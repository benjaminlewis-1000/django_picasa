"""Collapse video faces that are copies of each other: two or more face
rows in the same video whose thumbnails are the same moment (within
SAME_FRAME_SECONDS) with overlapping boxes (IoU >= MIN_BOX_IOU) -- the same
detection recorded more than once. Audit items S1 and H7.

Where they came from (production, 2026-12-22/23):
  * exact copies from timed-out retries (S1, fixed at the source by making
    each video's faces all-or-nothing);
  * a brief second track beside someone's face whose redetect snapped onto
    that face (H7, fixed at the source by REDETECT_MIN_TRACK_IOU);
  * videos extracted twice without clearing the old faces (H7, refused at
    the source by VideoAlreadyHasFaces);
  * two groups both rewritten from one frame by the old geometry fix,
    which had no same-person guard.

For each set of copies this keeps one -- a copy tagged to a real person
first, then one confirmed to .ignore/.realignore (a human decision too),
then validated, then kps, then det_score, then lowest id -- extends its
appearance span to cover all the copies, folds the others' rejected
suggestions into it, and deletes the rest with Face.delete() so their
thumbnail files go too.

A set whose copies are all named the same person is merged even if
their embeddings differ: someone already decided. Otherwise a set is left
alone, and reported, if its copies carry conflicting
decisions -- tagged to different real people, or named on one copy and
confirmed ignore on another -- or if two copies both have an embedding
and they look like different people (cosine below MIN_IDENTITY_COSINE):
those are for a human to decide (user, 2026-12-23). Once someone makes
the copies agree, the next run merges them.
(Confirming a face to .ignore clears its embedding by design, so a
missing embedding isn't evidence either way; the shared frame and box
are.)

    manage.py dedupe_video_face_copies --dry-run
    manage.py dedupe_video_face_copies --yes
"""
from collections import defaultdict

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import transaction

from face_manager.models import Face
from face_manager.video_geometry import box_iou

from filepopulator.management.commands.merge_duplicate_videofiles import _has_real_label

HUMAN_IGNORE_NAMES = {settings.SOFT_IGNORE_NAME, '.realignore'}
SAME_FRAME_SECONDS = 0.05
MIN_BOX_IOU = 0.5
# Copies from one detection that look like different people (production
# 2026-12-23: 194 of 210 checkable sets were >= 0.6, 16 below) are left
# for a human rather than merged.
MIN_IDENTITY_COSINE = 0.6


def _survivor_key(info):
    """Lower sorts first (wins). Never discards a human decision: a named
    copy, then a confirmed-ignore one, beats an unreviewed copy. (A set
    with both a name and an ignore is left alone, see find_copy_groups.)"""
    name = info['person_name']
    return (
        0 if _has_real_label(name) else (1 if name in HUMAN_IGNORE_NAMES else 2),
        0 if info['validated'] else 1,
        0 if info['has_kps'] else 1,
        0 if info['has_det_score'] else 1,
        info['id'],
    )


def _cosine(a, b):
    if a is None or b is None:
        return None
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else None


def _copy_sets():
    """Lists of face ids that are copies of each other (union-find over
    same-video pairs: thumbnails within SAME_FRAME_SECONDS, boxes
    overlapping at least MIN_BOX_IOU)."""
    by_video = defaultdict(list)
    rows = Face.objects.filter(
        source_video_file__isnull=False, video_thumbnail_frame_seconds__isnull=False,
    ).values_list('id', 'source_video_file_id', 'video_thumbnail_frame_seconds',
                  'box_left', 'box_top', 'box_right', 'box_bottom')
    for row in rows.iterator(chunk_size=5000):
        by_video[row[1]].append(row)

    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for faces in by_video.values():
        faces.sort(key=lambda r: r[2])
        for i in range(len(faces)):
            for j in range(i + 1, len(faces)):
                if faces[j][2] - faces[i][2] > SAME_FRAME_SECONDS:
                    break
                if box_iou(faces[i][3:7], faces[j][3:7]) >= MIN_BOX_IOU:
                    parent[find(faces[i][0])] = find(faces[j][0])

    sets = defaultdict(list)
    for face_id in parent:
        sets[find(face_id)].append(face_id)
    return [sorted(ids) for ids in sets.values() if len(ids) > 1]


def find_copy_groups():
    """Yields (survivor, losers, reason) per set of copies; reason is None
    for a set safe to collapse, otherwise why it's left alone."""
    for ids in _copy_sets():
        faces = list(Face.objects.filter(id__in=ids).select_related('declared_name').order_by('id'))
        if len(faces) < 2:
            continue
        infos = [{
            'face': f,
            'id': f.pk,
            'validated': f.validated,
            'person_name': f.declared_name.person_name,
            'has_kps': f.kps is not None,
            'has_det_score': f.det_score is not None,
        } for f in faces]
        infos.sort(key=_survivor_key)
        survivor, losers = infos[0]['face'], [i['face'] for i in infos[1:]]

        real_labels = {i['person_name'] for i in infos if _has_real_label(i['person_name'])}
        if len(real_labels) > 1:
            yield survivor, losers, f"tagged to different people ({', '.join(sorted(real_labels))})"
            continue
        if real_labels and any(i['person_name'] in HUMAN_IGNORE_NAMES for i in infos):
            yield survivor, losers, f"named {next(iter(real_labels))} on one copy and ignored on another"
            continue
        if len(real_labels) == 1 and all(_has_real_label(i['person_name']) for i in infos):
            # Every copy named the same person: a human already decided
            # they're one person, whatever the embeddings say (user,
            # 2026-12-23) -- groups of one person at different angles can
            # average out well under MIN_IDENTITY_COSINE.
            yield survivor, losers, None
            continue
        with_embedding = [f for f in faces if f.face_encoding_512 is not None]
        sims = [_cosine(a.face_encoding_512, b.face_encoding_512)
                for n, a in enumerate(with_embedding) for b in with_embedding[n + 1:]]
        sims = [s for s in sims if s is not None]
        if sims and min(sims) < MIN_IDENTITY_COSINE:
            yield survivor, losers, (f"embeddings differ (lowest similarity {min(sims):.2f}), "
                                     f"may be different people")
            continue
        yield survivor, losers, None


class Command(BaseCommand):
    help = "Collapse video faces recorded more than once for the same frame and box (audit S1/H7)."

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Report only.')
        parser.add_argument('--yes', action='store_true', help="Don't ask before deleting.")

    def handle(self, *args, dry_run=False, yes=False, **options):
        groups = list(find_copy_groups())
        safe = [(s, l) for s, l, reason in groups if reason is None]
        left_alone = [(s, l, reason) for s, l, reason in groups if reason is not None]
        n_delete = sum(len(l) for _, l in safe)

        self.stdout.write(
            f"{len(groups)} group(s) of copies: {len(safe)} to collapse ({n_delete} copies to "
            f"delete), {len(left_alone)} left alone."
        )
        for survivor, losers, reason in left_alone:
            ids = ', '.join(str(f.id) for f in [survivor] + losers)
            self.stdout.write(f"  left alone, {reason}: video {survivor.source_video_file_id}, faces {ids}")

        if dry_run or not safe:
            return
        if not yes and input(f"Delete {n_delete} duplicate face(s)? y/N: ").strip().lower() != 'y':
            self.stdout.write("Nothing deleted.")
            return

        deleted = 0
        for survivor, losers in safe:
            with transaction.atomic():
                rejected = set(survivor.rejected_fields or [])
                for f in losers:
                    rejected |= set(f.rejected_fields or [])
                firsts = [f.video_first_timestamp_seconds for f in [survivor] + losers
                          if f.video_first_timestamp_seconds is not None]
                lasts = [f.video_last_timestamp_seconds for f in [survivor] + losers
                         if f.video_last_timestamp_seconds is not None]
                update = {}
                if rejected != set(survivor.rejected_fields or []):
                    update['rejected_fields'] = sorted(rejected)
                if firsts and min(firsts) != survivor.video_first_timestamp_seconds:
                    update['video_first_timestamp_seconds'] = min(firsts)
                if lasts and max(lasts) != survivor.video_last_timestamp_seconds:
                    update['video_last_timestamp_seconds'] = max(lasts)
                if update:
                    for field, value in update.items():
                        setattr(survivor, field, value)
                    survivor.save(update_fields=list(update))
                for f in losers:
                    f.delete()
                    deleted += 1
        self.stdout.write(f"Deleted {deleted} duplicate face(s).")
