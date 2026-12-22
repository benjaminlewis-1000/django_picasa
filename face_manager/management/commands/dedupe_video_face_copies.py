"""Collapse exact copies of the same video face (audit item S1).

Before 2026-12-22, a video that hit its per-video timeout partway through
saving its faces kept the ones already saved, stayed unprocessed, and the
retry created the same faces again. The pipeline is deterministic, so the
copies are exact: same video, same first/last timestamps, same box, same
thumbnail frame, same embedding.

For each group of exact copies this keeps one -- a copy tagged to a real
person first, then one confirmed to .ignore/.realignore (a human decision
too), then validated, then kps, then det_score, then lowest id -- folds
the others' rejected suggestions into it, and deletes the rest with
Face.delete() so their thumbnail files go too. A group is left alone, and
reported, if its copies are tagged to different real people, or if two
copies both have an embedding and they aren't essentially identical.
(Confirming a face to .ignore clears its embedding by design, so a
missing embedding isn't evidence either way; the exact box/timestamp
match is.)

Production on 2026-12-22 had 133 groups. Not all come from timeouts:
61 are on non-square-pixel videos re-processed by
redetect_sar_affected_videos, which skips embedding-less (e.g. ignored)
faces when matching and so can re-create them; 41 were created within
the same run, cause not yet known (see AUDIT_FINDINGS S1).

    manage.py dedupe_video_face_copies --dry-run
    manage.py dedupe_video_face_copies --yes
"""
import numpy as np
from django.core.management.base import BaseCommand
from django.db import transaction
from django.db.models import Count

from face_manager.models import Face
from django.conf import settings

from filepopulator.management.commands.merge_duplicate_videofiles import _has_real_label

HUMAN_IGNORE_NAMES = {settings.SOFT_IGNORE_NAME, '.realignore'}


def _survivor_key(info):
    """Lower sorts first (wins). Never discards a human decision: a real
    name beats a confirmed ignore, which beats an unreviewed copy."""
    name = info['person_name']
    return (
        0 if _has_real_label(name) else (1 if name in HUMAN_IGNORE_NAMES else 2),
        0 if info['validated'] else 1,
        0 if info['has_kps'] else 1,
        0 if info['has_det_score'] else 1,
        info['id'],
    )

COPY_KEY = [
    'source_video_file_id', 'video_first_timestamp_seconds', 'video_last_timestamp_seconds',
    'box_left', 'box_top', 'box_right', 'box_bottom', 'video_thumbnail_frame_seconds',
]
MIN_COPY_SIMILARITY = 0.999


def _cosine(a, b):
    if a is None or b is None:
        return None
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else None


def find_copy_groups():
    """Yields (survivor, losers, reason) per group of exact copies; reason
    is None for a group safe to collapse, otherwise why it's left alone."""
    keys = (
        Face.objects.filter(source_video_file__isnull=False)
        .values(*COPY_KEY).annotate(n=Count('id')).filter(n__gt=1)
    )
    for key in keys:
        filters = {k: key[k] for k in COPY_KEY}
        faces = list(Face.objects.filter(**filters).select_related('declared_name').order_by('id'))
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
        with_embedding = [f for f in [survivor] + losers if f.face_encoding_512 is not None]
        sims = [_cosine(with_embedding[0].face_encoding_512, f.face_encoding_512) for f in with_embedding[1:]]
        if any(sim is not None and sim < MIN_COPY_SIMILARITY for sim in sims):
            yield survivor, losers, "two copies' embeddings differ, so these may not be copies"
            continue
        yield survivor, losers, None


class Command(BaseCommand):
    help = "Collapse exact copies of the same video face left by timed-out retries (audit S1)."

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Report only.')
        parser.add_argument('--yes', action='store_true', help="Don't ask before deleting.")

    def handle(self, *args, dry_run=False, yes=False, **options):
        groups = list(find_copy_groups())
        safe = [(s, l) for s, l, reason in groups if reason is None]
        left_alone = [(s, l, reason) for s, l, reason in groups if reason is not None]
        n_delete = sum(len(l) for _, l in safe)

        self.stdout.write(
            f"{len(groups)} group(s) of exact copies: {len(safe)} to collapse ({n_delete} copies to "
            f"delete), {len(left_alone)} left alone."
        )
        for survivor, losers, reason in left_alone:
            ids = ', '.join(str(f.id) for f in [survivor] + losers)
            self.stdout.write(f"  left alone, {reason}: faces {ids}")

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
                if rejected != set(survivor.rejected_fields or []):
                    survivor.rejected_fields = sorted(rejected)
                    survivor.save(update_fields=['rejected_fields'])
                for f in losers:
                    f.delete()
                    deleted += 1
        self.stdout.write(f"Deleted {deleted} duplicate face(s).")
