#! /usr/bin/env python

# Manual version of the hourly sweep's video-face check (audit item H6,
# 2026-12-22): for each video face, does its thumbnail show a clear face
# where its box is, and if not, move it to a clear frame of the SAME
# subject within +/-1.5 s. The check and the fix live in
# face_manager/video_geometry.py, shared with video extraction (which now
# picks a clear frame when a face is first saved) and with the hourly
# sweep (FaceExtractor.reencode_missing_faces), which works through
# existing faces on its own -- this command is for doing that on demand,
# re-checking faces already marked, and listing what's flagged.
#
# History: built 2026-10-29 for faces whose box had landed on background
# (a since-fixed redetect bug). It used to pick "already checked" faces by
# whether they had LVFace, which the hourly job filled without checking,
# so it never saw most faces (H6); and its fix accepted any confident face
# nearest the old box, which could be a different person, and replaced
# the face's averaged embedding with a single-frame one. Faces now carry
# Face.video_geometry_status, and the fix requires the same subject
# (overlapping box) with a thumbnail that passes the check, and keeps
# face_encoding_512.
#
#   manage.py remediate_video_face_geometry                     # unchecked faces
#   manage.py remediate_video_face_geometry --recheck-status unresolved,failed
#   manage.py remediate_video_face_geometry --list failed      # or unresolved

import time
from collections import Counter, defaultdict

from django.conf import settings
from django.core.management.base import BaseCommand
from django.db.models import Q

from common.advisory_lock import advisory_lock
from face_manager import video_geometry
from face_manager.models import Face

STATUSES = [s.value for s in Face.VideoGeometryStatus]


class Command(BaseCommand):
    help = (
        "Checks video faces for a clear face at their box and moves any that aren't to a clear "
        "frame of the same subject nearby. Picks up faces not checked yet; see --recheck-status "
        "and --list-flagged."
    )

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Report outcomes, write nothing.')
        parser.add_argument('--limit', type=int, default=None, help='Only the first N faces.')
        parser.add_argument('--person-ids', type=str, default=None,
                            help='Comma-separated Person ids: faces declared or proposed to them.')
        parser.add_argument('--video-ids', type=str, default=None,
                            help='Comma-separated VideoFile ids: faces on these videos.')
        parser.add_argument('--lvface-sizes', type=str, default='B',
                            help='LVFace sizes to recompute for a moved face from its new frame '
                                 '(default B; empty disables).')
        parser.add_argument('--recheck-status', type=str, default='',
                            help=f'Also re-check faces already marked with these statuses '
                                 f'(comma-separated: {", ".join(STATUSES)}).')
        parser.add_argument('--recheck-all', action='store_true',
                            help='Re-check every video face, whatever its status.')
        parser.add_argument('--list', choices=['failed', 'unresolved'], default=None,
                            help='Only list video faces with this status that no one has named or '
                                 'ignored yet, by video, and exit.')

    def handle(self, *args, **options):
        if options['list']:
            return self._list(options['list'])
        # One run at a time. (Concurrent runs used to race on thumbnail
        # files, 2026-11-09; saves now lock the row and skip a face that
        # changed, but there's no point doing the same work twice.)
        with advisory_lock('face_manager.remediate_video_face_geometry') as acquired:
            if not acquired:
                self.stdout.write("Another remediate_video_face_geometry run holds the lock -- skipping.")
                return
            self._run(**options)

    def _list(self, status):
        by_video = defaultdict(list)
        for face in video_geometry.flagged_faces(status).select_related('source_video_file').order_by('id'):
            by_video[face.source_video_file].append(face)
        total = sum(len(f) for f in by_video.values())
        self.stdout.write(f"{total} {status} face(s) in {len(by_video)} video(s).")
        for video, faces in sorted(by_video.items(), key=lambda kv: kv[0].id):
            self.stdout.write(f"  video {video.id} {video.filename}")
            for face in faces:
                ts = face.video_thumbnail_frame_seconds
                self.stdout.write(f"    face {face.id}: {face.video_geometry_status}"
                                  f"{'' if ts is None else f' at {ts:.1f}s'}")

    @staticmethod
    def _ids(value):
        return [int(s) for s in value.split(',') if s.strip()] if value else None

    def _run(self, dry_run=False, limit=None, person_ids=None, video_ids=None, lvface_sizes='B',
             recheck_status='', recheck_all=False, **_):
        person_ids, video_ids = self._ids(person_ids), self._ids(video_ids)
        sizes = tuple(s.strip().upper() for s in lvface_sizes.split(',') if s.strip())
        recheck = [s.strip() for s in recheck_status.split(',') if s.strip()]
        unknown = set(recheck) - set(STATUSES)
        if unknown:
            self.stderr.write(f"Unknown status(es): {', '.join(sorted(unknown))}. Known: {', '.join(STATUSES)}")
            return

        qs = Face.objects.filter(source_video_file__isnull=False).select_related('source_video_file')
        if not recheck_all:
            qs = qs.filter(Q(video_geometry_status__isnull=True) | Q(video_geometry_status__in=recheck))
        if video_ids is not None:
            qs = qs.filter(source_video_file_id__in=video_ids)
        if person_ids is not None:
            qs = qs.filter(Q(declared_name_id__in=person_ids) | Q(poss_ident1_id__in=person_ids))
        qs = qs.order_by('id')
        if limit is not None:
            qs = qs[:limit]

        from video_face_pipeline import VideoFaceExtractor
        models = VideoFaceExtractor()
        outcomes, details, ffprobe_cache = Counter(), defaultdict(list), {}
        t0 = time.time()
        for n, face in enumerate(qs.iterator(chunk_size=500), 1):
            try:
                with video_geometry.face_timeout(video_geometry.PER_FACE_TIMEOUT_SECONDS):
                    outcome, detail = video_geometry.check_and_fix_video_face(
                        face, models, ffprobe_cache, lvface_sizes=sizes, dry_run=dry_run)
            except video_geometry.FaceCheckTimeout:
                detail = f'timed out after {video_geometry.PER_FACE_TIMEOUT_SECONDS}s'
                outcome = video_geometry.FAILED if dry_run else video_geometry.mark_failed(face, detail)[0]
            except Exception as e:
                detail = f'{type(e).__name__}: {e}'
                settings.LOGGER.error(f"video face {face.id}: geometry check crashed: {detail}", exc_info=True)
                outcome = video_geometry.FAILED if dry_run else video_geometry.mark_failed(face, detail)[0]
            outcomes[outcome] += 1
            if outcome in (video_geometry.UNRESOLVED, video_geometry.FAILED):
                details[outcome].append((face.id, detail))
            if n % 100 == 0:
                self.stdout.write(f"  ...{n} checked ({n / (time.time() - t0):.2f}/s): {dict(outcomes)}")

        total = sum(outcomes.values())
        self.stdout.write(
            f"\nChecked {total} video face(s) in {time.time() - t0:.0f}s{' (dry run)' if dry_run else ''}.\n"
            f"  {outcomes[video_geometry.OK]} ok (clear face where the box is).\n"
            f"  {outcomes[video_geometry.FIXED]} moved to a clear frame of the same subject.\n"
            f"  {outcomes[video_geometry.UNRESOLVED]} unresolved -- no clear frame of the subject "
            f"within {video_geometry.SEARCH_WINDOW_SECONDS:g}s; left as is.\n"
            f"  {outcomes[video_geometry.FAILED]} failed -- the video couldn't be read or searched, or it timed out.\n"
            f"  {outcomes[video_geometry.SKIPPED_CHANGED]} skipped because the face changed (or was deleted) "
            f"while this ran."
        )
        for outcome in (video_geometry.FAILED, video_geometry.UNRESOLVED):
            if details[outcome]:
                self.stdout.write(f"\n{outcome.capitalize()} faces (first 50):")
                for face_id, detail in details[outcome][:50]:
                    self.stdout.write(f"  {face_id}{f': {detail}' if detail else ''}")
        if not dry_run:
            video_geometry.refresh_alerts(
                newly_flagged=outcomes[video_geometry.FAILED])
