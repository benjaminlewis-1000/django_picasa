"""Apply saved video face data to videos' Face rows (the video face
re-pin's apply stage; rules in face_manager/video_repin.py).

    manage.py repin_video_faces                    # every computed, not-yet-applied video
    manage.py repin_video_faces --video-ids 12,34  # just these (re-applies if already applied)
    manage.py repin_video_faces --limit 20
    manage.py repin_video_faces --dry-run          # plan and report only

New videos get this as part of extraction; this is for videos whose faces
came from the previous extraction path. One transaction per video; safe
to stop and re-run (applied videos are skipped).
"""
import time
from collections import Counter

from django.core.management.base import BaseCommand, CommandError

from common.advisory_lock import advisory_lock
from common.error_log import log_error
from face_manager import video_repin
from filepopulator.models import VideoFile


class Command(BaseCommand):
    help = "Reconcile videos' Face rows with their saved face data (video face re-pin)."

    def add_arguments(self, parser):
        parser.add_argument('--video-ids', default=None,
                            help='Comma-separated VideoFile ids (re-applied even if already applied).')
        parser.add_argument('--limit', type=int, default=None, help='Stop after this many videos.')
        parser.add_argument('--dry-run', action='store_true', help='Plan and report only; change nothing.')

    def handle(self, *args, **opts):
        if opts['video_ids']:
            try:
                ids = [int(x) for x in opts['video_ids'].split(',') if x.strip()]
            except ValueError:
                raise CommandError('--video-ids takes comma-separated integers')
            videos = VideoFile.objects.filter(id__in=ids).order_by('id')
        else:
            videos = video_repin.apply_queue()
        ids = list(videos.values_list('id', flat=True))
        if opts['limit'] is not None:
            ids = ids[:opts['limit']]
        verb = 'Planning' if opts['dry_run'] else 'Applying'
        self.stdout.write(f'{verb} saved face data for {len(ids)} video(s).')

        with advisory_lock('face_manager.repin_video_faces') as acquired:
            if not acquired:
                raise CommandError('Another repin_video_faces run is in progress.')
            totals = Counter()
            deleted = untouched = failed = errors = skipped = crashed = 0
            start = time.time()
            for n, vid in enumerate(ids, 1):
                video = VideoFile.objects.filter(id=vid).first()
                if video is None:
                    continue
                try:
                    result = video_repin.apply_video_face_data(video, dry_run=opts['dry_run'])
                except Exception as e:
                    crashed += 1
                    message = f'video {vid} ({video.filename}): {type(e).__name__}: {e}'
                    self.stdout.write(self.style.ERROR(message))
                    if not opts['dry_run']:
                        log_error('face_manager.repin_video_faces', message, related_video_id=vid)
                    continue
                self.stdout.write(video_repin.describe(result))
                if not result['applied']:
                    skipped += 1
                    continue
                totals.update(result['counts'])
                deleted += result['deleted']
                untouched += result['untouched']
                failed += len(result['failed_face_ids'])
                errors += result['errors']
                if n % 200 == 0:
                    self.stdout.write(f'  ... {n}/{len(ids)} in {time.time() - start:.0f}s')

        groups = sum(totals.values())
        self.stdout.write(self.style.SUCCESS(
            f"{'Would apply' if opts['dry_run'] else 'Applied'}: {len(ids) - skipped - crashed} video(s), "
            f"{groups} group(s): {totals[video_repin.NAMED]} named, {totals[video_repin.IGNORE]} ignore, "
            f"{totals[video_repin.UNASSIGNED]} unassigned, {totals[video_repin.CONFLICT]} conflict -> "
            f"unassigned, {totals[video_repin.NEW]} new; {deleted} duplicate face(s) deleted; "
            f"{untouched} old face(s) unmatched and left as is; {failed} face(s) whose video "
            f"couldn't be searched for a clear thumbnail; {errors} group(s) failed to save; "
            f"{skipped} video(s) skipped; {crashed} video(s) failed. {time.time() - start:.0f}s."))
