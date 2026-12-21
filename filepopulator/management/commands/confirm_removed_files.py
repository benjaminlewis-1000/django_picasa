"""Delete the photo/video rows under one root whose files are really gone,
for when the scheduled removal pass's guards (filepopulator/
removal_guard.py) are holding off -- e.g. a whole folder, or more than
half of a root, was deleted on purpose.

Without --yes it only reports what would be deleted, including how many
human-tagged faces go with it. With --yes it deletes those rows straight
away (no grace period -- this is the human confirmation the grace period
stands in for). It refuses to run while any file under the root can't be
checked (permission/I/O errors), since that looks like a disk problem,
not a deletion.

    manage.py confirm_removed_files --root /photos/Some/Folder
    manage.py confirm_removed_files --root /photos/Some/Folder --yes

--root can be any folder, not just a configured root; only rows under it
are considered.
"""
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from face_manager.models import Face
from filepopulator.models import ImageFile, VideoFile
from filepopulator.removal_guard import MISSING, UNKNOWN, file_status


class Command(BaseCommand):
    help = "Delete photo/video rows under --root whose files are gone (report only without --yes)."

    def add_arguments(self, parser):
        parser.add_argument('--root', required=True, help='Folder whose missing files should be removed.')
        parser.add_argument('--yes', action='store_true', help='Actually delete (otherwise just report).')

    def handle(self, *args, root, yes, **options):
        root = root.rstrip('/') or '/'
        prefix = root if root.endswith('/') else root + '/'

        plan = []
        for model, label, face_fk in (
            (ImageFile, 'photo', 'source_image_file'),
            (VideoFile, 'video', 'source_video_file'),
        ):
            missing, unknown = [], 0
            for pk, filename in model.objects.filter(filename__startswith=prefix).values_list('id', 'filename'):
                status = file_status(filename)
                if status == MISSING:
                    missing.append(pk)
                elif status == UNKNOWN:
                    unknown += 1
            if unknown:
                raise CommandError(
                    f"{unknown} {label} file(s) under {root} couldn't be checked (permission or I/O "
                    f"error). That looks like a disk problem, not a deletion -- not removing anything."
                )
            faces = Face.objects.filter(**{f'{face_fk}__in': missing})
            tagged = faces.exclude(declared_name__person_name__in=settings.IGNORED_NAMES).exclude(
                declared_name__person_name=settings.BLANK_FACE_NAME,
            ).count()
            plan.append((model, label, missing, faces.count(), tagged))

        for _, label, missing, n_faces, tagged in plan:
            self.stdout.write(
                f"{label}s under {root} with their file gone: {len(missing)} "
                f"({n_faces} faces, {tagged} of them tagged to a real person)"
            )

        if not any(missing for _, _, missing, _, _ in plan):
            self.stdout.write("Nothing to remove.")
            return
        if not yes:
            self.stdout.write("Report only. Re-run with --yes to delete these rows and their faces.")
            return

        for model, label, missing, _, _ in plan:
            deleted = 0
            # Per-instance delete() so thumbnail files are cleaned up too.
            for obj in model.objects.filter(pk__in=missing).iterator():
                obj.delete()
                deleted += 1
            self.stdout.write(f"Deleted {deleted} {label} row(s).")
