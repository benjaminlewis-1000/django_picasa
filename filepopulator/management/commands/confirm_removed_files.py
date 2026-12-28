"""Delete the photo/video rows under a folder whose files are really gone,
for when the scheduled removal pass's guards (filepopulator/
removal_guard.py) are holding off -- e.g. a whole folder, or more than
half of a root, was deleted on purpose. The same thing can be confirmed
from the alert in the app's notification bell; both use
filepopulator/removal_confirm.py.

Without --yes it only reports what would be deleted, including how many
human-tagged faces go with it. With --yes it deletes those rows straight
away (no grace period -- this is the human confirmation the grace period
stands in for). Only database rows and the app's own thumbnails/
transcodes go; the library is mounted read-only.

It refuses to run while any file under the folder can't be checked
(permission/I/O errors), since that looks like a disk problem, not a
deletion, and while a photo or video scan is running. Deleting most of a
root (the root missing or empty, or more than half its photos or videos)
also needs --whole-root: that usually means a disk that didn't mount.

    manage.py confirm_removed_files --root /photos/Some/Folder
    manage.py confirm_removed_files --root /photos/Some/Folder --yes

--root can be any folder, not just a configured root; only rows under it
are considered.
"""
from django.core.management.base import BaseCommand, CommandError

from filepopulator import removal_confirm


class Command(BaseCommand):
    help = "Delete photo/video rows under --root whose files are gone (report only without --yes)."

    def add_arguments(self, parser):
        parser.add_argument('--root', required=True, help='Folder whose missing files should be removed.')
        parser.add_argument('--yes', action='store_true', help='Actually delete (otherwise just report).')
        parser.add_argument('--whole-root', action='store_true',
                            help='Also needed when this deletes most of a root, or a root that is missing or empty.')

    def handle(self, *args, root, yes, whole_root, **options):
        folder = removal_confirm.normalize_folder(root)
        if folder is None:
            raise CommandError("--root has to be an absolute path.")

        with removal_confirm.scan_locks() as acquired:
            if not acquired:
                raise CommandError("A photo or video scan is running. Try again once it has finished.")

            scan = removal_confirm.Scan(folder)
            if scan.unreadable:
                raise CommandError(
                    f"{scan.unreadable} file(s) under {folder} couldn't be checked (permission or I/O "
                    f"error). That looks like a disk problem, not a deletion -- not removing anything."
                )
            for _, label in removal_confirm.MODELS:
                n_faces, people = removal_confirm.face_counts(scan, labels=[label])
                self.stdout.write(
                    f"{label}s under {folder} with their file gone: {scan.count(label)} "
                    f"({n_faces} faces, {sum(people.values())} of them tagged to a real person)"
                )
            if not scan.total:
                self.stdout.write("Nothing to remove.")
                return

            reference_root = removal_confirm.root_containing(folder) or folder
            reason = removal_confirm.whole_root_reason(scan, reference_root)
            if reason:
                self.stdout.write(
                    f"This deletes a whole root: {reason}. If a disk or share isn't mounted, remount it "
                    f"instead -- the files would come back."
                )
            if not yes:
                flags = '--yes --whole-root' if reason else '--yes'
                self.stdout.write(f"Report only. Re-run with {flags} to delete these rows and their faces.")
                return
            if reason and not whole_root:
                raise CommandError("This deletes a whole root, so it needs --whole-root as well as --yes.")

            done = removal_confirm.delete_missing_rows(scan)
            self.stdout.write(f"Deleted {done['photo']} photo row(s).")
            self.stdout.write(f"Deleted {done['video']} video row(s).")
            if done['kept']:
                self.stdout.write(f"Kept {done['kept']} whose file came back while this ran.")
            dismissed = removal_confirm.finish(reference_root)
            if dismissed:
                self.stdout.write(f"Dismissed {dismissed} alert(s) about {reference_root}.")
