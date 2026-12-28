"""Audit item H1 (2026-12-20): the removal pass must not delete rows when
a root is missing/empty, when most of a root vanishes at once, or when a
file can't be checked -- and it must only run after a complete scan.

Rows here are bulk_create()d with placeholder files on disk: the removal
pass only stat()s paths, so real image content isn't needed.

Run with: manage.py test filepopulator.tests.test_removal_guard
"""
import binascii
import errno
import os
import shutil
import tempfile
import zlib
from datetime import timedelta
from io import StringIO
from unittest import mock

import psycopg2
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import connection
from django.test import TestCase, override_settings
from django.utils import timezone

from common.models import ApplicationError
from filepopulator import removal_guard
from filepopulator.models import Directory, ImageFile, PhotoCollection, VideoFile
from filepopulator.removal_guard import MISSING, PRESENT, UNKNOWN, file_status, root_problem
from filepopulator.scripts import delete_removed_photos
from filepopulator.video_scripts import delete_removed_videos

PAST_GRACE = settings.MISSING_FILE_GRACE_PERIOD + timedelta(minutes=1)


def _hex():
    return binascii.hexlify(os.urandom(16)).decode()


class _RootFixture:
    def make_root(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        # Something that isn't a tracked file, so removing every tracked
        # file doesn't make the root itself empty.
        open(os.path.join(root, 'README'), 'w').close()
        return root

    def make_rows(self, root, n, model=ImageFile, **extra):
        directory, _ = Directory.objects.get_or_create(dir_path=root)
        paths = []
        objs = []
        for i in range(n):
            path = os.path.join(root, f'f{i:04d}.jpg' if model is ImageFile else f'v{i:04d}.mp4')
            open(path, 'w').close()
            paths.append(path)
            fields = dict(filename=path, directory=directory, width=10, height=10, **extra)
            if model is ImageFile:
                fields.update(pixel_hash=_hex(), file_hash=_hex())
            objs.append(model(**fields))
        model.objects.bulk_create(objs)
        return paths

    def missing_since(self, path, model=ImageFile):
        return model.objects.get(filename=path).missing_since


class FileStatusTests(_RootFixture, TestCase):

    def test_present_missing_and_wrong_type(self):
        root = self.make_root()
        path = os.path.join(root, 'README')
        self.assertEqual(file_status(path), PRESENT)
        self.assertEqual(file_status(os.path.join(root, 'nope.jpg')), MISSING)
        self.assertEqual(file_status(os.path.join(path, 'under_a_file.jpg')), MISSING)
        self.assertEqual(file_status(root), MISSING)  # a directory isn't the tracked file

    def test_permission_and_io_errors_are_unknown_not_missing(self):
        for exc in (PermissionError(errno.EACCES, 'denied'), OSError(errno.EIO, 'I/O error')):
            with mock.patch('filepopulator.removal_guard.os.stat', side_effect=exc):
                self.assertEqual(file_status('/whatever.jpg'), UNKNOWN, exc)

    def test_root_problem(self):
        root = self.make_root()
        self.assertIsNone(root_problem(root))
        self.assertEqual(root_problem(os.path.join(root, 'nope')), 'does not exist')
        self.assertEqual(root_problem(os.path.join(root, 'README')), 'is not a directory')
        empty = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, empty, ignore_errors=True)
        self.assertEqual(root_problem(empty), 'is empty')


class RemovalPassGuardTests(_RootFixture, TestCase):

    def test_small_removal_is_marked_then_deleted_after_grace(self):
        root = self.make_root()
        paths = self.make_rows(root, 10)
        os.remove(paths[0])
        os.remove(paths[1])

        delete_removed_photos(roots=[root])
        self.assertIsNotNone(self.missing_since(paths[0]))
        self.assertIsNone(self.missing_since(paths[2]))

        ImageFile.objects.filter(filename__in=paths[:2]).update(missing_since=timezone.now() - PAST_GRACE)
        delete_removed_photos(roots=[root])
        self.assertFalse(ImageFile.objects.filter(filename__in=paths[:2]).exists())
        self.assertEqual(ImageFile.objects.count(), 8)
        self.assertEqual(ApplicationError.objects.count(), 0)

    def test_emptied_root_touches_nothing(self):
        # What an unmounted disk looks like from inside the container:
        # the bind-mount source is an empty directory.
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        paths = self.make_rows(root, 5)
        for p in paths:
            os.remove(p)

        summary = delete_removed_photos(roots=[root])

        self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 0)
        self.assertEqual(summary['skipped_roots'], {root: 'is empty'})
        error = ApplicationError.objects.get()
        self.assertEqual(error.source, 'filepopulator.removal_guard.root_unavailable')
        self.assertIn(root, error.message)

    def test_missing_root_does_not_delete_rows_already_past_grace(self):
        root = self.make_root()
        paths = self.make_rows(root, 3)
        ImageFile.objects.update(missing_since=timezone.now() - PAST_GRACE)
        shutil.rmtree(root)

        delete_removed_photos(roots=[root])

        self.assertEqual(ImageFile.objects.count(), 3)

    def test_root_alert_is_raised_once_per_outage(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for p in self.make_rows(root, 3):
            os.remove(p)

        for _ in range(3):
            delete_removed_photos(roots=[root])
        self.assertEqual(ApplicationError.objects.count(), 1)

        # Dismissed while still broken: a fresh alert, once.
        ApplicationError.objects.update(dismissed=True)
        delete_removed_photos(roots=[root])
        delete_removed_photos(roots=[root])
        self.assertEqual(ApplicationError.objects.filter(dismissed=False).count(), 1)

    @override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5)
    def test_most_of_a_root_vanishing_at_once_is_blocked(self):
        root = self.make_root()
        paths = self.make_rows(root, 10)
        for p in paths[:6]:
            os.remove(p)

        for _ in range(2):  # alerts once two passes in a row see it
            summary = delete_removed_photos(roots=[root])
            self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 0)
            self.assertIn(root, summary['skipped_roots'])
        error = ApplicationError.objects.get()
        self.assertEqual(error.source, 'filepopulator.removal_guard.mass_missing')
        self.assertIn('confirm_removed_files', error.message)

    @override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5)
    def test_block_needs_the_minimum_count_too(self):
        # 3 of 4 is over half, but a handful of files isn't a disk failure.
        root = self.make_root()
        paths = self.make_rows(root, 4)
        for p in paths[:3]:
            os.remove(p)
        delete_removed_photos(roots=[root])
        self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 3)

    @override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5)
    def test_rows_marked_on_an_earlier_pass_do_not_count_toward_the_block(self):
        # e.g. after confirm_removed_files, or a gradual cleanup: rows
        # already marked carry on through the grace period.
        root = self.make_root()
        paths = self.make_rows(root, 10)
        for p in paths[:6]:
            os.remove(p)
        ImageFile.objects.filter(filename__in=paths[:6]).update(missing_since=timezone.now() - PAST_GRACE)

        delete_removed_photos(roots=[root])

        self.assertEqual(ImageFile.objects.count(), 4)
        self.assertEqual(ApplicationError.objects.count(), 0)

    def _big_batch_in_subfolder(self, n_total=10, n_gone=4):
        root = self.make_root()
        # A configured root, as every root is on the live system: otherwise
        # confirm_removed_files would treat the emptied subfolder as a root
        # of its own, and want --whole-root.
        PhotoCollection.objects.create(name=f'Batch {root}', root_directory=root)
        sub = os.path.join(root, 'Old trip')
        os.makedirs(sub)
        keep = self.make_rows(root, n_total - n_gone)
        gone = self.make_rows(sub, n_gone)
        for p in gone:
            os.remove(p)
        return root, sub, keep, gone

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_large_batch_waits_for_confirmation(self):
        # Under half the root, so not a "bad disk" -- but big enough that
        # a human has to confirm it rather than it going by default.
        root, sub, keep, gone = self._big_batch_in_subfolder()

        for _ in range(2):
            summary = delete_removed_photos(roots=[root])
            self.assertIn(root, summary['skipped_roots'])
            self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 0)

        error = ApplicationError.objects.get()  # once, not once per pass
        self.assertEqual(error.source, 'filepopulator.removal_guard.mass_missing')
        self.assertIn('needs a human to confirm', error.message)
        self.assertIn(f'{sub} (4)', error.message)  # says which folder
        self.assertIn('confirm_removed_files', error.message)

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_confirming_the_batch_removes_it_and_unblocks_the_root(self):
        root, sub, keep, gone = self._big_batch_in_subfolder()
        delete_removed_photos(roots=[root])

        call_command('confirm_removed_files', '--root', sub, '--yes', stdout=StringIO())

        self.assertFalse(ImageFile.objects.filter(filename__in=gone).exists())
        self.assertEqual(ImageFile.objects.filter(filename__in=keep).count(), len(keep))
        summary = delete_removed_photos(roots=[root])
        self.assertEqual(summary['skipped_roots'], {})

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_a_batch_that_comes_back_resolves_itself(self):
        # e.g. a slow copy-then-delete move between shares: blocked while
        # the copies aren't there yet, fine once they are.
        root, sub, keep, gone = self._big_batch_in_subfolder()
        delete_removed_photos(roots=[root])
        for p in gone:
            open(p, 'w').close()

        summary = delete_removed_photos(roots=[root])

        self.assertEqual(summary['skipped_roots'], {})
        self.assertEqual(ImageFile.objects.count(), 10)
        self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 0)

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_move_straddling_a_scan_never_alerts(self):
        # 2026-12-24: a folder moved while a scan ran -- its walk had passed
        # the new folder, then the files left the old one -- so one pass
        # saw 815 photos gone. The next scan matched them as moves.
        root, sub, keep, gone = self._big_batch_in_subfolder()
        summary = delete_removed_photos(roots=[root])
        self.assertIn(root, summary['skipped_roots'])           # still blocked...
        self.assertEqual(ApplicationError.objects.count(), 0)   # ...but no alert yet
        self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 0)

        # The next scan re-points the moved rows (here: the files are back).
        for p in gone:
            open(p, 'w').close()
        summary = delete_removed_photos(roots=[root])
        self.assertEqual(summary['skipped_roots'], {})
        self.assertEqual(ApplicationError.objects.count(), 0)

        # A later, unrelated disappearance starts from scratch: one pass, no alert.
        for p in gone:
            os.remove(p)
        delete_removed_photos(roots=[root])
        self.assertEqual(ApplicationError.objects.count(), 0)

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_alert_is_dismissed_once_the_files_are_back(self):
        root, sub, keep, gone = self._big_batch_in_subfolder()
        delete_removed_photos(roots=[root])
        delete_removed_photos(roots=[root])
        self.assertEqual(ApplicationError.objects.filter(dismissed=False).count(), 1)

        for p in gone:
            open(p, 'w').close()
        delete_removed_photos(roots=[root])
        error = ApplicationError.objects.get()
        self.assertTrue(error.dismissed)
        self.assertIsNotNone(error.dismissed_at)

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_alert_is_dismissed_once_confirmed(self):
        root, sub, keep, gone = self._big_batch_in_subfolder()
        delete_removed_photos(roots=[root])
        delete_removed_photos(roots=[root])
        call_command('confirm_removed_files', '--root', sub, '--yes', stdout=StringIO())
        delete_removed_photos(roots=[root])
        self.assertTrue(ApplicationError.objects.get().dismissed)

    @override_settings(REMOVAL_CONFIRM_COUNT=3, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_photo_and_video_alerts_for_one_root_are_separate(self):
        root = self.make_root()
        for name in ('gone', 'kept'):
            os.makedirs(os.path.join(root, name))
        photos = self.make_rows(os.path.join(root, 'gone'), 4)
        videos = self.make_rows(os.path.join(root, 'gone'), 4, model=VideoFile)
        self.make_rows(os.path.join(root, 'kept'), 6)
        for p in photos + videos:
            os.remove(p)

        delete_removed_videos(roots=[root])
        delete_removed_photos(roots=[root])          # first photo sighting: the video one doesn't count
        self.assertEqual(ApplicationError.objects.count(), 0)
        delete_removed_videos(roots=[root])
        delete_removed_photos(roots=[root])
        alerts = ApplicationError.objects.filter(source='filepopulator.removal_guard.mass_missing')
        self.assertEqual(alerts.count(), 2)          # one each: the video alert didn't block the photo one
        self.assertEqual(alerts.filter(message__contains='photos tracked under').count(), 1)
        self.assertEqual(alerts.filter(message__contains='videos tracked under').count(), 1)

        for p in photos:                              # only the photos come back
            open(p, 'w').close()
        delete_removed_photos(roots=[root])
        self.assertTrue(alerts.get(message__contains='photos tracked under').dismissed)
        self.assertFalse(alerts.get(message__contains='videos tracked under').dismissed)

    @override_settings(REMOVAL_CONFIRM_COUNT=5, REMOVAL_BLOCK_MIN_COUNT=50)
    def test_batches_under_the_confirm_count_go_through_normally(self):
        root, sub, keep, gone = self._big_batch_in_subfolder(n_total=10, n_gone=4)
        delete_removed_photos(roots=[root])
        self.assertEqual(ImageFile.objects.filter(missing_since__isnull=False).count(), 4)
        self.assertEqual(ApplicationError.objects.count(), 0)

    def test_unreadable_files_are_left_alone(self):
        root = self.make_root()
        paths = self.make_rows(root, 4)
        os.remove(paths[0])
        ImageFile.objects.filter(filename=paths[1]).update(missing_since=timezone.now() - PAST_GRACE)
        real_stat = os.stat

        def flaky_stat(path, *args, **kwargs):
            if path in (paths[1], paths[2]):
                raise OSError(errno.EIO, 'I/O error')
            return real_stat(path, *args, **kwargs)

        with mock.patch('filepopulator.removal_guard.os.stat', side_effect=flaky_stat):
            summary = delete_removed_photos(roots=[root])

        self.assertEqual(summary['unknown'], 2)
        self.assertIsNotNone(self.missing_since(paths[0]))   # really gone: marked
        self.assertTrue(ImageFile.objects.filter(filename=paths[1]).exists())  # not deleted
        self.assertIsNone(self.missing_since(paths[2]))      # not marked
        self.assertEqual(
            ApplicationError.objects.get().source, 'filepopulator.removal_guard.unreadable_files',
        )

    def test_rows_outside_every_root_are_never_touched(self):
        root = self.make_root()
        elsewhere = self.make_root()
        outside = self.make_rows(elsewhere, 2)
        for p in outside:
            os.remove(p)
        ImageFile.objects.filter(filename=outside[0]).update(missing_since=timezone.now() - PAST_GRACE)
        self.make_rows(root, 2)

        summary = delete_removed_photos(roots=[root])

        self.assertEqual(summary['outside_roots'], 2)
        self.assertTrue(ImageFile.objects.filter(filename=outside[0]).exists())
        self.assertIsNone(self.missing_since(outside[1]))

    def test_reappeared_file_is_cleared_even_when_the_root_is_blocked(self):
        root = self.make_root()
        paths = self.make_rows(root, 3)
        ImageFile.objects.filter(filename=paths[0]).update(missing_since=timezone.now())
        with override_settings(REMOVAL_BLOCK_MIN_COUNT=1, REMOVAL_BLOCK_FRACTION=0.4):
            os.remove(paths[1])
            os.remove(paths[2])
            delete_removed_photos(roots=[root])
        self.assertIsNone(self.missing_since(paths[0]))

    def test_default_roots_come_from_photo_collections(self):
        root = self.make_root()
        PhotoCollection.objects.create(name='Guard test', root_directory=root)
        paths = self.make_rows(root, 3)
        os.remove(paths[0])
        delete_removed_photos()
        self.assertIsNotNone(self.missing_since(paths[0]))

    def test_videos_get_the_same_guard(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        paths = self.make_rows(root, 3, model=VideoFile)
        VideoFile.objects.update(missing_since=timezone.now() - PAST_GRACE)
        for p in paths:
            os.remove(p)

        delete_removed_videos(roots=[root])

        self.assertEqual(VideoFile.objects.count(), 3)
        self.assertEqual(ApplicationError.objects.get().source, 'filepopulator.removal_guard.root_unavailable')

    def test_default_video_roots_include_extra_video_roots(self):
        photo_root = self.make_root()
        video_root = self.make_root()
        PhotoCollection.objects.create(
            name='Guard video test', root_directory=photo_root, extra_video_roots=[video_root],
        )
        paths = self.make_rows(video_root, 2, model=VideoFile)
        os.remove(paths[0])
        delete_removed_videos()
        self.assertIsNotNone(self.missing_since(paths[0], model=VideoFile))


class ScanThenRemoveOrderingTests(TestCase):
    """The removal pass only runs after a complete scan, inside the scan's
    lock -- otherwise a big move can be checked before the scan has seen
    the files at their new paths."""

    def test_removal_skipped_if_a_roots_scan_did_not_complete(self):
        from filepopulator.tasks import load_images_into_db
        with mock.patch('filepopulator.tasks.add_from_root_dir', side_effect=[True, False, True] * 5) as scan, \
             mock.patch('filepopulator.tasks.delete_removed_photos') as remove:
            PhotoCollection.objects.create(name='Second', root_directory='/tmp/second_root_for_ordering')
            PhotoCollection.objects.create(name='Third', root_directory='/tmp/third_root_for_ordering')
            load_images_into_db()
        self.assertEqual(scan.call_count, PhotoCollection.objects.count())  # every root still scanned
        remove.assert_not_called()

    def test_removal_runs_with_the_scanned_roots_after_a_complete_scan(self):
        from filepopulator.tasks import load_images_into_db
        with mock.patch('filepopulator.tasks.add_from_root_dir', return_value=True), \
             mock.patch('filepopulator.tasks.delete_removed_photos') as remove:
            load_images_into_db()
        remove.assert_called_once()
        self.assertEqual(
            sorted(remove.call_args.args[0]),
            sorted(PhotoCollection.objects.values_list('root_directory', flat=True)),
        )

    def test_nothing_runs_while_another_scan_holds_the_lock(self):
        from filepopulator.tasks import load_images_into_db
        cfg = connection.settings_dict
        other = psycopg2.connect(
            dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
            host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432,
        )
        other.autocommit = True
        self.addCleanup(other.close)
        with other.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", [zlib.crc32(b'filepopulator.add_from_root_dir')])
            with mock.patch('filepopulator.tasks.add_from_root_dir') as scan, \
                 mock.patch('filepopulator.tasks.delete_removed_photos') as remove:
                load_images_into_db()
            scan.assert_not_called()
            remove.assert_not_called()

    def test_video_removal_skipped_if_the_scan_did_not_complete(self):
        from filepopulator.tasks import load_videos_into_db
        with mock.patch('filepopulator.tasks.add_videos_from_root_dir', return_value=False), \
             mock.patch('filepopulator.tasks.delete_removed_videos') as remove:
            load_videos_into_db()
        remove.assert_not_called()
        with mock.patch('filepopulator.tasks.add_videos_from_root_dir', return_value=True), \
             mock.patch('filepopulator.tasks.delete_removed_videos') as remove:
            load_videos_into_db()
        remove.assert_called_once()


class ConfirmRemovedFilesCommandTests(_RootFixture, TestCase):

    def _run(self, *args):
        out = StringIO()
        call_command('confirm_removed_files', *args, stdout=out)
        return out.getvalue()

    def test_report_only_without_yes(self):
        root = self.make_root()
        paths = self.make_rows(root, 3)
        os.remove(paths[0])
        out = self._run('--root', root)
        self.assertIn('photos under', out)
        self.assertIn(': 1 ', out)
        self.assertEqual(ImageFile.objects.count(), 3)

    def test_yes_deletes_only_missing_rows_under_the_root(self):
        root = self.make_root()
        other = self.make_root()
        paths = self.make_rows(root, 3)
        other_paths = self.make_rows(other, 1)
        os.remove(paths[0])
        os.remove(other_paths[0])
        self._run('--root', root, '--yes')
        self.assertFalse(ImageFile.objects.filter(filename=paths[0]).exists())
        self.assertTrue(ImageFile.objects.filter(filename=paths[1]).exists())
        self.assertTrue(ImageFile.objects.filter(filename=other_paths[0]).exists())

    def test_whole_root_removed_on_purpose(self):
        root = self.make_root()
        self.make_rows(root, 2)
        self.make_rows(root, 1, model=VideoFile)
        shutil.rmtree(root)
        self._run('--root', root, '--yes', '--whole-root')  # see test_removal_confirm.CommandTests
        self.assertEqual(ImageFile.objects.count(), 0)
        self.assertEqual(VideoFile.objects.count(), 0)

    def test_refuses_when_files_cannot_be_checked(self):
        root = self.make_root()
        self.make_rows(root, 2)
        with mock.patch('filepopulator.removal_guard.os.stat', side_effect=OSError(errno.EIO, 'I/O error')):
            with self.assertRaises(CommandError):
                self._run('--root', root, '--yes')
        self.assertEqual(ImageFile.objects.count(), 2)
