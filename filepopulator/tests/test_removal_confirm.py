"""Frontend audit F1 (2026-12-28): confirming a deletion the removal pass
is holding off on, from the app or the confirm_removed_files command
(filepopulator/removal_confirm.py).

Rows are bulk_create()d with placeholder files, as in test_removal_guard.

Run with: manage.py test filepopulator.tests.test_removal_confirm
"""
import errno
import os
import shutil
import tempfile
import uuid
import zlib
from datetime import timedelta
from io import StringIO
from unittest import mock

import psycopg2
from django.core.cache import cache
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import connection
from django.test import TestCase, override_settings
from django.utils import timezone

from common.models import ApplicationError
from face_manager.models import Face, Person
from filepopulator import removal_confirm as rc
from filepopulator import removal_guard
from filepopulator.models import ImageFile, PhotoCollection, VideoFile
from filepopulator.scripts import delete_removed_photos
from filepopulator.tests.test_removal_guard import _RootFixture
from filepopulator.video_scripts import delete_removed_videos

def isolate(test):
    """Give `test` its own media folder and an in-memory cache. The default
    cache is the shared Redis, which other test classes clear and which
    parallel workers share (alert ids repeat across their databases, so
    job keys would collide)."""
    test.media = tempfile.mkdtemp(prefix='removal_confirm_media_')
    test.addCleanup(shutil.rmtree, test.media, ignore_errors=True)
    overrides = test.settings(MEDIA_ROOT=test.media, CACHES={'default': {
        'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
        'LOCATION': f'removal-confirm-{uuid.uuid4().hex}',
    }})
    overrides.enable()
    test.addCleanup(overrides.disable)


class _Fixture(_RootFixture):

    def setUp(self):
        super().setUp()
        isolate(self)

    def hold_photo_scan_lock(self):
        """Hold the photo scan's lock from another connection, as a running scan would."""
        cfg = connection.settings_dict
        other = psycopg2.connect(dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
                                 host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432)
        other.autocommit = True
        self.addCleanup(other.close)
        with other.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", [zlib.crc32(rc.PHOTO_SCAN_LOCK.encode())])

    def make_library(self, root=None):
        """A configured root, as a PhotoCollection."""
        root = root or self.make_root()
        PhotoCollection.objects.create(name=f'Test {root}', root_directory=root)
        return root

    def subfolder(self, root, name):
        path = os.path.join(root, name)
        os.makedirs(path)
        return path

    def person(self, name):
        if not Person.objects.filter(person_name=name).exists():
            Person.objects.bulk_create([Person(person_name=name)])  # skips save()'s highlight image
        return Person.objects.get(person_name=name)

    def add_faces(self, path, *names, model=ImageFile, thumbnail_on_disk=False):
        obj = model.objects.get(filename=path)
        fk = 'source_image_file' if model is ImageFile else 'source_video_file'
        faces = []
        for i, name in enumerate(names):
            thumb = f'face_thumbnails/test/{obj.pk}_{i}.jpg'
            if thumbnail_on_disk:
                os.makedirs(os.path.join(self.media, 'face_thumbnails/test'), exist_ok=True)
                open(os.path.join(self.media, thumb), 'w').close()
            faces.append(Face(declared_name=self.person(name), box_left=1, box_top=1, box_right=5, box_bottom=5,
                              face_thumbnail=thumb, **{fk: obj}))
        Face.objects.bulk_create(faces)

    def remove(self, paths):
        for p in paths:
            os.remove(p)


class ReportTests(_Fixture, TestCase):

    def setUp(self):
        super().setUp()
        self.root = self.make_library()
        trip_a = self.subfolder(self.root, 'Trip A')
        trip_b = self.subfolder(self.root, 'Trip B')
        self.a = self.make_rows(trip_a, 5)
        self.b = self.make_rows(trip_b, 2)
        self.loose = self.make_rows(self.root, 3)
        self.video = self.make_rows(self.root, 1, model=VideoFile)
        self.remove(self.a[:4] + self.b[:1] + self.loose[:1] + self.video)
        self.add_faces(self.a[0], 'Alice', 'Alice', '.ignore', '_NO_FACE_ASSIGNED_')
        self.add_faces(self.a[1], 'Bob')
        self.add_faces(self.video[0], 'Bob', model=VideoFile)
        self.add_faces(self.a[4], 'Alice')  # still on disk: not counted

    def test_report_counts_what_would_go(self):
        _, report = rc.build_report(self.root, self.root)
        self.assertEqual(report['photos'], 6)
        self.assertEqual(report['videos'], 1)
        self.assertEqual(report['faces'], 6)  # Unassigned and .ignore faces go too...
        self.assertEqual(report['tagged_faces'], 4)  # ...but only these are tagged
        self.assertEqual(sorted((p['name'], p['faces']) for p in report['people']), [('Alice', 2), ('Bob', 2)])
        self.assertEqual([(s['name'], s['files']) for s in report['subfolders']], [('Trip A', 4), ('Trip B', 1)])
        self.assertEqual(report['subfolders'][0]['path'], os.path.join(self.root, 'Trip A'))
        self.assertEqual(report['files_directly_in_folder'], 2)
        self.assertEqual(report['samples'], sorted(self.a[:4] + self.b[:1] + self.loose[:1] + self.video))
        self.assertEqual(report['unreadable'], 0)
        self.assertIsNone(report['parent'])
        self.assertIsNone(report['whole_root'])

    def test_report_for_a_subfolder(self):
        folder = os.path.join(self.root, 'Trip A')
        _, report = rc.build_report(folder, self.root)
        self.assertEqual((report['photos'], report['videos']), (4, 0))
        self.assertEqual(report['parent'], self.root)
        self.assertEqual(report['files_directly_in_folder'], 4)
        self.assertEqual(report['subfolders'], [])

    def test_a_folder_name_that_only_starts_the_same_is_not_inside(self):
        other = self.root + ' (copy)'
        os.makedirs(other)
        self.addCleanup(shutil.rmtree, other, ignore_errors=True)
        self.remove(self.make_rows(other, 2))
        _, report = rc.build_report(self.root, self.root)
        self.assertEqual(report['photos'], 6)

    def test_fingerprint_follows_exactly_which_rows_would_go(self):
        first = rc.Scan(self.root).fingerprint
        self.assertEqual(rc.Scan(self.root).fingerprint, first)
        os.remove(self.loose[1])
        second = rc.Scan(self.root).fingerprint
        self.assertNotEqual(second, first)
        open(self.a[0], 'w').close()
        self.assertNotEqual(rc.Scan(self.root).fingerprint, second)

    def test_unreadable_files_block_confirming(self):
        real_stat = os.stat

        def stat(path, *a, **kw):
            if path == self.b[1]:
                raise OSError(errno.EIO, 'I/O error')
            return real_stat(path, *a, **kw)

        with mock.patch('filepopulator.removal_guard.os.stat', side_effect=stat):
            _, report = rc.build_report(self.root, self.root)
        self.assertEqual(report['unreadable'], 1)
        rule = rc.confirm_rules(report)
        self.assertEqual(rule['kind'], 'none')
        self.assertIn("couldn't be checked", rule['reason'])

    def test_nothing_missing_means_nothing_to_confirm(self):
        folder = self.subfolder(self.root, 'Fine')
        self.make_rows(folder, 2)
        _, report = rc.build_report(folder, self.root)
        self.assertEqual(rc.confirm_rules(report)['kind'], 'none')


class WholeRootTests(_Fixture, TestCase):

    def test_a_missing_or_emptied_root_is_a_whole_root(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.make_library(root)
        self.remove(self.make_rows(root, 3))
        self.assertIn('is empty', rc.whole_root_reason(rc.Scan(root), root))
        shutil.rmtree(root)
        self.assertIn('does not exist', rc.whole_root_reason(rc.Scan(root), root))

    @override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5)
    def test_more_than_half_of_a_root_is_a_whole_root_even_from_a_subfolder(self):
        root = self.make_library()
        sub = self.subfolder(root, 'Most of it')
        self.make_rows(root, 4)
        self.remove(self.make_rows(sub, 6))
        self.assertIn('6 of the 10 photos', rc.whole_root_reason(rc.Scan(sub), root))

    @override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5)
    def test_half_or_less_or_a_handful_is_not(self):
        root = self.make_library()
        self.remove(self.make_rows(root, 10)[:5])
        self.assertIsNone(rc.whole_root_reason(rc.Scan(root), root))
        small = self.make_library()
        self.remove(self.make_rows(small, 4)[:3])
        self.assertIsNone(rc.whole_root_reason(rc.Scan(small), small))


@override_settings(REMOVAL_BLOCK_MIN_COUNT=5, REMOVAL_BLOCK_FRACTION=0.5, REMOVAL_CONFIRM_COUNT=3)
class AlertRootTests(_Fixture, TestCase):
    """The guard's own alerts map back to their root -- if its messages are
    reworded without keeping the keys, this fails rather than the bell
    silently losing its Review deletion button."""

    def test_every_held_deletion_alert_maps_back_to_its_root(self):
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        lib = os.path.join(base, 'lib')
        lib2 = os.path.join(base, 'lib2')  # starts with 'lib' too
        for r in (lib, lib2):
            os.makedirs(r)
            self.make_library(r)
        open(os.path.join(lib, 'README'), 'w').close()
        self.remove(self.make_rows(lib, 10)[:6])                  # most of lib: bad disk
        self.remove(self.make_rows(lib, 10, model=VideoFile)[:4])  # 4 of 10 videos: confirm count
        self.remove(self.make_rows(lib2, 2))                      # lib2 emptied
        for _ in range(2):
            delete_removed_photos(roots=[lib, lib2])
            delete_removed_videos(roots=[lib, lib2])

        alerts = {(e.source, rc.alert_root(e.source, e.message)) for e in ApplicationError.objects.all()}
        self.assertEqual(alerts, {
            (removal_guard.MASS_MISSING_SOURCE, lib),
            (removal_guard.ROOT_UNAVAILABLE_SOURCE, lib2),
        })
        self.assertEqual(ApplicationError.objects.filter(source=removal_guard.MASS_MISSING_SOURCE).count(), 2)
        kinds = {e.message.split(' ')[4]: rc.is_whole_root_alert(e.source, e.message)
                 for e in ApplicationError.objects.filter(source=removal_guard.MASS_MISSING_SOURCE)}
        self.assertEqual(kinds, {'photos': True, 'videos': False})
        self.assertTrue(rc.is_whole_root_alert(removal_guard.ROOT_UNAVAILABLE_SOURCE, 'anything'))

    def test_other_alerts_have_no_root(self):
        root = self.make_library()
        self.assertIsNone(rc.alert_root('filepopulator.removal_guard.unreadable_files', f"under '{root}'"))
        self.assertIsNone(rc.alert_root('face_manager.something', f"'{root}'"))
        self.assertIsNone(rc.alert_root(removal_guard.ROOT_UNAVAILABLE_SOURCE, "'/not/a/configured/root'"))

    def test_the_guard_dismisses_a_root_alert_once_the_root_is_back(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.make_library(root)
        paths = self.make_rows(root, 3)
        self.remove(paths)
        delete_removed_photos(roots=[root])
        alert = ApplicationError.objects.get(source=removal_guard.ROOT_UNAVAILABLE_SOURCE)

        for p in paths:  # remounted
            open(p, 'w').close()
        delete_removed_photos(roots=[root])

        alert.refresh_from_db()
        self.assertTrue(alert.dismissed)


class ConfirmRulesTests(_Fixture, TestCase):

    def emptied_root(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.make_library(root)
        self.remove(self.make_rows(root, 3))
        return root

    def report(self, root):
        return rc.build_report(root, root)[1]

    def test_a_small_deletion_is_simple(self):
        root = self.make_library()
        self.remove(self.make_rows(root, 3)[:1])
        self.assertEqual(rc.confirm_rules(self.report(root)), {'kind': 'simple'})

    def test_a_whole_root_with_no_whole_root_alert_cannot_be_confirmed_here(self):
        root = self.emptied_root()
        rule = rc.confirm_rules(self.report(root))
        self.assertEqual((rule['kind'], rule['locked'], rule['unlock_at']), ('whole_root', True, None))
        self.assertIn('command line', rule['reason'])

    def test_a_whole_root_unlocks_a_day_after_the_scan_flagged_it(self):
        root = self.emptied_root()
        delete_removed_photos(roots=[root])
        alert = ApplicationError.objects.get(source=removal_guard.ROOT_UNAVAILABLE_SOURCE)
        rule = rc.confirm_rules(self.report(root))
        self.assertEqual(rule['kind'], 'whole_root')
        self.assertTrue(rule['locked'])
        self.assertEqual(rule['unlock_at'], (alert.created_at + timedelta(hours=24)).isoformat())
        self.assertEqual((rule['root'], rule['count']), (root, 3))

        rule = rc.confirm_rules(self.report(root), now=alert.created_at + timedelta(hours=24, seconds=1))
        self.assertFalse(rule['locked'])

    def test_an_old_alert_of_another_kind_does_not_shorten_the_wait(self):
        # A small batch alert left open for days, then the disk unmounts.
        root = self.emptied_root()
        common_msg = f"700 of the 9000 photos tracked under '{root}' went missing at once -- 500 or more"
        old = ApplicationError.objects.create(source=removal_guard.MASS_MISSING_SOURCE, message=common_msg)
        ApplicationError.objects.filter(pk=old.pk).update(created_at=timezone.now() - timedelta(days=3))
        self.assertTrue(rc.confirm_rules(self.report(root))['locked'])
        # ...and a dismissed whole-root alert doesn't count either.
        ApplicationError.objects.create(source=removal_guard.ROOT_UNAVAILABLE_SOURCE, message=f"'{root}'",
                                        dismissed=True)
        ApplicationError.objects.filter(source=removal_guard.ROOT_UNAVAILABLE_SOURCE).update(
            created_at=timezone.now() - timedelta(days=3))
        self.assertTrue(rc.confirm_rules(self.report(root))['locked'])

    def test_a_whole_root_needs_its_path_and_the_count_typed(self):
        rule = {'kind': 'whole_root', 'root': '/lewis_parents', 'count': 163298, 'locked': False, 'reason': None}
        self.assertIsNotNone(rc.confirmation_problem(rule))
        self.assertIsNotNone(rc.confirmation_problem(rule, '/lewis_parents', '163297'))
        self.assertIsNotNone(rc.confirmation_problem(rule, '/lewis', '163298'))
        self.assertIsNotNone(rc.confirmation_problem(rule, 'delete', 'delete'))
        self.assertIsNone(rc.confirmation_problem(rule, '/lewis_parents', '163298'))
        self.assertIsNone(rc.confirmation_problem(rule, ' /lewis_parents/ ', '163,298'))
        self.assertIsNone(rc.confirmation_problem(rule, '/lewis_parents', 163298))
        locked = dict(rule, locked=True, reason='wait')
        self.assertEqual(rc.confirmation_problem(locked, '/lewis_parents', '163298'), 'wait')
        self.assertIsNone(rc.confirmation_problem({'kind': 'simple'}))
        self.assertEqual(rc.confirmation_problem({'kind': 'none', 'reason': 'no'}), 'no')


class RemovalJobTests(_Fixture, TestCase):

    def setUp(self):
        super().setUp()
        self.root = self.make_library()
        self.trip = self.subfolder(self.root, 'Trip')
        self.other = self.subfolder(self.root, 'Other')
        self.keep = self.make_rows(self.root, 3)
        self.gone = self.make_rows(self.trip, 3)
        self.gone_video = self.make_rows(self.trip, 1, model=VideoFile)
        self.remove(self.gone + self.gone_video)
        self.add_faces(self.gone[0], 'Alice', thumbnail_on_disk=True)
        self.add_faces(self.keep[0], 'Alice', thumbnail_on_disk=True)
        self.alert = ApplicationError.objects.create(
            source=removal_guard.MASS_MISSING_SOURCE,
            message=f"4 of the 7 photos tracked under '{self.root}' went missing at once")
        for label in ('photo', 'video'):
            cache.set(removal_guard.mass_missing_pending_key(label, self.root), 'x', 60)
        self.addCleanup(cache.delete, rc._job_key(self.alert.id))

    def start(self, folder=None):
        scan = rc.Scan(folder or self.root)
        with mock.patch('filepopulator.tasks.confirm_removed_files_task.delay') as delay:
            job = rc.start_removal(self.alert.id, folder or self.root, scan, 'tester')
        return scan, job, delay

    def run_job(self, job, scan, folder=None, **kw):
        rc.run_confirmed_removal(self.alert.id, job['id'], folder or self.root, scan.fingerprint, 'tester', **kw)
        return rc.get_job(self.alert.id)

    def test_deletes_exactly_the_confirmed_rows_and_the_apps_own_files(self):
        scan, job, delay = self.start()
        delay.assert_called_once_with(self.alert.id, job['id'], self.root, scan.fingerprint, 'tester')
        gone_thumb = Face.objects.get(source_image_file__filename=self.gone[0]).face_thumbnail.path
        kept_thumb = Face.objects.get(source_image_file__filename=self.keep[0]).face_thumbnail.path

        job = self.run_job(job, scan)

        self.assertEqual(job['state'], 'done')
        self.assertEqual((job['deleted_photos'], job['deleted_videos'], job['kept']), (3, 1, 0))
        self.assertFalse(ImageFile.objects.filter(filename__in=self.gone).exists())
        self.assertFalse(VideoFile.objects.filter(filename__in=self.gone_video).exists())
        self.assertEqual(ImageFile.objects.filter(filename__in=self.keep).count(), 3)
        self.assertFalse(os.path.exists(gone_thumb))
        self.assertTrue(os.path.exists(kept_thumb))
        for p in self.keep:  # the library itself is never touched
            self.assertTrue(os.path.exists(p))
        self.alert.refresh_from_db()
        self.assertTrue(self.alert.dismissed)
        self.assertTrue(job['alert_dismissed'])
        self.assertIsNone(cache.get(removal_guard.mass_missing_pending_key('photo', self.root)))

    def test_a_subfolder_leaves_the_alert_open_while_more_is_missing(self):
        self.remove(self.make_rows(self.other, 1))
        scan, job, _ = self.start(self.trip)
        job = self.run_job(job, scan, self.trip)
        self.assertEqual(job['state'], 'done')
        self.assertFalse(job['alert_dismissed'])
        self.alert.refresh_from_db()
        self.assertFalse(self.alert.dismissed)

    def test_nothing_is_deleted_if_the_files_changed_since_the_report(self):
        scan, job, _ = self.start()
        os.remove(self.keep[1])
        job = self.run_job(job, scan)
        self.assertEqual(job['state'], 'changed')
        self.assertEqual(ImageFile.objects.count(), 6)

    def test_a_file_that_comes_back_during_the_deletion_is_kept(self):
        scan = rc.Scan(self.root)
        open(self.gone[2], 'w').close()
        done = rc.delete_missing_rows(scan)
        self.assertEqual(done, {'photo': 2, 'video': 1, 'kept': 1})
        self.assertTrue(ImageFile.objects.filter(filename=self.gone[2]).exists())

    def test_waits_while_a_scan_holds_the_library(self):
        scan, job, _ = self.start()
        self.hold_photo_scan_lock()
        with mock.patch('filepopulator.tasks.confirm_removed_files_task.apply_async') as later:
            job = self.run_job(job, scan, waits=2)
        self.assertEqual(job['state'], 'waiting')
        later.assert_called_once()
        self.assertEqual(later.call_args.kwargs['kwargs'], {'waits': 3})
        self.assertEqual(later.call_args.kwargs['countdown'], rc.WAIT_SECONDS)
        self.assertEqual(ImageFile.objects.count(), 6)

    def test_gives_up_after_waiting_hours(self):
        scan, job, _ = self.start()
        self.hold_photo_scan_lock()
        with mock.patch('filepopulator.tasks.confirm_removed_files_task.apply_async') as later:
            job = self.run_job(job, scan, waits=rc.MAX_WAITS)
        later.assert_not_called()
        self.assertEqual(job['state'], 'failed')
        self.assertTrue(ApplicationError.objects.filter(source=rc.FAILURE_SOURCE).exists())
        self.assertEqual(ImageFile.objects.count(), 6)

    def test_a_job_that_was_replaced_does_nothing(self):
        scan, job, _ = self.start()
        rc.run_confirmed_removal(self.alert.id, 'someone-elses-job', self.root, scan.fingerprint, 'tester')
        self.assertEqual(ImageFile.objects.count(), 6)
        self.assertEqual(rc.get_job(self.alert.id)['state'], 'queued')

    def test_a_failure_is_reported(self):
        scan, job, _ = self.start()
        with mock.patch('filepopulator.removal_confirm.delete_missing_rows', side_effect=RuntimeError('disk on fire')):
            job = self.run_job(job, scan)
        self.assertEqual(job['state'], 'failed')
        self.assertIn('disk on fire', job['message'])
        self.assertIn('disk on fire', ApplicationError.objects.get(source=rc.FAILURE_SOURCE).message)

    def test_one_job_per_alert_at_a_time(self):
        _, job, _ = self.start()
        self.assertIsNotNone(job)
        self.assertIsNone(self.start()[1])
        # A job that stopped moving (worker restarted) can be replaced.
        job['updated_at'] = (timezone.now() - rc.STALE_AFTER - timedelta(seconds=1)).isoformat()
        cache.set(rc._job_key(self.alert.id), job, 60)
        self.assertIsNotNone(self.start()[1])
        # So can a finished one.
        cache.set(rc._job_key(self.alert.id), dict(job, state='done', updated_at=timezone.now().isoformat()), 60)
        self.assertIsNotNone(self.start()[1])


class CommandTests(_Fixture, TestCase):

    def _run(self, *args):
        out = StringIO()
        call_command('confirm_removed_files', *args, stdout=out)
        return out.getvalue()

    def test_a_whole_root_needs_the_extra_flag(self):
        root = self.make_library()
        self.make_rows(root, 2)
        shutil.rmtree(root)
        out = self._run('--root', root)
        self.assertIn('This deletes a whole root', out)
        self.assertIn('--yes --whole-root', out)
        with self.assertRaises(CommandError):
            self._run('--root', root, '--yes')
        self.assertEqual(ImageFile.objects.count(), 2)
        self._run('--root', root, '--yes', '--whole-root')
        self.assertEqual(ImageFile.objects.count(), 0)

    def test_refuses_while_a_scan_is_running(self):
        root = self.make_library()
        self.remove(self.make_rows(root, 3)[:1])
        self.hold_photo_scan_lock()
        with self.assertRaises(CommandError):
            self._run('--root', root, '--yes')
        self.assertEqual(ImageFile.objects.count(), 3)

    def test_dismisses_the_alert_once_nothing_is_missing(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.make_library(root)
        self.remove(self.make_rows(root, 2))
        delete_removed_photos(roots=[root])
        alert = ApplicationError.objects.get(source=removal_guard.ROOT_UNAVAILABLE_SOURCE)
        out = self._run('--root', root, '--yes', '--whole-root')
        self.assertIn('Dismissed 1 alert', out)
        alert.refresh_from_db()
        self.assertTrue(alert.dismissed)

    def test_rejects_a_relative_path(self):
        with self.assertRaises(CommandError):
            self._run('--root', 'photos/x', '--yes')
