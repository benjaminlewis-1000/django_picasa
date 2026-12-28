"""Frontend audit F1 (2026-12-28): reviewing and confirming a held
deletion from the notification bell -- ApplicationErrorViewSet's
removal_report / confirm_removal / removal_status, and held_root on the
alert list. The logic itself is tested in
filepopulator.tests.test_removal_confirm.

Run with: manage.py test api.tests.test_held_removals
"""
import os
import shutil
import tempfile
from datetime import timedelta
from unittest import mock

from django.contrib.auth.models import User
from django.core.cache import cache
from django.utils import timezone
from rest_framework.test import APIClient

from api.tests import ApiTestCase
from common.models import ApplicationError
from filepopulator import removal_confirm as rc
from filepopulator import removal_guard
from filepopulator.models import ImageFile, PhotoCollection, VideoFile
from filepopulator.scripts import delete_removed_photos
from filepopulator.tests.test_removal_confirm import isolate
from filepopulator.tests.test_removal_guard import _RootFixture

BASE = '/api/application_errors'


class HeldRemovalApiTests(_RootFixture, ApiTestCase):

    def setUp(self):
        super().setUp()
        isolate(self)
        self.root = self.make_root()
        PhotoCollection.objects.create(name='Held root', root_directory=self.root)
        self.trip = os.path.join(self.root, 'Trip')
        os.makedirs(self.trip)
        self.keep = self.make_rows(self.root, 4)
        self.gone = self.make_rows(self.trip, 3)
        for p in self.gone:
            os.remove(p)
        self.alert = ApplicationError.objects.create(
            source=removal_guard.MASS_MISSING_SOURCE,
            message=f"3 of the 7 photos tracked under '{self.root}' went missing at once -- 500 or more")
        self.addCleanup(cache.delete, rc._job_key(self.alert.id))
        self.other_alert = ApplicationError.objects.create(source='face_manager.something', message='hm')

        non_admin = User.objects.create_user(username='not_admin', password='pw123456')
        self.non_admin = APIClient()
        self.non_admin.force_authenticate(user=non_admin)

    def report(self, folder=None, client=None, alert=None):
        params = {'folder': folder} if folder is not None else {}
        return (client or self.client).get(f'{BASE}/{(alert or self.alert).pk}/removal_report/', params)

    def confirm(self, body, alert=None):
        with mock.patch('filepopulator.tasks.confirm_removed_files_task.delay') as delay:
            resp = self.client.post(f'{BASE}/{(alert or self.alert).pk}/confirm_removal/', body, format='json')
        return resp, delay

    # --- the alert list ---

    def test_alert_list_says_which_root_a_held_deletion_alert_is_about(self):
        ApplicationError.objects.create(source='filepopulator.removal_guard.unreadable_files',
                                        message=f"2 photo file(s) under '{self.root}' couldn't be checked")
        rows = self.client.get(f'{BASE}/').json()
        rows = rows['results'] if isinstance(rows, dict) else rows
        held = {row['source']: row['held_root'] for row in rows}
        self.assertEqual(held[removal_guard.MASS_MISSING_SOURCE], self.root)
        self.assertIsNone(held['face_manager.something'])
        self.assertIsNone(held['filepopulator.removal_guard.unreadable_files'])

    # --- the report ---

    def test_report_defaults_to_the_whole_root(self):
        resp = self.report()
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual((data['root'], data['folder'], data['photos'], data['videos']), (self.root, self.root, 3, 0))
        self.assertEqual(data['subfolders'], [{'path': self.trip, 'name': 'Trip', 'files': 3}])
        self.assertEqual(data['confirm'], {'kind': 'simple'})
        self.assertEqual(data['alert_id'], self.alert.pk)
        self.assertIsNone(data['job'])
        self.assertEqual(data['fingerprint'], rc.Scan(self.root).fingerprint)

    def test_report_for_a_subfolder(self):
        data = self.report(self.trip).json()
        self.assertEqual((data['folder'], data['parent'], data['photos']), (self.trip, self.root, 3))

    def test_report_folder_has_to_be_inside_the_alerts_root(self):
        for folder in ('/etc', self.root + '/../', self.root + '2', 'relative/path', self.trip + '/../../x'):
            resp = self.report(folder)
            self.assertEqual(resp.status_code, 400, folder)
            self.assertIn(self.root, resp.json()['error'])

    def test_report_is_admin_only(self):
        self.assertEqual(self.report(client=self.non_admin).status_code, 403)
        self.assertIn(self.anon_client.get(f'{BASE}/{self.alert.pk}/removal_report/').status_code, (401, 403))

    def test_report_only_for_open_held_deletion_alerts(self):
        self.assertEqual(self.report(alert=self.other_alert).status_code, 404)
        ApplicationError.objects.filter(pk=self.alert.pk).update(dismissed=True)
        self.assertEqual(self.report().status_code, 404)
        self.assertEqual(self.client.get(f'{BASE}/nope/removal_report/').status_code, 404)

    # --- confirming ---

    def test_confirm_queues_the_deletion(self):
        fingerprint = self.report().json()['fingerprint']
        resp, delay = self.confirm({'folder': self.root, 'fingerprint': fingerprint})
        self.assertEqual(resp.status_code, 202)
        job = resp.json()['job']
        self.assertEqual((job['state'], job['photos'], job['requested_by']), ('queued', 3, 'tester'))
        delay.assert_called_once_with(self.alert.pk, job['id'], self.root, fingerprint, 'tester')

        status = self.client.get(f'{BASE}/{self.alert.pk}/removal_status/').json()
        self.assertEqual(status['job']['id'], job['id'])
        self.assertEqual(self.report().json()['job']['id'], job['id'])

        again, delay = self.confirm({'folder': self.root, 'fingerprint': fingerprint})
        self.assertEqual(again.status_code, 409)
        delay.assert_not_called()

    def test_the_whole_thing_end_to_end(self):
        fingerprint = self.report().json()['fingerprint']
        resp, delay = self.confirm({'folder': self.root, 'fingerprint': fingerprint})
        rc.run_confirmed_removal(*delay.call_args.args)  # what the Celery worker would do
        status = self.client.get(f'{BASE}/{self.alert.pk}/removal_status/').json()
        self.assertEqual(status['job']['state'], 'done')
        self.assertTrue(status['alert_dismissed'])  # answers after the alert is dismissed
        self.assertFalse(ImageFile.objects.filter(filename__in=self.gone).exists())
        self.assertEqual(ImageFile.objects.filter(filename__in=self.keep).count(), 4)

    def test_confirm_refuses_if_the_files_changed_since_the_report(self):
        fingerprint = self.report().json()['fingerprint']
        os.remove(self.keep[0])
        resp, delay = self.confirm({'folder': self.root, 'fingerprint': fingerprint})
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.json()['report']['photos'], 4)
        delay.assert_not_called()

    def test_confirm_needs_a_folder_inside_the_root_and_a_fingerprint(self):
        fingerprint = self.report().json()['fingerprint']
        for body in ({'folder': self.root}, {'folder': '/etc', 'fingerprint': fingerprint},
                     {'folder': self.root, 'fingerprint': 7}):
            resp, delay = self.confirm(body)
            self.assertEqual(resp.status_code, 400, body)
            delay.assert_not_called()

    def test_nothing_to_delete_is_refused(self):
        fine = os.path.join(self.root, 'Fine')
        os.makedirs(fine)
        self.make_rows(fine, 1)
        fingerprint = self.report(fine).json()['fingerprint']
        resp, delay = self.confirm({'folder': fine, 'fingerprint': fingerprint})
        self.assertEqual(resp.status_code, 400)
        delay.assert_not_called()

    def test_confirm_is_admin_only(self):
        fingerprint = self.report().json()['fingerprint']
        with mock.patch('filepopulator.tasks.confirm_removed_files_task.delay') as delay:
            resp = self.non_admin.post(f'{BASE}/{self.alert.pk}/confirm_removal/',
                                       {'folder': self.root, 'fingerprint': fingerprint}, format='json')
        self.assertEqual(resp.status_code, 403)
        delay.assert_not_called()
        self.assertEqual(self.non_admin.get(f'{BASE}/{self.alert.pk}/removal_status/').status_code, 403)

    # --- a whole root ---

    def emptied_root_alert(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        PhotoCollection.objects.create(name='Emptied root', root_directory=root)
        for p in self.make_rows(root, 3) + self.make_rows(root, 1, model=VideoFile):
            os.remove(p)
        delete_removed_photos(roots=[root])
        alert = ApplicationError.objects.get(source=removal_guard.ROOT_UNAVAILABLE_SOURCE)
        self.addCleanup(cache.delete, rc._job_key(alert.id))
        return root, alert

    def test_a_whole_root_is_locked_for_a_day_then_needs_the_path_and_count_typed(self):
        root, alert = self.emptied_root_alert()
        data = self.report(alert=alert).json()
        self.assertIn('is empty', data['whole_root'])
        rule = data['confirm']
        self.assertEqual((rule['kind'], rule['locked'], rule['root'], rule['count']), ('whole_root', True, root, 4))
        body = {'folder': root, 'fingerprint': data['fingerprint'], 'confirm_root': root, 'confirm_count': '4'}

        resp, delay = self.confirm(body, alert=alert)
        self.assertEqual(resp.status_code, 400)
        self.assertIn('24 hours', resp.json()['error'])
        delay.assert_not_called()

        ApplicationError.objects.filter(pk=alert.pk).update(created_at=timezone.now() - timedelta(hours=25))
        self.assertFalse(self.report(alert=alert).json()['confirm']['locked'])
        for wrong in ({'confirm_root': root, 'confirm_count': '3'}, {'confirm_root': '/x', 'confirm_count': '4'},
                      {'confirm_root': 'delete'}, {}):
            resp, delay = self.confirm({'folder': root, 'fingerprint': data['fingerprint'], **wrong}, alert=alert)
            self.assertEqual(resp.status_code, 400, wrong)
            delay.assert_not_called()

        resp, delay = self.confirm(body, alert=alert)
        self.assertEqual(resp.status_code, 202)
        delay.assert_called_once()
