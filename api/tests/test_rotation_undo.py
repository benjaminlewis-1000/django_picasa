"""Undoing and redoing a rotation-review commit (dev_facewire rotation undo,
2026-12-31): the undo_token RotationReviewBulkActionView returns, and
RotationReviewRestoreView (PATCH /api/rotation_review/restore/).

The face geometry side (moving faces into and back out of a correction) is
in face_manager/tests/test_rotation_undo.py; RoundTripWithRealFacesTests
here runs the two together. The Dispatch*Tests classes cover the job
failing to start once a change is saved (AUDIT.md L28).

Run with: manage.py test api.tests.test_rotation_undo
"""
from unittest import mock

from django.conf import settings
from django.contrib.auth.models import User
from django.core import signing
from django.test import TransactionTestCase
from rest_framework import status
from rest_framework.test import APIClient

from api.rotation_review_views import ROTATION_UNDO_SALT
from api.tests import ApiTestCase, FaceFixtureMixin, ensure_sentinel_people
from face_manager.rotation_correction import run_rotation_correction
from face_manager.tests.test_rotation_correction import _mock_extractor
from filepopulator.models import ROTATION_REVIEW_FIELDS, ImageFile

ScanState = ImageFile.RotationScanState
Source = ImageFile.RotationSignalSource

BULK = "/api/rotation_review/bulk_action/"
RESTORE = "/api/rotation_review/restore/"


class RotationUndoTestCase(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.a = self.flagged("naming/good/1.JPG", 92.5, Source.LANDMARK_SINGLE_FACE)
        self.b = self.flagged("naming/good/2.jpg", -88.0, Source.LANDMARK_MULTI_FACE)
        self.c = self.flagged("naming/good/3.JPEG", 178.0, Source.ML_CLASSIFIER)
        patcher = mock.patch('api.rotation_review_views.correct_image_rotation_ids_task.delay')
        self.dispatched = patcher.start()
        self.addCleanup(patcher.stop)

    def flagged(self, fixture, proposed, source):
        image = self.make_image(relative_fixture=fixture)
        ImageFile.objects.filter(id=image.id).update(
            rotation_scan_state=ScanState.FLAGGED, proposed_rotation_degrees=proposed,
            rotation_signal_source=source)
        image.refresh_from_db()
        return image

    def review_state(self, image):
        return ImageFile.objects.filter(id=image.id).values(*ROTATION_REVIEW_FIELDS).get()

    def commit(self, confirm=(), dismiss=(), client=None, **extra):
        body = {'confirm': [{'id': image.id, 'direction': d} for image, d in confirm],
                'dismiss_ids': [image.id for image in dismiss], **extra}
        with self.captureOnCommitCallbacks(execute=True):
            resp = (client or self.client).patch(BULK, body, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content)
        return resp.json()

    def restore(self, token, direction, expect=200, client=None, **extra):
        with self.captureOnCommitCallbacks(execute=True):
            resp = (client or self.client).patch(
                RESTORE, {'undo_token': token, 'direction': direction, **extra}, format='json')
        self.assertEqual(resp.status_code, expect, resp.content)
        return resp.json()

    def settle(self, image):
        """As if the correction job had run for a confirm."""
        image.refresh_from_db()
        ImageFile.objects.filter(id=image.id).update(
            rotation_applied_degrees=image.face_rotation_target_degrees,
            rotation_correction_applied=image.face_rotation_target_degrees is not None)

    def listed_ids(self):
        return {row['id'] for row in self.client.get("/api/rotation_review/?limit=200").json()['results']}


class UndoTokenTests(RotationUndoTestCase):
    def test_a_commit_returns_a_token_of_what_it_changed(self):
        reply = self.commit(confirm=[(self.a, 'cw')], dismiss=[self.b])
        data = signing.loads(reply['undo_token'], salt=ROTATION_UNDO_SALT)
        self.assertEqual(data['user'], self.user.pk)
        entries = {image_id: (before, after) for image_id, before, after in data['images']}
        self.assertEqual(entries[self.a.id], (
            {'rotation_scan_state': 'flagged', 'proposed_rotation_degrees': 92.5,
             'rotation_signal_source': 'landmark_single_face'},
            {'rotation_scan_state': 'confirmed', 'proposed_rotation_degrees': 90.0,
             'rotation_signal_source': 'human'},
        ))
        self.assertEqual(entries[self.b.id], (
            {'rotation_scan_state': 'flagged', 'proposed_rotation_degrees': -88.0,
             'rotation_signal_source': 'landmark_multi_face'},
            {'rotation_scan_state': 'dismissed_not_rotated', 'proposed_rotation_degrees': None,
             'rotation_signal_source': 'landmark_multi_face'},
        ))
        self.assertNotIn(self.c.id, entries)

    def test_nothing_changed_means_no_token(self):
        self.commit(dismiss=[self.a])
        reply = self.commit(dismiss=[self.a])  # already dismissed
        self.assertEqual(reply['dismissed'], 1)
        self.assertIsNone(reply['undo_token'])

    def test_rejected_images_are_not_in_the_token(self):
        self.commit(confirm=[(self.a, 'cw')])
        self.settle(self.a)
        reply = self.commit(confirm=[(self.a, 'ccw'), (self.b, 'sideways'), (self.c, '180')])
        self.assertEqual({r['id'] for r in reply['rejected']}, {self.a.id, self.b.id})
        data = signing.loads(reply['undo_token'], salt=ROTATION_UNDO_SALT)
        self.assertEqual([entry[0] for entry in data['images']], [self.c.id])

    def test_a_retry_with_the_same_request_id_gets_the_first_reply(self):
        first = self.commit(confirm=[(self.a, 'cw')], request_id='retry-1')
        second = self.commit(confirm=[(self.a, 'cw')], request_id='retry-1')
        self.assertEqual(second, first)
        self.assertEqual(self.dispatched.call_count, 1)

    def test_an_image_in_both_lists_ends_dismissed_and_undoes_to_where_it_began(self):
        before = self.review_state(self.a)
        reply = self.commit(confirm=[(self.a, 'cw')], dismiss=[self.a])
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.DISMISSED_NOT_ROTATED)
        self.restore(reply['undo_token'], 'undo')
        self.assertEqual(self.review_state(self.a), before)
        self.restore(reply['undo_token'], 'redo')
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.DISMISSED_NOT_ROTATED)

    def test_malformed_commits_are_refused(self):
        for body in ({'confirm': 'nope'}, {'dismiss_ids': 5}, {'request_id': 'x' * 65}):
            resp = self.client.patch(BULK, body, format='json')
            self.assertEqual(resp.status_code, 400, body)


class RestoreTests(RotationUndoTestCase):
    def test_undo_a_confirm_brings_back_the_audits_proposal(self):
        before = self.review_state(self.a)
        reply = self.commit(confirm=[(self.a, 'cw')])
        self.assertNotIn(self.a.id, self.listed_ids())
        result = self.restore(reply['undo_token'], 'undo')
        self.assertEqual(result, {'direction': 'undo', 'applied': [self.a.id], 'skipped': []})
        self.assertEqual(self.review_state(self.a), before)
        self.assertIn(self.a.id, self.listed_ids())

    def test_undo_a_dismiss(self):
        before = self.review_state(self.b)
        reply = self.commit(dismiss=[self.b])
        self.restore(reply['undo_token'], 'undo')
        self.assertEqual(self.review_state(self.b), before)

    def test_undo_then_redo_a_mixed_commit(self):
        originals = {i.id: self.review_state(i) for i in (self.a, self.b, self.c)}
        reply = self.commit(confirm=[(self.a, '180'), (self.c, 'ccw')], dismiss=[self.b])
        committed = {i.id: self.review_state(i) for i in (self.a, self.b, self.c)}

        result = self.restore(reply['undo_token'], 'undo')
        self.assertEqual(sorted(result['applied']), sorted(originals))
        self.assertEqual({i.id: self.review_state(i) for i in (self.a, self.b, self.c)}, originals)

        result = self.restore(reply['undo_token'], 'redo')
        self.assertEqual(sorted(result['applied']), sorted(originals))
        self.assertEqual({i.id: self.review_state(i) for i in (self.a, self.b, self.c)}, committed)

    def test_undo_redo_undo_redo(self):
        original, token = self.review_state(self.a), self.commit(confirm=[(self.a, 'ccw')])['undo_token']
        committed = self.review_state(self.a)
        for direction, expected in (('undo', original), ('redo', committed), ('undo', original), ('redo', committed)):
            self.restore(token, direction)
            self.assertEqual(self.review_state(self.a), expected, direction)

    def test_undoing_twice_changes_nothing_the_second_time(self):
        original, token = self.review_state(self.a), self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.restore(token, 'undo')
        result = self.restore(token, 'undo')
        self.assertEqual(result['applied'], [self.a.id])
        self.assertEqual(result['skipped'], [])
        self.assertEqual(self.review_state(self.a), original)

    def test_an_image_changed_since_is_left_alone(self):
        token = self.commit(confirm=[(self.a, 'cw')], dismiss=[self.b])['undo_token']
        # Reviewed again since, some other way.
        ImageFile.objects.filter(id=self.a.id).update(proposed_rotation_degrees=180.0)
        result = self.restore(token, 'undo')
        self.assertEqual(result['applied'], [self.b.id])
        self.assertEqual(result['skipped'], [{'id': self.a.id, 'reason': 'changed_since'}])
        self.assertEqual(self.review_state(self.a)['proposed_rotation_degrees'], 180.0)
        self.assertEqual(self.review_state(self.b)['rotation_scan_state'], ScanState.FLAGGED)

    def test_an_image_reset_for_reprocessing_since_is_left_alone(self):
        token = self.commit(dismiss=[self.a])['undo_token']
        self.restore(token, 'undo')
        # What reset_rotation_scan_state_for_reprocessing() does to a FLAGGED image.
        ImageFile.objects.filter(id=self.a.id).update(
            rotation_scan_state=ScanState.NOT_SCANNED, proposed_rotation_degrees=None, rotation_signal_source=None)
        result = self.restore(token, 'redo')
        self.assertEqual(result['skipped'], [{'id': self.a.id, 'reason': 'changed_since'}])
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.NOT_SCANNED)

    def test_a_deleted_image_is_reported(self):
        token = self.commit(dismiss=[self.a, self.b])['undo_token']
        ImageFile.objects.filter(id=self.a.id).delete()
        result = self.restore(token, 'undo')
        self.assertEqual(result['skipped'], [{'id': self.a.id, 'reason': 'not_found'}])
        self.assertEqual(result['applied'], [self.b.id])

    def test_a_retry_with_the_same_request_id_gets_the_first_reply(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        first = self.restore(token, 'undo', request_id='undo-1')
        self.restore(token, 'redo')
        again = self.restore(token, 'undo', request_id='undo-1')
        self.assertEqual(again, first)
        # The retry didn't run again: still as the redo left it.
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)


class RestoreMovesFacesTests(RotationUndoTestCase):
    """Which restores start the job that moves the faces."""

    def test_undoing_a_corrected_confirm_starts_the_job(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.dispatched.assert_called_once_with([self.a.id])
        self.settle(self.a)
        self.dispatched.reset_mock()
        self.restore(token, 'undo')
        self.dispatched.assert_called_once_with([self.a.id])

    def test_undoing_a_confirm_before_its_job_ran_needs_no_job(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.dispatched.reset_mock()
        self.restore(token, 'undo')
        self.dispatched.assert_not_called()

    def test_undoing_a_dismiss_needs_no_job(self):
        token = self.commit(dismiss=[self.a])['undo_token']
        self.restore(token, 'undo')
        self.dispatched.assert_not_called()

    def test_redo_starts_the_job_again_only_if_the_faces_went_back(self):
        token = self.commit(confirm=[(self.a, 'cw'), (self.b, '180')])['undo_token']
        self.settle(self.a)
        self.settle(self.b)
        self.restore(token, 'undo')
        self.settle(self.a)  # a's faces went back; b's job hasn't run yet
        self.dispatched.reset_mock()
        self.restore(token, 'redo')
        self.dispatched.assert_called_once_with([self.a.id])

    def test_the_job_starts_only_once_the_restore_is_committed(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.settle(self.a)
        self.dispatched.reset_mock()
        with self.captureOnCommitCallbacks(execute=False) as callbacks:
            self.client.patch(RESTORE, {'undo_token': token, 'direction': 'undo'}, format='json')
        self.dispatched.assert_not_called()
        for callback in callbacks:
            callback()
        self.dispatched.assert_called_once_with([self.a.id])

    def test_an_undone_image_can_be_committed_again_while_its_faces_are_on_their_way_back(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.settle(self.a)
        self.restore(token, 'undo')  # faces still at 90 until the job runs
        self.dispatched.reset_mock()
        reply = self.commit(confirm=[(self.a, '180')])
        self.assertEqual(reply['confirmed'], 1)
        self.dispatched.assert_called_once_with([self.a.id])
        # Still on its way to 180, so not finished: it can still be dismissed.
        reply = self.commit(dismiss=[self.a])
        self.assertEqual(reply['dismissed'], 1)

    def test_a_settled_confirm_still_cant_be_changed_by_a_commit(self):
        self.commit(confirm=[(self.a, 'cw')])
        self.settle(self.a)
        reply = self.commit(confirm=[(self.a, '180')], dismiss=[self.a])
        self.assertEqual((reply['confirmed'], reply['dismissed']), (0, 0))
        self.assertEqual(self.review_state(self.a)['proposed_rotation_degrees'], 90.0)


class RestoreRefusalTests(RotationUndoTestCase):
    def setUp(self):
        super().setUp()
        self.token = self.commit(confirm=[(self.a, 'cw')])['undo_token']

    def test_anonymous_request_rejected(self):
        resp = self.anon_client.patch(RESTORE, {'undo_token': self.token, 'direction': 'undo'}, format='json')
        self.assertIn(resp.status_code, (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)

    def test_someone_elses_token_is_refused(self):
        other = APIClient()
        other.force_authenticate(user=User.objects.create_user(username='other', password='pw123456', is_staff=True))
        body = self.restore(self.token, 'undo', expect=403, client=other)
        self.assertIn('someone else', body['error'])
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)

    def test_an_old_token_is_refused(self):
        with mock.patch('api.bulk_faces.UNDO_MAX_AGE', -1):
            body = self.restore(self.token, 'undo', expect=400)
        self.assertIn('more than a day old', body['error'])

    def test_an_altered_token_is_refused(self):
        body = self.restore(self.token[:-3] + 'AAA', 'undo', expect=400)
        self.assertIn("isn't valid", body['error'])

    def test_a_face_undo_token_isnt_taken_here_nor_this_one_there(self):
        face_token = signing.dumps({'v': 1, 'user': self.user.pk, 'faces': []},
                                   salt='api.bulk_faces.undo', compress=True)
        self.restore(face_token, 'undo', expect=400)
        resp = self.client.patch('/api/faces/restore/', {'undo_tokens': [self.token], 'direction': 'undo'},
                                 format='json')
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)

    def test_malformed_requests_are_refused(self):
        for body in ({'direction': 'undo'}, {'undo_token': self.token},
                     {'undo_token': self.token, 'direction': 'sideways'},
                     {'undo_token': ['a'], 'direction': 'undo'},
                     {'undo_token': self.token, 'direction': 'undo', 'request_id': 'x' * 65}):
            resp = self.client.patch(RESTORE, body, format='json')
            self.assertEqual(resp.status_code, 400, body)
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)


class RoundTripWithRealFacesTests(RotationUndoTestCase):
    """Commit, undo and redo through the API, with the correction job run
    for real (FaceExtractor mocked for its thumbnail crop only) whenever
    the API would start it."""

    def setUp(self):
        super().setUp()
        self.dispatched.side_effect = self.run_job
        self.faces = [
            self.make_face(self.a, box_left=5, box_top=6, box_right=40, box_bottom=45,
                           kps=[10.0, 12.0, 30.0, 11.0, 20.0, 20.0, 12.0, 28.0, 29.0, 27.0]),
            self.make_face(self.a, box_left=100, box_top=50, box_right=160, box_bottom=120, kps=None),
        ]
        self.original = self.geometry()

    def run_job(self, image_ids):
        with mock.patch('face_extract_encode.FaceExtractor', return_value=_mock_extractor()):
            run_rotation_correction(image_ids=image_ids)

    def geometry(self):
        image = ImageFile.objects.get(id=self.a.id)
        faces = []
        for face in self.faces:
            face.refresh_from_db()
            faces.append(((face.box_left, face.box_top, face.box_right, face.box_bottom),
                          list(face.kps) if face.kps else None))
        return (image.width, image.height), faces

    def test_confirm_undo_redo_undo(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        corrected = self.geometry()
        self.assertEqual(corrected[0], tuple(reversed(self.original[0])))
        self.assertNotEqual(corrected[1], self.original[1])

        self.restore(token, 'undo')
        self.assertEqual(self.geometry(), self.original)
        self.assertFalse(ImageFile.objects.get(id=self.a.id).face_rotation_pending)

        self.restore(token, 'redo')
        self.assertEqual(self.geometry(), corrected)

        self.restore(token, 'undo')
        self.assertEqual(self.geometry(), self.original)

    def test_undo_then_a_different_correction(self):
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.restore(token, 'undo')
        self.commit(confirm=[(self.a, '180')])
        size, faces = self.geometry()
        self.assertEqual(size, self.original[0])
        w, h = self.original[0]
        (left, top, right, bottom), _ = self.original[1][0]
        self.assertEqual(faces[0][0], (w - 1 - right, h - 1 - bottom, w - 1 - left, h - 1 - top))


class DispatchFailureTests(RotationUndoTestCase):
    """The job that moves the faces can't be started once a commit or undo
    is saved (Redis down, say): the reply is still the real one, undo token
    and all, and the hourly sweep moves the faces instead."""

    def setUp(self):
        super().setUp()
        self.dispatched.side_effect = ConnectionError('Redis is down')

    def test_a_commit_still_replies_with_its_undo_token(self):
        with self.assertLogs(settings.LOGGER, level='ERROR') as logs:
            reply = self.commit(confirm=[(self.a, 'cw')], dismiss=[self.b])
        self.assertEqual((reply['confirmed'], reply['dismissed']), (1, 1))
        self.assertIsNotNone(reply['undo_token'])
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.CONFIRMED)
        self.assertEqual(self.dispatched.call_count, 1)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(str(self.a.id), logs.output[0])
        self.assertIn('hourly correction sweep', logs.output[0])

    def test_an_undo_still_replies_with_what_it_restored(self):
        self.dispatched.side_effect = None
        token = self.commit(confirm=[(self.a, 'cw')])['undo_token']
        self.settle(self.a)
        self.dispatched.side_effect = ConnectionError('Redis is down')
        with self.assertLogs(settings.LOGGER, level='ERROR'):
            reply = self.restore(token, 'undo')
        self.assertEqual(reply['applied'], [self.a.id])
        self.assertEqual(self.review_state(self.a)['rotation_scan_state'], ScanState.FLAGGED)

    def test_a_retry_gets_the_same_reply_token_and_all(self):
        with self.assertLogs(settings.LOGGER, level='ERROR'):
            first = self.commit(confirm=[(self.a, 'cw')], request_id='redis-down-1')
        second = self.commit(confirm=[(self.a, 'cw')], request_id='redis-down-1')
        self.assertEqual(second, first)
        self.assertIsNotNone(second['undo_token'])

    def test_a_failing_lookup_is_caught_too(self):
        self.dispatched.side_effect = None
        with mock.patch.object(ImageFile, 'face_rotation_pending', new_callable=mock.PropertyMock,
                               side_effect=RuntimeError('boom')), \
                self.assertLogs(settings.LOGGER, level='ERROR'):
            reply = self.commit(confirm=[(self.a, 'cw')])
        self.assertIsNotNone(reply['undo_token'])
        self.dispatched.assert_not_called()

    def test_the_hourly_sweep_moves_the_faces_afterwards(self):
        from face_manager.tasks import correct_image_rotation_task
        face = self.make_face(self.a, box_left=5, box_top=6, box_right=40, box_bottom=45, kps=None)
        with self.assertLogs(settings.LOGGER, level='ERROR'):
            self.commit(confirm=[(self.a, 'cw')])
        self.assertTrue(ImageFile.objects.get(id=self.a.id).face_rotation_pending)

        with mock.patch('face_extract_encode.FaceExtractor', return_value=_mock_extractor()):
            correct_image_rotation_task()

        image = ImageFile.objects.get(id=self.a.id)
        self.assertFalse(image.face_rotation_pending)
        self.assertEqual(image.rotation_applied_degrees, 90.0)
        face.refresh_from_db()
        self.assertEqual((face.box_left, face.box_top), (6, 800 - 1 - 40))


class DispatchFailureWithRealCommitsTests(FaceFixtureMixin, TransactionTestCase):
    """The same with real commits: the callback then runs inside the
    request, where its failure used to become the reply (a 500 after the
    change was saved)."""

    def setUp(self):
        ensure_sentinel_people()
        user = User.objects.create_user(username='tester', password='pw123456', is_staff=True)
        self.client = APIClient()
        self.client.force_authenticate(user=user)
        self.image = self.make_image(relative_fixture="naming/good/1.JPG")
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=ScanState.FLAGGED, proposed_rotation_degrees=92.5,
            rotation_signal_source=Source.LANDMARK_SINGLE_FACE)
        patcher = mock.patch('api.rotation_review_views.correct_image_rotation_ids_task.delay',
                             side_effect=ConnectionError('Redis is down'))
        self.dispatched = patcher.start()
        self.addCleanup(patcher.stop)

    def test_commit_and_undo_reply_normally(self):
        with self.assertLogs(settings.LOGGER, level='ERROR'):
            resp = self.client.patch(BULK, {'confirm': [{'id': self.image.id, 'direction': 'cw'}],
                                            'dismiss_ids': []}, format='json')
        self.assertEqual(resp.status_code, 200, resp.content)
        token = resp.json()['undo_token']
        self.assertIsNotNone(token)
        self.assertEqual(self.dispatched.call_count, 1)

        ImageFile.objects.filter(id=self.image.id).update(rotation_applied_degrees=90.0, rotation_correction_applied=True)
        with self.assertLogs(settings.LOGGER, level='ERROR'):
            resp = self.client.patch(RESTORE, {'undo_token': token, 'direction': 'undo'}, format='json')
        self.assertEqual(resp.status_code, 200, resp.content)
        self.assertEqual(resp.json()['applied'], [self.image.id])
        self.assertEqual(self.dispatched.call_count, 2)
