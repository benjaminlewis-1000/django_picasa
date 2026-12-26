"""Undo and redo of face actions: PATCH /api/faces/restore/ with the signed
undo bundles bulk_operation and face_to_new_person return
(api/bulk_faces.py, dev_facewire AUDIT.md H1, 2026-12-26).

A face is restored only if its whole review state is still exactly what
the action left (undo) or found (redo); otherwise it's left alone and
reported as skipped.
"""
import json
import threading
from unittest import mock

from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.db import connection, transaction
from django.test import TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext
from rest_framework import status
from rest_framework.test import APIClient

from api import bulk_faces
from api.bulk_faces import STATE_FIELDS
from api.tests import ApiTestCase, FaceFixtureMixin, _tiny_jpeg_bytes, ensure_sentinel_people
from api.tests.test_bulk_operation import _person
from face_manager.models import Face, Person
from filepopulator.models import Directory, VideoFile


def state(face):
    return Face.objects.filter(id=face.id).values(*STATE_FIELDS).get()


class FaceUndoTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name='_NO_FACE_ASSIGNED_')
        self.ignore = Person.objects.get(person_name='.ignore')
        self.realignore = Person.objects.get(person_name='.realignore')
        self.alice = _person('Alice')
        self.bob = _person('Bob')
        self.carol = _person('Carol')

    def suggested(self, *people, weights=(0.91, 0.72, 0.53, 0.34, 0.15), **extra):
        fields = {}
        for i, p in enumerate(people, start=1):
            fields[f'poss_ident{i}'] = p
            fields[f'weight_{i}'] = weights[i - 1] if p is not None else 0.0
        fields.update(extra)
        return self.make_face(self.image, declared_name=self.blank, **fields)

    def bulk(self, operation, faces, person, client=None):
        resp = (client or self.client).patch('/api/faces/bulk_operation/', {
            'face_id_list': [f.id for f in faces], 'operation': operation,
            'current_person_id': person.id,
        }, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        return json.loads(resp.content)

    def restore(self, tokens, direction, expect=status.HTTP_200_OK, client=None, **extra):
        resp = (client or self.client).patch('/api/faces/restore/', {
            'undo_tokens': tokens, 'direction': direction, **extra,
        }, format='json')
        self.assertEqual(resp.status_code, expect, resp.content[:300])
        return json.loads(resp.content) if resp['Content-Type'] == 'application/json' else None

    # --- every action round-trips ---

    def scenarios(self):
        """(label, faces, operation, person) for every action, from every
        kind of gallery it's used on."""
        return [
            ('confirm a suggestion', [self.suggested(self.alice, self.bob, verification_cluster_group=4)],
             'confirm_proposed', self.alice),
            ('send a verified face to another person',
             [self.make_face(self.image, declared_name=self.alice, validated=True, written_to_photo_metadata=True)],
             'confirm_proposed', self.bob),
            ('send an Unassigned face with suggestions to another person',
             [self.suggested(self.alice, self.carol)], 'confirm_proposed', self.bob),
            ('send a suggested face to ignore', [self.suggested(self.alice, self.bob)], 'close_unassigned', self.alice),
            ('send a verified face to ignore', [self.make_face(self.image, declared_name=self.alice, validated=True)],
             'close_unassigned', self.alice),
            ('hard-ignore', [self.make_face(self.image, declared_name=self.ignore), self.suggested(self.ignore, self.bob)],
             'close_ignored', self.ignore),
            ('verify', [self.make_face(self.image, declared_name=self.alice, verification_cluster_group=2)],
             'verify_face', self.alice),
            ('flag for review', [self.suggested(self.ignore)], 'flag_for_review', self.ignore),
            ('decline a suggestion, with a gap', [self.suggested(self.alice, self.bob, None, self.carol)],
             'close_assigned', self.bob),
            ('remove from person', [self.make_face(self.image, declared_name=self.alice, validated=True,
                                                   rejected_fields=[self.carol.id])],
             'close_assigned', self.alice),
            ('remove from .ignore', [self.make_face(self.image, declared_name=self.ignore)], 'close_assigned', self.ignore),
        ]

    def test_every_action_undoes_and_redoes(self):
        # Collects problems rather than using subTest: a subTest failure
        # can't be sent back from a --parallel worker, which crashes the
        # whole run instead of reporting it.
        problems = []
        for label, faces, operation, person in self.scenarios():
            originals = [state(f) for f in faces]
            body = self.bulk(operation, faces, person)
            done = [state(f) for f in faces]
            token = body['undo_token']
            if body['skipped'] or done == originals or not token:
                problems.append(f'{label}: the action itself did nothing (skipped: {body["skipped"]})')
                continue
            for direction, expected in (('undo', originals), ('redo', done), ('undo', originals)):
                reply = self.restore([token], direction)
                now = [state(f) for f in faces]
                if reply['skipped'] or now != expected:
                    problems.append(f'{label}: {direction} left {now} instead of {expected} '
                                    f'(skipped: {reply["skipped"]})')
                    break
        self.assertEqual(problems, [])

    def test_restore_reply_lists_what_it_changed(self):
        face = self.make_face(self.image, declared_name=self.alice, verification_cluster_group=2)
        token = self.bulk('verify_face', [face], self.alice)['undo_token']
        body = self.restore([token], 'undo')
        self.assertEqual(body['direction'], 'undo')
        self.assertEqual(body['applied'], [{
            'id': face.id,
            'before': {'validated': True, 'verification_cluster_group': None},
            'after': {'validated': False, 'verification_cluster_group': 2},
        }])

    def test_no_undo_token_when_nothing_changed(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True)
        self.assertIsNone(self.bulk('verify_face', [face], self.alice)['undo_token'])

    # --- faces that changed since are left alone ---

    def test_undo_leaves_alone_a_face_changed_since_even_in_a_column_the_action_didnt_touch(self):
        moved, kept = self.suggested(self.alice), self.suggested(self.alice, self.bob)
        kept_before = state(kept)
        token = self.bulk('confirm_proposed', [moved, kept], self.alice)['undo_token']
        # The phone app verifies one of them - confirm didn't change
        # 'validated', but undoing it now would leave an Unassigned face
        # marked verified.
        Face.objects.filter(id=moved.id).update(validated=True)
        moved_now = state(moved)

        body = self.restore([token], 'undo')

        self.assertEqual(body['skipped'], [{'id': moved.id, 'reason': 'changed_since'}])
        self.assertEqual(state(moved), moved_now)
        self.assertEqual(state(kept), kept_before)

    def test_redo_leaves_alone_a_face_changed_after_the_undo(self):
        face = self.suggested(self.alice)
        token = self.bulk('close_unassigned', [face], self.alice)['undo_token']
        self.restore([token], 'undo')
        # The classifier adds another suggestion.
        Face.objects.filter(id=face.id).update(poss_ident2_id=self.bob.id, weight_2=0.4)
        now = state(face)
        body = self.restore([token], 'redo')
        self.assertEqual(body['skipped'], [{'id': face.id, 'reason': 'changed_since'}])
        self.assertEqual(state(face), now)

    def test_undoing_twice_is_applied_with_no_change(self):
        face = self.suggested(self.alice)
        original = state(face)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        self.restore([token], 'undo')
        body = self.restore([token], 'undo')
        self.assertEqual(body['applied'], [{'id': face.id, 'before': {}, 'after': {}}])
        self.assertEqual(state(face), original)

    def test_deleted_face_is_skipped(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        face_id = face.id
        face.delete()
        body = self.restore([token], 'undo')
        self.assertEqual(body['skipped'], [{'id': face_id, 'reason': 'not_found'}])

    def test_undo_to_a_deleted_person_is_skipped(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True)
        token = self.bulk('confirm_proposed', [face], self.bob)['undo_token']
        self.alice.delete()
        now = state(face)
        body = self.restore([token], 'undo')
        self.assertEqual(body['skipped'], [{'id': face.id, 'reason': 'person_gone'}])
        self.assertEqual(state(face), now)

    def test_undo_to_a_deleted_suggested_person_is_skipped(self):
        face = self.suggested(self.alice, self.bob)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        self.bob.delete()
        body = self.restore([token], 'undo')
        self.assertEqual(body['skipped'], [{'id': face.id, 'reason': 'person_gone'}])

    def test_redo_to_a_deleted_person_is_skipped(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.carol)['undo_token']
        self.restore([token], 'undo')
        self.carol.delete()
        body = self.restore([token], 'redo')
        self.assertEqual(body['skipped'], [{'id': face.id, 'reason': 'person_gone'}])

    # --- several bundles in one request ---

    def test_bundles_are_undone_newest_first_and_redone_oldest_first(self):
        face = self.suggested(self.alice, self.bob, verification_cluster_group=1)
        original = state(face)
        confirm = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        verify = self.bulk('verify_face', [face], self.alice)['undo_token']
        done = state(face)

        self.restore([confirm, verify], 'undo')
        self.assertEqual(state(face), original)
        self.restore([confirm, verify], 'redo')
        self.assertEqual(state(face), done)

    # --- request handling ---

    def test_retry_with_same_request_id_returns_the_original_reply(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        first = self.restore([token], 'undo', request_id='undo-1')
        self.assertEqual(len(first['applied']), 1)
        # Without the cached reply, a retry would say "applied, no change"
        # and lose the reply the browser needed.
        second = self.restore([token], 'undo', request_id='undo-1')
        self.assertEqual(second, first)

    def test_altered_bundle_is_refused(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        body = self.restore([token[:-2] + ('AA' if token[-2:] != 'AA' else 'BB')], 'undo', expect=400)
        self.assertIn("isn't valid", body['error'])
        self.assertEqual(state(face)['declared_name_id'], self.alice.id)

    def test_expired_bundle_is_refused(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        with mock.patch.object(bulk_faces, 'UNDO_MAX_AGE', -1):
            body = self.restore([token], 'undo', expect=400)
        self.assertIn('more than a day old', body['error'])

    def test_someone_elses_bundle_is_refused(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        other = APIClient()
        other.force_authenticate(user=User.objects.create_user(username='other', password='pw123456', is_staff=True))
        self.restore([token], 'undo', expect=403, client=other)
        self.assertEqual(state(face)['declared_name_id'], self.alice.id)

    def test_malformed_requests_are_refused(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        for payload in ({'direction': 'undo'},
                        {'undo_tokens': [], 'direction': 'undo'},
                        {'undo_tokens': token, 'direction': 'undo'},
                        {'undo_tokens': [token, 5], 'direction': 'undo'},
                        {'undo_tokens': [token] * 11, 'direction': 'undo'},
                        {'undo_tokens': [token], 'direction': 'sideways'},
                        {'undo_tokens': [token], 'direction': 'undo', 'request_id': 'x' * 65}):
            resp = self.client.patch('/api/faces/restore/', payload, format='json')
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND, payload.keys())
        self.assertEqual(state(face)['declared_name_id'], self.alice.id)

    def test_busy_faces_return_503(self):
        face = self.suggested(self.alice)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        with mock.patch('api.bulk_faces.restore_faces', side_effect=bulk_faces.FacesBusy()):
            self.restore([token], 'undo', expect=503)

    # --- how it writes ---

    def test_restore_writes_with_update_not_save(self):
        face = self.suggested(self.alice, det_score=0.5)
        original = state(face)
        token = self.bulk('confirm_proposed', [face], self.alice)['undo_token']
        with mock.patch.object(Face, 'save', side_effect=AssertionError('restore must not call save()')):
            self.restore([token], 'undo')
        self.assertEqual(state(face), original)

    def test_query_count_does_not_grow_with_batch_size(self):
        # Different weights on every face, so no two restored rows are alike.
        faces = [self.suggested(self.alice, self.bob, weights=(0.9 - i / 100, 0.5 - i / 100, 0, 0, 0))
                 for i in range(30)]
        small = self.bulk('confirm_proposed', faces[:3], self.alice)['undo_token']
        large = self.bulk('confirm_proposed', faces[3:], self.alice)['undo_token']
        with CaptureQueriesContext(connection) as small_q:
            self.restore([small], 'undo')
        with CaptureQueriesContext(connection) as large_q:
            body = self.restore([large], 'undo')
        self.assertEqual(len(body['applied']), 27)
        self.assertLessEqual(len(large_q.captured_queries), len(small_q.captured_queries))
        for i, f in enumerate(faces):
            self.assertAlmostEqual(state(f)['weight_1'], 0.9 - i / 100)


class NewPersonUndoTests(ApiTestCase):
    """Undo of "send to a new person": the face goes back; the new person
    stays (an empty record, hidden by the frontend - deleting people is a
    later step)."""

    def setUp(self):
        super().setUp()
        directory = Directory.objects.create(dir_path='/videos/undo_test')
        video = VideoFile.objects.create(
            filename='/videos/undo_test/a.mp4', directory=directory,
            width=200, height=200, duration_seconds=30, isProcessed=True, content_hash='undo1',
        )
        self.alice = _person('Alice')
        self.face = Face(
            declared_name=Person.objects.get(person_name='_NO_FACE_ASSIGNED_'),
            poss_ident1=self.alice, weight_1=0.8, verification_cluster_group=3,
            source_video_file=video, box_left=50, box_top=50, box_right=100, box_bottom=100,
            video_thumbnail_frame_seconds=1.5,
        )
        self.face.face_thumbnail.save('undo_thumb.jpg', ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        self.face.save()

    def test_new_person_can_be_undone_and_redone(self):
        original = state(self.face)
        with mock.patch('api.views._extract_video_face_frame', return_value=None):
            resp = self.client.put(f'/api/faces/{self.face.id}/face_to_new_person/', {'person_name': 'Dora'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        body = json.loads(resp.content)
        done = state(self.face)
        self.assertEqual(done['declared_name_id'], body['new_id'])

        resp = self.client.patch('/api/faces/restore/', {'undo_tokens': [body['undo_token']], 'direction': 'undo'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        self.assertEqual(state(self.face), original)
        self.assertTrue(Person.objects.filter(id=body['new_id']).exists())

        self.client.patch('/api/faces/restore/', {'undo_tokens': [body['undo_token']], 'direction': 'redo'}, format='json')
        self.assertEqual(state(self.face), done)


@override_settings(MEDIA_ROOT='/tmp/api_test_media')
class RestoreLockTests(FaceFixtureMixin, TransactionTestCase):
    """A face locked by another connection makes a restore give up with
    FacesBusy after LOCK_TIMEOUT, writing nothing."""

    def setUp(self):
        ensure_sentinel_people()
        self.alice = _person('Alice')
        self.face = self.make_face(self.make_image(), declared_name=self.alice)

    def test_lock_timeout_raises_faces_busy_and_writes_nothing(self):
        before = state(self.face)
        bundle = [[self.face.id, before, {'validated': True}]]
        Face.objects.filter(id=self.face.id).update(validated=True)  # as the action left it
        locked, release = threading.Event(), threading.Event()

        def hold_lock():
            from django.db import connection as thread_conn
            try:
                with transaction.atomic():
                    list(Face.objects.select_for_update().filter(id=self.face.id))
                    locked.set()
                    release.wait(10)
            finally:
                thread_conn.close()

        holder = threading.Thread(target=hold_lock)
        holder.start()
        try:
            self.assertTrue(locked.wait(10))
            with mock.patch.object(bulk_faces, 'LOCK_TIMEOUT', '200ms'):
                with self.assertRaises(bulk_faces.FacesBusy):
                    bulk_faces.restore_faces([bundle], 'undo')
        finally:
            release.set()
            holder.join(10)
        self.assertTrue(state(self.face)['validated'])
