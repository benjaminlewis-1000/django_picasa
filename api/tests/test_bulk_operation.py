"""PATCH /api/faces/bulk_operation/ runs inside the request (api/bulk_faces.py).

Each action's rules are the ones the old per-face background code
(bulk_thread, removed 2026-12-25) had; these tests pin them, plus the reply
shape the frontend reads (applied with before/after, skipped with a reason).
"""
import json
import threading
from unittest import mock

from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.db import connection, transaction
from django.test import TransactionTestCase, override_settings
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from api import bulk_faces
from api.tests import ApiTestCase, FaceFixtureMixin, _tiny_jpeg_bytes, ensure_sentinel_people
from face_manager.models import Face, Person
from filepopulator.models import Directory, VideoFile


def _person(name):
    p = Person(person_name=name)
    p.highlight_img.save(f"{name.strip('.')}_t.jpg", ContentFile(_tiny_jpeg_bytes()), save=False)
    p.save()
    return p


class BulkOperationTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.ignore = Person.objects.get(person_name='.ignore')
        self.realignore = Person.objects.get(person_name='.realignore')
        self.alice = _person('Alice')
        self.bob = _person('Bob')
        self.carol = _person('Carol')

    def suggested(self, *people, weights=None, **extra):
        """An Unassigned face with these people suggested, in slot order
        (None leaves a slot empty)."""
        weights = weights or [0.9, 0.7, 0.5, 0.3, 0.1]
        fields = {}
        for i, p in enumerate(people, start=1):
            fields[f'poss_ident{i}'] = p
            fields[f'weight_{i}'] = weights[i - 1] if p is not None else 0.0
        fields.update(extra)
        return self.make_face(self.image, declared_name=self.blank, **fields)

    def bulk(self, operation, faces, person, check=True, **extra):
        ids = [f if isinstance(f, int) else f.id for f in faces]
        resp = self.client.patch('/api/faces/bulk_operation/', {
            'face_id_list': ids, 'operation': operation,
            'current_person_id': person.id, **extra,
        }, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        body = json.loads(resp.content)
        # Every reply's "after" must be what's now in the database - undo
        # compares against it.
        for entry in body['applied'] if check else []:
            if entry['after']:
                stored = Face.objects.filter(id=entry['id']).values(*entry['after']).get()
                self.assertEqual(stored, entry['after'], entry['id'])
        return body

    def poss(self, face):
        face.refresh_from_db()
        return ([getattr(face, f'poss_ident{i}_id') for i in range(1, 6)],
                [getattr(face, f'weight_{i}') for i in range(1, 6)])

    # --- confirm / send to person ---

    def test_confirm_declares_the_face_and_clears_suggestions(self):
        face = self.suggested(self.alice, self.bob, verification_cluster_group=3)
        body = self.bulk('confirm_proposed', [face], self.alice)

        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.alice.id)
        self.assertFalse(face.validated)
        self.assertIsNone(face.verification_cluster_group)
        self.assertEqual(self.poss(face), ([None] * 5, [0.0] * 5))

        self.assertEqual(body['operation'], 'confirm_proposed')
        self.assertEqual(body['skipped'], [])
        [entry] = body['applied']
        self.assertEqual(entry['id'], face.id)
        self.assertEqual(entry['before']['declared_name_id'], self.blank.id)
        self.assertEqual(entry['after']['declared_name_id'], self.alice.id)
        self.assertEqual(entry['before']['poss_ident2_id'], self.bob.id)
        self.assertIsNone(entry['after']['poss_ident2_id'])
        self.assertEqual(entry['before']['verification_cluster_group'], 3)
        # Only changed columns are reported.
        self.assertNotIn('validated', entry['before'])
        self.assertNotIn('poss_ident3_id', entry['before'])

    def test_confirm_works_on_any_face_not_only_suggested_ones(self):
        # "Send to other person" relies on this (sendFacesToPerson).
        face = self.make_face(self.image, declared_name=self.bob, validated=True)
        self.bulk('confirm_proposed', [face], self.alice)
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.alice.id)
        self.assertFalse(face.validated)

    # --- verify ---

    def test_verify(self):
        face = self.make_face(self.image, declared_name=self.alice, verification_cluster_group=0)
        body = self.bulk('verify_face', [face], self.alice)
        face.refresh_from_db()
        self.assertTrue(face.validated)
        self.assertIsNone(face.verification_cluster_group)
        self.assertEqual(body['applied'][0]['after'], {'validated': True, 'verification_cluster_group': None})

    def test_verify_already_verified_is_applied_with_no_change(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True)
        body = self.bulk('verify_face', [face], self.alice)
        self.assertEqual(body['applied'], [{'id': face.id, 'before': {}, 'after': {}}])

    # --- send to ignore / hard ignore ---

    def test_send_to_ignore(self):
        face = self.suggested(self.alice)
        self.bulk('close_unassigned', [face], self.blank)
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.ignore.id)
        self.assertEqual(self.poss(face)[0], [None] * 5)

    def test_hard_ignore_only_for_ignored_or_ignore_suggested_faces(self):
        declared = self.make_face(self.image, declared_name=self.ignore)
        suggested = self.suggested(self.ignore)
        other = self.make_face(self.image, declared_name=self.alice)
        body = self.bulk('close_ignored', [declared, suggested, other], self.ignore)

        for f in (declared, suggested):
            f.refresh_from_db()
            self.assertEqual(f.declared_name_id, self.realignore.id)
        other.refresh_from_db()
        self.assertEqual(other.declared_name_id, self.alice.id)
        self.assertEqual(body['skipped'], [{'id': other.id, 'reason': 'not_ignored'}])
        self.assertEqual([a['id'] for a in body['applied']], [declared.id, suggested.id])

    # --- flag for review ---

    def test_flag_for_review(self):
        candidate = self.suggested(self.ignore)
        flagged = self.suggested(self.ignore, mobile_review_hidden=True)
        not_ignore = self.suggested(self.alice, self.ignore)
        body = self.bulk('flag_for_review', [candidate, flagged, not_ignore], self.ignore)

        candidate.refresh_from_db()
        self.assertTrue(candidate.mobile_review_hidden)
        self.assertEqual(candidate.poss_ident1_id, self.ignore.id)
        not_ignore.refresh_from_db()
        self.assertIsNone(not_ignore.mobile_review_hidden)
        self.assertEqual(body['applied'], [
            {'id': candidate.id, 'before': {'mobile_review_hidden': None}, 'after': {'mobile_review_hidden': True}},
            {'id': flagged.id, 'before': {}, 'after': {}},
        ])
        self.assertEqual(body['skipped'], [{'id': not_ignore.id, 'reason': 'not_an_ignore_suggestion'}])

    # --- close_assigned: decline a suggestion / remove from person ---

    def test_decline_moves_the_other_suggestions_up(self):
        face = self.suggested(self.alice, self.bob, self.carol)
        self.bulk('close_assigned', [face], self.bob)
        self.assertEqual(self.poss(face), (
            [self.alice.id, self.carol.id, None, None, None],
            [0.9, 0.5, 0.0, 0.0, 0.0],
        ))
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.blank.id)
        self.assertEqual(face.rejected_fields, [self.bob.id])

    def test_decline_closes_gaps_like_reject_association(self):
        face = self.suggested(self.alice, None, self.bob, self.carol)
        self.bulk('close_assigned', [face], self.bob)
        self.assertEqual(self.poss(face), (
            [self.alice.id, self.carol.id, None, None, None],
            [0.9, 0.3, 0.0, 0.0, 0.0],
        ))

    def test_decline_first_slot_and_last_slot(self):
        first = self.suggested(self.alice, self.bob)
        last = self.suggested(self.bob, self.carol, self.alice)
        self.bulk('close_assigned', [first, last], self.alice)
        self.assertEqual(self.poss(first), ([self.bob.id, None, None, None, None], [0.7, 0.0, 0.0, 0.0, 0.0]))
        self.assertEqual(self.poss(last), ([self.bob.id, self.carol.id, None, None, None], [0.9, 0.7, 0.0, 0.0, 0.0]))

    def test_decline_matches_the_model_method(self):
        # Face.reject_association() is what the old per-face code called.
        patterns = [
            (self.alice, self.bob, self.carol), (self.bob, self.alice), (self.carol, None, self.bob, self.alice),
            (self.alice,), (self.bob, self.carol, None, None, self.alice),
        ]
        for pattern in patterns:
            via_bulk = self.suggested(*pattern, rejected_fields=[self.carol.id] if self.carol not in pattern else None)
            via_model = self.suggested(*pattern, rejected_fields=[self.carol.id] if self.carol not in pattern else None)
            self.bulk('close_assigned', [via_bulk], self.alice)
            via_model.reject_association(self.alice.id)
            self.assertEqual(self.poss(via_bulk), self.poss(via_model), pattern)
            via_bulk.refresh_from_db()
            via_model.refresh_from_db()
            self.assertEqual(sorted(via_bulk.rejected_fields), sorted(via_model.rejected_fields), pattern)

    def test_remove_from_person_unassigns_and_records_the_rejection(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True, rejected_fields=[self.bob.id])
        body = self.bulk('close_assigned', [face], self.alice)
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.blank.id)
        self.assertFalse(face.validated)
        self.assertEqual(face.rejected_fields, [self.bob.id, self.alice.id])
        self.assertEqual(body['applied'][0]['before']['rejected_fields'], [self.bob.id])

    def test_rejection_is_not_recorded_twice(self):
        face = self.make_face(self.image, declared_name=self.alice, rejected_fields=[self.alice.id])
        self.bulk('close_assigned', [face], self.alice)
        face.refresh_from_db()
        self.assertEqual(face.rejected_fields, [self.alice.id])

    def test_removing_an_already_removed_face_is_applied_with_no_change(self):
        face = self.suggested(self.bob, rejected_fields=[self.alice.id])
        body = self.bulk('close_assigned', [face], self.alice)
        self.assertEqual(body['applied'], [{'id': face.id, 'before': {}, 'after': {}}])

    def test_face_unrelated_to_the_person_is_skipped(self):
        face = self.make_face(self.image, declared_name=self.bob)
        body = self.bulk('close_assigned', [face], self.alice)
        self.assertEqual(body['skipped'], [{'id': face.id, 'reason': 'not_assigned'}])
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.bob.id)

    # --- batches ---

    def test_mixed_batch_missing_and_duplicate_ids(self):
        a = self.suggested(self.alice, self.bob)
        b = self.suggested(self.bob, self.alice)
        declared = self.make_face(self.image, declared_name=self.alice)
        body = self.bulk('close_assigned', [999999, a, b, a, declared], self.alice)

        self.assertEqual([e['id'] for e in body['applied']], [a.id, b.id, declared.id])
        self.assertEqual(body['skipped'], [{'id': 999999, 'reason': 'not_found'}])
        self.assertEqual(self.poss(a)[0][:2], [self.bob.id, None])
        self.assertEqual(self.poss(b)[0][:2], [self.bob.id, None])
        declared.refresh_from_db()
        self.assertEqual(declared.declared_name_id, self.blank.id)

    def test_bulk_writes_with_update_not_save(self):
        # Plain UPDATEs of the changed columns only - no per-face save().
        face = self.suggested(self.alice, det_score=0.5)
        with mock.patch.object(Face, 'save', side_effect=AssertionError('bulk must not call save()')):
            self.bulk('confirm_proposed', [face], self.alice)
        face.refresh_from_db()
        self.assertEqual(face.det_score, 0.5)

    def test_query_count_does_not_grow_with_batch_size(self):
        faces = [self.suggested(self.alice, self.bob) for _ in range(30)]
        from django.test.utils import CaptureQueriesContext
        with CaptureQueriesContext(connection) as small:
            self.bulk('confirm_proposed', faces[:3], self.alice, check=False)
        with CaptureQueriesContext(connection) as large:
            self.bulk('close_assigned', faces[3:], self.bob, check=False)
        self.assertLessEqual(len(large.captured_queries), len(small.captured_queries) + 2)

    # --- request handling ---

    def test_retry_with_same_request_id_returns_the_original_reply(self):
        face = self.suggested(self.alice)
        first = self.bulk('confirm_proposed', [face], self.alice, request_id='req-1')
        # Something else moves the face; the retried request must not redo it.
        Face.objects.filter(id=face.id).update(declared_name_id=self.bob.id)
        second = self.bulk('confirm_proposed', [face], self.alice, check=False, request_id='req-1')
        self.assertEqual(second, first)
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.bob.id)
        # A new request id runs normally.
        self.bulk('confirm_proposed', [face], self.alice, request_id='req-2')
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, self.alice.id)

    def test_rejects_non_int_ids_and_bad_request_id(self):
        face = self.suggested(self.alice)
        for extra in ({'face_id_list': [face.id, '5']}, {'face_id_list': [True]},
                      {'face_id_list': [face.id], 'request_id': 7},
                      {'face_id_list': [face.id], 'request_id': 'x' * 65}):
            payload = {'operation': 'verify_face', 'current_person_id': self.alice.id, **extra}
            resp = self.client.patch('/api/faces/bulk_operation/', payload, format='json')
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND, extra)

    def test_busy_faces_return_503(self):
        face = self.suggested(self.alice)
        with mock.patch('api.bulk_faces.apply_bulk_operation', side_effect=bulk_faces.FacesBusy()):
            resp = self.client.patch('/api/faces/bulk_operation/', {
                'face_id_list': [face.id], 'operation': 'verify_face', 'current_person_id': self.alice.id,
            }, format='json')
        self.assertEqual(resp.status_code, 503)


@override_settings(MEDIA_ROOT="/tmp/api_test_media")
class BulkOperationLockTests(FaceFixtureMixin, TransactionTestCase):
    """A face locked by another connection (a background job mid-save)
    makes the request give up with FacesBusy after LOCK_TIMEOUT, writing
    nothing."""

    def setUp(self):
        ensure_sentinel_people()
        self.alice = _person('Alice')
        self.face = self.make_face(self.make_image(), declared_name=self.alice)

    def test_lock_timeout_raises_faces_busy_and_writes_nothing(self):
        locked = threading.Event()
        release = threading.Event()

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
                    bulk_faces.apply_bulk_operation('verify_face', [self.face.id], self.alice.id)
        finally:
            release.set()
            holder.join(10)
        self.face.refresh_from_db()
        self.assertFalse(self.face.validated)


class VideoFacePersonActionTests(ApiTestCase):
    """face_to_new_person / set_as_person_thumbnail on a video face used to
    500 (highlight_from_face read source_image_file.filename) - backend
    AUDIT_FINDINGS M12."""

    def setUp(self):
        super().setUp()
        directory = Directory.objects.create(dir_path="/videos/m12_test")
        self.video = VideoFile.objects.create(
            filename="/videos/m12_test/a.mp4", directory=directory,
            width=200, height=200, duration_seconds=30, isProcessed=True,
            content_hash='abc123',
        )
        person = _person('Video Person')
        self.face = Face(
            declared_name=person, source_video_file=self.video,
            box_left=50, box_top=50, box_right=100, box_bottom=100,
            video_thumbnail_frame_seconds=1.5,
        )
        self.face.face_thumbnail.save("face_thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        self.face.save()

    def new_person(self, name='From Video'):
        return self.client.put(f"/api/faces/{self.face.id}/face_to_new_person/", {"person_name": name}, format="json")

    def test_new_person_from_video_face_crops_the_video_frame(self):
        frame = Image.new('RGB', (200, 200), (10, 200, 10))
        with mock.patch('api.views._extract_video_face_frame', return_value=frame) as extract:
            resp = self.new_person()
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        extract.assert_called_once()
        person = Person.objects.get(person_name='From Video')
        self.assertIn('abc123_From_Video', person.highlight_img.name)
        with Image.open(person.highlight_img.path) as img:
            self.assertEqual(img.size, (500, 500))
            r, g, b = img.convert('RGB').getpixel((250, 250))
            self.assertGreater(g, 150)  # came from the frame, not the black thumbnail
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name_id, person.id)

    def test_unreadable_video_falls_back_to_the_face_thumbnail(self):
        with mock.patch('api.views._extract_video_face_frame', return_value=None):
            resp = self.new_person()
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        person = Person.objects.get(person_name='From Video')
        with Image.open(person.highlight_img.path) as img:
            self.assertEqual(img.size, (500, 500))

    def test_set_as_thumbnail_from_video_face(self):
        frame = Image.new('RGB', (200, 200), (10, 200, 10))
        with mock.patch('api.views._extract_video_face_frame', return_value=frame):
            resp = self.client.put(f"/api/faces/{self.face.id}/set_as_person_thumbnail/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])

    def test_new_person_name_must_be_present_and_unique(self):
        for name in ('', '   ', 'video person', '.IGNORE', 'x' * 300):
            with mock.patch('api.views._extract_video_face_frame', return_value=None):
                resp = self.new_person(name)
            self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST, name)
            self.assertFalse(json.loads(resp.content)['success'])
        self.assertFalse(Person.objects.filter(person_name='').exists())
        self.assertEqual(Person.objects.filter(person_name__iexact='video person').count(), 1)

    def test_new_person_name_is_trimmed_and_kept_out_of_the_path(self):
        with mock.patch('api.views._extract_video_face_frame', return_value=None):
            resp = self.new_person('  AC/DC  ')
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:300])
        person = Person.objects.get(person_name='AC/DC')
        # (Django adds a suffix if the file already exists from an earlier run.)
        self.assertRegex(person.highlight_img.name, r'^face_highlights/a/abc123_AC_DC[^/]*\.jpg$')
