"""Does the frontend's undo actually restore a face to its prior state?

Each test replays one undoable action exactly the way dev_facewire does
it: the forward call (gallery.jsx runBulkOperation / mutableSelect.jsx
assignPerson), then the reverse call picasaScreen.jsx's runUndoRedoCall
fires for it. It then checks the face is back where it started.

Written 2026-12-18 to confirm audit finding H1 (dev_facewire/AUDIT.md):
undo used to fire a different action as the "reverse" (send to ignore was
undone with a hard ignore, confirm with "remove from person", send to other
person by sending the face back), and every case except an Unassigned face
with no suggestions failed - they were marked expectedFailure while the
frontend stopped recording those undos. Since 2026-12-26 undo sends the
action's own undo bundle to /faces/restore/ (api/bulk_faces.py), and every
case passes. The broader restore tests are in test_face_undo.py.

Run with: manage.py test api.tests.test_undo_reversals
"""
import json

from django.conf import settings
from django.core.files.base import ContentFile

from api.tests import ApiTestCase, _tiny_jpeg_bytes
from face_manager.models import Face, Person


SNAPSHOT_FIELDS = (
    ['declared_name_id', 'validated', 'mobile_review_hidden', 'verification_cluster_group']
    + [f'poss_ident{i}_id' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)]
    + [f'weight_{i}' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)]
)


def snapshot(face):
    face.refresh_from_db()
    snap = {f: getattr(face, f) for f in SNAPSHOT_FIELDS}
    snap['rejected_fields'] = sorted(face.rejected_fields or [])
    return snap


def describe_diff(before, after, names):
    """Human-readable 'field: before -> after' lines, with person ids
    shown as names, so a failure reads as a story, not a dict dump."""
    def show(field, value):
        if value is None:
            return 'None'
        if field.endswith('_id') or field == 'declared_name_id':
            return names.get(value, value)
        if field == 'rejected_fields':
            return [names.get(v, v) for v in value]
        return value
    return '\n'.join(
        f'    {field}: {show(field, before[field])!r} -> {show(field, after[field])!r}'
        for field in before if before[field] != after[field]
    )


class UndoReversalTests(ApiTestCase):

    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.ignore = Person.objects.get(person_name=settings.SOFT_IGNORE_NAME)
        self.alice = self._make_person('Alice')
        self.bob = self._make_person('Bob')
        self.names = {p.id: p.person_name for p in Person.objects.all()}

    def _make_person(self, name):
        p = Person(person_name=name)
        p.highlight_img.save(f'{name}_sentinel.jpg', ContentFile(_tiny_jpeg_bytes()), save=False)
        p.save()
        return p

    # Mirrors faceActions.js: bulkFaceOperation -> PATCH /faces/bulk_operation/.
    # "Send to other person" is sendFacesToPerson, the same call with
    # confirm_proposed and the target person.
    def _bulk(self, operation, face, current_person):
        resp = self.client.patch('/api/faces/bulk_operation/', {
            'face_id_list': [face.id], 'operation': operation,
            'current_person_id': current_person.id,
        }, format='json')
        self.assertEqual(resp.status_code, 200, resp.content)
        return json.loads(resp.content)['undo_token']

    # Mirrors faceActions.js: restoreFaceState -> PATCH /faces/restore/.
    def _undo(self, token):
        resp = self.client.patch('/api/faces/restore/', {
            'undo_tokens': [token], 'direction': 'undo',
        }, format='json')
        self.assertEqual(resp.status_code, 200, resp.content)
        self.assertEqual(json.loads(resp.content)['skipped'], [])

    def _assert_round_trip(self, face, before, label):
        after = snapshot(face)
        if after != before:
            self.fail(f'{label}: undo did not restore the face. Changed fields:\n'
                      + describe_diff(before, after, self.names))

    # ---- close_unassigned ("Send to ignore") ----

    def test_send_to_ignore_from_unassigned_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank)
        before = snapshot(face)
        self._undo(self._bulk('close_unassigned', face, self.blank))   # Q / menu
        self._assert_round_trip(face, before, 'Send to ignore (Unassigned tab)')

    def test_send_to_ignore_proposed_face_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank,
                              poss_ident1=self.alice, weight_1=0.8,
                              poss_ident2=self.bob, weight_2=0.4)
        before = snapshot(face)
        self._undo(self._bulk('close_unassigned', face, self.alice))   # Q on Alice's unlabeled view
        self._assert_round_trip(face, before, 'Send to ignore (proposed for Alice)')

    def test_send_to_ignore_verified_face_then_undo(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True)
        before = snapshot(face)
        self._undo(self._bulk('close_unassigned', face, self.alice))   # context menu on Alice's gallery
        self._assert_round_trip(face, before, 'Send to ignore (verified Alice face)')

    # ---- confirm_proposed ("Confirm") ----

    def test_confirm_proposed_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank,
                              poss_ident1=self.alice, weight_1=0.8,
                              poss_ident2=self.bob, weight_2=0.4)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.alice))   # C / checkmark / Confirm row
        self._assert_round_trip(face, before, 'Confirm (proposed for Alice)')

    # ---- assign_to_person ("Send to other person") ----

    def test_reassign_from_unassigned_no_suggestions_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.bob))
        self._assert_round_trip(face, before, 'Send to other person (Unassigned, no suggestions)')

    def test_reassign_from_unassigned_with_suggestions_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank,
                              poss_ident1=self.alice, weight_1=0.8)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.bob))
        self._assert_round_trip(face, before, 'Send to other person (Unassigned, suggested Alice)')

    def test_reassign_proposed_face_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank,
                              poss_ident1=self.alice, weight_1=0.8)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.bob))      # R on Alice's unlabeled view
        self._assert_round_trip(face, before, 'Send to other person (proposed for Alice)')

    def test_reassign_ignore_candidate_then_undo(self):
        face = self.make_face(self.image, declared_name=self.blank,
                              poss_ident1=self.ignore, weight_1=0.7)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.bob))      # R on the .ignore tab
        self._assert_round_trip(face, before, 'Send to other person (.ignore candidate)')

    def test_reassign_verified_face_then_undo(self):
        face = self.make_face(self.image, declared_name=self.alice, validated=True)
        before = snapshot(face)
        self._undo(self._bulk('confirm_proposed', face, self.bob))      # R on Alice's gallery
        self._assert_round_trip(face, before, 'Send to other person (verified Alice face)')
