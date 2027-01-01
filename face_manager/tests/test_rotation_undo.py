"""Moving an image's faces between rotations in either direction, so a
rotation-review commit can be undone (dev_facewire rotation undo,
2026-12-31): rotation_between(), ImageFile.rotation_applied_degrees and the
pending rule, run_rotation_correction() into, out of and between
corrections, the on-demand task's retry of locked images, the face scan's
per-image lock, and migration 0043.

The API side (the undo token, the restore endpoint) is in
api/tests/test_rotation_undo.py.

Run with: manage.py test face_manager.tests.test_rotation_undo
"""
import importlib
import itertools
import random
import zlib
from unittest.mock import patch

import numpy as np
import PIL.Image
import psycopg2
from django.apps import apps
from django.conf import settings
from django.db import connection
from django.test import SimpleTestCase, TestCase

import common
from face_manager.models import Face
from face_manager.rotation_correction import apply_rotation_correction, run_rotation_correction
from face_manager.rotation_correction_geometry import (
    CANONICAL_ROTATIONS_DEG,
    rotation_between,
    transform_box,
    transform_kps,
    transform_point,
    transformed_image_size,
)
from face_manager.tests import make_face, make_image, make_person
from face_manager.tests.test_rotation_correction import _mock_extractor
from filepopulator.models import ImageFile, face_rotation_pending_q, image_rotation_lock_name
from filepopulator.scripts import create_image_file

ANGLES = (None,) + CANONICAL_ROTATIONS_DEG
ScanState = ImageFile.RotationScanState
Source = ImageFile.RotationSignalSource

KPS = [10.0, 12.0, 30.0, 11.0, 20.0, 20.0, 12.0, 28.0, 29.0, 27.0]
BOX = dict(box_left=5, box_top=6, box_right=40, box_bottom=45)


def _box(face):
    return (face.box_left, face.box_top, face.box_right, face.box_bottom)


def _size_at(width, height, degrees):
    return (width, height) if degrees is None else transformed_image_size(width, height, degrees)


class RotationBetweenTests(SimpleTestCase):
    def test_the_same_rotation_needs_no_turn(self):
        for degrees in ANGLES:
            self.assertIsNone(rotation_between(degrees, degrees))

    def test_every_pair(self):
        expected = {
            (None, 90.0): 90.0, (None, -90.0): -90.0, (None, 180.0): 180.0,
            (90.0, None): -90.0, (-90.0, None): 90.0, (180.0, None): 180.0,
            (90.0, -90.0): 180.0, (-90.0, 90.0): 180.0,
            (90.0, 180.0): 90.0, (180.0, 90.0): -90.0,
            (-90.0, 180.0): -90.0, (180.0, -90.0): 90.0,
        }
        for (a, b), turn in expected.items():
            self.assertEqual(rotation_between(a, b), turn, (a, b))

    def test_a_turn_there_and_the_turn_back_cancel(self):
        for a, b in itertools.product(ANGLES, repeat=2):
            there, back = rotation_between(a, b), rotation_between(b, a)
            self.assertEqual(rotation_between(None, there) if there else None,
                             rotation_between(back, None) if back else None, (a, b))

    def test_an_angle_that_isnt_a_quarter_turn_is_refused(self):
        for bad in (45.0, 92.5, 0.0, 270.0):
            with self.assertRaises(ValueError):
                rotation_between(bad, None)
            with self.assertRaises(ValueError):
                rotation_between(None, bad)


class RotationBetweenAgainstPilTests(SimpleTestCase):
    """The real check: for every pair of rotations, a pixel's position in
    the image decoded at `a`, moved by rotation_between(a, b), is exactly
    where that same pixel is in the image decoded at `b` -- against PIL's
    own transpose, which is what every decode uses."""

    W, H = 7, 4  # not square, so a wrong width/height swap shows

    def _image_at(self, degrees, marked):
        pixels = np.zeros((self.H, self.W), dtype=np.uint8)
        pixels[marked[1], marked[0]] = 255
        return common.apply_additional_rotation(PIL.Image.fromarray(pixels), degrees)

    def _where(self, image):
        ys, xs = np.nonzero(np.array(image))
        self.assertEqual(len(xs), 1)
        return int(xs[0]), int(ys[0])

    def test_every_pair_and_every_pixel(self):
        for a, b in itertools.product(ANGLES, repeat=2):
            for x, y in itertools.product(range(self.W), range(self.H)):
                at_a = self._image_at(a, (x, y))
                at_b = self._image_at(b, (x, y))
                turn = rotation_between(a, b)
                start = self._where(at_a)
                if turn is None:
                    moved = start
                else:
                    moved = transform_point(*start, at_a.size[0], at_a.size[1], turn)
                self.assertEqual(moved, self._where(at_b), (a, b, x, y))


class RoundTripGeometryTests(SimpleTestCase):
    """Boxes and landmarks come back exactly after any chain of turns that
    ends where it started."""

    W, H = 800, 286

    def _move(self, box, kps, from_deg, to_deg):
        turn = rotation_between(from_deg, to_deg)
        if turn is None:
            return box, kps
        w, h = _size_at(self.W, self.H, from_deg)
        return transform_box(*box, w, h, turn), transform_kps(kps, w, h, turn)

    def test_random_boxes_and_landmarks_survive_every_chain(self):
        rng = random.Random(1231)
        for _ in range(300):
            left, top = rng.randrange(0, self.W - 2), rng.randrange(0, self.H - 2)
            box = (left, top, rng.randrange(left + 1, self.W), rng.randrange(top + 1, self.H))
            kps = [float(rng.randrange(0, self.W)) if i % 2 == 0 else float(rng.randrange(0, self.H))
                   for i in range(10)]
            chain = [None] + [rng.choice(ANGLES) for _ in range(rng.randrange(1, 6))] + [None]
            moved_box, moved_kps = box, kps
            for a, b in zip(chain, chain[1:]):
                moved_box, moved_kps = self._move(moved_box, moved_kps, a, b)
            self.assertEqual(moved_box, box, chain)
            self.assertEqual(moved_kps, kps, chain)

    def test_going_via_another_correction_lands_where_going_direct_does(self):
        box, kps = (5, 6, 40, 45), KPS
        for a, b, c in itertools.product(ANGLES, repeat=3):
            via = self._move(*self._move(box, kps, a, b), b, c)
            direct = self._move(box, kps, a, c)
            self.assertEqual(via, direct, (a, b, c))


class FaceRotationPendingTests(TestCase):
    def setUp(self):
        self.image = make_image()

    def _set(self, state, proposed, applied):
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=state, proposed_rotation_degrees=proposed, rotation_applied_degrees=applied)
        self.image.refresh_from_db()

    def test_the_rule_and_the_query_agree(self):
        cases = [
            (ScanState.NOT_SCANNED, None, None, False),
            (ScanState.FLAGGED, 92.5, None, False),
            (ScanState.FLAGGED, 90.0, 90.0, True),       # a confirm undone, faces not yet back
            (ScanState.CONFIRMED, 90.0, None, True),     # confirmed, job not yet run
            (ScanState.CONFIRMED, 90.0, 90.0, False),
            (ScanState.CONFIRMED, -90.0, 90.0, True),    # changed from one correction to another
            (ScanState.CONFIRMED, 180.0, 180.0, False),
            (ScanState.DISMISSED_NOT_ROTATED, None, 180.0, True),
            (ScanState.DISMISSED_NOT_ROTATED, None, None, False),
            (ScanState.NOT_SCANNED, None, -90.0, True),
        ]
        for state, proposed, applied, pending in cases:
            self._set(state, proposed, applied)
            self.assertEqual(self.image.face_rotation_pending, pending, (state, proposed, applied))
            matched = ImageFile.objects.filter(face_rotation_pending_q(), id=self.image.id).exists()
            self.assertEqual(matched, pending, (state, proposed, applied))

    def test_a_confirmed_angle_off_the_quarter_turns_is_snapped(self):
        # The query can't snap, so it matches; the exact rule says no.
        self._set(ScanState.CONFIRMED, 92.5, 90.0)
        self.assertEqual(self.image.face_rotation_target_degrees, 90.0)
        self.assertFalse(self.image.face_rotation_pending)
        with patch('face_extract_encode.FaceExtractor'), \
             patch('face_manager.rotation_correction.apply_rotation_correction') as mock_apply:
            result = run_rotation_correction()
        mock_apply.assert_not_called()
        self.assertEqual(result['corrected'], 0)

    def test_an_orientation_change_resets_where_the_faces_are(self):
        self._set(ScanState.CONFIRMED, 90.0, 90.0)
        self.image.reset_rotation_scan_state_for_orientation_change()
        self.assertIsNone(self.image.rotation_applied_degrees)
        self.assertFalse(self.image.rotation_correction_applied)
        self.assertFalse(self.image.face_rotation_pending)


class MoveFacesBothWaysTests(TestCase):
    """run_rotation_correction() on a real image and real Face rows (the
    FaceExtractor is mocked, as in test_rotation_correction.py: only its
    thumbnail crop is used)."""

    def setUp(self):
        self.image = make_image()  # 800 x 286
        self.w, self.h = self.image.width, self.image.height
        self.person = make_person('Rotation Person')
        self.face = make_face(self.image, declared_name=self.person, kps=list(KPS), **BOX)
        self.face.validated = True
        self.face.rejected_fields = [12345]
        self.face.face_encoding_512 = [0.25] * 512
        self.face.save()
        self.original_box = _box(self.face)
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=ScanState.FLAGGED, proposed_rotation_degrees=92.5,
            rotation_signal_source=Source.LANDMARK_SINGLE_FACE, isProcessed=True)
        self.extractor = _mock_extractor()

    def run_job(self, **kwargs):
        with patch('face_extract_encode.FaceExtractor', return_value=self.extractor):
            return run_rotation_correction(**kwargs)

    def set_state(self, state, proposed, source=Source.HUMAN):
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=state, proposed_rotation_degrees=proposed, rotation_signal_source=source)

    def confirm(self, degrees):
        self.set_state(ScanState.CONFIRMED, degrees)

    def undo(self):
        self.set_state(ScanState.FLAGGED, 92.5, Source.LANDMARK_SINGLE_FACE)

    def reload(self):
        self.image.refresh_from_db()
        self.face.refresh_from_db()

    def expected_at(self, degrees, box=None, kps=None, from_deg=None):
        box, kps = box or self.original_box, kps or KPS
        turn = rotation_between(from_deg, degrees)
        if turn is None:
            return box, kps
        w, h = _size_at(self.w, self.h, from_deg)
        new_box = transform_box(*box, w, h, turn)
        return (max(0, new_box[0]), max(0, new_box[1]), new_box[2], new_box[3]), transform_kps(kps, w, h, turn)

    def assert_faces_at(self, degrees):
        self.reload()
        box, kps = self.expected_at(degrees)
        self.assertEqual(_box(self.face), box)
        self.assertEqual(list(self.face.kps), kps)
        self.assertEqual((self.image.width, self.image.height), _size_at(self.w, self.h, degrees))
        self.assertEqual(self.image.rotation_applied_degrees, degrees)
        self.assertEqual(self.image.rotation_correction_applied, degrees is not None)
        self.assertFalse(self.image.face_rotation_pending)

    def test_confirm_then_undo_puts_every_face_back_exactly(self):
        self.confirm(90.0)
        self.assertEqual(self.run_job()['corrected'], 1)
        self.assert_faces_at(90.0)
        self.assertFalse(self.image.isProcessed)  # into a correction: scan the new orientation

        ImageFile.objects.filter(id=self.image.id).update(isProcessed=True)
        self.undo()
        self.assertEqual(self.run_job()['corrected'], 1)
        self.assert_faces_at(None)
        self.assertTrue(self.image.isProcessed)  # back out: the original was scanned already

    def test_undo_works_for_every_correction(self):
        for degrees in CANONICAL_ROTATIONS_DEG:
            self.confirm(degrees)
            self.run_job()
            self.assert_faces_at(degrees)
            self.undo()
            self.run_job()
            self.assert_faces_at(None)

    def test_redo_after_undo_gives_the_same_result_as_the_first_confirm(self):
        self.confirm(-90.0)
        self.run_job()
        self.reload()
        first = (_box(self.face), list(self.face.kps), self.image.width, self.image.height)
        self.undo()
        self.run_job()
        self.confirm(-90.0)
        self.run_job()
        self.reload()
        self.assertEqual((_box(self.face), list(self.face.kps), self.image.width, self.image.height), first)

    def test_changing_from_one_correction_to_another(self):
        for a, b in itertools.permutations(CANONICAL_ROTATIONS_DEG, 2):
            self.confirm(a)
            self.run_job()
            self.confirm(b)
            self.run_job()
            self.assert_faces_at(b)
            self.undo()
            self.run_job()
            self.assert_faces_at(None)

    def test_a_dismiss_after_an_undo_also_brings_the_faces_back(self):
        self.confirm(180.0)
        self.run_job()
        self.set_state(ScanState.DISMISSED_NOT_ROTATED, None, Source.LANDMARK_SINGLE_FACE)
        self.run_job()
        self.assert_faces_at(None)

    def test_a_face_found_while_corrected_comes_back_out_correctly(self):
        self.confirm(90.0)
        self.run_job()
        self.image.refresh_from_db()
        rw, rh = self.image.width, self.image.height
        new_kps = [50.0, 60.0, 70.0, 61.0, 60.0, 70.0, 52.0, 80.0, 69.0, 79.0]
        later = make_face(self.image, declared_name=self.person, box_left=40, box_top=50,
                          box_right=80, box_bottom=90, kps=list(new_kps))
        self.undo()
        self.run_job()
        later.refresh_from_db()
        self.assertEqual(_box(later), transform_box(40, 50, 80, 90, rw, rh, -90.0))
        self.assertEqual(list(later.kps), transform_kps(new_kps, rw, rh, -90.0))
        # ... and the face that was there all along is back where it began.
        self.assert_faces_at(None)

    def test_the_face_review_state_and_embedding_are_never_touched(self):
        self.confirm(90.0)
        self.run_job()
        self.undo()
        self.run_job()
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name_id, self.person.id)
        self.assertTrue(self.face.validated)
        self.assertEqual(self.face.rejected_fields, [12345])
        self.assertEqual(list(self.face.face_encoding_512), [0.25] * 512)

    def _thumbnail_is_portrait(self):
        with PIL.Image.open(self.image.thumbnail_small.path) as thumb:
            return thumb.size[1] > thumb.size[0]

    def test_thumbnails_are_regenerated_each_way(self):
        self.assertFalse(self._thumbnail_is_portrait())  # 800 x 286
        original_face_thumb = self.face.face_thumbnail.name
        self.confirm(90.0)
        self.run_job()
        self.reload()
        corrected_face_thumb = self.face.face_thumbnail.name
        self.assertNotEqual(corrected_face_thumb, original_face_thumb)
        self.assertTrue(self._thumbnail_is_portrait())
        self.undo()
        self.run_job()
        self.reload()
        self.assertNotIn(self.face.face_thumbnail.name, (original_face_thumb, corrected_face_thumb))
        self.assertFalse(self._thumbnail_is_portrait())
        # Each crop is taken from the image at the faces' new rotation.
        crops = self.extractor.get_square_face_img.call_args_list
        self.assertEqual([call.args[2].shape[:2] for call in crops], [(self.w, self.h), (self.h, self.w)])

    def test_a_box_clamped_at_the_edge_comes_back_within_a_pixel(self):
        # apply clamps a box that ran past the image edge (see
        # test_rotation_correction.py); that one pixel can't come back.
        edge = make_face(self.image, declared_name=self.person, box_left=5, box_top=5,
                         box_right=self.w, box_bottom=25, kps=list(KPS))
        self.confirm(90.0)
        self.run_job()
        self.undo()
        self.run_job()
        edge.refresh_from_db()
        self.assertGreaterEqual(min(edge.box_left, edge.box_top), 0)
        for got, want in zip(_box(edge), (5, 5, self.w, 25)):
            self.assertLessEqual(abs(got - want), 1)
        self.assertEqual(list(edge.kps), KPS)

    def test_a_box_past_the_edge_comes_back_trimmed_at_the_edge(self):
        # Seen on prod (face 1528689: right edge 23 px past a 4608 px wide
        # photo). The correction trims the overhang at 0, so it's gone for
        # good; the landmarks are untouched by that and come back exactly.
        kps = [float(self.w - 30), 20.0, float(self.w - 10), 20.0, float(self.w - 20), 30.0,
               float(self.w - 28), 45.0, float(self.w - 12), 45.0]
        over = make_face(self.image, declared_name=self.person, box_left=self.w - 40, box_top=5,
                         box_right=self.w + 23, box_bottom=60, kps=list(kps))
        self.confirm(180.0)
        self.run_job()
        self.undo()
        self.run_job()
        over.refresh_from_db()
        self.assertEqual(_box(over), (self.w - 40, 5, self.w - 1, 60))
        self.assertEqual(list(over.kps), kps)

    def test_nothing_to_do_when_the_faces_are_already_there(self):
        self.confirm(90.0)
        self.run_job()
        with patch('face_manager.rotation_correction.apply_rotation_correction') as mock_apply:
            result = self.run_job()
        mock_apply.assert_not_called()
        self.assertEqual(result, {'corrected': 0, 'failed': 0, 'failures': [], 'busy': []})

    def test_an_undo_that_lands_while_the_confirm_is_being_applied(self):
        # The job moves the faces for the confirm; meanwhile the undo
        # flips the image back. Before releasing the image the job looks
        # again and moves them back.
        self.confirm(90.0)
        calls = []

        def apply_then_undo(image, extractor):
            result = apply_rotation_correction(image, extractor)
            calls.append(result['faces_now_at'])
            if len(calls) == 1:
                self.undo()
            return result

        with patch('face_manager.rotation_correction.apply_rotation_correction', side_effect=apply_then_undo):
            result = self.run_job()
        self.assertEqual(calls, [90.0, None])
        self.assertEqual(result['corrected'], 1)
        self.assert_faces_at(None)

    def test_a_failed_save_leaves_the_faces_and_the_record_as_they_were(self):
        self.confirm(90.0)
        real_save = ImageFile.save

        def failing_save(image, *args, **kwargs):
            if 'rotation_applied_degrees' in (kwargs.get('update_fields') or ()):
                raise RuntimeError('disk full')
            return real_save(image, *args, **kwargs)

        with patch.object(ImageFile, 'save', failing_save):
            result = self.run_job()
        self.assertEqual(result['failed'], 1)
        self.reload()
        self.assertEqual(_box(self.face), self.original_box)
        self.assertEqual(list(self.face.kps), KPS)
        self.assertIsNone(self.image.rotation_applied_degrees)
        self.assertTrue(self.image.face_rotation_pending)
        # ... so the next run does it, once.
        self.run_job()
        self.assert_faces_at(90.0)

    def test_an_image_locked_elsewhere_is_reported_busy_and_left_alone(self):
        self.confirm(90.0)
        other = _other_connection()
        try:
            with other.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", [_key(self.image.id)])
                self.assertTrue(cur.fetchone()[0])
                result = self.run_job()
                cur.execute("SELECT pg_advisory_unlock(%s)", [_key(self.image.id)])
        finally:
            other.close()
        self.assertEqual(result['busy'], [self.image.id])
        self.reload()
        self.assertEqual(_box(self.face), self.original_box)
        self.assertTrue(self.image.face_rotation_pending)
        self.run_job()
        self.assert_faces_at(90.0)

    def test_the_lock_is_released_afterwards(self):
        self.confirm(90.0)
        self.run_job()
        self.assertFalse(_advisory_locks_held_here(self.image.id))


def _key(image_id):
    return zlib.crc32(image_rotation_lock_name(image_id).encode())


def _other_connection():
    """A separate Postgres session: advisory locks are re-entrant within
    one, so another holder has to be a real other connection."""
    cfg = connection.settings_dict
    other = psycopg2.connect(dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
                             host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432)
    other.autocommit = True
    return other


def _advisory_locks_held_here(image_id):
    """Whether this session holds the image's rotation lock (a bigint key
    below 2**32 shows in pg_locks as objid, with objsubid 1)."""
    with connection.cursor() as cur:
        cur.execute("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid() "
                    "AND objid::text::bigint = %s AND objsubid = 1", [_key(image_id)])
        return cur.fetchone()[0] > 0


class CorrectImageRotationIdsRetryTests(SimpleTestCase):
    def _run(self, busy, attempt=1):
        from face_manager.tasks import correct_image_rotation_ids_task
        result = {'corrected': 0, 'failed': 0, 'failures': [], 'busy': busy}
        with patch('face_manager.tasks.run_rotation_correction', return_value=result), \
             patch.object(correct_image_rotation_ids_task, 'apply_async') as mock_later:
            correct_image_rotation_ids_task([1, 2, 3], attempt=attempt)
        return mock_later

    def test_locked_images_are_tried_again_shortly(self):
        from face_manager.tasks import ROTATION_BUSY_RETRY_SECONDS
        mock_later = self._run([2])
        mock_later.assert_called_once_with(args=[[2]], kwargs={'attempt': 2}, countdown=ROTATION_BUSY_RETRY_SECONDS)

    def test_nothing_busy_means_no_retry(self):
        self._run([]).assert_not_called()

    def test_it_gives_up_to_the_hourly_sweep_eventually(self):
        from face_manager.tasks import ROTATION_BUSY_MAX_ATTEMPTS
        self._run([2], attempt=ROTATION_BUSY_MAX_ATTEMPTS - 1).assert_called_once()
        self._run([2], attempt=ROTATION_BUSY_MAX_ATTEMPTS).assert_not_called()

    def test_a_result_without_busy_is_fine(self):
        from face_manager.tasks import correct_image_rotation_ids_task
        with patch('face_manager.tasks.run_rotation_correction',
                   return_value={'corrected': 1, 'failed': 0, 'failures': []}), \
             patch.object(correct_image_rotation_ids_task, 'apply_async') as mock_later:
            correct_image_rotation_ids_task([1])
        mock_later.assert_not_called()


class FaceScanRotationGuardTests(TestCase):
    """find_and_encode_faces() holds the image's rotation lock while it
    works on it, re-reads its rotation first, and skips an image whose
    faces aren't in the rotation it's shown at."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from face_extract_encode import FaceExtractor
        cls.extractor = FaceExtractor()

    def setUp(self):
        path = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/has_face_tags.jpg"
        create_image_file(path)
        self.image = ImageFile.objects.get(filename=path)
        ImageFile.objects.filter(id=self.image.id).update(isProcessed=False)

    def _set(self, state, proposed, applied):
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=state, proposed_rotation_degrees=proposed,
            rotation_applied_degrees=applied, rotation_correction_applied=applied is not None)

    def _scan(self):
        self.extractor.find_and_encode_faces()
        self.image.refresh_from_db()
        return Face.objects.filter(source_image_file=self.image).count()

    def test_a_confirm_whose_faces_havent_moved_yet_is_skipped(self):
        self._set(ScanState.CONFIRMED, 90.0, None)
        self.assertEqual(self._scan(), 0)
        self.assertFalse(self.image.isProcessed)

    def test_an_undo_whose_faces_havent_moved_back_yet_is_skipped(self):
        self._set(ScanState.FLAGGED, 90.0, 90.0)
        self.assertEqual(self._scan(), 0)
        self.assertFalse(self.image.isProcessed)

    def test_an_image_being_corrected_elsewhere_is_skipped_then_done(self):
        other = _other_connection()
        try:
            with other.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", [_key(self.image.id)])
                self.assertTrue(cur.fetchone()[0])
                self.assertEqual(self._scan(), 0)
                self.assertFalse(self.image.isProcessed)
                cur.execute("SELECT pg_advisory_unlock(%s)", [_key(self.image.id)])
        finally:
            other.close()
        self._scan()
        self.assertTrue(self.image.isProcessed)

    def test_an_image_whose_faces_are_in_place_is_scanned_and_the_lock_let_go(self):
        self._set(ScanState.CONFIRMED, 180.0, 180.0)
        self._scan()
        self.assertTrue(self.image.isProcessed)
        self.assertFalse(_advisory_locks_held_here(self.image.id))

    def test_while_an_image_is_scanned_its_lock_is_held(self):
        held = []
        real_open = common.open_img_oriented

        def open_and_check(*args, **kwargs):
            held.append(_advisory_locks_held_here(self.image.id))
            return real_open(*args, **kwargs)

        with patch('face_extract_encode.common.open_img_oriented', side_effect=open_and_check):
            self._scan()
        self.assertTrue(held and all(held))
        self.assertFalse(_advisory_locks_held_here(self.image.id))

    def test_the_rotation_is_reread_not_taken_from_the_list_loaded_at_the_start(self):
        stale = ImageFile.objects.get(id=self.image.id)  # not confirmed, as loaded
        self._set(ScanState.CONFIRMED, 90.0, 90.0)
        self.assertTrue(self.extractor._hold_image_rotation_lock(stale))
        try:
            self.assertEqual(stale.confirmed_rotation_override_degrees, 90.0)
            self.assertTrue(_advisory_locks_held_here(self.image.id))
        finally:
            self.extractor._release_image_rotation_lock()
        self.assertFalse(_advisory_locks_held_here(self.image.id))

    def test_a_pending_image_doesnt_keep_its_lock(self):
        self._set(ScanState.CONFIRMED, 90.0, None)
        self.assertFalse(self.extractor._hold_image_rotation_lock(self.image))
        self.assertFalse(_advisory_locks_held_here(self.image.id))


class FillAppliedDegreesMigrationTests(TestCase):
    def test_images_corrected_so_far_get_the_angle_they_were_corrected_at(self):
        migration = importlib.import_module('filepopulator.migrations.0043_imagefile_rotation_applied_degrees')
        cases = [
            ("naming/good/1.JPG", ScanState.CONFIRMED, -90.0, True, -90.0),
            ("naming/good/2.jpg", ScanState.CONFIRMED, 180.0, True, 180.0),
            ("naming/good/3.JPEG", ScanState.CONFIRMED, 92.5, True, 90.0),
            ("naming/good/4.jpeg", ScanState.CONFIRMED, 90.0, False, None),   # job not run yet
            ("naming/good/6.JpEg", ScanState.FLAGGED, 90.0, False, None),
        ]
        images = []
        for fixture, state, proposed, applied, _ in cases:
            image = make_image(relative_fixture=fixture)
            ImageFile.objects.filter(id=image.id).update(
                rotation_scan_state=state, proposed_rotation_degrees=proposed,
                rotation_correction_applied=applied, rotation_applied_degrees=None)
            images.append(image)

        migration.fill_applied_degrees(apps, None)

        for image, (fixture, state, _, applied, expected) in zip(images, cases):
            image.refresh_from_db()
            self.assertEqual(image.rotation_applied_degrees, expected, fixture)
            # Only the confirm whose job hasn't run still has work to do.
            self.assertEqual(image.face_rotation_pending, state == ScanState.CONFIRMED and not applied, fixture)
