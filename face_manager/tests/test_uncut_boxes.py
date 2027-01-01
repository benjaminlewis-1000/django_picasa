"""Face boxes aren't cut at the photo's edge (2027-01-01, AUDIT.md F3): a
face running off the photo keeps the box the detector found, and moving it
into or out of a rotation correction (or a confirm, undo, redo) gives it back
exactly.

- box_overlaps_photo(), Face.save()'s rule for a photo face's box, and that
  a quarter turn can never make a box that passes fail it;
- Face.save() for photo and video faces;
- the rotation correction moving boxes past every edge, there and back,
  with the real thumbnail crop;
- the face scan with the real detector on a photo whose face runs off the
  left edge: found, found again, corrected, rescanned and undone.

The face scan's individual paths are in test_face_extraction.py
(AddNewFaceEdgeOfFrameBoxTests, UpdateExistingFaceUncutBoxTests,
UpdateListOfNoMatchingDetectsTests).

Run with: manage.py test face_manager.tests.test_uncut_boxes
"""
import itertools
import os
import random
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import PIL.Image
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.base import ContentFile
from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase, override_settings

import common
from face_manager.face_extract_encode import FaceExtractor
from face_manager.models import Face, Person, box_overlaps_photo
from face_manager.rotation_correction import run_rotation_correction
from face_manager.rotation_correction_geometry import (
    CANONICAL_ROTATIONS_DEG,
    rotation_between,
    transform_box,
    transform_kps,
    transformed_image_size,
)
from face_manager.tests import _tiny_jpeg_bytes, make_face, make_image, make_person
from filepopulator.models import Directory, ImageFile, VideoFile
from filepopulator.scripts import create_image_file

BOX_COLUMNS = ('box_left', 'box_top', 'box_right', 'box_bottom')
ScanState = ImageFile.RotationScanState
Source = ImageFile.RotationSignalSource


def _box(face):
    return tuple(getattr(face, column) for column in BOX_COLUMNS)


def _as_kwargs(box):
    return dict(zip(BOX_COLUMNS, box))


def _kps_for(box):
    """Five whole-pixel landmarks around the box's middle (whole numbers so
    a turn there and back is exact), wherever the box is."""
    left, top, right, bottom = box
    cx, cy, w, h = (left + right) // 2, (top + bottom) // 2, right - left, bottom - top
    points = [(cx - w // 4, cy - h // 6), (cx + w // 4, cy - h // 6), (cx, cy),
              (cx - w // 5, cy + h // 4), (cx + w // 5, cy + h // 4)]
    return [float(v) for point in points for v in point]


class BoxOverlapsPhotoTests(SimpleTestCase):
    W, H = 800, 286

    def test_a_box_passes_while_it_reaches_the_photo_at_each_edge(self):
        for box in [(799, 10, 900, 50), (10, 285, 50, 400), (-100, 10, 0, 50), (10, -100, 50, 0),
                    (-50, -40, 900, 400), (5, 5, 40, 40)]:
            with self.subTest(box=box):
                self.assertTrue(box_overlaps_photo(*box, self.W, self.H))

    def test_a_box_fails_once_it_is_a_pixel_past_each_edge(self):
        for box in [(800, 10, 900, 50), (10, 286, 50, 400), (-100, 10, -1, 50), (10, -100, 50, -1)]:
            with self.subTest(box=box):
                self.assertFalse(box_overlaps_photo(*box, self.W, self.H))

    def test_every_quarter_turn_keeps_the_answer_for_every_small_box(self):
        # Every box with corners up to 3 px outside some small photos, every
        # turn: a box that passes passes afterwards, and one that fails
        # fails. So moving faces into or out of a correction can never make
        # Face.save() refuse a box it accepted.
        checked = {True: 0, False: 0}
        for width, height in ((5, 3), (4, 4), (3, 6), (1, 2), (2, 1)):
            xs, ys = range(-3, width + 4), range(-3, height + 4)
            for left, right in itertools.combinations(xs, 2):
                for top, bottom in itertools.combinations(ys, 2):
                    before = box_overlaps_photo(left, top, right, bottom, width, height)
                    checked[before] += 1
                    for turn in CANONICAL_ROTATIONS_DEG:
                        new_w, new_h = transformed_image_size(width, height, turn)
                        after = box_overlaps_photo(
                            *transform_box(left, top, right, bottom, width, height, turn), new_w, new_h)
                        self.assertEqual(after, before, ((left, top, right, bottom), (width, height), turn))
        self.assertGreater(min(checked.values()), 1000, checked)

    def test_chains_of_turns_on_real_photo_sizes(self):
        rng = random.Random(20270101)
        for _ in range(3000):
            width, height = rng.choice([(4608, 3456), (3024, 4032), (800, 286), (1, 1)])
            left = rng.randint(-200, width + 200)
            top = rng.randint(-200, height + 200)
            box = (left, top, left + rng.randint(1, 400), top + rng.randint(1, 400))
            expected = box_overlaps_photo(*box, width, height)
            size = (width, height)
            for turn in [rng.choice(CANONICAL_ROTATIONS_DEG) for _ in range(rng.randint(1, 4))]:
                box = transform_box(*box, *size, turn)
                size = transformed_image_size(*size, turn)
                self.assertEqual(box_overlaps_photo(*box, *size), expected)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class FaceSaveBoxRuleTests(TestCase):
    def setUp(self):
        self.image = make_image()  # 800 x 286
        self.w, self.h = self.image.width, self.image.height

    def test_a_box_past_the_left_and_top_edges_saves_and_reads_back(self):
        face = make_face(self.image, **_as_kwargs((-30, -20, 40, 50)))
        face.refresh_from_db()
        self.assertEqual(_box(face), (-30, -20, 40, 50))

    def test_a_box_bigger_than_the_photo_saves(self):
        box = (-50, -40, self.w + 60, self.h + 70)
        face = make_face(self.image, kps=_kps_for(box), **_as_kwargs(box))
        face.refresh_from_db()
        self.assertEqual(_box(face), box)

    def test_a_box_reaching_one_pixel_into_the_photo_saves(self):
        for box in [(self.w - 1, 10, self.w + 50, 60), (10, self.h - 1, 60, self.h + 50),
                    (-50, 10, 0, 60), (10, -50, 60, 0)]:
            with self.subTest(box=box):
                face = make_face(self.image, **_as_kwargs(box))
                self.assertEqual(_box(Face.objects.get(id=face.id)), box)

    def test_a_box_that_doesnt_reach_the_photo_is_refused_on_any_side(self):
        before = Face.objects.count()
        for box in [(self.w, 10, self.w + 50, 60), (10, self.h, 60, self.h + 50),
                    (-50, 10, -1, 60), (10, -50, 60, -1)]:
            with self.subTest(box=box):
                with self.assertRaises(ValidationError):
                    make_face(self.image, **_as_kwargs(box))
        self.assertEqual(Face.objects.count(), before)

    def test_an_inverted_box_is_still_refused(self):
        for box in [(-10, 5, -20, 40), (5, -10, 40, -20), (10, 10, 10, 40)]:
            with self.subTest(box=box):
                with self.assertRaises(ValidationError):
                    make_face(self.image, **_as_kwargs(box))

    def _face_stored_outside_the_photo(self):
        # Like prod face 1080319: stored before the check, its box entirely
        # below its photo.
        face = make_face(self.image)
        Face.objects.filter(id=face.id).update(**_as_kwargs((100, self.h + 100, 180, self.h + 200)))
        face.refresh_from_db()
        return face

    def test_a_review_save_doesnt_trip_over_a_box_stored_before_the_check(self):
        face = self._face_stored_outside_the_photo()
        person = make_person('Reviewed Person')
        face.declared_name = person
        face.validated = True
        face.save(update_fields=['declared_name', 'validated'])
        face.refresh_from_db()
        self.assertEqual((face.declared_name_id, face.validated), (person.id, True))

    def test_associating_doesnt_trip_over_it_either(self):
        # associate_person() -- "send to other person", the phone app's
        # ignore -- saves with a plain save().
        for face in (self._face_stored_outside_the_photo(),
                     Face.objects.get(id=self._face_stored_outside_the_photo().id)):  # loaded fresh
            with self.subTest(face=face.id):
                person = make_person('Associated Person')
                face.associate_person(person.id)
                face.refresh_from_db()
                self.assertEqual(face.declared_name_id, person.id)

    def test_a_save_that_names_a_box_column_checks_the_box(self):
        face = self._face_stored_outside_the_photo()
        for update_fields in (['box_left', 'box_right'], ['box_top'], ['declared_name', 'box_bottom']):
            with self.subTest(update_fields=update_fields):
                with self.assertRaises(ValidationError):
                    face.save(update_fields=update_fields)
        face.box_top, face.box_bottom = 10, 60
        face.save(update_fields=['box_top', 'box_bottom'])
        self.assertEqual(_box(Face.objects.get(id=face.id)), (100, 10, 180, 60))

    def test_inserting_a_face_checks_the_box_even_with_a_plain_save(self):
        face = Face(declared_name=make_person('New Person'), source_image_file=self.image,
                    **_as_kwargs((100, self.h + 100, 180, self.h + 200)))
        face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        with self.assertRaises(ValidationError):
            face.save()
        self.assertIsNone(face.pk)

    def test_the_kps_constraint_accepts_a_box_past_the_left_edge_with_its_landmarks(self):
        box = (-60, 40, 50, 160)
        face = make_face(self.image, kps=_kps_for(box), **_as_kwargs(box))
        self.assertEqual(list(Face.objects.get(id=face.id).kps), _kps_for(box))

    def test_the_kps_constraint_still_refuses_landmarks_far_from_a_box_past_the_edge(self):
        box = (-60, 40, 50, 160)
        far = [v + 2000.0 for v in _kps_for(box)]
        with self.assertRaises(IntegrityError), transaction.atomic():
            make_face(self.image, kps=far, **_as_kwargs(box))

    def _video_face(self, box):
        directory, _ = Directory.objects.get_or_create(dir_path='/tmp/uncut_box_video_test')
        video, _ = VideoFile.objects.get_or_create(
            filename='/tmp/uncut_box_video_test/a.mp4', directory=directory,
            defaults=dict(width=320, height=240, duration_seconds=10.0))
        face = Face(source_video_file=video, declared_name=Person.objects.get(person_name=settings.BLANK_FACE_NAME),
                    video_thumbnail_frame_seconds=1.5, **_as_kwargs(box))
        face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        face.save()
        return face

    def test_video_faces_keep_the_old_rule(self):
        # Nothing negative...
        for box in [(-5, 10, 50, 50), (10, -5, 50, 50)]:
            with self.subTest(box=box):
                with self.assertRaises(ValidationError):
                    self._video_face(box)
        # ... and no check against the video's size, which video boxes
        # aren't measured in (1,329 on prod run past it).
        for box in [(300, 200, 400, 300), (500, 400, 600, 500)]:
            with self.subTest(box=box):
                self.assertEqual(_box(Face.objects.get(id=self._video_face(box).id)), box)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class MoveFacesPastEveryEdgeTests(TestCase):
    """run_rotation_correction() on faces whose boxes run past each edge of a
    real 800 x 286 photo, with the real thumbnail crop (FaceExtractor built
    without its models; the crop doesn't use them)."""

    def setUp(self):
        self.image = make_image()
        self.w, self.h = self.image.width, self.image.height
        self.person = make_person('Edge Person')
        self.boxes = {
            'left': (-40, 100, 60, 180), 'top': (300, -30, 380, 60),
            'right': (760, 100, 830, 180), 'bottom': (500, 240, 570, 320),
            'corner': (770, 250, 840, 330), 'touching the right edge': (600, 20, self.w, 90),
            'bigger than the photo': (-20, -20, self.w + 20, self.h + 14),
        }
        self.faces = {name: make_face(self.image, declared_name=self.person, kps=_kps_for(box), **_as_kwargs(box))
                      for name, box in self.boxes.items()}
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=ScanState.FLAGGED, proposed_rotation_degrees=92.5,
            rotation_signal_source=Source.LANDMARK_SINGLE_FACE, isProcessed=True)
        self.extractor = FaceExtractor.__new__(FaceExtractor)
        self.extractor.thumbnail_extension_mult = 2

    def run_job(self):
        with patch('face_extract_encode.FaceExtractor', return_value=self.extractor):
            return run_rotation_correction()

    def set_state(self, state, proposed, source=Source.HUMAN):
        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=state, proposed_rotation_degrees=proposed, rotation_signal_source=source)

    def confirm(self, degrees):
        self.set_state(ScanState.CONFIRMED, degrees)
        self.assertEqual(self.run_job(), {'corrected': 1, 'failed': 0, 'failures': [], 'busy': []})

    def undo(self):
        self.set_state(ScanState.FLAGGED, 92.5, Source.LANDMARK_SINGLE_FACE)
        self.assertEqual(self.run_job(), {'corrected': 1, 'failed': 0, 'failures': [], 'busy': []})

    def geometry(self):
        out = {}
        for name, face in self.faces.items():
            face.refresh_from_db()
            out[name] = (_box(face), list(face.kps))
        return out

    def expected_at(self, degrees):
        turn = rotation_between(None, degrees)
        if turn is None:
            return {name: (box, _kps_for(box)) for name, box in self.boxes.items()}
        return {name: (transform_box(*box, self.w, self.h, turn), transform_kps(_kps_for(box), self.w, self.h, turn))
                for name, box in self.boxes.items()}

    def test_every_correction_moves_every_box_exactly_and_back(self):
        for degrees in CANONICAL_ROTATIONS_DEG:
            with self.subTest(degrees=degrees):
                self.confirm(degrees)
                self.assertEqual(self.geometry(), self.expected_at(degrees))
                self.undo()
                self.assertEqual(self.geometry(), self.expected_at(None))

    def test_nothing_is_cut_along_the_way(self):
        # Under some turn every edge's overhang lands on the left or top,
        # where it used to be cut at 0.
        went_negative = set()
        for degrees in CANONICAL_ROTATIONS_DEG:
            self.confirm(degrees)
            for name, (box, _) in self.geometry().items():
                if min(box[0], box[1]) < 0:
                    went_negative.add(name)
            self.undo()
        self.assertEqual(went_negative, set(self.boxes))

    def test_changing_from_one_correction_to_another_and_undoing(self):
        for a, b in itertools.permutations(CANONICAL_ROTATIONS_DEG, 2):
            with self.subTest(a=a, b=b):
                self.confirm(a)
                self.confirm(b)
                self.assertEqual(self.geometry(), self.expected_at(b))
                self.undo()
                self.assertEqual(self.geometry(), self.expected_at(None))

    def test_redo_gives_what_the_first_confirm_gave(self):
        self.confirm(-90.0)
        first = self.geometry()
        self.undo()
        self.confirm(-90.0)
        self.assertEqual(self.geometry(), first)

    def test_every_face_gets_a_real_thumbnail_each_way(self):
        for step in (lambda: self.confirm(90.0), self.undo):
            step()
            for name, face in self.faces.items():
                face.refresh_from_db()
                with self.subTest(name=name), PIL.Image.open(face.face_thumbnail.path) as thumb:
                    self.assertEqual(thumb.size, tuple(settings.FACE_THUMBNAIL_SIZE))


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class FaceScanPastTheEdgeTests(TestCase):
    """The real detector on a crop of has_face_tags.jpg whose one face loses
    a quarter of its width off the left edge (the detector puts its box
    about 30 px past it)."""

    # Measured 2027-01-01 on the oriented 2101 x 2919 photo: its larger face
    # is at (891, 1726, 1059, 1916); cropping from here cuts 25% of it off.
    CROP_ORIGIN = (933, 1536)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.extractor = FaceExtractor()
        cls.tmp = tempfile.mkdtemp(prefix='uncut_box_test_')
        source = common.open_img_oriented(f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/has_face_tags.jpg", as_numpy=False)
        x0, y0 = cls.CROP_ORIGIN
        cls.path = os.path.join(cls.tmp, 'cut_off_face.jpg')
        source.crop((x0, y0, source.size[0], source.size[1])).save(cls.path, quality=95)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        create_image_file(self.path)
        self.image = ImageFile.objects.get(filename=self.path)
        ImageFile.objects.filter(id=self.image.id).update(isProcessed=False)

    def scan(self):
        self.extractor.find_and_encode_faces()
        self.image.refresh_from_db()
        self.assertTrue(self.image.isProcessed)
        return {face.id: face for face in Face.objects.filter(source_image_file=self.image)}

    def the_cut_off_face(self, faces):
        cut = [face for face in faces.values() if face.box_left < 0]
        self.assertEqual(len(cut), 1, [_box(face) for face in faces.values()])
        return cut[0]

    def move_faces(self):
        with patch('face_extract_encode.FaceExtractor', return_value=self.extractor):
            result = run_rotation_correction(image_ids=[self.image.id])
        self.assertEqual((result['corrected'], result['failed']), (1, 0), result)
        self.image.refresh_from_db()

    def test_the_box_runs_past_the_left_edge_as_the_detector_found_it(self):
        face = self.the_cut_off_face(self.scan())
        self.assertLess(face.box_left, -10)  # used to be cut to 0
        self.assertLess(min(face.kps[0::2]), face.box_right)
        with PIL.Image.open(face.face_thumbnail.path) as thumb:
            self.assertEqual(thumb.size, tuple(settings.FACE_THUMBNAIL_SIZE))
        # Its size is the whole face's, not the part inside the photo.
        width, height = face.box_right - face.box_left, face.box_bottom - face.box_top
        self.assertAlmostEqual(face.relative_size, min(width, height) / min(self.image.width, self.image.height))

    def test_scanning_again_finds_the_same_face_and_keeps_its_box(self):
        first = self.the_cut_off_face(self.scan())
        ImageFile.objects.filter(id=self.image.id).update(isProcessed=False)
        again = self.scan()
        self.assertIn(first.id, again)
        self.assertEqual(_box(again[first.id]), _box(first))
        self.assertTrue(again[first.id].reencoded)

    def test_confirm_rescan_and_undo_never_cut_it(self):
        face = self.the_cut_off_face(self.scan())
        original = _box(face)
        w, h = self.image.width, self.image.height

        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=ScanState.CONFIRMED, proposed_rotation_degrees=180.0,
            rotation_signal_source=Source.HUMAN)
        self.move_faces()
        face.refresh_from_db()
        self.assertEqual(_box(face), transform_box(*original, w, h, 180.0))
        self.assertGreater(face.box_right, w)  # the overhang, now on the right

        # The scan looks at the corrected photo (upside down here): whether
        # it finds the face again or not, the box isn't cut.
        self.assertFalse(self.image.isProcessed)
        faces = self.scan()
        self.assertIn(face.id, faces)
        rescanned = _box(faces[face.id])
        self.assertTrue(rescanned[2] > w or rescanned == transform_box(*original, w, h, 180.0), rescanned)

        ImageFile.objects.filter(id=self.image.id).update(
            rotation_scan_state=ScanState.FLAGGED, proposed_rotation_degrees=178.0,
            rotation_signal_source=Source.ML_CLASSIFIER)
        self.move_faces()
        face.refresh_from_db()
        self.assertEqual(_box(face), transform_box(*rescanned, w, h, 180.0))
        self.assertLess(face.box_left, 0)
