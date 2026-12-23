"""Audit item H2 (2026-12-20): long-running jobs must not undo edits made
while they were running.

Every test here makes a change "mid-run" -- from inside a mocked step of
the job, i.e. after the job loaded the face and before it saved -- and
checks that the job neither reverts it nor writes stale work over it.

Run with: manage.py test face_manager.tests.test_safe_save
"""
import io
import os
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import psycopg2
from django.conf import settings
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.db import connection
from django.test import TestCase, TransactionTestCase, override_settings

from face_manager.assign_faces import faceAssigner
from face_manager.face_extract_encode import FaceExtractor
from face_manager.models import Face, Person, get_default_blank_person
from face_manager.safe_save import bulk_update_faces_if_unchanged, face_snapshot, save_face_if_unchanged
from face_manager.tests import _tiny_jpeg_bytes, halfvec_round, make_face, make_image, make_person

MEDIA = "/tmp/face_manager_test_media"


def _human_tags(face_id, person, **extra):
    """What the frontend does when someone confirms a face."""
    Face.objects.filter(pk=face_id).update(declared_name=person, validated=True, **extra)


@override_settings(MEDIA_ROOT=MEDIA)
class SaveFaceIfUnchangedTests(TestCase):

    def setUp(self):
        self.image = make_image()
        self.face = make_face(self.image, declared_name=get_default_blank_person())
        self.nathaniel = make_person("Nathaniel")

    def test_saves_only_update_fields_so_other_edits_survive(self):
        snap = face_snapshot(self.face, ['kps', 'face_encoding_lvface_b'])
        _human_tags(self.face.id, self.nathaniel)
        self.face.set_embedding('face_encoding_lvface_b', [0.5] * 512)

        self.assertTrue(save_face_if_unchanged(self.face, snap, ['face_encoding_lvface_b']))

        self.face.refresh_from_db()
        self.assertEqual(self.face.face_encoding_lvface_b, [0.5] * 512)
        self.assertEqual(self.face.declared_name, self.nathaniel)
        self.assertTrue(self.face.validated)

    def test_skips_when_a_checked_field_changed(self):
        snap = face_snapshot(self.face, ['declared_name_id'])
        _human_tags(self.face.id, self.nathaniel)
        self.face.set_embedding('face_encoding_lvface_b', [0.5] * 512)

        self.assertFalse(save_face_if_unchanged(self.face, snap, ['face_encoding_lvface_b']))

        self.face.refresh_from_db()
        self.assertIsNone(self.face.face_encoding_lvface_b)

    def test_a_face_deleted_mid_run_is_not_brought_back(self):
        snap = face_snapshot(self.face, ['kps'])
        face_id = self.face.id
        Face.objects.filter(pk=face_id).delete()

        self.assertFalse(save_face_if_unchanged(self.face, snap, ['face_encoding_lvface_b']))
        self.assertFalse(Face.objects.filter(pk=face_id).exists())

    def test_before_save_only_runs_when_saving(self):
        snap = face_snapshot(self.face, ['declared_name_id'])
        hook = MagicMock()
        self.assertTrue(save_face_if_unchanged(self.face, snap, ['validated'], before_save=hook))
        hook.assert_called_once()

        hook.reset_mock()
        _human_tags(self.face.id, self.nathaniel)
        self.assertFalse(save_face_if_unchanged(self.face, snap, ['validated'], before_save=hook))
        hook.assert_not_called()

    def test_embeddings_compare_by_whether_they_are_missing(self):
        snap = face_snapshot(self.face, ['face_encoding_512'])  # missing (None)
        Face.objects.filter(pk=self.face.pk).update(face_encoding_512=list(settings.NON_DETECTED_FACE_ENCODING))
        self.assertTrue(save_face_if_unchanged(self.face, snap, ['validated']))  # sentinel = still missing

        Face.objects.filter(pk=self.face.pk).update(face_encoding_512=[0.5] * 512)
        self.assertFalse(save_face_if_unchanged(self.face, snap, ['validated']))  # filled by someone else

    def test_bulk_version_leaves_out_only_the_changed_faces(self):
        other = make_face(self.image, declared_name=get_default_blank_person())
        gone = make_face(self.image, declared_name=get_default_blank_person())
        faces = [self.face, other, gone]
        snaps = {f.id: face_snapshot(f, ['declared_name_id', 'rejected_fields']) for f in faces}
        _human_tags(other.id, self.nathaniel)
        Face.objects.filter(pk=gone.pk).delete()
        for f in faces:
            f.poss_ident1 = self.nathaniel
            f.weight_1 = 0.9

        skipped = bulk_update_faces_if_unchanged(faces, snaps, ['poss_ident1', 'weight_1'])

        self.assertEqual(skipped, 2)
        self.face.refresh_from_db()
        other.refresh_from_db()
        self.assertEqual(self.face.poss_ident1, self.nathaniel)
        self.assertNotEqual(other.poss_ident1, self.nathaniel)
        self.assertFalse(Face.objects.filter(pk=gone.pk).exists())


@override_settings(MEDIA_ROOT=MEDIA)
class RowLockRaceTests(TransactionTestCase):
    """A real race with a second database connection: the check must wait
    for an in-flight edit to commit and then see it, not read the old
    value and save over it. Without select_for_update() the check reads
    the pre-edit row and saves.

    TransactionTestCase empties every table between tests, including rows
    only data migrations create, so setUp re-creates the ones needed --
    the same pattern as ReencodeMissingFacesMismatchedKpsTransactionTests
    (serialized_rollback=True isn't usable here: under --parallel it
    re-inserts django_content_type rows that already exist)."""

    def setUp(self):
        from api.tests import ensure_sentinel_people
        from filepopulator.models import PhotoCollection
        ensure_sentinel_people()
        PhotoCollection.objects.get_or_create(
            root_directory=settings.PHOTO_ROOT, defaults={'name': 'Default', 'is_default': True},
        )

    def test_check_waits_for_an_in_flight_edit_and_then_skips(self):
        image = make_image()
        face = make_face(image, declared_name=get_default_blank_person())
        person = make_person("Racing Tagger")
        snap = face_snapshot(face, ['declared_name_id'])
        face.set_embedding('face_encoding_lvface_b', [0.5] * 512)

        cfg = connection.settings_dict
        other = psycopg2.connect(
            dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
            host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432,
        )
        self.addCleanup(other.close)
        cur = other.cursor()
        cur.execute("SELECT id FROM face_manager_face WHERE id = %s FOR UPDATE", [face.id])

        result = {}

        def job_saves():
            try:
                result['saved'] = save_face_if_unchanged(face, snap, ['face_encoding_lvface_b'])
            finally:
                connection.close()

        worker = threading.Thread(target=job_saves)
        worker.start()
        time.sleep(1.0)
        self.assertTrue(worker.is_alive(), "the job's check should be waiting on the row lock")

        cur.execute("UPDATE face_manager_face SET declared_name_id = %s WHERE id = %s", [person.id, face.id])
        other.commit()
        worker.join(timeout=10)

        self.assertFalse(worker.is_alive())
        self.assertIs(result.get('saved'), False)
        face.refresh_from_db()
        self.assertEqual(face.declared_name_id, person.id)
        self.assertIsNone(face.face_encoding_lvface_b)


@override_settings(MEDIA_ROOT=MEDIA)
class ReencodeMidRunEditTests(TestCase):
    """reencode_missing_faces() -- the hourly job. The mid-run edit
    happens inside the (mocked) detector call, after the job loaded its
    face list and before it saves."""

    def setUp(self):
        self.image = make_image()
        self.extractor = FaceExtractor.__new__(FaceExtractor)
        self.extractor.reencode_crop_margin_mult = 0.6
        self.extractor.LVFACE_REENCODE_MAX_RUNTIME_SECONDS = 3000
        self.mock_face_analysis = MagicMock()
        mock_pyramidal = MagicMock()
        mock_pyramidal.app = self.mock_face_analysis
        self.extractor.app = mock_pyramidal
        patcher = patch('lvface.embed_from_image_array', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.face = make_face(self.image, declared_name=get_default_blank_person())
        Face.objects.filter(pk=self.face.pk).update(face_encoding_512=None)
        self.nathaniel = make_person("Nathaniel")

    def _run_with_mid_run_edit(self, edit):
        def detector(_crop):
            edit()
            return [{'bbox': [0, 0, 40, 40], 'kps': np.full((5, 2), 20.0), 'embedding': np.full(512, 0.4)}]
        self.mock_face_analysis.get.side_effect = detector
        self.extractor.reencode_missing_faces()
        self.mock_face_analysis.get.assert_called()

    def test_a_tag_made_mid_run_is_not_reverted(self):
        self._run_with_mid_run_edit(lambda: _human_tags(self.face.id, self.nathaniel))
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name, self.nathaniel)
        self.assertTrue(self.face.validated)

    def test_a_face_confirmed_to_ignore_mid_run_gets_no_embedding(self):
        ignore = Person.objects.get(person_name=settings.SOFT_IGNORE_NAME)
        self._run_with_mid_run_edit(lambda: _human_tags(self.face.id, ignore))
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name, ignore)
        self.assertIsNone(self.face.face_encoding_512)

    def test_edits_to_fields_it_does_not_check_survive_and_the_work_still_lands(self):
        # e.g. the classifier or nightly clustering touching the face.
        self._run_with_mid_run_edit(lambda: Face.objects.filter(pk=self.face.pk).update(
            poss_ident1=self.nathaniel, weight_1=0.77, verification_cluster_group=5,
        ))
        self.face.refresh_from_db()
        self.assertEqual(self.face.face_encoding_512, halfvec_round(0.4))
        self.assertTrue(self.face.reencoded)
        self.assertEqual(self.face.poss_ident1, self.nathaniel)
        self.assertEqual(self.face.verification_cluster_group, 5)

    def test_a_face_deleted_mid_run_is_not_brought_back(self):
        face_id = self.face.id
        self._run_with_mid_run_edit(lambda: Face.objects.filter(pk=face_id).delete())
        self.assertFalse(Face.objects.filter(pk=face_id).exists())

    @override_settings(LVFACE_ENCODING_ENABLED=True)
    def test_video_face_deleted_mid_run_is_not_brought_back(self):
        from filepopulator.models import Directory, VideoFile
        directory, _ = Directory.objects.get_or_create(dir_path='/videos/safe_save_test')
        video_path = '/tmp/safe_save_test_video.mp4'
        with open(video_path, 'wb') as f:
            f.write(b'placeholder')
        self.addCleanup(lambda: os.path.exists(video_path) and os.remove(video_path))
        video = VideoFile.objects.create(filename=video_path, directory=directory, width=640, height=480)
        vface = Face(
            declared_name=get_default_blank_person(), source_video_file=video,
            box_left=1, box_top=1, box_right=10, box_bottom=10, video_thumbnail_frame_seconds=12.3,
            kps=[5.0] * 10, video_geometry_status='ok',  # checked already: straight to the LVFace path
        )
        vface.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        vface.save()
        Face.objects.filter(pk=self.face.pk).delete()  # only the video face in this run
        vface_id = vface.id

        def embed_and_delete(*args, **kwargs):
            Face.objects.filter(pk=vface_id).delete()
            return np.full(512, 0.5, dtype=np.float32)

        with patch('video_face_pipeline.ffprobe_info', return_value=(640, 480, 30.0, None, 0, None, None)), \
             patch('video_face_pipeline.extract_frame_near_timestamp',
                   return_value=np.zeros((480, 640, 3), dtype=np.uint8)), \
             patch('lvface.embed_from_image_array', side_effect=embed_and_delete):
            self.extractor.reencode_missing_faces()
        self.assertFalse(Face.objects.filter(pk=vface_id).exists())


@override_settings(MEDIA_ROOT=MEDIA)
class RemediateVideoGeometryMidRunEditTests(TestCase):
    """remediate_video_face_geometry -- runs for hours to days. The
    mid-run edit happens inside the (mocked) frame search, after the
    command loaded the face and before it saves."""

    CMD = 'face_manager.management.commands.remediate_video_face_geometry'

    def setUp(self):
        from filepopulator.models import Directory, VideoFile
        directory, _ = Directory.objects.get_or_create(dir_path='/videos/remediate_safe_save')
        video_path = '/tmp/remediate_safe_save_video.mp4'
        with open(video_path, 'wb') as f:
            f.write(b'placeholder')
        self.addCleanup(lambda: os.path.exists(video_path) and os.remove(video_path))
        video = VideoFile.objects.create(filename=video_path, directory=directory, width=640, height=480)
        self.face = Face(
            declared_name=get_default_blank_person(), source_video_file=video,
            box_left=10, box_top=10, box_right=50, box_bottom=50, video_thumbnail_frame_seconds=12.3,
            kps=[30.0, 30.0] * 5,
        )
        self.face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(200, 200))), save=False)
        self.face.save()
        self.old_thumb_path = self.face.face_thumbnail.path
        self.nathaniel = make_person("Nathaniel")
        self.frame = np.full((480, 640, 3), 90, dtype=np.uint8)

    @staticmethod
    def _dets(rows):
        return (np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)), None

    def _run(self, detections, locate=None, real_thumbnail_writer=True):
        """Runs the command with the thumbnail check seeing `detections`
        and the frame search answering via `locate` (geometry lives in
        face_manager/video_geometry.py; patched where it imports from)."""
        from video_face_pipeline import VideoFaceExtractor
        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor, \
             patch('video_face_pipeline.ffprobe_info', return_value=(640, 480, 30.0, 'progressive', 0, None, None)), \
             patch('video_face_pipeline.locate_confident_face_near_timestamp', side_effect=locate), \
             patch('lvface.embed_from_image_array', return_value=np.full(512, 0.4, dtype=np.float32)):
            mock_ext = MockExtractor.return_value
            mock_ext.check_det_model.detect.side_effect = detections
            if real_thumbnail_writer:
                real = VideoFaceExtractor.__new__(VideoFaceExtractor)
                mock_ext._set_face_box_and_thumbnail.side_effect = (
                    lambda *a, **k: VideoFaceExtractor._set_face_box_and_thumbnail(real, *a, **k)
                )
            out = io.StringIO()
            with self.captureOnCommitCallbacks(execute=True):
                call_command('remediate_video_face_geometry', stdout=out)
        return out.getvalue()

    def _run_fix(self, mid_run_edit=None):
        def locate(*args, **kwargs):
            if mid_run_edit:
                mid_run_edit()
            return (self.frame, [100, 100, 180, 180], [140.0, 140.0] * 5, 0.9, 13.0)
        return self._run(lambda img, **k: self._dets([]), locate)  # check fails -> search

    def test_a_tag_made_mid_run_survives_and_the_fix_still_lands(self):
        # The name isn't something a geometry fix depends on.
        out = self._run_fix(lambda: _human_tags(self.face.id, self.nathaniel))
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name, self.nathaniel)
        self.assertTrue(self.face.validated)
        self.assertEqual(self.face.box_left, 100)
        self.assertEqual(self.face.video_geometry_status, 'fixed')
        self.assertEqual(self.face.face_encoding_lvface_b, halfvec_round(0.4))
        self.assertIn("1 moved to a clear frame", out)

    def test_a_fix_keeps_the_groups_averaged_embedding(self):
        # It used to replace face_encoding_512 with one computed from the
        # single new frame; the average over the group's frames is the
        # better identity signal.
        Face.objects.filter(pk=self.face.pk).update(face_encoding_512=[0.7] * 512)
        self._run_fix()
        self.face.refresh_from_db()
        self.assertEqual(self.face.box_left, 100)
        self.assertEqual(self.face.face_encoding_512, halfvec_round(0.7))

    def test_fixed_face_gets_a_new_thumbnail_and_the_old_file_is_removed(self):
        self._run_fix()
        self.face.refresh_from_db()
        self.assertNotEqual(self.face.face_thumbnail.path, self.old_thumb_path)
        self.assertTrue(os.path.exists(self.face.face_thumbnail.path))
        self.assertFalse(os.path.exists(self.old_thumb_path))

    def test_geometry_changed_mid_run_is_skipped_and_its_thumbnail_kept(self):
        out = self._run_fix(lambda: Face.objects.filter(pk=self.face.pk).update(box_left=11, box_right=51))
        self.face.refresh_from_db()
        self.assertEqual(self.face.box_left, 11)  # the other job's box, not this one's
        self.assertEqual(self.face.face_thumbnail.path, self.old_thumb_path)
        self.assertTrue(os.path.exists(self.old_thumb_path))
        self.assertIsNone(self.face.face_encoding_lvface_b)
        self.assertIsNone(self.face.video_geometry_status)
        self.assertIn("1 skipped because the face changed", out)

    def test_a_face_deleted_mid_run_is_not_brought_back(self):
        face_id = self.face.id
        self._run_fix(lambda: Face.objects.filter(pk=face_id).delete())
        self.assertFalse(Face.objects.filter(pk=face_id).exists())

    def test_ok_path_keeps_a_mid_run_tag(self):
        def check(img, **kwargs):
            _human_tags(self.face.id, self.nathaniel)
            return self._dets([[70, 70, 130, 130, 0.9]])  # clear, centred

        self._run(check)
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name, self.nathaniel)
        self.assertTrue(self.face.validated)
        self.assertEqual(self.face.video_geometry_status, 'ok')

    def test_ok_status_not_written_if_the_box_changed_mid_check(self):
        def check(img, **kwargs):
            Face.objects.filter(pk=self.face.pk).update(box_left=11, box_right=51)
            return self._dets([[70, 70, 130, 130, 0.9]])

        out = self._run(check)
        self.face.refresh_from_db()
        self.assertIsNone(self.face.video_geometry_status)  # a later run checks the new box
        self.assertIn("1 skipped because the face changed", out)


@override_settings(MEDIA_ROOT=MEDIA)
class ClassifierMidRunEditTests(TestCase):
    """faceAssigner._classify_batch_safely() -- the weekly full pass runs
    for hours over exactly the faces being reviewed."""

    def setUp(self):
        self.candidate = make_person("Suggested Candidate")
        self.nathaniel = make_person("Nathaniel")
        self.assigner = faceAssigner()
        self.assigner.likely_people_ids = [self.candidate.id]
        self.assigner.num_likely_people = 1
        ref = np.zeros(512)
        ref[0] = 1.0
        self.assigner.embedding_dict = {self.candidate.id: ref.reshape(512, 1)}
        self.assigner.norm_dict = {self.candidate.id: np.array([1.0])}
        self.assigner._build_concatenated_gallery()

        image = make_image()
        self.faces = []
        for _ in range(3):
            f = make_face(image, declared_name=get_default_blank_person())
            f.face_encoding_512 = ref.tolist()
            f.save()
            self.faces.append(Face.objects.get(pk=f.pk))

    def _run_batch(self, mid_run_edit):
        calls = {'n': 0}

        def classify(face_id, face, **kwargs):
            if calls['n'] == 0:
                mid_run_edit()
            calls['n'] += 1
            face.poss_ident1 = self.candidate
            face.weight_1 = 0.8
            return True

        with patch.object(self.assigner, '_classify_one_safely', side_effect=classify):
            self.assigner._classify_batch_safely(self.faces)

    def test_confirmed_or_rejected_mid_run_gets_no_stale_suggestion(self):
        confirmed, rejected, untouched = self.faces
        self._run_batch(lambda: (
            _human_tags(confirmed.id, self.nathaniel),
            Face.objects.filter(pk=rejected.pk).update(rejected_fields=[self.candidate.id]),
        ))
        for f in self.faces:
            f.refresh_from_db()
        self.assertEqual(confirmed.declared_name, self.nathaniel)
        self.assertNotEqual(confirmed.poss_ident1_id, self.candidate.id)
        self.assertNotEqual(rejected.poss_ident1_id, self.candidate.id)
        self.assertEqual(untouched.poss_ident1_id, self.candidate.id)
        self.assertEqual(self.assigner.skipped_changed_mid_run, 2)


@override_settings(MEDIA_ROOT=MEDIA)
class RescaleLegacyBoxesMidRunEditTests(TestCase):
    """rescale_legacy_face_boxes -- loads every candidate face up front.
    Drives its per-face step directly; the mid-run edit happens at the
    pixel-comparison step, after the face was loaded and before it saves."""

    CMD = 'face_manager.management.commands.rescale_legacy_face_boxes'

    def setUp(self):
        self.image = make_image()  # 800x286
        self.face = make_face(self.image, declared_name=get_default_blank_person(),
                              box_left=10, box_top=10, box_right=40, box_bottom=40)
        Face.objects.filter(pk=self.face.pk).update(relative_size=30 / 286)
        self.face.refresh_from_db()
        self.old_thumb_path = self.face.face_thumbnail.path
        self.nathaniel = make_person("Nathaniel")

    def _process(self, mid_run_edit):
        from face_manager.management.commands.rescale_legacy_face_boxes import Command

        def diff(*args, **kwargs):
            mid_run_edit()
            return 0.0

        img = np.full((286, 800, 3), 120, dtype=np.uint8)
        with patch(f'{self.CMD}._mean_abs_pixel_diff', side_effect=diff), \
             self.captureOnCommitCallbacks(execute=True):
            return Command()._process_face(self.face, 1.0, img, 800, 286, 10.0, False)

    def test_a_tag_made_mid_run_survives_and_the_old_thumbnail_goes_after_commit(self):
        result = self._process(lambda: _human_tags(self.face.id, self.nathaniel))
        self.assertEqual(result, 'fixed')
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name, self.nathaniel)
        self.assertTrue(self.face.validated)
        self.assertNotEqual(self.face.face_thumbnail.path, self.old_thumb_path)
        self.assertTrue(os.path.exists(self.face.face_thumbnail.path))
        self.assertFalse(os.path.exists(self.old_thumb_path))

    def test_geometry_changed_mid_run_is_skipped(self):
        result = self._process(lambda: Face.objects.filter(pk=self.face.pk).update(box_left=12))
        self.assertEqual(result, 'changed_mid_run')
        self.face.refresh_from_db()
        self.assertEqual(self.face.box_left, 12)
        self.assertEqual(self.face.face_thumbnail.path, self.old_thumb_path)
        self.assertTrue(os.path.exists(self.old_thumb_path))
