"""face_manager/video_geometry.py -- the clear-thumbnail check, the
same-subject frame search, and where they're used: choosing a new video
face's thumbnail at extraction, the hourly sweep, and the alerts (audit
item H6, 2026-12-22). The fix command itself is covered by
test_video_pipeline.RemediateVideoFaceGeometryTests."""
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings

from common.models import ApplicationError
from face_manager import video_geometry
from face_manager.face_extract_encode import FaceExtractor
from face_manager.models import Face, get_default_blank_person
from face_manager.tests import _tiny_jpeg_bytes, make_person

MEDIA = "/tmp/face_manager_test_media"
CENTRED = [70, 70, 130, 130, 0.9]  # in a 200x200 thumbnail


def _dets(rows):
    return (np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)), None


def _detector(rows):
    det = MagicMock()
    det.detect.return_value = _dets(rows)
    return det


def _video(name='a'):
    from filepopulator.models import Directory, VideoFile
    directory, _ = Directory.objects.get_or_create(dir_path='/videos/geometry_test')
    path = f'/tmp/geometry_test_{name}.mp4'
    with open(path, 'wb') as f:
        f.write(b'not a real video')
    return VideoFile.objects.create(filename=path, directory=directory, width=640, height=480,
                                    duration_seconds=60.0)


def _video_face(video, **overrides):
    face = Face(
        declared_name=overrides.pop('declared_name', None) or get_default_blank_person(),
        source_video_file=video, box_left=10, box_top=10, box_right=50, box_bottom=50,
        video_thumbnail_frame_seconds=12.3, kps=[30.0, 30.0] * 5, **overrides,
    )
    face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(200, 200))), save=False)
    face.save()
    return face


class FaceTimeoutTests(unittest.TestCase):

    def test_times_out_on_the_main_thread(self):
        import time
        with self.assertRaises(video_geometry.FaceCheckTimeout):
            with video_geometry.face_timeout(1):
                time.sleep(3)

    def test_off_the_main_thread_it_runs_without_a_limit(self):
        import threading
        errors = []

        def run():
            try:
                with video_geometry.face_timeout(1):
                    pass
            except Exception as e:  # signal.signal() would raise ValueError here
                errors.append(e)

        t = threading.Thread(target=run)
        t.start()
        t.join()
        self.assertEqual(errors, [])


class ClearFaceCheckTests(unittest.TestCase):
    thumb = np.zeros((200, 200, 3), dtype=np.uint8)

    def test_confident_centred_face_passes(self):
        self.assertTrue(video_geometry.thumbnail_has_clear_face(self.thumb, _detector([CENTRED])))

    def test_off_centre_face_fails(self):
        # Centre at (20, 100): outside the middle 70% -- the box's face
        # isn't the one in view.
        self.assertFalse(video_geometry.thumbnail_has_clear_face(self.thumb, _detector([[0, 80, 40, 120, 0.95]])))

    def test_weak_face_fails(self):
        self.assertFalse(video_geometry.thumbnail_has_clear_face(self.thumb, _detector([[70, 70, 130, 130, 0.49]])))

    def test_no_face_or_no_thumbnail_fails(self):
        self.assertFalse(video_geometry.thumbnail_has_clear_face(self.thumb, _detector([])))
        self.assertFalse(video_geometry.thumbnail_has_clear_face(None, _detector([CENTRED])))

    def test_the_check_detector_runs_at_both_input_sizes(self):
        # At 640 alone det_10g misses many faces that fill a 200px
        # thumbnail (2026-12-23: 22 of 42 "unresolved" were clear faces).
        with patch('insightface.app.FaceAnalysis') as FA:
            video_geometry.load_check_detector()
        FA.return_value.prepare.assert_called_once_with(ctx_id=-1)

    def test_any_one_clear_face_is_enough(self):
        rows = [[0, 80, 40, 120, 0.95], [70, 70, 130, 130, 0.6]]
        self.assertTrue(video_geometry.thumbnail_has_clear_face(self.thumb, _detector(rows)))


class SameSubjectGuardTests(unittest.TestCase):
    """The search's `accept` test: the found face must overlap the old box
    (else it may be someone else -- e.g. face 1221723, the back of a
    woman's head with a man behind her) and its thumbnail must be clear."""

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_iou(self):
        self.assertAlmostEqual(video_geometry.box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(video_geometry.box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(video_geometry.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_a_face_elsewhere_is_rejected_even_if_clear(self):
        accept = video_geometry.same_subject_and_clear((100, 100, 200, 200), _detector([CENTRED]))
        self.assertFalse(accept(self.frame, [300, 100, 400, 200], None, 0.99))

    def test_the_same_spot_is_accepted_only_if_its_thumbnail_is_clear(self):
        old = (100, 100, 200, 200)
        self.assertTrue(video_geometry.same_subject_and_clear(old, _detector([CENTRED]))(
            self.frame, [110, 105, 210, 205], None, 0.9))
        self.assertFalse(video_geometry.same_subject_and_clear(old, _detector([]))(
            self.frame, [110, 105, 210, 205], None, 0.9))


class LocateAcceptTests(unittest.TestCase):
    """locate_confident_face_near_timestamp()'s `accept` hook: a rejected
    frame is skipped and the next-closest frame tried. Exercised on the
    raw-pipe (HDR) variant, where frames can be fed in directly."""

    def _run(self, accept):
        from video_face_pipeline import _locate_confident_face_near_timestamp_ffmpeg
        # Frames at t = 0, 0.5, 1.0 (fps 2), each filled with its index.
        frames = [np.full((40, 40, 3), i, dtype=np.uint8) for i in range(3)]
        det = MagicMock()
        det.detect.return_value = (np.array([[5, 5, 35, 35, 0.9]], dtype=np.float32),
                                   np.zeros((1, 5, 2), dtype=np.float32))
        with patch('video_face_pipeline.ffmpeg_frame_iterator', return_value=iter(frames)):
            return _locate_confident_face_near_timestamp_ffmpeg(
                '/fake.mp4', target_seconds=1.0, avg_fps=2.0, width=40, height=40,
                field_order='progressive', old_box=(5, 5, 35, 35), det_model=det, min_score=0.5,
                window_seconds=1.5, color_transfer='smpte2084', accept=accept)

    def test_without_accept_the_closest_frame_wins(self):
        self.assertEqual(self._run(None)[4], 1.0)

    def test_a_rejected_frame_is_skipped_for_the_next_closest(self):
        result = self._run(lambda frame, box, kps, score: frame[0, 0, 0] != 2)
        self.assertEqual(result[4], 0.5)

    def test_nothing_accepted_is_none(self):
        self.assertIsNone(self._run(lambda *a: False))

    def test_time_range_limits_the_frames_considered(self):
        from video_face_pipeline import _locate_confident_face_near_timestamp_ffmpeg
        frames = [np.full((40, 40, 3), i, dtype=np.uint8) for i in range(3)]
        det = MagicMock()
        det.detect.return_value = (np.array([[5, 5, 35, 35, 0.9]], dtype=np.float32),
                                   np.zeros((1, 5, 2), dtype=np.float32))
        with patch('video_face_pipeline.ffmpeg_frame_iterator', return_value=iter(frames)):
            result = _locate_confident_face_near_timestamp_ffmpeg(
                '/fake.mp4', target_seconds=1.0, avg_fps=2.0, width=40, height=40,
                field_order='progressive', old_box=(5, 5, 35, 35), det_model=det, min_score=0.5,
                window_seconds=1.5, color_transfer='smpte2084', time_range=(0.4, 0.6))
        self.assertEqual(result[4], 0.5)  # 1.0 is closer but outside the range

    def test_find_clear_frame_uses_the_guard(self):
        video = MagicMock(field_order=None, filename='/fake.mp4')
        models = MagicMock()
        with patch('video_face_pipeline.locate_confident_face_near_timestamp', return_value=None) as locate:
            video_geometry.find_clear_frame(video, 3.0, (1, 2, 3, 4), models,
                                            (640, 480, 30.0, 'tt', 90, None, None))
        self.assertIsNotNone(locate.call_args.kwargs['accept'])
        self.assertEqual(locate.call_args.args[2:4], ('tt', 90))  # probed field order, rotation


@override_settings(MEDIA_ROOT=MEDIA)
class CheckAndFixTests(TestCase):

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        self.video = _video()
        self.addCleanup(lambda: os.path.exists(self.video.filename) and os.remove(self.video.filename))
        self.face = _video_face(self.video)
        self.models = VideoFaceExtractor.__new__(VideoFaceExtractor)
        self.models._written_thumbnail_names = None
        self.models.det_model = MagicMock()

    def test_set_face_box_and_thumbnail_resets_the_status(self):
        # Any tool that re-boxes a face leaves it for the sweep to check.
        self.face.video_geometry_status = 'ok'
        self.models._set_face_box_and_thumbnail(
            self.face, np.zeros((480, 640, 3), dtype=np.uint8), (12, 12, 48, 48), [30.0, 30.0] * 5)
        self.assertIsNone(self.face.video_geometry_status)
        from video_face_pipeline import BOX_AND_THUMBNAIL_FIELDS
        self.assertIn('video_geometry_status', BOX_AND_THUMBNAIL_FIELDS)

    def test_ok_writes_only_the_status(self):
        self.models.check_det_model = _detector([CENTRED])
        Face.objects.filter(pk=self.face.pk).update(validated=True)  # someone else's edit, unseen
        outcome, _ = video_geometry.check_and_fix_video_face(self.face, self.models, {})
        self.assertEqual(outcome, video_geometry.OK)
        row = Face.objects.get(pk=self.face.pk)
        self.assertEqual(row.video_geometry_status, 'ok')
        self.assertTrue(row.validated)

    def test_fix_uses_the_found_frame(self):
        self.models.check_det_model = _detector([])
        found = (np.zeros((480, 640, 3), dtype=np.uint8), [12, 12, 48, 48], [30.0, 30.0] * 5, 0.8, 13.0)
        with patch.object(video_geometry, 'find_clear_frame', return_value=found), \
             patch.object(video_geometry, '_probe', return_value=None), \
             patch('lvface.embed_from_image_array', return_value=np.full(512, 0.25, dtype=np.float32)):
            with self.captureOnCommitCallbacks(execute=True):
                outcome, _ = video_geometry.check_and_fix_video_face(self.face, self.models, {})
        self.assertEqual(outcome, video_geometry.FIXED)
        row = Face.objects.get(pk=self.face.pk)
        self.assertEqual((row.box_left, row.video_thumbnail_frame_seconds, row.video_geometry_status),
                         (12, 13.0, 'fixed'))
        self.assertIsNotNone(row.face_encoding_lvface_b)

    def test_check_only_never_searches_or_moves(self):
        self.models.check_det_model = _detector([])
        with patch.object(video_geometry, 'find_clear_frame') as search:
            outcome, detail = video_geometry.check_and_fix_video_face(self.face, self.models, {}, search=False)
        search.assert_not_called()
        self.assertEqual((outcome, detail), (video_geometry.UNRESOLVED, 'not searched'))
        row = Face.objects.get(pk=self.face.pk)
        self.assertEqual((row.box_left, row.video_thumbnail_frame_seconds, row.video_geometry_status),
                         (10, 12.3, 'unresolved'))

    def test_unresolved_and_failed_write_only_the_status(self):
        self.models.check_det_model = _detector([])
        with patch.object(video_geometry, 'find_clear_frame', return_value=None), \
             patch.object(video_geometry, '_probe', return_value=None):
            self.assertEqual(video_geometry.check_and_fix_video_face(self.face, self.models, {})[0], 'unresolved')
        other = _video_face(self.video)
        with patch.object(video_geometry, '_probe', side_effect=KeyError('streams')):
            outcome, detail = video_geometry.check_and_fix_video_face(other, self.models, {})
        self.assertEqual((outcome, 'KeyError' in detail), ('failed', True))
        self.assertEqual(Face.objects.get(pk=self.face.pk).box_left, 10)

    def test_a_clear_thumbnail_outside_the_faces_span_is_searched_within_it(self):
        # 2026-12-23: a fix had moved face 1333928 (seen 11.23-11.89 s) to
        # 10.16 s, onto another group's face.
        self.models.check_det_model = _detector([CENTRED])
        Face.objects.filter(pk=self.face.pk).update(
            video_first_timestamp_seconds=20.0, video_last_timestamp_seconds=25.0)
        self.face.refresh_from_db()  # thumbnail at 12.3 s: 7.2 s before the span
        with patch.object(video_geometry, 'find_clear_frame', return_value=None) as search, \
             patch.object(video_geometry, '_probe', return_value=None):
            outcome, _ = video_geometry.check_and_fix_video_face(self.face, self.models, {})
        self.assertEqual(outcome, video_geometry.UNRESOLVED)
        self.assertEqual(search.call_args.args[1], 19.5)  # centred on the span's near edge
        self.assertEqual(search.call_args.kwargs['time_range'], (19.5, 25.5))

    def test_status_skipped_if_the_box_changed_meanwhile(self):
        def detect(img, **kwargs):
            Face.objects.filter(pk=self.face.pk).update(box_left=11, box_right=51)
            return _dets([CENTRED])
        self.models.check_det_model = MagicMock()
        self.models.check_det_model.detect.side_effect = detect
        outcome, _ = video_geometry.check_and_fix_video_face(self.face, self.models, {})
        self.assertEqual(outcome, video_geometry.SKIPPED_CHANGED)
        self.assertIsNone(Face.objects.get(pk=self.face.pk).video_geometry_status)


class ChooseThumbnailTests(unittest.TestCase):
    """VideoFaceExtractor._choose_thumbnail(): a new face is saved with a
    clear frame from the start rather than fixed afterwards."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        self.ext = VideoFaceExtractor.__new__(VideoFaceExtractor)
        self.ext.check_det_model = MagicMock()
        self.ext._probe_cache = {}
        # Frame index i is filled with value i; the check passes for the
        # frames listed in self.clear.
        self.frames = [np.full((480, 640, 3), i, dtype=np.uint8) for i in range(12)]
        self.clear = set()
        patcher = patch.object(video_geometry, 'frame_thumbnail_is_clear',
                               side_effect=lambda frame, box, det: int(frame[0, 0, 0]) in self.clear)
        self.check = patcher.start()
        self.addCleanup(patcher.stop)
        self.video = MagicMock(id=7, filename='/fake.mp4')

    def _rep(self, idx):
        return {'frame_idx': idx, 'box': [10 + idx, 10, 50, 50], 'kps': [30.0, 30.0] * 5, 'det_score': 0.6}

    def _cand(self, n):
        reps = [self._rep(i) for i in range(n)]
        return {'thumbnail_order': reps, 'provisional': reps[0], 'pooled_reps': reps}

    def test_first_clear_rep_in_preference_order_wins(self):
        self.clear = {1, 2}
        cand = self._cand(3)
        with patch.object(video_geometry, 'find_clear_frame') as search:
            choice = self.ext._choose_thumbnail(self.video, cand, self.frames, fps=10.0)
        search.assert_not_called()
        self.assertIs(self.check.call_args.args[2], self.ext.check_det_model)  # not the 640-only det10g_model
        self.assertIs(choice['rep'], cand['thumbnail_order'][1])
        self.assertEqual((choice['status'], choice['seconds']), ('ok', 0.1))

    def test_no_clear_rep_searches_the_video_around_the_best_one(self):
        cand = dict(self._cand(2), first_sample=0, last_sample=10)
        found = (self.frames[5], [11, 11, 49, 49], [30.0, 30.0] * 5, 0.9, 0.4)
        with patch('video_face_pipeline.ffprobe_info', return_value='probe'), \
             patch.object(video_geometry, 'find_clear_frame', return_value=found) as search:
            choice = self.ext._choose_thumbnail(self.video, cand, self.frames, fps=10.0)
        self.assertEqual(search.call_args.args[1:4], (0.0, cand['thumbnail_order'][0]['box'], self.ext))
        self.assertEqual(search.call_args.kwargs['time_range'], (-0.5, 1.5))  # the group's span, fps 10
        self.assertEqual((choice['status'], choice['rep'], choice['seconds']), ('ok', None, 0.4))
        self.assertIs(choice['frame'], self.frames[5])

    def test_nothing_clear_anywhere_keeps_the_best_rep_unresolved(self):
        cand = self._cand(2)
        with patch('video_face_pipeline.ffprobe_info', return_value='probe'), \
             patch.object(video_geometry, 'find_clear_frame', return_value=None):
            choice = self.ext._choose_thumbnail(self.video, cand, self.frames, fps=10.0)
        self.assertEqual(choice['status'], 'unresolved')
        self.assertIs(choice['rep'], cand['thumbnail_order'][0])

    def test_an_unreadable_video_keeps_the_best_rep_failed(self):
        with patch('video_face_pipeline.ffprobe_info', side_effect=KeyError('streams')):
            choice = self.ext._choose_thumbnail(self.video, self._cand(1), self.frames, fps=10.0)
        self.assertEqual(choice['status'], 'failed')

    def test_only_the_first_few_reps_are_checked(self):
        from video_face_pipeline import MAX_THUMBNAIL_REPS_TO_CHECK
        self.clear = {11}  # only the last of 12, past the cap
        with patch('video_face_pipeline.ffprobe_info', return_value='probe'), \
             patch.object(video_geometry, 'find_clear_frame', return_value=None):
            self.ext._choose_thumbnail(self.video, self._cand(12), self.frames, fps=10.0)
        self.assertEqual(self.check.call_count, MAX_THUMBNAIL_REPS_TO_CHECK)


@override_settings(MEDIA_ROOT=MEDIA)
class RepickOnlyClearFramesTests(TestCase):
    """After a confident match, the thumbnail is re-picked as the frame
    most like that person -- but only among frames that pass the check."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        self.video = _video('repick')
        self.addCleanup(lambda: os.path.exists(self.video.filename) and os.remove(self.video.filename))
        self.person = make_person('Repick Target')
        self.face = _video_face(self.video, video_geometry_status='ok')
        self.ext = VideoFaceExtractor.__new__(VideoFaceExtractor)
        self.ext.check_det_model = MagicMock()
        self.ext._written_thumbnail_names = None
        fa = MagicMock()
        fa.gallery_offsets = {self.person.id: (0, 1)}
        fa.all_embeddings = np.zeros((512, 1), dtype=np.float32)
        fa.all_embeddings[0, 0] = 1.0
        fa.all_norms = np.array([1.0], dtype=np.float32)
        fa.classify_unassigned.side_effect = (
            lambda face: Face.objects.filter(pk=face.pk).update(poss_ident1=self.person))
        self.ext._face_assigner = fa
        self.frames = [np.full((480, 640, 3), i, dtype=np.uint8) for i in range(3)]

    def _rep(self, idx, similarity):
        emb = np.zeros(512, dtype=np.float32)
        emb[0], emb[1] = similarity, (1 - similarity ** 2) ** 0.5
        return {'frame_idx': idx, 'emb_if': emb, 'box': (100, 100, 160, 160),
                'kps': [130.0, 130.0] * 5, 'det_score': 0.9}

    def test_the_most_similar_clear_frame_is_used(self):
        most_similar, clear_one = self._rep(0, 0.99), self._rep(1, 0.8)
        with patch.object(video_geometry, 'frame_thumbnail_is_clear',
                          side_effect=lambda frame, box, det: int(frame[0, 0, 0]) == 1):
            self.ext._classify_and_pick_thumbnail(self.face, [most_similar, clear_one], self.frames, fps=10.0)
        row = Face.objects.get(pk=self.face.pk)
        self.assertEqual((row.video_thumbnail_frame_seconds, row.video_geometry_status), (0.1, 'ok'))

    def test_no_clear_frame_keeps_the_current_thumbnail(self):
        with patch.object(video_geometry, 'frame_thumbnail_is_clear', return_value=False):
            self.ext._classify_and_pick_thumbnail(self.face, [self._rep(0, 0.99)], self.frames, fps=10.0)
        self.assertEqual(Face.objects.get(pk=self.face.pk).video_thumbnail_frame_seconds, 12.3)


@override_settings(MEDIA_ROOT=MEDIA, LVFACE_ENCODING_ENABLED=True)
class SweepTests(TestCase):
    """FaceExtractor.reencode_missing_faces(): unchecked video faces are
    checked (and fixed) first; a checked face missing LVFace goes on to the
    existing LVFace path."""

    def setUp(self):
        self.video = _video('sweep')
        self.addCleanup(lambda: os.path.exists(self.video.filename) and os.remove(self.video.filename))
        self.extractor = FaceExtractor.__new__(FaceExtractor)
        self.extractor.reencode_crop_margin_mult = 0.6
        self.extractor.LVFACE_REENCODE_MAX_RUNTIME_SECONDS = 3000
        self.extractor.app = MagicMock()
        self.extractor._video_geometry_models = MagicMock()
        self.extractor._video_geometry_models.check_det_model = _detector([CENTRED])

    def _sweep(self):
        with patch('video_face_pipeline.ffprobe_info', return_value=(640, 480, 30.0, None, 0, None, None)), \
             patch('video_face_pipeline.extract_frame_near_timestamp',
                   return_value=np.zeros((480, 640, 3), dtype=np.uint8)), \
             patch('lvface.embed_from_image_array', return_value=np.full(512, 0.5, dtype=np.float32)):
            self.extractor.reencode_missing_faces()

    def test_unchecked_face_is_checked_then_embedded(self):
        face = _video_face(self.video)
        self._sweep()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'ok')
        self.assertIsNotNone(face.face_encoding_lvface_b)

    def test_a_face_with_lvface_is_still_checked(self):
        # H6: having LVFace used to mean "done" -- now it doesn't.
        face = _video_face(self.video, face_encoding_lvface_b=[0.1] * 512)
        self._sweep()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'ok')

    def test_confirmed_ignore_faces_are_not_checked(self):
        ignore = Face._meta.get_field('declared_name').related_model.objects.get(
            person_name=settings.SOFT_IGNORE_NAME)
        face = _video_face(self.video, declared_name=ignore)
        self._sweep()
        face.refresh_from_db()
        self.assertIsNone(face.video_geometry_status)

    def test_the_sweep_only_checks_while_searching_is_paused(self):
        # 2026-12-23: the sweep's moves were putting two groups on one
        # frame and box, so it records a failing face without moving it.
        self.assertFalse(video_geometry.SWEEP_SEARCHES)
        self.extractor._video_geometry_models.check_det_model = _detector([])
        face = _video_face(self.video)
        with patch.object(video_geometry, 'find_clear_frame') as search:
            self._sweep()
        search.assert_not_called()
        face.refresh_from_db()
        self.assertEqual((face.video_geometry_status, face.box_left), ('unresolved', 10))
        self.assertIsNotNone(face.face_encoding_lvface_b)

    @patch.object(video_geometry, 'SWEEP_SEARCHES', True)
    def test_unresolved_face_is_recorded_not_alerted_and_still_gets_lvface(self):
        # No clear frame nearby is a property of the footage (back of a
        # head), not a failure; its box is still the best there is.
        self.extractor._video_geometry_models.check_det_model = _detector([])
        face = _video_face(self.video)
        with patch.object(video_geometry, 'find_clear_frame', return_value=None) as search:
            self._sweep()
        search.assert_called_once()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'unresolved')
        self.assertIsNotNone(face.face_encoding_lvface_b)
        self.assertFalse(ApplicationError.objects.filter(source__startswith='face_manager.video_geometry').exists())

    @patch.object(video_geometry, 'SWEEP_SEARCHES', True)
    def test_failed_face_raises_the_summary_alert_once(self):
        self.extractor._video_geometry_models.check_det_model = _detector([])
        face = _video_face(self.video)
        with patch.object(video_geometry, 'find_clear_frame', side_effect=OSError('unreadable')):
            self._sweep()
            self._sweep()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'failed')
        self.assertIsNone(face.face_encoding_lvface_b)
        alerts = ApplicationError.objects.filter(source=video_geometry.ALERT_SOURCE_SWEEP)
        self.assertEqual(alerts.count(), 1)
        self.assertIn("1 face(s) in 1 video(s)", alerts.get().message)

    def test_a_timeout_marks_the_face_failed(self):
        face = _video_face(self.video)
        with patch.object(video_geometry, 'check_and_fix_video_face',
                          side_effect=video_geometry.FaceCheckTimeout()):
            self._sweep()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'failed')


@override_settings(MEDIA_ROOT=MEDIA)
class AlertTests(TestCase):

    def setUp(self):
        self.video = _video('alerts')
        self.addCleanup(lambda: os.path.exists(self.video.filename) and os.remove(self.video.filename))

    def _summary(self):
        return ApplicationError.objects.filter(source=video_geometry.ALERT_SOURCE_SWEEP)

    def test_per_video_alert_from_extraction_links_the_video(self):
        face = _video_face(self.video, video_geometry_status='failed')
        video_geometry.alert_new_video_faces(self.video, [face.id])
        alert = ApplicationError.objects.get(source=video_geometry.ALERT_SOURCE_NEW)
        self.assertEqual(alert.related_video_id, self.video.id)
        self.assertIn(str(face.id), alert.message)

    def test_per_video_alert_is_dismissed_once_its_faces_are_dealt_with(self):
        face = _video_face(self.video, video_geometry_status='failed')
        video_geometry.alert_new_video_faces(self.video, [face.id])
        video_geometry.refresh_alerts()
        self.assertFalse(ApplicationError.objects.get(source=video_geometry.ALERT_SOURCE_NEW).dismissed)
        Face.objects.filter(pk=face.pk).update(declared_name=make_person('Looked At'))  # someone decided
        video_geometry.refresh_alerts()
        self.assertTrue(ApplicationError.objects.get(source=video_geometry.ALERT_SOURCE_NEW).dismissed)
        self.assertFalse(self._summary().exists())  # covered by the per-video alert, not double-reported

    def test_summary_is_raised_only_for_newly_flagged_faces_and_updated_in_place(self):
        _video_face(self.video, video_geometry_status='failed')
        video_geometry.refresh_alerts(newly_flagged=0)
        self.assertFalse(self._summary().exists())
        video_geometry.refresh_alerts(newly_flagged=1)
        self.assertIn("1 face(s)", self._summary().get().message)
        _video_face(self.video, video_geometry_status='failed')
        video_geometry.refresh_alerts(newly_flagged=0)
        self.assertEqual(self._summary().count(), 1)
        self.assertIn("2 face(s)", self._summary().get().message)

    def test_a_dismissed_summary_stays_quiet_until_something_new(self):
        _video_face(self.video, video_geometry_status='failed')
        video_geometry.refresh_alerts(newly_flagged=1)
        self._summary().update(dismissed=True)
        video_geometry.refresh_alerts(newly_flagged=0)
        self.assertEqual(self._summary().filter(dismissed=False).count(), 0)

    def test_summary_is_dismissed_when_nothing_is_left(self):
        face = _video_face(self.video, video_geometry_status='failed')
        video_geometry.refresh_alerts(newly_flagged=1)
        Face.objects.filter(pk=face.pk).update(video_geometry_status='fixed')
        video_geometry.refresh_alerts()
        self.assertTrue(self._summary().get().dismissed)

    def test_unresolved_faces_are_not_alerted(self):
        _video_face(self.video, video_geometry_status='unresolved')
        video_geometry.refresh_alerts(newly_flagged=1)
        self.assertFalse(self._summary().exists())
