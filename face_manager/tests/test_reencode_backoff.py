"""Retry cap for reencode_missing_faces() (face_manager/reencode_backoff.py,
audit G1): a face that keeps failing is skipped after MAX_FAILURES attempts
instead of being retried every hour forever."""
import os
from unittest.mock import patch, MagicMock

import numpy as np
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings

from common.models import ApplicationError
from face_manager import reencode_backoff
from face_manager.face_extract_encode import FaceExtractor
from face_manager.models import Face, get_default_blank_person
from face_manager.tests import make_face, make_person, make_image, _tiny_jpeg_bytes

PROBE = (640, 480, 30.0, None, 0, None, None)


def _extractor():
    extractor = FaceExtractor.__new__(FaceExtractor)
    extractor.reencode_crop_margin_mult = 0.6
    extractor.LVFACE_REENCODE_MAX_RUNTIME_SECONDS = 3000
    pyramidal = MagicMock()
    pyramidal.app = MagicMock()
    extractor.app = pyramidal
    return extractor


class ReencodeBackoffImageTests(TestCase):
    def setUp(self):
        cache.clear()
        self.extractor = _extractor()
        lvface_patcher = patch('lvface.embed_from_image_array', return_value=None)
        lvface_patcher.start()
        self.addCleanup(lvface_patcher.stop)
        self.image = make_image()
        self.face = make_face(self.image, declared_name=make_person("Undecodable Photo"))
        self.face.face_encoding_512 = None
        self.face.save()

    def _run(self):
        with patch('common.open_img_oriented', return_value=None) as mock_open:
            self.extractor.reencode_missing_faces()
        return mock_open.call_count

    def test_gives_up_after_max_failures_and_reports_once(self):
        for _ in range(reencode_backoff.MAX_FAILURES):
            self.assertEqual(self._run(), 1)
        errors = ApplicationError.objects.filter(source='face_manager.reencode_missing_faces')
        self.assertEqual(errors.count(), 1)
        self.assertIn(f'Face {self.face.id}: image failed to decode', errors.get().message)

        # Backing off: not opened again, and no second alert.
        self.assertEqual(self._run(), 0)
        self.assertEqual(self._run(), 0)
        self.assertEqual(errors.count(), 1)

    def test_retried_once_the_backoff_expires(self):
        for _ in range(reencode_backoff.MAX_FAILURES):
            self._run()
        self.assertEqual(self._run(), 0)
        cache.delete(f'face_manager.reencode_failures.{self.face.id}')  # as if 30 days passed
        self.assertEqual(self._run(), 1)

    def test_missing_source_file_does_not_count(self):
        with patch('face_manager.face_extract_encode.os.path.exists', return_value=False):
            for _ in range(reencode_backoff.MAX_FAILURES + 1):
                self.extractor.reencode_missing_faces()
        self.assertFalse(reencode_backoff.gave_up(self.face.id))
        self.assertEqual(self._run(), 1)

    def test_cache_errors_do_not_stop_the_run(self):
        with patch.object(reencode_backoff.cache, 'get', side_effect=ConnectionError('redis down')), \
             patch.object(reencode_backoff.cache, 'add', side_effect=ConnectionError('redis down')):
            self.assertEqual(self._run(), 1)
            self.assertEqual(self._run(), 1)


@override_settings(LVFACE_ENCODING_ENABLED=True)
class ReencodeBackoffVideoTests(TestCase):
    def setUp(self):
        cache.clear()
        self.extractor = _extractor()

    def _make_video_face(self):
        from filepopulator.models import Directory, VideoFile
        directory, _ = Directory.objects.get_or_create(dir_path='/videos/reencode_backoff_test')
        video_path = '/tmp/reencode_backoff_test_video.mp4'
        with open(video_path, 'wb') as f:
            f.write(b'not a real video')
        self.addCleanup(lambda: os.path.exists(video_path) and os.remove(video_path))
        video = VideoFile.objects.create(filename=video_path, directory=directory, width=640, height=480)
        face = Face(
            declared_name=get_default_blank_person(), source_video_file=video,
            box_left=1, box_top=1, box_right=10, box_bottom=10,
            video_thumbnail_frame_seconds=12.3, kps=[1.0] * 10, video_geometry_status='ok',
        )
        face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        face.save()
        return face

    def _run(self, driver):
        with patch('video_face_pipeline.ffprobe_info', return_value=PROBE), \
             patch('video_face_pipeline.extract_frame_near_timestamp', return_value=None) as mock_extract, \
             patch('lvface.embed_from_image_array') as mock_lv:
            driver()
        mock_lv.assert_not_called()
        return mock_extract.call_count

    def test_standalone_video_sweep_backs_off(self):
        face = self._make_video_face()
        for _ in range(reencode_backoff.MAX_FAILURES):
            self.assertEqual(self._run(self.extractor._backfill_lvface_video_encodings), 1)
        self.assertEqual(self._run(self.extractor._backfill_lvface_video_encodings), 0)
        error = ApplicationError.objects.get(source='face_manager.reencode_missing_faces')
        self.assertIn(f'Face {face.id}: no matching frame found', error.message)

    def test_hourly_sweep_backs_off_video_faces_too(self):
        face = self._make_video_face()
        for _ in range(reencode_backoff.MAX_FAILURES):
            self.assertEqual(self._run(self.extractor.reencode_missing_faces), 1)
        self.assertEqual(self._run(self.extractor.reencode_missing_faces), 0)
        self.assertTrue(reencode_backoff.gave_up(face.id))
