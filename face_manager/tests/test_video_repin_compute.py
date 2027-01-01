"""The video face re-pin's compute stage inside video_face_extraction
(face_manager/tasks.py _run_repin_compute / _repin_compute_queue).

Run with: manage.py test face_manager.tests.test_video_repin_compute
"""
import os
import shutil
import tempfile
import time
from unittest.mock import MagicMock, patch

import numpy as np
from django.conf import settings
from django.test import TestCase, override_settings

from common.models import ApplicationError
from face_manager import tasks
from face_manager import video_face_data as vfd
from face_manager.models import Face, Person
from face_manager.video_timeout import VideoProcessingTimeout
from filepopulator.models import Directory, VideoFile

SOURCE = 'face_manager.tasks.process_video_faces.repin_compute'
ENV = {'models': {}, 'libraries': {'numpy': '1'}, 'ffmpeg': 'x'}


def _hash(i):
    return f'{i:032x}'


class RepinComputeTests(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='repin_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root, VIDEO_FACE_REPIN_COMPUTE=True,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        env = patch.object(vfd, 'environment_fingerprint', return_value=ENV)
        env.start()
        self.addCleanup(env.stop)
        self.directory, _ = Directory.objects.get_or_create(dir_path='/tmp/repin_test')
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.n = 0

    def _video(self, processed=True, failed=False, faces=0, timeouts=0, version=None):
        self.n += 1
        v = VideoFile.objects.create(
            filename=f'/tmp/repin_test/{self.n}.mp4', directory=self.directory, width=320, height=240,
            duration_seconds=10.0, content_hash=_hash(self.n), isProcessed=processed,
            face_extraction_failed=failed, face_extraction_timeout_count=timeouts,
            face_data_version=version)
        for _ in range(faces):
            Face.objects.bulk_create([Face(source_video_file=v, declared_name=self.blank,
                                           box_top=1, box_left=1, box_bottom=20, box_right=20)])
        return v

    def _extractor(self, side_effect=None):
        ext = MagicMock()

        def compute_and_save(video, progress_cb=None):
            if side_effect is not None:
                side_effect(video)
            vfd.save_video_face_data(video, {'n_tracks': 1}, {'x': np.zeros(1)}, [b'j'])
            return {'n_tracks': 1, 'n_reps': 1, 'compute_seconds': 1.0}

        ext.compute_and_save_face_data.side_effect = compute_and_save
        return ext

    def _order(self):
        return [v.id for v in tasks._repin_compute_queue()]

    def test_queue_contents_and_order(self):
        faceless_old = self._video()
        with_faces = self._video(faces=2)
        timed_out = self._video(faces=1, timeouts=1)
        with_faces_later = self._video(faces=1)
        self._video(processed=False)                         # new video: the other loop's job
        self._video(failed=True, faces=1)                    # extraction failed
        self._video(faces=1, version=vfd.FACE_DATA_VERSION)  # already computed
        stale = self._video(faces=1, version='0')            # older version: recompute
        self.assertEqual(self._order(),
                         [with_faces.id, with_faces_later.id, stale.id, faceless_old.id, timed_out.id])

    def test_run_saves_each_video_once(self):
        a, b = self._video(faces=1), self._video()
        ext = self._extractor()
        tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual([c.args[0].id for c in ext.compute_and_save_face_data.call_args_list], [a.id, b.id])
        for v in (a, b):
            v.refresh_from_db()
            self.assertEqual(v.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertEqual(self._order(), [])
        self.assertTrue(os.path.exists(os.path.join(self.root, 'environment.json')))

    def test_stops_at_time_budget(self):
        self._video(faces=1)
        ext = self._extractor()
        tasks._run_repin_compute(ext, time.time() - 100, 50)
        ext.compute_and_save_face_data.assert_not_called()

    def test_timeout_retries_then_records_failure(self):
        a = self._video(faces=1)
        b = self._video(faces=1)

        def time_out_a(video):
            if video.id == a.id:
                raise VideoProcessingTimeout('slow')

        for attempt in range(1, tasks.MAX_VIDEO_TIMEOUT_RETRIES):
            tasks._run_repin_compute(self._extractor(time_out_a), time.time(), None)
            a.refresh_from_db()
            self.assertEqual(a.face_extraction_timeout_count, attempt)
            self.assertIsNone(a.face_data_version)
        b.refresh_from_db()
        self.assertEqual(b.face_data_version, vfd.FACE_DATA_VERSION)  # not blocked by a
        self.assertEqual(ApplicationError.objects.filter(source=SOURCE).count(), 0)

        tasks._run_repin_compute(self._extractor(time_out_a), time.time(), None)
        a.refresh_from_db()
        self.assertEqual(a.face_data_version, vfd.FACE_DATA_VERSION)   # failure recorded
        self.assertEqual(vfd.load_video_face_data(a)['meta']['status'], vfd.STATUS_FAILED)
        err = ApplicationError.objects.get(source=SOURCE)
        self.assertEqual(err.related_video_id, a.id)
        self.assertIn('timed out', err.message)
        self.assertEqual(self._order(), [])

    def test_timed_out_video_not_retried_in_the_same_run(self):
        a = self._video(faces=1)

        def time_out(video):
            raise VideoProcessingTimeout('slow')

        ext = self._extractor(time_out)
        tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual(ext.compute_and_save_face_data.call_count, 1)
        a.refresh_from_db()
        self.assertEqual(a.face_extraction_timeout_count, 1)

    def test_success_after_timeouts_resets_count(self):
        a = self._video(faces=1, timeouts=2)
        tasks._run_repin_compute(self._extractor(), time.time(), None)
        a.refresh_from_db()
        self.assertEqual(a.face_extraction_timeout_count, 0)

    def test_error_records_failure_and_moves_on(self):
        a, b = self._video(faces=1), self._video(faces=1)

        def fail_a(video):
            if video.id == a.id:
                raise RuntimeError('bad file')

        tasks._run_repin_compute(self._extractor(fail_a), time.time(), None)
        a.refresh_from_db()
        b.refresh_from_db()
        meta = vfd.load_video_face_data(a)['meta']
        self.assertEqual((meta['status'], meta['error']), (vfd.STATUS_FAILED, 'RuntimeError: bad file'))
        self.assertEqual(vfd.load_video_face_data(b)['meta']['status'], vfd.STATUS_OK)
        self.assertEqual(ApplicationError.objects.get(source=SOURCE).related_video_id, a.id)
        self.assertEqual(self._order(), [])

    def test_unrecordable_failure_stops_the_run(self):
        a = self._video(faces=1)
        self._video(faces=1)
        ext = MagicMock()
        ext.compute_and_save_face_data.side_effect = RuntimeError('boom')
        with patch.object(vfd, 'save_video_face_data', side_effect=OSError('disk full')):
            tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual(ext.compute_and_save_face_data.call_count, 1)
        a.refresh_from_db()
        self.assertIsNone(a.face_data_version)
        self.assertTrue(ApplicationError.objects.filter(source=SOURCE, message__contains='stopped').exists())

    def test_failures_in_a_row_stop_the_run(self):
        vids = [self._video(faces=1) for _ in range(tasks.REPIN_MAX_FAILURES_IN_A_ROW + 2)]

        def fail(video):
            raise RuntimeError('ffprobe broken')

        ext = self._extractor(fail)
        tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual(ext.compute_and_save_face_data.call_count, tasks.REPIN_MAX_FAILURES_IN_A_ROW)
        self.assertEqual(VideoFile.objects.filter(pk__in=[v.pk for v in vids],
                                                  face_data_version=None).count(), 2)
        self.assertTrue(ApplicationError.objects.filter(source=SOURCE, message__contains='in a row').exists())

    def test_a_success_resets_the_failure_streak(self):
        vids = [self._video(faces=1) for _ in range(2 * tasks.REPIN_MAX_FAILURES_IN_A_ROW)]
        ok_id = vids[tasks.REPIN_MAX_FAILURES_IN_A_ROW - 1].id

        def fail_most(video):
            if video.id != ok_id:
                raise RuntimeError('bad file')

        ext = self._extractor(fail_most)
        tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual(ext.compute_and_save_face_data.call_count, 2 * tasks.REPIN_MAX_FAILURES_IN_A_ROW)

    def test_environment_error_stops_without_marking(self):
        a = self._video(faces=1)
        self._video(faces=1)

        def env_broken(video):
            raise vfd.ComputeEnvironmentError('LVFace-B failed for all frames')

        ext = self._extractor(env_broken)
        tasks._run_repin_compute(ext, time.time(), None)
        self.assertEqual(ext.compute_and_save_face_data.call_count, 1)
        a.refresh_from_db()
        self.assertIsNone(a.face_data_version)
        self.assertTrue(ApplicationError.objects.filter(source=SOURCE, message__contains='LVFace').exists())

    def test_invalid_hash_not_queued(self):
        good = self._video(faces=1)
        bad = self._video(faces=1)
        VideoFile.objects.filter(pk=bad.pk).update(content_hash='not-a-hash')
        self.assertEqual(self._order(), [good.id])

    def test_missing_file_requeued(self):
        a = self._video(faces=1)
        tasks._run_repin_compute(self._extractor(), time.time(), None)
        a.refresh_from_db()
        os.remove(vfd.data_path(a.content_hash))
        self.assertEqual(vfd.reset_missing_face_data(), 1)
        a.refresh_from_db()
        self.assertIsNone(a.face_data_version)
        self.assertEqual(self._order(), [a.id])

    def test_many_missing_files_alert_instead_of_reset(self):
        vids = [self._video(version=vfd.FACE_DATA_VERSION) for _ in range(vfd.MAX_MISSING_TO_RESET + 1)]
        self.assertEqual(vfd.reset_missing_face_data(), 0)
        self.assertEqual(VideoFile.objects.filter(pk__in=[v.pk for v in vids],
                                                  face_data_version=vfd.FACE_DATA_VERSION).count(), len(vids))
        self.assertTrue(ApplicationError.objects.filter(source='face_manager.video_face_data.missing').exists())

    def test_missing_root_stops_with_an_alert(self):
        self._video(faces=1)
        ext = self._extractor()
        with override_settings(FACE_PIPELINE_DATA_ROOT=os.path.join(self.root, 'gone')):
            tasks._run_repin_compute(ext, time.time(), None)
        ext.compute_and_save_face_data.assert_not_called()
        self.assertIn('does not exist', ApplicationError.objects.get(source=SOURCE).message)

    def test_task_runs_compute_when_there_are_no_new_videos(self):
        a = self._video(faces=1)
        ext = self._extractor()
        with patch('video_face_pipeline.VideoFaceExtractor', return_value=ext):
            tasks.process_video_faces(max_runtime_seconds=3600)
        a.refresh_from_db()
        self.assertEqual(a.face_data_version, vfd.FACE_DATA_VERSION)
        ext.extract_video.assert_not_called()

    def test_task_skips_compute_when_switched_off_or_targeted(self):
        a = self._video(faces=1)
        ext = self._extractor()
        with override_settings(VIDEO_FACE_REPIN_COMPUTE=False), \
                patch('video_face_pipeline.VideoFaceExtractor', return_value=ext):
            tasks.process_video_faces(max_runtime_seconds=3600)
        ext.compute_and_save_face_data.assert_not_called()
        new = self._video(processed=False)
        ext.extract_video.return_value = []
        with patch('video_face_pipeline.VideoFaceExtractor', return_value=ext):
            tasks.process_video_faces(video_ids=[new.id])
        ext.compute_and_save_face_data.assert_not_called()
        a.refresh_from_db()
        self.assertIsNone(a.face_data_version)

    def test_new_videos_first_then_compute(self):
        old = self._video(faces=1)
        new = self._video(processed=False)
        order = []
        ext = self._extractor(side_effect=lambda v: order.append(('compute', v.id)))

        def process(video, progress_cb=None):
            order.append(('new', video.id))
            return []

        ext.extract_video.side_effect = process
        with patch('video_face_pipeline.VideoFaceExtractor', return_value=ext):
            tasks.process_video_faces(max_runtime_seconds=3600)
        # The new video is processed, then it joins the compute queue too
        # (only because the mocked extract_video saved no data).
        self.assertEqual(order, [('new', new.id), ('compute', old.id), ('compute', new.id)])


class ComputeAndSaveTests(RepinComputeTests.__base__):
    """VideoFaceExtractor.compute_and_save_face_data without loading models."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='repin_save_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        directory, _ = Directory.objects.get_or_create(dir_path='/tmp/repin_test')
        self.video = VideoFile.objects.create(
            filename='/tmp/repin_test/x.mp4', directory=directory, width=320, height=240,
            duration_seconds=10.0, content_hash=_hash(7), isProcessed=True)

    def _run(self, n_reps, lvface_failed):
        from video_face_pipeline import VideoFaceExtractor
        fake = MagicMock()
        fake.compute_video_face_data.return_value = (
            {'n_reps': n_reps, 'lvface_failed': lvface_failed}, {'x': np.zeros(n_reps)}, [b'j'] * n_reps)
        return VideoFaceExtractor.compute_and_save_face_data(fake, self.video)

    def test_all_lvface_failed_is_not_saved(self):
        with self.assertRaises(vfd.ComputeEnvironmentError):
            self._run(3, 3)
        self.video.refresh_from_db()
        self.assertIsNone(self.video.face_data_version)
        self.assertFalse(os.path.exists(vfd.data_path(self.video.content_hash)))

    def test_some_lvface_failed_or_no_faces_is_saved(self):
        self._run(3, 1)
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_version, vfd.FACE_DATA_VERSION)
        self._run(0, 0)
        self.assertEqual(vfd.load_video_face_data(self.video)['meta']['n_reps'], 0)
