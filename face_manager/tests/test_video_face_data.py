"""Saved per-video face-pipeline data (face_manager/video_face_data.py).

Run with: manage.py test face_manager.tests.test_video_face_data
"""
import json
import os
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
from django.test import TestCase, override_settings

from face_manager import video_face_data as vfd
from filepopulator.models import Directory, VideoFile

HASH_A = 'b3' + 'a' * 30
HASH_B = 'c4' + 'b' * 30


class VideoFaceDataTests(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='face_data_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        self.directory, _ = Directory.objects.get_or_create(dir_path='/tmp/face_data_test')
        self.video = self._video('a.mp4', HASH_A)
        self.arrays = {
            'rep_emb_if': np.random.default_rng(0).standard_normal((5, 512)).astype(np.float16),
            'rep_track': np.array([0, 0, 1, 2, 2], dtype=np.int32),
            'rep_box': np.arange(20, dtype=np.float32).reshape(5, 4),
        }
        self.crops = [b'\xff\xd8one', b'', b'\xff\xd8three-longer']

    def _video(self, name, content_hash):
        return VideoFile.objects.create(
            filename=f'/tmp/face_data_test/{name}', directory=self.directory,
            width=320, height=240, duration_seconds=10.0, content_hash=content_hash,
        )

    def _all_files(self):
        out = []
        for d, _, files in os.walk(self.root):
            out += [os.path.relpath(os.path.join(d, f), self.root) for f in files]
        return sorted(out)

    def test_round_trip(self):
        path = vfd.save_video_face_data(self.video, {'fps': 29.97, 'stride': 10}, self.arrays, self.crops)
        self.assertEqual(path, os.path.join(os.path.realpath(self.root), 'b3', HASH_A + '.npz'))
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertIsNone(self.video.face_pipeline_version)

        data = vfd.load_video_face_data(self.video, with_crops=True)
        self.assertEqual(data['meta']['fps'], 29.97)
        self.assertEqual(data['meta']['video_id'], self.video.id)
        self.assertEqual(data['meta']['content_hash'], HASH_A)
        self.assertEqual(data['meta']['version'], vfd.FACE_DATA_VERSION)
        self.assertEqual(data['meta']['status'], vfd.STATUS_OK)
        self.assertEqual(set(data['arrays']), set(self.arrays))
        for k, v in self.arrays.items():
            self.assertEqual(data['arrays'][k].dtype, v.dtype)
            np.testing.assert_array_equal(data['arrays'][k], v)
        self.assertEqual(data['crops'], self.crops)
        self.assertIsNone(vfd.load_video_face_data(self.video)['crops'])

    def test_modes_not_world_writable(self):
        path = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o644)
        self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o777, 0o755)

    def test_string_arrays_allowed(self):
        vfd.save_video_face_data(self.video, {}, {'names': np.array(['a', 'bc'])}, [])
        self.video.refresh_from_db()
        self.assertEqual(list(vfd.load_video_face_data(self.video)['arrays']['names']), ['a', 'bc'])

    def test_nothing_saved_loads_none(self):
        self.assertIsNone(vfd.load_video_face_data(self.video))

    def test_resave_replaces_in_place(self):
        vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        vfd.save_video_face_data(self.video, {'second': True}, self.arrays, [])
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])
        self.video.refresh_from_db()
        data = vfd.load_video_face_data(self.video, with_crops=True)
        self.assertTrue(data['meta']['second'])
        self.assertEqual(data['crops'], [])

    def test_failed_write_keeps_previous_file_and_leaves_no_tmp(self):
        vfd.save_video_face_data(self.video, {'first': True}, self.arrays, self.crops)
        with patch.object(vfd.np, 'savez', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                vfd.save_video_face_data(self.video, {}, self.arrays, [])
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])
        self.video.refresh_from_db()
        data = vfd.load_video_face_data(self.video, with_crops=True)
        self.assertTrue(data['meta']['first'])
        self.assertEqual(data['crops'], self.crops)

    def test_failed_first_write_leaves_nothing_and_db_untouched(self):
        with patch.object(vfd.np, 'savez', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertEqual(self._all_files(), [])
        self.video.refresh_from_db()
        self.assertIsNone(self.video.face_data_version)

    def test_leftover_tmp_file_cleaned_on_next_save(self):
        vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        leftover = vfd.data_path(HASH_A) + '.tmp99999'
        open(leftover, 'wb').write(b'partial')
        vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])

    def test_failed_status_recorded(self):
        vfd.save_video_face_data(self.video, {'error': 'boom'}, {}, [], status=vfd.STATUS_FAILED)
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_version, vfd.FACE_DATA_VERSION)
        meta = vfd.load_video_face_data(self.video)['meta']
        self.assertEqual((meta['status'], meta['error']), (vfd.STATUS_FAILED, 'boom'))

    def test_object_and_reserved_arrays_refused(self):
        with self.assertRaises(ValueError):
            vfd.save_video_face_data(self.video, {}, {'bad': np.array([{'a': 1}], dtype=object)}, [])
        with self.assertRaises(ValueError):
            vfd.save_video_face_data(self.video, {}, {'__meta__': np.zeros(1)}, [])
        self.assertEqual(self._all_files(), [])

    def test_missing_root_raises_and_writes_nothing(self):
        gone = os.path.join(self.root, 'not_mounted')
        with override_settings(FACE_PIPELINE_DATA_ROOT=gone):
            with self.assertRaises(vfd.FaceDataRootMissing):
                vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertFalse(os.path.exists(gone))
        self.video.refresh_from_db()
        self.assertIsNone(self.video.face_data_version)

    def test_bad_hashes_refused(self):
        for bad in ['../etc', 'B3' + 'a' * 30, 'b3' + 'a' * 29, 'b3' + 'a' * 31, 'b3/../../x', '', None]:
            with self.assertRaises(ValueError, msg=bad):
                vfd.data_rel_path(bad)
        self.assertEqual(vfd.data_rel_path(HASH_A), f'b3/{HASH_A}.npz')

    def test_computed_but_file_missing_raises(self):
        path = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        os.remove(path)
        self.video.refresh_from_db()
        with self.assertRaises(FileNotFoundError):
            vfd.load_video_face_data(self.video)

    def test_rows_sharing_a_hash_share_the_file(self):
        copy = self._video('copy.mp4', HASH_A)
        other = self._video('other.mp4', HASH_B)
        vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        copy.refresh_from_db()
        other.refresh_from_db()
        self.assertEqual(copy.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertIsNone(other.face_data_version)
        self.assertEqual(vfd.load_video_face_data(copy, with_crops=True)['crops'], self.crops)

        # Deleting one copy keeps the file for the other; deleting the
        # last one removes it (and its now-empty folder).
        self.video.refresh_from_db()
        self.video.delete()
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])
        copy.delete()
        self.assertEqual(self._all_files(), [])
        self.assertEqual(os.listdir(self.root), [])

    def test_delete_of_uncomputed_video_leaves_others_alone(self):
        copy = self._video('copy.mp4', HASH_A)
        vfd.save_video_face_data(copy, {}, self.arrays, self.crops)
        other = self._video('other.mp4', HASH_B)
        other.delete()
        self.assertEqual(self._all_files(), [f'b3/{HASH_A}.npz'])


class EnvironmentFingerprintTests(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='face_data_env_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)

    def _env(self, onnx='1.0', det='aaa'):
        return {'models': {'det_10g': {'file': 'det_10g.onnx', 'sha256': det}},
                'libraries': {'onnxruntime': onnx}, 'ffmpeg': 'ffmpeg version 6'}

    def test_changes_listed(self):
        self.assertEqual(vfd.environment_changes(self._env(), self._env()), [])
        changes = vfd.environment_changes(self._env(), self._env(onnx='2.0', det='bbb'))
        self.assertEqual(len(changes), 2)
        self.assertTrue(any('onnxruntime' in c and '2.0' in c for c in changes))
        self.assertTrue(any('det_10g' in c for c in changes))

    def test_one_alert_per_change(self):
        from common.models import ApplicationError
        source = 'face_manager.video_face_data.environment'
        with patch.object(vfd, 'environment_fingerprint', return_value=self._env()):
            vfd.check_environment(None)   # first run: nothing to compare with
            vfd.check_environment(None)   # unchanged
        self.assertEqual(ApplicationError.objects.filter(source=source).count(), 0)
        with patch.object(vfd, 'environment_fingerprint', return_value=self._env(onnx='2.0')):
            vfd.check_environment(None)   # changed: one alert
            vfd.check_environment(None)   # same new environment: no second alert
        alerts = ApplicationError.objects.filter(source=source)
        self.assertEqual(alerts.count(), 1)
        self.assertIn('onnxruntime', alerts.first().message)
        with open(os.path.join(self.root, 'environment.json')) as fh:
            self.assertEqual(json.load(fh)['libraries']['onnxruntime'], '2.0')


class ComputeCodeFingerprintTests(TestCase):
    def test_compute_code_fingerprint_is_pinned(self):
        """Fails when the compute stage's code changed. Decide which:
        (1) the saved output can change -> bump FACE_DATA_VERSION, which
            recomputes every video (~2 weeks), and re-pin; or
        (2) it can't (comments, logging, refactor) -> just re-pin.
        Re-pin = set PINNED_COMPUTE_CODE_FINGERPRINT to the value below."""
        current = vfd.compute_code_fingerprint()
        self.assertEqual(
            current, vfd.PINNED_COMPUTE_CODE_FINGERPRINT,
            f'video face compute code changed (fingerprint now {current!r}). Bump '
            f'FACE_DATA_VERSION if the saved output can change (full recompute), then set '
            f'PINNED_COMPUTE_CODE_FINGERPRINT = {current!r} in face_manager/video_face_data.py.')

    def test_fingerprint_sees_a_code_change(self):
        sources, constants = vfd._compute_code_parts()
        self.assertGreater(len(sources), 20)
        before = vfd.compute_code_fingerprint()
        import video_face_pipeline as vfp
        with patch.object(vfp, 'IOU_THRESH', vfp.IOU_THRESH + 0.01):
            self.assertNotEqual(vfd.compute_code_fingerprint(), before)
        self.assertEqual(vfd.compute_code_fingerprint(), before)
