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


class VideoFaceDataTests(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='face_data_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        directory, _ = Directory.objects.get_or_create(dir_path='/tmp/face_data_test')
        self.video = VideoFile.objects.create(
            filename='/tmp/face_data_test/a.mp4', directory=directory,
            width=320, height=240, duration_seconds=10.0, content_hash='abc123',
        )
        self.arrays = {
            'emb_if': np.random.default_rng(0).standard_normal((5, 512)).astype(np.float16),
            'rep_track': np.array([0, 0, 1, 2, 2], dtype=np.int32),
            'rep_box': np.arange(20, dtype=np.float32).reshape(5, 4),
        }
        self.crops = [b'\xff\xd8one', b'', b'\xff\xd8three-longer']

    def _all_files(self):
        out = []
        for d, _, files in os.walk(self.root):
            out += [os.path.relpath(os.path.join(d, f), self.root) for f in files]
        return sorted(out)

    def test_round_trip(self):
        rel = vfd.save_video_face_data(self.video, {'fps': 29.97, 'stride': 10}, self.arrays, self.crops)
        a, bc, u = rel.split('/')
        self.assertEqual((a, bc), (u[0], u[1:3]))
        self.assertEqual(len(u), 32)
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, a, bc, u))),
                         ['crops.npz', 'meta.json', 'tracks.npz'])
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_dir, rel)
        self.assertEqual(self.video.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertIsNone(self.video.face_pipeline_version)

        data = vfd.load_video_face_data(self.video, with_crops=True)
        self.assertEqual(data['meta']['fps'], 29.97)
        self.assertEqual(data['meta']['video_id'], self.video.id)
        self.assertEqual(data['meta']['content_hash'], 'abc123')
        self.assertEqual(data['meta']['version'], vfd.FACE_DATA_VERSION)
        self.assertEqual(set(data['arrays']), set(self.arrays))
        for k, v in self.arrays.items():
            self.assertEqual(data['arrays'][k].dtype, v.dtype)
            np.testing.assert_array_equal(data['arrays'][k], v)
        self.assertEqual(data['crops'], self.crops)
        self.assertIsNone(vfd.load_video_face_data(self.video)['crops'])

    def test_nothing_saved_loads_none(self):
        self.assertIsNone(vfd.load_video_face_data(self.video))

    def test_resave_replaces_old_folder(self):
        first = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        second = vfd.save_video_face_data(self.video, {}, self.arrays, [])
        self.assertNotEqual(first, second)
        self.assertFalse(os.path.exists(os.path.join(self.root, first)))
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_dir, second)
        self.assertEqual(vfd.load_video_face_data(self.video, with_crops=True)['crops'], [])

    def test_failed_write_leaves_nothing_and_db_untouched(self):
        real = vfd._write_npz

        def fail_on_crops(path, arrays):
            if path.endswith('crops.npz'):
                raise OSError('disk full')
            real(path, arrays)

        with patch.object(vfd, '_write_npz', side_effect=fail_on_crops):
            with self.assertRaises(OSError):
                vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertEqual(self._all_files(), [])
        self.video.refresh_from_db()
        self.assertIsNone(self.video.face_data_dir)

    def test_failed_resave_keeps_previous_folder(self):
        first = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        with patch.object(vfd, '_write_npz', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.video.refresh_from_db()
        self.assertEqual(self.video.face_data_dir, first)
        self.assertEqual(vfd.load_video_face_data(self.video, with_crops=True)['crops'], self.crops)

    def test_object_arrays_refused(self):
        with self.assertRaises(ValueError):
            vfd.save_video_face_data(self.video, {}, {'bad': np.array([{'a': 1}], dtype=object)}, [])
        self.assertEqual(self._all_files(), [])

    def test_missing_root_raises_and_writes_nothing(self):
        gone = os.path.join(self.root, 'not_mounted')
        with override_settings(FACE_PIPELINE_DATA_ROOT=gone):
            with self.assertRaises(vfd.FaceDataRootMissing):
                vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.assertFalse(os.path.exists(gone))
        self.video.refresh_from_db()
        self.assertIsNone(self.video.face_data_dir)

    def test_folder_path_rejects_bad_paths(self):
        good = vfd.new_rel_dir()
        self.assertTrue(vfd.folder_path(good).startswith(os.path.realpath(self.root)))
        u = good.split('/')[2]
        for bad in ['../etc', f'{u[0]}/{u[1:3]}/../../x', f'b/{u[1:3]}/{u}' if u[0] != 'b' else f'c/{u[1:3]}/{u}',
                    f'{u[0]}/{u[1:3]}/{u[:-1]}', u, '', None]:
            with self.assertRaises(ValueError, msg=bad):
                vfd.folder_path(bad)

    def test_pointing_at_missing_folder_raises(self):
        rel = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        shutil.rmtree(os.path.join(self.root, rel))
        self.video.refresh_from_db()
        with self.assertRaises(FileNotFoundError):
            vfd.load_video_face_data(self.video)

    def test_video_delete_removes_folder(self):
        rel = vfd.save_video_face_data(self.video, {}, self.arrays, self.crops)
        self.video.refresh_from_db()
        self.video.delete()
        self.assertFalse(os.path.exists(os.path.join(self.root, rel)))
        self.assertEqual(os.listdir(self.root), [])

    def test_video_deleted_meanwhile_leaves_no_folder(self):
        stale = VideoFile.objects.get(pk=self.video.pk)
        VideoFile.objects.filter(pk=self.video.pk).delete()
        self.assertIsNone(vfd.save_video_face_data(stale, {}, self.arrays, self.crops))
        self.assertEqual(self._all_files(), [])

    def test_meta_is_readable_json(self):
        rel = vfd.save_video_face_data(self.video, {'note': 'x'}, self.arrays, self.crops)
        with open(os.path.join(self.root, rel, 'meta.json')) as fh:
            meta = json.load(fh)
        self.assertEqual(meta['n_crops'], 3)
        self.assertEqual(meta['filename'], '/tmp/face_data_test/a.mp4')
