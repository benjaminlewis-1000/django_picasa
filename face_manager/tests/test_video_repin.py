"""Applying saved video face data to a video's faces (face_manager/
video_repin.py), the repin_video_faces command, and the pipeline wiring
(VideoFaceExtractor.extract_video, the re-pin queue's apply switch).

Saved data is built by hand: tracks with synthetic embeddings around
near-orthogonal directions (one per person), so two tracks of one person
that aren't on screen together form one group, and different people don't.

Run with: manage.py test face_manager.tests.test_video_repin
"""
import io
import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.test import TestCase, override_settings, tag

from common.models import ApplicationError
from face_manager import tasks, video_geometry, video_repin
from face_manager import video_face_data as vfd
from face_manager.models import Face, Person
from face_manager.tests import _embedding
from filepopulator.models import Directory, VideoFile

FPS = 10.0
W, H = 320, 240
ENV = {'models': {}, 'libraries': {'numpy': '1'}, 'ffmpeg': 'x'}


def _jpeg(shade):
    img = np.full((40, 40, 3), shade % 256, dtype=np.uint8)
    ok, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


def _kps(box):
    l, t, r, b = box
    cx, cy = (l + r) / 2, (t + b) / 2
    return [[cx - 5, cy - 5], [cx + 5, cy - 5], [cx, cy], [cx - 4, cy + 6], [cx + 4, cy + 6]]


def track(person, frames, box, clear=True, search=0, lvface=True):
    """One track: `person` (an embedding direction) at `box` on each of
    `frames`; its first and last frames are its saved frames."""
    return {'person': person, 'frames': list(frames), 'box': box, 'clear': clear,
            'search': search, 'lvface': lvface}


def build(tracks):
    """(meta, arrays, crops) as compute_video_face_data() saves them."""
    sample_track, sample_frame, sample_box = [], [], []
    reps = []
    for ti, t in enumerate(tracks):
        for f in t['frames']:
            sample_track.append(ti)
            sample_frame.append(f)
            sample_box.append(t['box'])
        for k, f in enumerate(sorted({t['frames'][0], t['frames'][-1]})):
            seed = 1000 * ti + k
            reps.append({'track': ti, 'frame': f, 'box': t['box'],
                         'if': _embedding(t['person'], seed) * 20,
                         'fn': _embedding(t['person'] + 50, seed),
                         'lv': _embedding(t['person'] + 100, seed) if t['lvface'] else None,
                         'clear': t['clear']})
    n = len(reps)
    lv = np.full((n, 512), np.nan, dtype=np.float16)
    for i, r in enumerate(reps):
        if r['lv'] is not None:
            lv[i] = r['lv'] / np.linalg.norm(r['lv'])
    arrays = {
        'track_span': np.array([[t['frames'][0], t['frames'][-1]] for t in tracks], dtype=np.int64).reshape(-1, 2),
        'track_search': np.array([t['search'] for t in tracks], dtype=np.int8),
        'sample_track': np.array(sample_track, dtype=np.int32),
        'sample_frame': np.array(sample_frame, dtype=np.int64),
        'sample_box': np.array(sample_box, dtype=np.float32).reshape(-1, 4),
        'sample_score': np.full(len(sample_frame), 0.9, dtype=np.float32),
        'sample_kps': np.array([np.array(_kps(b), dtype=np.float32).reshape(10) for b in sample_box],
                               dtype=np.float32).reshape(-1, 10),
        'rep_track': np.array([r['track'] for r in reps], dtype=np.int32),
        'rep_frame': np.array([r['frame'] for r in reps], dtype=np.int64),
        'rep_seconds': np.array([r['frame'] / FPS for r in reps], dtype=np.float64),
        'rep_box': np.array([r['box'] for r in reps], dtype=np.float32).reshape(-1, 4),
        'rep_kps': np.array([_kps(r['box']) for r in reps], dtype=np.float32).reshape(-1, 5, 2),
        'rep_det_score': np.full(n, 0.8, dtype=np.float32),
        'rep_emb_if': np.array([r['if'] for r in reps], dtype=np.float16).reshape(-1, 512),
        'rep_emb_fn': np.array([r['fn'] for r in reps], dtype=np.float16).reshape(-1, 512),
        'rep_lvface_b': lv,
        'rep_lvface_ok': np.array([r['lv'] is not None for r in reps], dtype=bool),
        'rep_clear': np.array([r['clear'] for r in reps], dtype=bool),
        'rep_searched': np.zeros(n, dtype=bool),
    }
    meta = {'fps': FPS, 'frame_height': H, 'frame_width': W, 'n_tracks': len(tracks), 'n_reps': n,
            'n_raw_tracks': len(tracks), 'compute_seconds': 1.0}
    return meta, arrays, [_jpeg(40 * i + 20) for i in range(n)]


class RepinTestBase(TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='repin_apply_test_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        self.directory, _ = Directory.objects.get_or_create(dir_path='/tmp/repin_apply')
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.ignore = Person.objects.get(person_name=settings.SOFT_IGNORE_NAME)
        self.realignore = Person.objects.get(person_name='.realignore')
        self.bob = Person.objects.create(person_name='Bob Repin')
        self.carol = Person.objects.create(person_name='Carol Repin')
        self.n = 0

    def video(self, tracks=None, processed=True):
        self.n += 1
        v = VideoFile.objects.create(
            filename=f'/tmp/repin_apply/{self.n}.mp4', directory=self.directory, width=W, height=H,
            duration_seconds=30.0, content_hash=f'{self.n + 500:032x}', isProcessed=processed)
        if tracks is not None:
            vfd.save_video_face_data(v, *build(tracks))
        return v

    def face(self, video, person, frame, box, embedding_person=None, validated=False, rejected=None,
             span=None, lvface=False):
        """An existing video face whose thumbnail shows `box` at `frame`;
        its embedding points at embedding_person (None: no embedding)."""
        l, t, r, b = box
        f = Face(source_video_file=video, declared_name=person, box_left=l, box_top=t, box_right=r,
                 box_bottom=b, validated=validated, rejected_fields=rejected,
                 video_thumbnail_frame_seconds=frame / FPS,
                 video_first_timestamp_seconds=(span or (frame, frame))[0] / FPS,
                 video_last_timestamp_seconds=(span or (frame, frame))[1] / FPS)
        if embedding_person is not None:
            f.set_embedding('face_encoding_512', (_embedding(embedding_person, 99) * 20).tolist())
            if lvface:
                f.set_embedding('face_encoding_lvface_b', _embedding(embedding_person + 100, 99).tolist())
        f.poss_ident1 = self.carol
        f.weight_1 = 0.7
        f.face_thumbnail.save('old.jpg', ContentFile(_jpeg(200)), save=False)
        f.save()
        return f

    def apply(self, video):
        video.refresh_from_db()
        with self.captureOnCommitCallbacks(execute=True):
            return video_repin.apply_video_face_data(video)

    def faces(self, video):
        return list(Face.objects.filter(source_video_file=video).order_by('id'))


A = (20, 20, 80, 90)
B = (200, 30, 260, 100)
C = (120, 120, 170, 180)


class ApplyRulesTests(RepinTestBase):
    def test_copies_of_one_name_merge_into_the_verified_one(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        f1 = self.face(v, self.bob, 10, A, embedding_person=1)
        f2 = self.face(v, self.bob, 50, B, embedding_person=1, validated=True, rejected=[self.carol.id])
        old_thumb_1, old_thumb_2 = f1.face_thumbnail.path, f2.face_thumbnail.path
        with patch.object(video_repin.gallery_changes, 'mark') as mark:
            result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.NAMED: 1})
        self.assertEqual(result['deleted'], 1)
        [kept] = self.faces(v)
        self.assertEqual(kept.id, f2.id)
        self.assertEqual(kept.declared_name_id, self.bob.id)
        self.assertTrue(kept.validated)
        self.assertEqual(kept.rejected_fields, [self.carol.id])
        self.assertAlmostEqual(kept.video_first_timestamp_seconds, 0.0)
        self.assertAlmostEqual(kept.video_last_timestamp_seconds, 6.0)
        self.assertEqual(kept.video_geometry_status, video_geometry.OK)
        self.assertIsNotNone(kept.kps)
        self.assertIsNotNone(kept.face_encoding_lvface_b)
        self.assertTrue(os.path.exists(kept.face_thumbnail.path))
        self.assertFalse(os.path.exists(old_thumb_1))
        self.assertFalse(os.path.exists(old_thumb_2))
        mark.assert_called_once_with({self.bob.id})
        v.refresh_from_db()
        self.assertEqual(v.face_pipeline_version, vfd.FACE_DATA_VERSION)

    def test_a_name_plus_unassigned_copies_resolve_to_the_name(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        unassigned = self.face(v, self.blank, 10, A, embedding_person=1)
        named = self.face(v, self.bob, 50, B, embedding_person=1, validated=True)
        self.apply(v)
        [kept] = self.faces(v)
        self.assertEqual((kept.id, kept.declared_name_id, kept.validated), (named.id, self.bob.id, True))
        self.assertFalse(Face.objects.filter(pk=unassigned.pk).exists())

    def test_ignore_and_unassigned_resolve_to_ignore_without_an_insightface_embedding(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        self.face(v, self.ignore, 10, A)                     # confirmed ignore: no embedding kept
        self.face(v, self.blank, 50, B, embedding_person=1)
        result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.IGNORE: 1})
        [kept] = self.faces(v)
        self.assertEqual(kept.declared_name_id, self.ignore.id)
        self.assertIsNone(kept.face_encoding_512)
        self.assertIsNotNone(kept.face_encoding_lvface_b)

    def test_two_names_conflict_back_to_unassigned_with_no_suggestions(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        self.face(v, self.bob, 10, A, embedding_person=1, validated=True, rejected=[self.ignore.id])
        self.face(v, self.carol, 50, B, embedding_person=1, validated=True)
        with patch.object(video_repin.gallery_changes, 'mark') as mark:
            result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.CONFLICT: 1})
        [kept] = self.faces(v)
        self.assertEqual(kept.declared_name_id, self.blank.id)
        self.assertFalse(kept.validated)
        self.assertIsNone(kept.poss_ident1)
        self.assertEqual(kept.weight_1, 0.0)
        self.assertEqual(kept.rejected_fields, [self.ignore.id])
        self.assertIsNotNone(kept.face_encoding_512)
        mark.assert_called_once_with({self.bob.id, self.carol.id})

    def test_a_name_plus_ignore_is_a_conflict(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        self.face(v, self.bob, 10, A, embedding_person=1)
        self.face(v, self.ignore, 50, B)
        self.assertEqual(self.apply(v)['counts'], {video_repin.CONFLICT: 1})
        [kept] = self.faces(v)
        self.assertEqual(kept.declared_name_id, self.blank.id)

    def test_two_ignore_kinds_are_a_conflict(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        self.face(v, self.ignore, 10, A)
        self.face(v, self.realignore, 50, B)
        self.assertEqual(self.apply(v)['counts'], {video_repin.CONFLICT: 1})

    def test_a_box_match_whose_embedding_disagrees_carries_an_ignore_but_not_a_name(self):
        v = self.video([track(1, range(0, 21, 2), A), track(2, range(0, 21, 2), B)])
        named = self.face(v, self.bob, 10, A, embedding_person=7)        # embedding: someone else
        ignored = self.face(v, self.ignore, 10, B, embedding_person=8, lvface=True)
        result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.CONFLICT: 1, video_repin.IGNORE: 1})
        named.refresh_from_db()
        ignored.refresh_from_db()
        self.assertEqual(named.declared_name_id, self.blank.id)
        self.assertEqual(ignored.declared_name_id, self.ignore.id)

    def test_an_embedding_match_counts_when_the_box_doesnt_match(self):
        v = self.video([track(1, range(0, 21, 2), A)])
        moved = self.face(v, self.bob, 10, C, embedding_person=1, span=(0, 20))
        self.assertEqual(self.apply(v)['counts'], {video_repin.NAMED: 1})
        moved.refresh_from_db()
        self.assertEqual((moved.box_left, moved.box_top), (A[0], A[1]))
        self.assertEqual(moved.declared_name_id, self.bob.id)

    def test_an_unmatched_old_face_is_left_as_it_is(self):
        v = self.video([track(1, range(0, 21, 2), A)])
        stray = self.face(v, self.bob, 100, C, embedding_person=3)
        before = (stray.box_left, stray.face_thumbnail.name, stray.poss_ident1_id)
        result = self.apply(v)
        self.assertEqual(result['untouched'], 1)
        self.assertEqual(result['counts'], {video_repin.NEW: 1})
        stray.refresh_from_db()
        self.assertEqual((stray.box_left, stray.face_thumbnail.name, stray.poss_ident1_id), before)
        self.assertEqual(stray.declared_name_id, self.bob.id)

    def test_a_group_with_no_old_face_becomes_a_new_unassigned_face(self):
        v = self.video([track(1, range(0, 21, 2), A),
                        track(2, range(0, 21, 2), B, clear=False, search=3)])
        result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.NEW: 2})
        clear_one, unclear = self.faces(v)
        for f in (clear_one, unclear):
            self.assertEqual(f.declared_name_id, self.blank.id)
            self.assertIsNone(f.poss_ident1)
            self.assertIsNotNone(f.face_encoding_512)
            self.assertTrue(os.path.exists(f.face_thumbnail.path))
            self.assertEqual(f.dateTakenUTC, v.dateTakenUTC)
        self.assertEqual(clear_one.video_geometry_status, video_geometry.OK)
        # Not clear, and the track's search for a clear frame failed.
        self.assertEqual(unclear.video_geometry_status, video_geometry.FAILED)
        self.assertEqual(result['failed_face_ids'], [unclear.id])

    def test_people_on_screen_together_stay_separate(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(0, 21, 2), B)])
        self.face(v, self.bob, 10, A, embedding_person=1)
        self.face(v, self.bob, 10, B, embedding_person=1)
        result = self.apply(v)
        self.assertEqual(result['counts'], {video_repin.NAMED: 2})
        self.assertEqual(result['deleted'], 0)

    def test_applying_again_changes_nothing(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B),
                        track(2, range(100, 121, 2), C)])
        self.face(v, self.bob, 10, A, embedding_person=1)
        self.face(v, self.blank, 50, B, embedding_person=1)
        self.apply(v)
        first = {f.id: (f.declared_name_id, f.box_left, f.video_first_timestamp_seconds) for f in self.faces(v)}
        again = self.apply(v)
        self.assertEqual(again['deleted'], 0)
        self.assertEqual(again['counts'], {video_repin.NAMED: 1, video_repin.UNASSIGNED: 1})
        self.assertEqual(
            {f.id: (f.declared_name_id, f.box_left, f.video_first_timestamp_seconds) for f in self.faces(v)},
            first)

    def test_dry_run_changes_nothing(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B)])
        self.face(v, self.bob, 10, A, embedding_person=1)
        self.face(v, self.carol, 50, B, embedding_person=1)
        before = [(f.id, f.declared_name_id, f.face_thumbnail.name) for f in self.faces(v)]
        v.refresh_from_db()
        result = video_repin.apply_video_face_data(v, dry_run=True)
        self.assertEqual(result['counts'], {video_repin.CONFLICT: 1})
        self.assertEqual([(f.id, f.declared_name_id, f.face_thumbnail.name) for f in self.faces(v)], before)
        v.refresh_from_db()
        self.assertIsNone(v.face_pipeline_version)

    def test_nothing_to_apply(self):
        v = self.video()
        self.assertFalse(video_repin.apply_video_face_data(v)['applied'])
        failed = self.video()
        vfd.save_video_face_data(failed, {'error': 'boom'}, {}, [], status=vfd.STATUS_FAILED)
        failed.refresh_from_db()
        result = video_repin.apply_video_face_data(failed)
        self.assertFalse(result['applied'])
        self.assertIn('failed', result['reason'])

    def test_a_group_that_fails_to_save_is_left_as_it_was(self):
        v = self.video([track(1, range(0, 21, 2), A), track(1, range(40, 61, 2), B),
                        track(2, range(100, 121, 2), C)])
        f1 = self.face(v, self.bob, 10, A, embedding_person=1)
        f2 = self.face(v, self.bob, 50, B, embedding_person=1)
        real = video_repin._set_from_group
        written = []

        def fail_first(face, video, group, arrays, meta, crops, files):
            out = real(face, video, group, arrays, meta, crops, files)
            written.append(files[-1])
            if len(written) == 1:
                raise RuntimeError('boom')
            return out

        with patch.object(video_repin, '_set_from_group', side_effect=fail_first):
            result = self.apply(v)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(result['counts'], {video_repin.NEW: 1})
        f1.refresh_from_db()
        self.assertTrue(Face.objects.filter(pk=f2.pk).exists())
        self.assertEqual(f1.box_left, A[0])
        self.assertTrue(os.path.exists(f1.face_thumbnail.path))
        self.assertIn('boom', ApplicationError.objects.get(source='face_manager.video_repin').message)
        # The failed group's new thumbnail file was removed; the other's kept.
        self.assertFalse(os.path.exists(written[0]))
        self.assertTrue(os.path.exists(written[1]))

    def test_a_failure_rolls_back_the_video_and_removes_new_thumbnails(self):
        v = self.video([track(1, range(0, 21, 2), A), track(2, range(100, 121, 2), C)])
        f1 = self.face(v, self.bob, 10, A, embedding_person=1)
        written = []
        real = video_repin._set_from_group

        def record(face, video, group, arrays, meta, crops, files):
            out = real(face, video, group, arrays, meta, crops, files)
            written.append(files[-1])
            return out

        v.refresh_from_db()
        # The only VideoFile.objects.filter() call is the final version
        # update, after every group is written.
        with patch.object(video_repin, '_set_from_group', side_effect=record), \
                patch.object(video_repin.VideoFile.objects, 'filter', side_effect=RuntimeError('db gone')):
            with self.assertRaises(RuntimeError):
                video_repin.apply_video_face_data(v)
        self.assertEqual(len(written), 2)
        for path in written:
            self.assertFalse(os.path.exists(path))
        f1.refresh_from_db()
        self.assertEqual(f1.box_left, A[0])
        self.assertTrue(os.path.exists(f1.face_thumbnail.path))
        self.assertEqual(len(self.faces(v)), 1)


class RepinCommandTests(RepinTestBase):
    def test_applies_the_queue_and_skips_applied_videos(self):
        a = self.video([track(1, range(0, 21, 2), A)])
        b = self.video([track(2, range(0, 21, 2), B)])
        self.video()                                   # nothing computed: not queued
        self.assertEqual(list(video_repin.apply_queue()), [a, b])
        out = io.StringIO()
        call_command('repin_video_faces', stdout=out)
        self.assertEqual(list(video_repin.apply_queue()), [])
        self.assertEqual(Face.objects.filter(source_video_file__in=[a, b]).count(), 2)
        self.assertIn('Applied: 2 video(s)', out.getvalue())
        out = io.StringIO()
        call_command('repin_video_faces', stdout=out)
        self.assertIn('for 0 video(s)', out.getvalue())

    def test_video_ids_re_applies_and_dry_run_writes_nothing(self):
        a = self.video([track(1, range(0, 21, 2), A)])
        out = io.StringIO()
        call_command('repin_video_faces', '--dry-run', stdout=out)
        self.assertIn('Would apply: 1 video(s)', out.getvalue())
        self.assertEqual(Face.objects.filter(source_video_file=a).count(), 0)
        call_command('repin_video_faces', stdout=io.StringIO())
        call_command('repin_video_faces', '--video-ids', str(a.id), stdout=io.StringIO())
        self.assertEqual(Face.objects.filter(source_video_file=a).count(), 1)


class PipelineWiringTests(RepinTestBase):
    def setUp(self):
        super().setUp()
        env = patch.object(vfd, 'environment_fingerprint', return_value=ENV)
        env.start()
        self.addCleanup(env.stop)

    def _extractor(self, tracks_by_video):
        """A VideoFaceExtractor whose compute step saves hand-built data
        instead of decoding (no models loaded)."""
        from video_face_pipeline import VideoFaceExtractor
        ext = VideoFaceExtractor.__new__(VideoFaceExtractor)

        def compute_and_save(video, progress_cb=None):
            meta, arrays, crops = build(tracks_by_video[video.id])
            vfd.save_video_face_data(video, meta, arrays, crops)
            return meta

        ext.compute_and_save_face_data = compute_and_save
        return ext

    def test_a_new_video_gets_faces_from_its_saved_data(self):
        v = self.video(processed=False)
        ext = self._extractor({v.id: [track(1, range(0, 21, 2), A),
                                      track(2, range(0, 21, 2), B, clear=False, search=3)]})
        with patch('video_face_pipeline.VideoFaceExtractor', return_value=ext), \
                patch.object(video_geometry, 'alert_new_video_faces') as alert:
            tasks.process_video_faces(max_runtime_seconds=3600)
        v.refresh_from_db()
        self.assertTrue(v.isProcessed)
        self.assertEqual(v.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertEqual(v.face_pipeline_version, vfd.FACE_DATA_VERSION)
        faces = self.faces(v)
        self.assertEqual(len(faces), 2)
        self.assertTrue(all(f.declared_name_id == self.blank.id for f in faces))
        alert.assert_called_once()
        self.assertEqual(alert.call_args[0][1], [faces[1].id])

    def test_reprocessing_a_video_keeps_its_names(self):
        v = self.video([track(1, range(0, 21, 2), A)])
        named = self.face(v, self.bob, 10, A, embedding_person=1)
        ext = self._extractor({v.id: [track(1, range(0, 21, 2), A), track(2, range(40, 61, 2), B)]})
        with patch('video_face_pipeline.VideoFaceExtractor', return_value=ext):
            tasks.process_video_faces(video_ids=[v.id])
        faces = self.faces(v)
        self.assertEqual([f.id for f in faces][0], named.id)
        self.assertEqual(faces[0].declared_name_id, self.bob.id)
        self.assertEqual(len(faces), 2)

    def test_the_repin_queue_applies_only_when_switched_on(self):
        old = self.video()
        named = self.face(old, self.bob, 10, A, embedding_person=1)
        ext = self._extractor({old.id: [track(1, range(0, 21, 2), A)]})
        with override_settings(VIDEO_FACE_REPIN_COMPUTE=True, VIDEO_FACE_REPIN_APPLY=False):
            tasks._run_repin_compute(ext, time.time(), None)
        old.refresh_from_db()
        self.assertEqual(old.face_data_version, vfd.FACE_DATA_VERSION)
        self.assertIsNone(old.face_pipeline_version)
        VideoFile.objects.filter(pk=old.pk).update(face_data_version=None)
        with override_settings(VIDEO_FACE_REPIN_COMPUTE=True, VIDEO_FACE_REPIN_APPLY=True):
            tasks._run_repin_compute(ext, time.time(), None)
        old.refresh_from_db()
        self.assertEqual(old.face_pipeline_version, vfd.FACE_DATA_VERSION)
        named.refresh_from_db()
        self.assertEqual(named.video_geometry_status, video_geometry.OK)


@tag('slow')
class ExtractVideoRealInferenceTests(TestCase):
    """VideoFaceExtractor.extract_video() for real: decode, detect, embed,
    save, apply, against the IMG_0760.MOV fixture; then a second run
    reconciles with the faces the first made (a name given in between is
    kept, nothing is duplicated)."""

    VIDEO_PATH = '/photos/video_samples/IMG_0760.MOV'

    @classmethod
    def setUpClass(cls):
        import lvface
        if not os.path.exists(lvface.LVFACE_MODEL_PATHS['B']):
            raise unittest.SkipTest('LVFace-B model not present (extract_video refuses to save without it)')
        super().setUpClass()
        from video_face_pipeline import VideoFaceExtractor
        cls.extractor = VideoFaceExtractor()

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='repin_real_')
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        override = override_settings(FACE_PIPELINE_DATA_ROOT=self.root,
                                     UPLOAD_FILE_OWNER_UID=None, UPLOAD_FILE_OWNER_GID=None)
        override.enable()
        self.addCleanup(override.disable)
        directory, _ = Directory.objects.get_or_create(dir_path='/photos/video_samples')
        self.video = VideoFile.objects.create(
            filename=self.VIDEO_PATH, directory=directory, width=1920, height=1080,
            duration_seconds=7.6, content_hash='0' * 31 + 'f')

    def test_extract_then_reextract_keeps_faces_and_names(self):
        first = self.extractor.extract_video(self.video)
        self.assertTrue(first['applied'])
        faces = list(Face.objects.filter(source_video_file=self.video).order_by('id'))
        self.assertGreaterEqual(len(faces), 1)
        blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        for f in faces:
            self.assertEqual(f.declared_name_id, blank.id)
            self.assertEqual(len(f.face_encoding_512), 512)
            self.assertEqual(len(f.kps), 10)
            self.assertIsNotNone(f.video_geometry_status)
            self.assertTrue(os.path.exists(f.face_thumbnail.path))
            self.assertLessEqual(f.video_last_timestamp_seconds, 7.6)
        self.assertTrue(any(f.face_encoding_lvface_b is not None for f in faces))

        person = Person.objects.create(person_name='Real Repin Person')
        Face.objects.filter(pk=faces[0].pk).update(declared_name=person, validated=True)
        self.video.refresh_from_db()
        second = self.extractor.extract_video(self.video)
        self.assertEqual(second['deleted'], 0)
        again = list(Face.objects.filter(source_video_file=self.video).order_by('id'))
        self.assertEqual([f.id for f in again], [f.id for f in faces])
        named = next(f for f in again if f.id == faces[0].id)
        self.assertEqual((named.declared_name_id, named.validated), (person.id, True))
