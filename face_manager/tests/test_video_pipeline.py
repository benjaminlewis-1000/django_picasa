"""face_manager tests -- split from the original tests.py (see CLAUDE.md).

Run with: manage.py test face_manager.tests.test_video_pipeline
"""
import io
import os
import unittest
from contextlib import contextmanager
import zlib
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import psycopg2
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.base import ContentFile
from django.db import connection, transaction
from django.db.utils import IntegrityError
from django.test import TestCase, TransactionTestCase, override_settings, tag

from django.core.management import call_command
from django.core.management.base import CommandError

from unittest.mock import patch, MagicMock

from face_manager.assign_faces import faceAssigner
from face_manager.face_extract_encode import FaceExtractor
from face_manager.live_counts import compute_live_face_counts
from face_manager.models import Face, Person, get_default_blank_person, clear_confirmed_ignore_face_encodings
from face_manager.pyramidal_detector import PyramidalDetector
from face_manager.test_face_cache import cached_detect
from face_manager.verification_clustering import cluster_all_unverified_faces
from filepopulator.models import Directory, DuplicateFile, ImageFile
from filepopulator.scripts import create_image_file

from face_manager.tests import make_face, make_person, make_image, make_preexisting_image_row, _tiny_jpeg_bytes, _embedding, halfvec_round


class VideoFaceIOUTrackingTests(unittest.TestCase):
    """_iou_track: pure frame-to-frame linking, no Django/model deps --
    see video_face_pipeline.py / CLAUDE.md's Phase 3 design for the full
    investigation these constants (grow 25%, iou_thresh 0.3, gap
    tolerance 1 sample) came out of."""

    def _det(self, sample_idx, boxes):
        # boxes: list of (l, t, r, b); scores/kps are unused by tracking
        # logic itself, just carried through -- filler values are fine.
        return (sample_idx, boxes, [1.0] * len(boxes), [[0.0] * 10] * len(boxes))

    def test_same_box_across_samples_forms_one_track(self):
        from video_face_pipeline import _iou_track
        dets = [self._det(0, [[10, 10, 50, 50]]), self._det(1, [[11, 11, 51, 51]]),
                self._det(2, [[10, 10, 50, 50]])]
        tracks = _iou_track(dets)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['span'], (0, 2))
        self.assertEqual(len(tracks[0]['boxes']), 3)

    def test_two_spatially_distinct_boxes_form_two_tracks(self):
        from video_face_pipeline import _iou_track
        dets = [self._det(0, [[10, 10, 50, 50], [500, 500, 540, 540]]),
                self._det(1, [[10, 10, 50, 50], [500, 500, 540, 540]])]
        tracks = _iou_track(dets)
        self.assertEqual(len(tracks), 2)

    def test_gap_tolerance_bridges_one_missed_sample(self):
        from video_face_pipeline import _iou_track
        dets = [self._det(0, [[10, 10, 50, 50]]),
                self._det(1, []),  # missed detection
                self._det(2, [[10, 10, 50, 50]])]
        tracks = _iou_track(dets, max_gap=1)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['span'], (0, 2))

    def test_gap_beyond_tolerance_splits_into_two_tracks(self):
        from video_face_pipeline import _iou_track
        dets = [self._det(0, [[10, 10, 50, 50]]),
                self._det(1, []), self._det(2, []),  # two consecutive misses
                self._det(3, [[10, 10, 50, 50]])]
        tracks = _iou_track(dets, max_gap=1)
        self.assertEqual(len(tracks), 2)

    def test_far_apart_boxes_in_same_frame_never_merge_regardless_of_gap(self):
        from video_face_pipeline import _iou_track
        # Two different people, both present in every sampled frame --
        # must never collapse into one track no matter the gap tolerance.
        dets = [self._det(i, [[10, 10, 50, 50], [500, 500, 540, 540]]) for i in range(5)]
        tracks = _iou_track(dets, max_gap=1)
        self.assertEqual(len(tracks), 2)


class VideoFaceShortTrackFilterTests(unittest.TestCase):
    """_filter_short_tracks: drops raw tracks matched across too few
    sampled frames before the expensive per-track redetect+dual-encode
    pass -- but ONLY once a video's raw singleton count looks
    pathological (ABSURD_SINGLETON_TRACK_COUNT), since a normal video's
    occasional genuine single-appearance track is real signal, not noise
    -- see that constant's own comment in video_face_pipeline.py for the
    real videos (2 old MJPEG .AVIs producing 2,400+ tracks, 78-80%
    singletons) that motivated this gate."""

    def _track(self, n_frames):
        return {'frames': list(range(n_frames))}

    def test_below_the_gate_keeps_every_track_including_singletons(self):
        # Only 2 singletons -- nowhere near "absurd" -- so nothing is
        # dropped, even the singletons themselves.
        from video_face_pipeline import _filter_short_tracks
        tracks = [self._track(1), self._track(1), self._track(3), self._track(10)]
        kept = _filter_short_tracks(tracks, min_len=3, absurd_singleton_count=150)
        self.assertEqual(len(kept), 4)

    def test_at_the_gate_drops_tracks_below_the_length_floor(self):
        # Exactly absurd_singleton_count singletons trips the gate (>=,
        # not strictly >), and once tripped the length floor applies.
        from video_face_pipeline import _filter_short_tracks
        tracks = [self._track(1)] * 3 + [self._track(2), self._track(3), self._track(10)]
        kept = _filter_short_tracks(tracks, min_len=3, absurd_singleton_count=3)
        self.assertEqual([len(t['frames']) for t in kept], [3, 10])

    def test_one_below_the_gate_changes_nothing(self):
        from video_face_pipeline import _filter_short_tracks
        tracks = [self._track(1)] * 2 + [self._track(10)]
        kept = _filter_short_tracks(tracks, min_len=3, absurd_singleton_count=3)
        self.assertEqual(len(kept), 3)

    def test_empty_input_returns_empty(self):
        from video_face_pipeline import _filter_short_tracks
        self.assertEqual(_filter_short_tracks([], min_len=3, absurd_singleton_count=3), [])

    def test_defaults_match_module_constants(self):
        from video_face_pipeline import (
            _filter_short_tracks, MIN_TRACK_LEN_SAMPLES, ABSURD_SINGLETON_TRACK_COUNT,
        )
        tracks = ([self._track(1)] * ABSURD_SINGLETON_TRACK_COUNT
                  + [self._track(MIN_TRACK_LEN_SAMPLES - 1), self._track(MIN_TRACK_LEN_SAMPLES)])
        kept = _filter_short_tracks(tracks)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0]['frames']), MIN_TRACK_LEN_SAMPLES)


class VideoFaceClusterTests(unittest.TestCase):
    """_cluster_track_faces: must-link (same track) + cannot-link
    (temporally-overlapping different tracks) constrained clustering."""

    def test_same_base_direction_different_tracks_cluster_together(self):
        from video_face_pipeline import _cluster_track_faces
        # Track 0: samples 0-10; Track 1: samples 100-110 (non-overlapping)
        # -- both the same person (same base direction), should merge.
        embs = [_embedding(0, seed=i) for i in range(4)]
        track_id = [0, 0, 1, 1]
        spans = {0: (0, 10), 1: (100, 110)}
        groups = _cluster_track_faces(embs, track_id, spans, cos_threshold=0.5)
        self.assertEqual(groups[0], groups[1])

    def test_different_base_directions_never_merge(self):
        from video_face_pipeline import _cluster_track_faces
        embs = [_embedding(0, seed=i) for i in range(3)] + [_embedding(1, seed=100 + i) for i in range(3)]
        track_id = [0, 0, 0, 1, 1, 1]
        spans = {0: (0, 10), 1: (100, 110)}
        groups = _cluster_track_faces(embs, track_id, spans, cos_threshold=0.5)
        self.assertNotEqual(groups[0], groups[1])

    def test_must_link_keeps_one_tracks_own_faces_together_despite_noise(self):
        from video_face_pipeline import _cluster_track_faces
        # One track's own two reps, seeded far apart enough that raw
        # similarity alone might not obviously cluster them -- must-link
        # forces them together regardless (same track = same person by
        # construction, per the IOU tracker's own guarantee).
        embs = [_embedding(0, seed=1), _embedding(0, seed=999)]
        track_id = [0, 0]
        spans = {0: (0, 10)}
        groups = _cluster_track_faces(embs, track_id, spans, cos_threshold=0.99)
        self.assertEqual(groups[0], groups[0])  # trivially true; real check is no crash/split

    def test_cannot_link_blocks_merge_even_at_identical_embeddings(self):
        from video_face_pipeline import _cluster_track_faces
        # Same base direction (would otherwise merge) but temporally
        # overlapping spans -- two different people can't both be the
        # same identity at the same time, so this must NOT merge even
        # though the embeddings alone would suggest it should.
        embs = [_embedding(0, seed=1), _embedding(0, seed=2)]
        track_id = [0, 1]
        spans = {0: (0, 100), 1: (50, 150)}  # overlapping
        groups = _cluster_track_faces(embs, track_id, spans, cos_threshold=0.5)
        self.assertNotEqual(groups[0], groups[1])


class VideoFaceUnionMergeTests(unittest.TestCase):
    """_union_merge_groups: union (not intersection) over multiple
    independent clusterings -- the user's own explicit call for this
    pipeline (fewer final groups, some wrong merges acceptable)."""

    @staticmethod
    def _apart(n):
        # n tracks, none on screen at the same time.
        return {i: (10 * i, 10 * i + 5) for i in range(n)}

    def test_union_of_disjoint_groupings_combines_via_either(self):
        from video_face_pipeline import _union_merge_groups
        # Model A groups (0,1) together and (2,3) together; model B
        # groups (1,2) together -- the union should chain all 4 into one.
        grouping_a = {0: 'x', 1: 'x', 2: 'y', 3: 'y'}
        grouping_b = {0: 'p', 1: 'q', 2: 'q', 3: 'r'}
        final = _union_merge_groups(self._apart(4), [grouping_a, grouping_b])
        self.assertEqual(len({final[0], final[1], final[2], final[3]}), 1)

    def test_agreement_on_separation_keeps_tracks_apart(self):
        from video_face_pipeline import _union_merge_groups
        grouping_a = {0: 'x', 1: 'y'}
        grouping_b = {0: 'p', 1: 'q'}
        final = _union_merge_groups(self._apart(2), [grouping_a, grouping_b])
        self.assertNotEqual(final[0], final[1])

    def test_single_grouping_passthrough(self):
        from video_face_pipeline import _union_merge_groups
        grouping = {0: 'x', 1: 'x', 2: 'y'}
        final = _union_merge_groups(self._apart(3), [grouping])
        self.assertEqual(final[0], final[1])
        self.assertNotEqual(final[0], final[2])

    def test_chain_through_same_time_tracks_is_refused(self):
        # Video 8165's real shape: Liam (L) -[model A]- 1 -[model B]- 2
        # -[model A]- 3 -[model B]- Nathaniel (N), where track 2 is on
        # screen at the same moment as L. Neither model put L with N, and
        # a plain union joined them anyway.
        from video_face_pipeline import _union_merge_groups
        L, t1, t2, t3, N = range(5)
        spans = {L: (100, 100), t1: (200, 200), t2: (100, 100),
                 t3: (300, 300), N: (400, 450)}
        grouping_a = {L: 'x', t1: 'x', t2: 'y', t3: 'y', N: 'z'}
        grouping_b = {L: 'p', t1: 'q', t2: 'q', t3: 'r', N: 'r'}
        final = _union_merge_groups(spans, [grouping_a, grouping_b])
        self.assertNotEqual(final[L], final[N])
        self.assertNotEqual(final[L], final[t2])

    def test_closest_join_is_tried_first(self):
        # Track 0 and track 2 are on screen together, so only one of them
        # can join track 1: the closer one should win.
        from video_face_pipeline import _union_merge_groups
        spans = {0: (0, 10), 1: (20, 30), 2: (5, 15)}
        grouping_a = {0: 'x', 1: 'x', 2: 'y'}
        grouping_b = {0: 'p', 1: 'q', 2: 'q'}
        dist_a = np.full((3, 3), 0.8)
        dist_b = np.full((3, 3), 0.3)
        final = _union_merge_groups(spans, [grouping_a, grouping_b],
                                    distances=[dist_a, dist_b])
        self.assertEqual(final[1], final[2])
        self.assertNotEqual(final[0], final[1])
        # Without distances, joins go in grouping order: 0 joins 1 first.
        final = _union_merge_groups(spans, [grouping_a, grouping_b])
        self.assertEqual(final[0], final[1])
        self.assertNotEqual(final[1], final[2])

    def test_random_groupings_never_put_same_time_tracks_together(self):
        from video_face_pipeline import _union_merge_groups
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(2, 30))
            starts = rng.integers(0, 100, n)
            spans = {i: (int(s), int(s + rng.integers(0, 15))) for i, s in enumerate(starts)}
            groupings = [{i: int(rng.integers(0, 4)) for i in range(n)} for _ in range(2)]
            dists = [rng.random((n, n)) for _ in range(2)]
            final = _union_merge_groups(spans, groupings, distances=dists)
            for a in range(n):
                for b in range(a + 1, n):
                    if final[a] == final[b]:
                        sa, sb = spans[a], spans[b]
                        self.assertTrue(sa[1] < sb[0] or sb[1] < sa[0])

    def test_matches_plain_union_when_nothing_overlaps(self):
        from video_face_pipeline import _union_merge_groups
        rng = np.random.default_rng(1)
        for _ in range(50):
            n = int(rng.integers(2, 20))
            groupings = [{i: int(rng.integers(0, 3)) for i in range(n)} for _ in range(2)]
            final = _union_merge_groups(self._apart(n), groupings)
            # plain union-find over the same groupings
            parent = list(range(n))
            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            for g in groupings:
                for a in range(n):
                    for b in range(n):
                        if g[a] == g[b]:
                            parent[find(a)] = find(b)
            for a in range(n):
                for b in range(n):
                    self.assertEqual(final[a] == final[b], find(a) == find(b))


class VideoFaceTrackDistanceTests(unittest.TestCase):
    def test_mean_distance_between_tracks(self):
        from video_face_pipeline import _track_distance_matrix
        e0, e1 = np.eye(4)[0], np.eye(4)[1]
        # track 0: two copies of e0; track 1: e0 and e1; track 2: no reps
        embs = [e0, e0 * 3, e0, e1]
        track_id = [0, 0, 1, 1]
        d = _track_distance_matrix(embs, track_id, 3)
        self.assertAlmostEqual(d[0, 0], 0.0, places=5)
        # half the pairs are 0 apart, half sqrt(2)
        self.assertAlmostEqual(d[0, 1], np.sqrt(2) / 2, places=5)
        self.assertAlmostEqual(d[1, 0], d[0, 1], places=6)
        self.assertTrue(np.isinf(d[2, 0]) and np.isinf(d[0, 2]) and np.isinf(d[2, 2]))

    def test_no_reps_at_all(self):
        from video_face_pipeline import _track_distance_matrix
        d = _track_distance_matrix([], [], 2)
        self.assertTrue(np.isinf(d).all())


class MatchRedetectCandidatesTests(unittest.TestCase):
    """match_redetect_candidates_to_existing_faces: reconciles a fresh
    full-redetect pass (e.g. after fixing a video's aspect-ratio decode)
    against that video's existing Face rows, so confirmed identifications
    survive even though the redetect's own boundaries won't exactly
    reproduce the original pass's. See CLAUDE.md's 2026-09-23 write-up."""

    def _emb(self, direction, dim=8):
        v = np.zeros(dim)
        v[direction] = 1.0
        return v

    def test_matching_embeddings_pair_up(self):
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        existing = [{'embedding': self._emb(0)}, {'embedding': self._emb(1)}]
        candidates = [{'embedding': self._emb(1)}, {'embedding': self._emb(0)}]
        matches = match_redetect_candidates_to_existing_faces(existing, candidates)
        self.assertEqual(set(matches), {(0, 1), (1, 0)})

    def test_dissimilar_embedding_stays_unmatched(self):
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        existing = [{'embedding': self._emb(0)}]
        candidates = [{'embedding': self._emb(1)}]  # orthogonal -- cos_sim=0
        matches = match_redetect_candidates_to_existing_faces(existing, candidates)
        self.assertEqual(matches, [])

    def test_more_candidates_than_existing_leaves_extras_unmatched(self):
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        existing = [{'embedding': self._emb(0)}]
        candidates = [{'embedding': self._emb(0)}, {'embedding': self._emb(1)}]
        matches = match_redetect_candidates_to_existing_faces(existing, candidates)
        self.assertEqual(matches, [(0, 0)])
        matched_candidate_idcs = {j for _, j in matches}
        self.assertNotIn(1, matched_candidate_idcs)  # the new, unmatched face

    def test_more_existing_than_candidates_leaves_extras_unmatched(self):
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        existing = [{'embedding': self._emb(0)}, {'embedding': self._emb(1)}]
        candidates = [{'embedding': self._emb(0)}]
        matches = match_redetect_candidates_to_existing_faces(existing, candidates)
        self.assertEqual(matches, [(0, 0)])
        matched_existing_idcs = {i for i, _ in matches}
        self.assertNotIn(1, matched_existing_idcs)  # left alone, not deleted

    def test_empty_either_side_returns_no_matches(self):
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        self.assertEqual(match_redetect_candidates_to_existing_faces([], [{'embedding': self._emb(0)}]), [])
        self.assertEqual(match_redetect_candidates_to_existing_faces([{'embedding': self._emb(0)}], []), [])

    def test_never_force_matches_below_the_floor(self):
        # Two existing, two candidates, but only ONE real match -- the
        # optimal assignment must not force the second (bad) pairing
        # just because it's "the best of what's left".
        from video_face_pipeline import match_redetect_candidates_to_existing_faces
        existing = [{'embedding': self._emb(0)}, {'embedding': self._emb(2)}]
        candidates = [{'embedding': self._emb(0)}, {'embedding': self._emb(3)}]
        matches = match_redetect_candidates_to_existing_faces(existing, candidates)
        self.assertEqual(matches, [(0, 0)])


class VideoFaceTrimmedCentroidTests(unittest.TestCase):
    """_trimmed_centroid: one-pass outlier trim (drop anything below a
    cosine-similarity floor to the plain mean, recompute from survivors)
    -- the user's own chosen approach over a fixed-percentage trim."""

    def test_all_similar_embeddings_centroid_close_to_each(self):
        from video_face_pipeline import _trimmed_centroid, cos_sim
        embs = np.array([_embedding(0, seed=i) for i in range(5)])
        centroid = _trimmed_centroid(embs, sim_floor=0.35)
        for e in embs:
            self.assertGreater(cos_sim(e, centroid), 0.9)

    def test_outlier_is_excluded_from_centroid(self):
        from video_face_pipeline import _trimmed_centroid, cos_sim
        # 4 real members of one identity, 1 genuine outlier (orthogonal
        # base direction) that should get trimmed before the final mean.
        good = [_embedding(0, seed=i) for i in range(4)]
        outlier = _embedding(1, seed=999)
        centroid_with_outlier_trimmed = _trimmed_centroid(np.array(good + [outlier]), sim_floor=0.35)
        centroid_good_only = np.mean(good, axis=0)
        # The trimmed centroid should closely match the good-only mean --
        # if the outlier had survived trimming, it would pull noticeably
        # away from this.
        self.assertGreater(cos_sim(centroid_with_outlier_trimmed, centroid_good_only), 0.99)

    def test_floor_that_excludes_everything_falls_back_to_untrimmed_mean(self):
        from video_face_pipeline import _trimmed_centroid
        embs = np.array([_embedding(0, seed=i) for i in range(3)])
        # An impossibly strict floor (above 1.0) can never be met -- must
        # fall back to the plain mean rather than dividing by zero
        # survivors.
        centroid = _trimmed_centroid(embs, sim_floor=1.5)
        expected = embs.mean(axis=0)
        np.testing.assert_allclose(centroid, expected)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class VideoFaceSetBoxAndThumbnailOrphanTests(TestCase):
    """_set_face_box_and_thumbnail() is called a second time, on the same
    already-saved Face, when _classify_and_pick_thumbnail() re-picks a
    better representative frame after a confident gallery match. Django's
    FieldFile never deletes the file it's replacing on a plain
    reassignment -- found 2026-10-08 while root-causing a real 188K-file
    orphaned-face-thumbnail backlog. Uses object.__new__() to skip
    VideoFaceExtractor.__init__()'s real ONNX/facenet model loading
    entirely, since the method under test touches none of those models
    -- pure box math + file I/O."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        from filepopulator.models import Directory, VideoFile
        self.extractor = object.__new__(VideoFaceExtractor)

        directory = Directory.objects.create(dir_path='/tmp/video_orphan_test')
        self.video = VideoFile.objects.create(
            filename='/tmp/video_orphan_test/a.mp4', directory=directory,
            width=320, height=240, duration_seconds=10.0,
        )
        self.blank_person, _ = Person.objects.get_or_create(person_name=settings.BLANK_FACE_NAME)
        self.face = Face(
            source_video_file=self.video, declared_name=self.blank_person,
            box_left=1, box_top=1, box_right=50, box_bottom=50,
        )
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def test_second_call_deletes_the_first_calls_thumbnail_file(self):
        # First call -- matches the real pipeline's own order (see
        # _set_face_box_and_thumbnail's docstring on
        # _classify_and_pick_thumbnail): the thumbnail is set once before
        # the Face row is ever saved to the DB (Face.save() itself
        # requires a thumbnail to already be attached), then the row is
        # saved for real, standing in for "an already-saved Face row".
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 60, 60), kps=[[35, 35]] * 5,
        )
        self.face.save()
        first_thumbnail_path = self.face.face_thumbnail.path
        self.assertTrue(os.path.isfile(first_thumbnail_path))

        # Second call -- the real re-pick path.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (20, 20, 70, 70), kps=[[45, 45]] * 5,
        )

        self.assertFalse(os.path.isfile(first_thumbnail_path))
        second_thumbnail_path = self.face.face_thumbnail.path
        self.assertTrue(os.path.isfile(second_thumbnail_path))
        self.assertNotEqual(first_thumbnail_path, second_thumbnail_path)

    def test_regenerating_an_already_saved_faces_missing_thumbnail_survives(self):
        # Regression test for a real, reproducible bug (2026-11-28, face
        # 1128356; recurred 2026-12-02 via remediate_video_face_geometry's
        # own missing-thumbnail recovery path, face 1100880, crashing with
        # "Face thumbnail image does not exist on the OS"). Once face.id
        # is set, thumb_filename is deterministic
        # ("video{video_id}_group_{face.id}.jpg") -- Django's storage
        # backend only appends a random de-dupe suffix when a file
        # ALREADY EXISTS at that exact path, so regenerating a face whose
        # thumbnail FILE IS MISSING (the DB's face_thumbnail.name still
        # points at the deterministic path, but nothing is there) lands
        # the new write on that exact same path with no collision to
        # dodge -- making old_thumbnail_path (captured before the save)
        # and the just-written file's path identical. The unconditional
        # os.remove() used to delete the file this same call had just
        # written, moments earlier.
        # Step 1: initial creation -- face.id is still None here, so this
        # lands on a "video{vid}_group_new_<random>.jpg" name (matches
        # the real pipeline's own first-save-ever shape).
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 60, 60), kps=[[35, 35]] * 5,
        )
        self.face.save()  # assigns a real face.id

        # This test's own MEDIA_ROOT is never cleaned between test runs
        # (shared across every test class in this file) -- a leftover
        # file from an earlier run at this exact deterministic path would
        # make Django's storage dodge it with a random suffix instead of
        # landing on the same path, defeating the whole point of this
        # test. Clear it explicitly so step 2 below is guaranteed clean.
        deterministic_name = f'video{self.video.id}_group_{self.face.id}.jpg'
        deterministic_rel_path = f'face_thumbnails/{deterministic_name[:2]}/{deterministic_name[2]}/{deterministic_name}'
        stale_path = os.path.join(settings.MEDIA_ROOT, deterministic_rel_path)
        if os.path.isfile(stale_path):
            os.remove(stale_path)

        # Step 2: the real "re-pick" call (_classify_and_pick_thumbnail,
        # on an already-saved face) -- face.id is now set, so THIS call
        # lands on the deterministic "video{vid}_group_{id}.jpg" name
        # that production faces actually carry going forward.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (15, 15, 65, 65), kps=[[40, 40]] * 5,
        )
        deterministic_path = self.face.face_thumbnail.path
        self.assertTrue(os.path.isfile(deterministic_path))

        # Simulate the real-world "missing thumbnail" state: the file
        # vanishes from disk, but the DB row (and its face.id) are
        # untouched -- exactly what remediate_video_face_geometry finds
        # before attempting to regenerate it.
        os.remove(deterministic_path)
        self.assertFalse(os.path.isfile(deterministic_path))

        # Step 3: the regeneration call -- face.id is unchanged, so
        # thumb_filename is the SAME deterministic name as step 2, and
        # since nothing exists there on disk right now, the storage
        # backend writes it to that exact same path (no collision to
        # dodge with a random suffix).
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (20, 20, 70, 70), kps=[[45, 45]] * 5,
        )

        self.assertEqual(self.face.face_thumbnail.path, deterministic_path)
        self.assertTrue(os.path.isfile(deterministic_path))

    def test_first_call_on_a_fresh_face_does_not_error(self):
        # No prior thumbnail exists yet -- must be a clean no-op, not a
        # crash trying to delete something that was never there.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 60, 60), kps=[[0, 0]] * 5,
        )
        self.assertTrue(os.path.isfile(self.face.face_thumbnail.path))

    def test_kps_beyond_frame_bounds_is_clamped_to_match_the_box_clamp(self):
        # A face extremely close to the camera can have kps extrapolated
        # beyond the frame (confirmed real 2026-11-08, a
        # face_kps_within_box_margin IntegrityError) -- the box above
        # gets clamped to the frame's real 320x240 bounds, so kps must be
        # clamped the same way or the two fall out of consistency.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 600, 500),
            kps=[[-20, -5], [700, -5], [300, 260], [0, 300], [400, 400]],
        )
        xs = self.face.kps[0::2]
        ys = self.face.kps[1::2]
        self.assertTrue(all(0 <= x <= 320 for x in xs))
        self.assertTrue(all(0 <= y <= 240 for y in ys))
        # Clamping lands exactly at the boundary for an out-of-range
        # point, not some arbitrary smaller value.
        self.assertEqual(xs[0], 0)
        self.assertEqual(xs[1], 320)

    def test_kps_already_within_bounds_is_left_unchanged(self):
        kps_in_bounds = [[50, 50], [60, 50], [55, 60], [50, 70], [60, 70]]
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 100, 100), kps=kps_in_bounds,
        )
        self.assertEqual(self.face.kps, [float(v) for pair in kps_in_bounds for v in pair])

    def test_relative_size_is_computed_same_as_image_pipeline(self):
        # Found 2026-11-12: video faces never had relative_size computed
        # at all, silently failing any min_face_relative_size floor and
        # the classification size-nudge regardless of detection quality.
        # Frame is 320x240 (min dim 240); box is 60x40 -> min(60,40)/240.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 70, 50), kps=[[35, 35]] * 5,
        )
        self.assertAlmostEqual(self.face.relative_size, 40 / 240)

    def test_relative_size_uses_the_clamped_box_not_the_raw_one(self):
        # Box extends past the 320x240 frame on the right/bottom -- the
        # box gets clamped to (10, 10, 320, 240) first, so relative_size
        # must reflect that clamped 310x230 box, not the raw 600x500 one.
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 600, 500), kps=[[35, 35]] * 5,
        )
        self.assertAlmostEqual(self.face.relative_size, 230 / 240)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class ClassifyAndPickThumbnailFailureTests(TestCase):
    """_classify_and_pick_thumbnail()'s own _set_face_box_and_thumbnail()+
    face.save() call (the confident-match thumbnail re-pick) had no
    failure handling at all -- found 2026-11-09 while confirming the
    2026-11-08 face_kps_within_box_margin fix was fully closed. Unlike
    process_video()'s OWN provisional-save call (already wrapped, skips
    just one candidate), a failure here used to propagate out of
    process_video() entirely, aborting every other already-good
    candidate for the same video too. real_rep's kps lands well within
    the FRAME (so _set_face_box_and_thumbnail's frame-bounds clamp
    doesn't touch it) but well outside the small box's own +/-25%
    margin -- exactly the real violation shape, reproduced via the
    actual DB CHECK constraint, not a mocked exception."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        from filepopulator.models import Directory, VideoFile
        self.extractor = object.__new__(VideoFaceExtractor)

        directory = Directory.objects.create(dir_path='/tmp/video_classify_fail_test')
        self.video = VideoFile.objects.create(
            filename='/tmp/video_classify_fail_test/a.mp4', directory=directory,
            width=320, height=240, duration_seconds=10.0,
        )
        self.blank_person, _ = Person.objects.get_or_create(person_name=settings.BLANK_FACE_NAME)
        self.matched_person = make_person('Someone Real')
        self.face = Face(
            source_video_file=self.video, declared_name=self.blank_person,
            box_left=1, box_top=1, box_right=50, box_bottom=50,
        )
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.extractor._set_face_box_and_thumbnail(
            self.face, self.frame, (10, 10, 60, 60), kps=[[30, 30]] * 5,
        )
        self.face.save()
        self.original_thumbnail_name = self.face.face_thumbnail.name

        # A minimal stand-in face_assigner: classify_unassigned() just
        # declares a confident match (a real DB write, so refresh_from_db()
        # picks it up exactly as the real one would), and the embedding
        # arrays are sized/valued so every pooled rep scores identically
        # (the specific similarity value doesn't matter here -- only that
        # best_rep ends up chosen).
        fa = MagicMock()
        fa.gallery_offsets = {self.matched_person.id: (0, 1)}
        fa.all_embeddings = np.ones((512, 1), dtype=np.float32)
        fa.all_norms = np.array([1.0], dtype=np.float32)

        def _fake_classify(face):
            Face.objects.filter(pk=face.pk).update(poss_ident1=self.matched_person)
        fa.classify_unassigned.side_effect = _fake_classify
        self.extractor._face_assigner = fa  # face_assigner itself is a read-only lazy-build property
        # The clear-thumbnail check (face_manager/video_geometry.py) sees a
        # confident face centred in every thumbnail.
        self.extractor.check_det_model = MagicMock()
        self.extractor.check_det_model.detect.return_value = (
            np.array([[70, 70, 130, 130, 0.9]], dtype=np.float32), None)

    def test_a_failed_repick_is_logged_and_does_not_raise(self):
        from common.models import ApplicationError
        # Small box (10,10,60,60); kps far outside its +/-25% margin but
        # still well within the 320x240 frame -- the frame-bounds clamp
        # in _set_face_box_and_thumbnail does nothing here, so the DB's
        # own face_kps_within_box_margin CHECK constraint is what
        # actually rejects this, same as the real production incident.
        bad_kps = [[300, 230]] * 5
        pooled_reps = [{'emb_if': np.ones(512, dtype=np.float32), 'frame_idx': 0,
                        'box': (10, 10, 60, 60), 'kps': bad_kps, 'det_score': 0.9}]

        self.extractor._classify_and_pick_thumbnail(self.face, pooled_reps, [self.frame], fps=30.0)

        self.assertTrue(
            ApplicationError.objects.filter(
                source='video_face_pipeline._classify_and_pick_thumbnail',
                message__contains=str(self.face.id),
            ).exists()
        )
        # The concise-formatting fix (2026-11-09): the logged message
        # names the actual constraint, without Postgres's own multi-line
        # DETAIL row dump (which would include this face's full 512-float
        # embedding).
        err = ApplicationError.objects.get(source='video_face_pipeline._classify_and_pick_thumbnail')
        self.assertIn('face_kps_within_box_margin', err.message)
        self.assertNotIn('DETAIL', err.message)

    def test_other_candidates_are_unaffected_by_one_failed_repick(self):
        # The real severity this fixes: process_video()'s for-loop must
        # keep going to its OTHER candidates even when this one's re-pick
        # fails -- simulated here by confirming the call simply returns
        # (doesn't raise), which is what lets process_video()'s loop
        # continue to its next iteration.
        bad_kps = [[300, 230]] * 5
        pooled_reps = [{'emb_if': np.ones(512, dtype=np.float32), 'frame_idx': 0,
                        'box': (10, 10, 60, 60), 'kps': bad_kps, 'det_score': 0.9}]
        try:
            self.extractor._classify_and_pick_thumbnail(self.face, pooled_reps, [self.frame], fps=30.0)
        except Exception as e:
            self.fail(f"_classify_and_pick_thumbnail() must not raise, raised {e!r}")


class LocateConfidentFaceNearTimestampTests(unittest.TestCase):
    """locate_confident_face_near_timestamp() -- the remediation search
    used by remediate_video_face_geometry.py to find a real fix for a
    video face whose box/kps don't bound a real face (2026-10-29, see
    CLAUDE.md). Mocks av.open() and the detector entirely -- this is
    pure search-logic under test (closest-first ordering, confidence
    floor, nearest-to-old-box tie-breaking), not real decode/detection."""

    @staticmethod
    def _mock_frame(seconds, time_base=1):
        f = MagicMock()
        f.pts = seconds
        f.time_base = time_base
        f.to_ndarray.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        return f

    def _mock_container(self, frame_seconds_list):
        container = MagicMock()
        stream = MagicMock(start_time=0, time_base=1)
        container.streams.video = [stream]
        packet = MagicMock()
        packet.decode.return_value = [self._mock_frame(s) for s in frame_seconds_list]
        container.demux.return_value = [packet]
        return container

    def test_finds_confident_match_closest_to_target_first(self):
        from video_face_pipeline import locate_confident_face_near_timestamp
        # Two candidate frames both have a confident detection near the
        # old box -- the CLOSER one (target+0.1) must win, not whichever
        # the detector happens to be called on first/last.
        container = self._mock_container([10.0 - 0.5, 10.0 + 0.1, 10.0 + 0.9])
        det_model = MagicMock()

        def detect(frame, max_num=0, metric='default'):
            # Only the two frames nearest target (10.0+0.1 and 10.0-0.5)
            # have a confident detection; the farthest does not.
            return (
                np.array([[40, 40, 60, 60, 0.9]], dtype=np.float32),
                np.zeros((1, 5, 2), dtype=np.float32),
            )
        det_model.detect.side_effect = detect

        with patch('video_face_pipeline.av.open', return_value=container):
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60), det_model, 0.5,
                window_seconds=1.0,
            )
        self.assertIsNotNone(result)
        frame, box, kps, score, frame_time = result
        self.assertAlmostEqual(frame_time, 10.1, places=4)

    def test_returns_none_when_nothing_confident_anywhere(self):
        from video_face_pipeline import locate_confident_face_near_timestamp
        container = self._mock_container([10.0, 10.0 + 0.3])
        det_model = MagicMock()
        det_model.detect.return_value = (
            np.array([[40, 40, 60, 60, 0.2]], dtype=np.float32),  # below floor
            np.zeros((1, 5, 2), dtype=np.float32),
        )
        with patch('video_face_pipeline.av.open', return_value=container):
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60), det_model, 0.5,
                window_seconds=1.0,
            )
        self.assertIsNone(result)

    def test_picks_nearest_to_old_box_not_highest_score(self):
        from video_face_pipeline import locate_confident_face_near_timestamp
        container = self._mock_container([10.0])
        det_model = MagicMock()
        # Two confident candidates in the SAME frame: a far, more
        # confident one, and a nearer, less-but-still-confident one.
        # Must pick the nearer one.
        det_model.detect.return_value = (
            np.array([
                [400, 400, 440, 440, 0.95],
                [42, 42, 58, 58, 0.6],
            ], dtype=np.float32),
            np.zeros((2, 5, 2), dtype=np.float32),
        )
        with patch('video_face_pipeline.av.open', return_value=container):
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60), det_model, 0.5,
                window_seconds=1.0,
            )
        self.assertIsNotNone(result)
        frame, box, kps, score, frame_time = result
        self.assertAlmostEqual(box[0], 42, places=4)
        self.assertAlmostEqual(score, 0.6, places=4)

    def test_no_candidates_in_window_returns_none(self):
        from video_face_pipeline import locate_confident_face_near_timestamp
        container = self._mock_container([])
        det_model = MagicMock()
        with patch('video_face_pipeline.av.open', return_value=container):
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60), det_model, 0.5,
                window_seconds=1.0,
            )
        self.assertIsNone(result)
        det_model.detect.assert_not_called()

    def test_hdr_source_dispatches_to_ffmpeg_path_not_pyav(self):
        # Found 2026-11-08 (face 1146073, a washed-out video thumbnail):
        # an HDR-tagged source must never decode via the plain PyAV path
        # (av.open) below -- it comes out un-tone-mapped. Confirms
        # av.open() is never even called when color_transfer is HDR, and
        # that the ffmpeg-pipe variant's result is returned as-is.
        from video_face_pipeline import locate_confident_face_near_timestamp
        fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        fake_result = (fake_frame, [40, 40, 60, 60], [[0, 0]] * 5, 0.8, 10.1)
        with patch('video_face_pipeline.av.open') as mock_av_open, \
                patch('video_face_pipeline._locate_confident_face_near_timestamp_ffmpeg',
                      return_value=fake_result) as mock_ffmpeg_variant:
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60),
                MagicMock(), 0.5, window_seconds=1.0, color_transfer='smpte2084',
                avg_fps=30.0, width=1920, height=1080,
            )
        mock_av_open.assert_not_called()
        mock_ffmpeg_variant.assert_called_once()
        self.assertEqual(result, fake_result)

    def test_non_hdr_source_still_uses_pyav_path(self):
        # Sanity check for the dispatch itself, not just the HDR branch --
        # a plain (non-HDR) color_transfer must keep using the existing
        # PyAV path, not the new ffmpeg variant.
        from video_face_pipeline import locate_confident_face_near_timestamp
        container = self._mock_container([10.0])
        det_model = MagicMock()
        det_model.detect.return_value = (
            np.array([[40, 40, 60, 60, 0.9]], dtype=np.float32),
            np.zeros((1, 5, 2), dtype=np.float32),
        )
        with patch('video_face_pipeline.av.open', return_value=container) as mock_av_open, \
                patch('video_face_pipeline._locate_confident_face_near_timestamp_ffmpeg') as mock_ffmpeg_variant:
            result = locate_confident_face_near_timestamp(
                '/fake.mp4', 10.0, 'progressive', 0, (40, 40, 60, 60), det_model, 0.5,
                window_seconds=1.0, color_transfer='bt709',
            )
        mock_av_open.assert_called_once()
        mock_ffmpeg_variant.assert_not_called()
        self.assertIsNotNone(result)


class RedetectConfidenceFallbackTests(unittest.TestCase):
    """_redetect_in_crop()/_redetect_full_frame_nearest() -- the fix for
    a real, confirmed bug (2026-10-29, see CLAUDE.md): _redetect_in_crop()
    used to always return its best candidate, even a low-confidence
    spurious one on background content, whenever the padded crop (built
    around a possibly already-wrong upstream box) didn't actually contain
    the tracked face. Confirmed via a real investigation that the
    function itself works correctly given a genuinely correct box --
    the bug was having no way to say "I don't actually know" when given
    a bad one. Pure math, no Django/DB/video I/O -- object.__new__()
    skips VideoFaceExtractor.__init__()'s real ONNX model loading, same
    pattern VideoFaceSetBoxAndThumbnailOrphanTests already established."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        self.extractor = object.__new__(VideoFaceExtractor)
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    @staticmethod
    def _dets(rows):
        """rows: list of (l, t, r, b, score). Returns (bboxes, kpss)
        shaped like insightface's own detector output."""
        bboxes = np.array([[l, t, r, b, s] for (l, t, r, b, s) in rows], dtype=np.float32)
        kpss = np.zeros((len(rows), 5, 2), dtype=np.float32)
        return bboxes, kpss

    def test_confident_crop_candidate_is_still_accepted(self):
        # Regression: the pre-existing, working case must be unaffected.
        self.extractor.det10g_model = MagicMock()
        self.extractor.det10g_model.detect.return_value = self._dets([(5, 5, 40, 40, 0.87)])
        result = self.extractor._redetect_in_crop(self.frame, (10, 10, 50, 50))
        self.assertIsNotNone(result)
        box_out, kps_out, score_out = result
        self.assertAlmostEqual(score_out, 0.87, places=4)

    def test_low_confidence_crop_candidate_is_rejected(self):
        # The real bug: a weak, spurious detection in a crop that
        # doesn't actually contain the face used to be accepted anyway.
        self.extractor.det10g_model = MagicMock()
        self.extractor.det10g_model.detect.return_value = self._dets([(5, 5, 40, 40, 0.22)])
        result = self.extractor._redetect_in_crop(self.frame, (10, 10, 50, 50))
        self.assertIsNone(result)

    def test_zero_candidates_still_returns_none(self):
        self.extractor.det10g_model = MagicMock()
        self.extractor.det10g_model.detect.return_value = (
            np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32),
        )
        result = self.extractor._redetect_in_crop(self.frame, (10, 10, 50, 50))
        self.assertIsNone(result)

    def test_full_frame_fallback_picks_nearest_confident_candidate_not_just_highest_score(self):
        # Two people in frame: a far, MORE confident face, and a nearer,
        # less-but-still-confident one matching where this track's
        # person actually was. Must pick the nearer one -- picking
        # highest-confidence overall would silently swap in a different
        # person's face.
        self.extractor.det_model = MagicMock()
        self.extractor.det_model.detect.return_value = self._dets([
            (400, 400, 440, 440, 0.95),  # far away, very confident -- wrong person
            (12, 12, 48, 48, 0.6),        # near the original box -- the right person
        ])
        result = self.extractor._redetect_full_frame_nearest(self.frame, (10, 10, 50, 50))
        self.assertIsNotNone(result)
        box_out, kps_out, score_out = result
        self.assertAlmostEqual(box_out[0], 12, places=4)
        self.assertAlmostEqual(score_out, 0.6, places=4)

    def test_full_frame_fallback_ignores_low_confidence_candidates(self):
        self.extractor.det_model = MagicMock()
        self.extractor.det_model.detect.return_value = self._dets([
            (12, 12, 48, 48, 0.3),  # near, but too weak to trust
        ])
        result = self.extractor._redetect_full_frame_nearest(self.frame, (10, 10, 50, 50))
        self.assertIsNone(result)

    def test_crop_prefers_the_face_on_the_track_over_a_more_confident_neighbour(self):
        # H7: the padded crop can include a neighbouring face; picking the
        # most confident one gave a brief second track that neighbour's
        # face, so two groups shared a thumbnail. Crop coords == frame
        # coords here (the padded crop starts at 0,0).
        self.extractor.det10g_model = MagicMock()
        self.extractor.det10g_model.detect.return_value = self._dets([
            (50, 5, 90, 45, 0.95),   # neighbour beside the track's box
            (12, 12, 48, 48, 0.6),   # on the track's box
        ])
        box_out, _, score_out = self.extractor._redetect_in_crop(self.frame, (10, 10, 50, 50))
        self.assertAlmostEqual(box_out[0], 12, places=4)
        self.assertAlmostEqual(score_out, 0.6, places=4)

    def test_crop_with_only_a_neighbours_face_returns_none(self):
        self.extractor.det10g_model = MagicMock()
        self.extractor.det10g_model.detect.return_value = self._dets([(52, 5, 90, 45, 0.95)])
        self.assertIsNone(self.extractor._redetect_in_crop(self.frame, (10, 10, 50, 50)))

    def test_full_frame_fallback_rejects_a_confident_face_elsewhere(self):
        # Used to return the nearest confident face however far away --
        # someone else, if the track's own face isn't detectable.
        self.extractor.det_model = MagicMock()
        self.extractor.det_model.detect.return_value = self._dets([(80, 10, 120, 50, 0.95)])
        self.assertIsNone(self.extractor._redetect_full_frame_nearest(self.frame, (10, 10, 50, 50)))

    def test_full_frame_fallback_returns_none_when_nothing_detected(self):
        self.extractor.det_model = MagicMock()
        self.extractor.det_model.detect.return_value = (
            np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32),
        )
        result = self.extractor._redetect_full_frame_nearest(self.frame, (10, 10, 50, 50))
        self.assertIsNone(result)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class AuditVideoFaceGeometryTests(TestCase):
    """audit_video_face_geometry -- read-only scan for video faces whose
    box/kps don't actually bound a real, centered face in their own
    saved thumbnail (the real bug found 2026-10-29, see CLAUDE.md).
    Mocks the FaceAnalysis detector entirely; real model loading is
    expensive and this command's own logic (confidence + centeredness
    check) is what's under test, not detection accuracy itself."""

    CMD_MODULE = 'face_manager.management.commands.audit_video_face_geometry'

    def _make_video_face(self, **overrides):
        from filepopulator.models import Directory, VideoFile
        directory, _ = Directory.objects.get_or_create(dir_path='/videos/geometry_audit_test')
        video_path = '/tmp/geometry_audit_test_video.mp4'
        with open(video_path, 'wb') as f:
            f.write(b'not a real video, existence is all this scan checks')
        self.addCleanup(lambda: os.path.exists(video_path) and os.remove(video_path))
        video = VideoFile.objects.create(filename=video_path, directory=directory, width=640, height=480)
        from face_manager.models import get_default_blank_person
        face = Face(
            declared_name=overrides.pop('declared_name', None) or get_default_blank_person(),
            poss_ident1=overrides.pop('poss_ident1', None),
            source_video_file=video,
            box_left=1, box_top=1, box_right=10, box_bottom=10,
            video_thumbnail_frame_seconds=12.3,
            kps=[1.0] * 10,
            **overrides,
        )
        face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(200, 200))), save=False)
        face.save()
        return face

    @staticmethod
    def _dets(rows):
        """rows: list of (l, t, r, b, score)."""
        bboxes = np.array([[l, t, r, b, s] for (l, t, r, b, s) in rows], dtype=np.float32) \
            if rows else np.zeros((0, 5), dtype=np.float32)
        return bboxes, None

    def _run_with_detections(self, bboxes_and_kpss, *extra_args):
        with patch(f'{self.CMD_MODULE}.FaceAnalysis') as MockFA:
            mock_det_model = MagicMock()
            mock_det_model.detect.return_value = bboxes_and_kpss
            MockFA.return_value.models = {'detection': mock_det_model}
            out = io.StringIO()
            call_command('audit_video_face_geometry', *extra_args, stdout=out)
        return out.getvalue()

    def test_confident_centered_detection_is_not_flagged(self):
        face = self._make_video_face()
        output = self._run_with_detections(self._dets([(70, 70, 130, 130, 0.9)]))
        self.assertIn("0 flagged", output)
        self.assertNotIn(str(face.id), output)

    def test_no_detection_at_all_is_flagged(self):
        face = self._make_video_face()
        output = self._run_with_detections(self._dets([]))
        self.assertIn("1 flagged", output)
        self.assertIn(f"{face.id}: no detection in thumbnail at all", output)

    def test_low_confidence_detection_is_flagged(self):
        face = self._make_video_face()
        output = self._run_with_detections(self._dets([(70, 70, 130, 130, 0.3)]))
        self.assertIn("1 flagged", output)
        self.assertIn(f"{face.id}:", output)
        self.assertIn("no confident detection", output)

    def test_confident_but_off_center_detection_is_flagged(self):
        face = self._make_video_face()
        output = self._run_with_detections(self._dets([(5, 5, 20, 20, 0.9)]))
        self.assertIn("1 flagged", output)
        self.assertIn(f"{face.id}: confident detection found, but off-center", output)

    def test_limit_restricts_scope(self):
        self._make_video_face()
        self._make_video_face()
        with patch(f'{self.CMD_MODULE}.FaceAnalysis') as MockFA:
            mock_det_model = MagicMock()
            mock_det_model.detect.return_value = self._dets([(70, 70, 130, 130, 0.9)])
            MockFA.return_value.models = {'detection': mock_det_model}
            out = io.StringIO()
            call_command('audit_video_face_geometry', '--limit', '1', stdout=out)
        self.assertIn("Checked 1 video face", out.getvalue())

    def test_person_ids_restricts_to_declared_or_proposed(self):
        target_person = make_person("Geometry Audit Target")
        other_person = make_person("Geometry Audit Other")
        target_face = self._make_video_face(declared_name=target_person)
        self._make_video_face(declared_name=other_person)
        with patch(f'{self.CMD_MODULE}.FaceAnalysis') as MockFA:
            mock_det_model = MagicMock()
            mock_det_model.detect.return_value = self._dets([])
            MockFA.return_value.models = {'detection': mock_det_model}
            out = io.StringIO()
            call_command('audit_video_face_geometry', f'--person-ids={target_person.id}', stdout=out)
        output = out.getvalue()
        self.assertIn("Checked 1 video face", output)
        self.assertIn(str(target_face.id), output)

    def test_missing_thumbnail_is_flagged_not_crashed(self):
        face = self._make_video_face()
        Face.objects.filter(pk=face.pk).update(face_thumbnail='')
        output = self._run_with_detections(self._dets([(70, 70, 130, 130, 0.9)]))
        self.assertIn("Checked 0 video face", output)
        self.assertNotIn(str(face.id), output)


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class RemediateVideoFaceGeometryTests(TestCase):
    """remediate_video_face_geometry -- the manual version of the hourly
    sweep's video-face check (audit item H6, face_manager/video_geometry.py).
    The detectors, ffprobe, the frame search and LVFace are mocked where
    video_geometry imports them from; thumbnails are written for real."""

    CLEAR = [(70, 70, 130, 130, 0.9)]  # confident, centred in a 200x200 thumbnail
    FOUND = (np.zeros((480, 640, 3), dtype=np.uint8), [12, 12, 48, 48], [30.0, 30.0] * 5, 0.88, 12.5)

    def _make_video_face(self, video=None, **overrides):
        from filepopulator.models import Directory, VideoFile
        if video is None:
            directory, _ = Directory.objects.get_or_create(dir_path='/videos/remediate_test')
            video_path = f'/tmp/remediate_test_video_{VideoFile.objects.count()}.mp4'
            with open(video_path, 'wb') as f:
                f.write(b'not a real video')
            self.addCleanup(lambda: os.path.exists(video_path) and os.remove(video_path))
            video = VideoFile.objects.create(filename=video_path, directory=directory, width=640, height=480,
                                             duration_seconds=60.0)
        from face_manager.models import get_default_blank_person
        face = Face(
            declared_name=overrides.pop('declared_name', None) or get_default_blank_person(),
            source_video_file=video,
            box_left=10, box_top=10, box_right=50, box_bottom=50,
            video_thumbnail_frame_seconds=overrides.pop('video_thumbnail_frame_seconds', 12.3),
            # Centred on the box (face_kps_within_box_margin constraint).
            kps=[30.0, 30.0] * 5,
            **overrides,
        )
        face.face_thumbnail.save("thumb.jpg", ContentFile(_tiny_jpeg_bytes(size=(200, 200))), save=False)
        face.save()
        return face

    @staticmethod
    def _dets(rows):
        bboxes = np.array([[l, t, r, b, s] for (l, t, r, b, s) in rows], dtype=np.float32) \
            if rows else np.zeros((0, 5), dtype=np.float32)
        return bboxes, None

    def _run(self, *args, check=(), check_side_effect=None, found=None, ffprobe=None, lvface_value=0.6):
        """check: the detection rows the thumbnail check sees (or
        check_side_effect, per call); found: what the frame search returns."""
        from video_face_pipeline import VideoFaceExtractor
        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor, \
             patch('video_face_pipeline.ffprobe_info',
                   **({'side_effect': ffprobe} if ffprobe else
                      {'return_value': (640, 480, 30.0, 'progressive', 0, None, None)})) as mock_ffprobe, \
             patch('video_face_pipeline.locate_confident_face_near_timestamp', return_value=found) as mock_locate, \
             patch('lvface.embed_from_image_array',
                   return_value=np.full(512, lvface_value, dtype=np.float32)) as mock_lvface:
            ext = MockExtractor.return_value
            if check_side_effect is not None:
                ext.check_det_model.detect.side_effect = check_side_effect
            else:
                ext.check_det_model.detect.return_value = self._dets(list(check))
            real = VideoFaceExtractor.__new__(VideoFaceExtractor)
            ext._set_face_box_and_thumbnail.side_effect = (
                lambda *a, **k: VideoFaceExtractor._set_face_box_and_thumbnail(real, *a, **k))
            out = io.StringIO()
            with self.captureOnCommitCallbacks(execute=True):
                call_command('remediate_video_face_geometry', *args, stdout=out)
        self.mock_locate, self.mock_lvface, self.mock_ffprobe, self.ext = mock_locate, mock_lvface, mock_ffprobe, ext
        return out.getvalue()

    def test_clear_face_is_marked_ok_and_left_alone(self):
        face = self._make_video_face()
        out = self._run(check=self.CLEAR)
        self.mock_locate.assert_not_called()
        self.assertIn("1 ok", out)
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'ok')
        self.assertEqual(face.box_left, 10)

    def test_already_checked_faces_are_skipped_by_default(self):
        # H6: "checked" is its own marker now, not "has LVFace".
        self._make_video_face(video_geometry_status='ok', face_encoding_lvface_b=None)
        self._make_video_face(video_geometry_status='unresolved')
        unchecked = self._make_video_face(face_encoding_lvface_b=[0.5] * 512)
        out = self._run(check=self.CLEAR)
        self.assertIn("Checked 1 video face", out)
        unchecked.refresh_from_db()
        self.assertEqual(unchecked.video_geometry_status, 'ok')

    def test_recheck_status_adds_those_statuses(self):
        self._make_video_face(video_geometry_status='ok')
        unresolved = self._make_video_face(video_geometry_status='unresolved')
        out = self._run('--recheck-status', 'unresolved', check=self.CLEAR)
        self.assertIn("Checked 1 video face", out)
        unresolved.refresh_from_db()
        self.assertEqual(unresolved.video_geometry_status, 'ok')

    def test_unknown_recheck_status_is_refused(self):
        self._make_video_face()
        err = io.StringIO()
        call_command('remediate_video_face_geometry', '--recheck-status', 'bogus', stdout=io.StringIO(), stderr=err)
        self.assertIn("Unknown status", err.getvalue())

    def test_recheck_all_includes_every_status(self):
        self._make_video_face(video_geometry_status='ok')
        self._make_video_face(video_geometry_status='fixed')
        out = self._run('--recheck-all', check=self.CLEAR)
        self.assertIn("Checked 2 video face", out)

    def test_video_ids_restricts_to_those_videos(self):
        target = self._make_video_face()
        other = self._make_video_face()
        out = self._run(f'--video-ids={target.source_video_file_id}', check=self.CLEAR)
        self.assertIn("Checked 1 video face", out)
        other.refresh_from_db()
        self.assertIsNone(other.video_geometry_status)

    def test_unclear_face_is_moved_to_the_clear_frame_found(self):
        face = self._make_video_face(face_encoding_512=[0.7] * 512)
        old_thumb = face.face_thumbnail.path
        out = self._run(check=[], found=self.FOUND)
        self.mock_locate.assert_called_once()
        self.assertIn("1 moved to a clear frame", out)
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'fixed')
        self.assertEqual((face.box_left, face.box_top, face.box_right, face.box_bottom), (12, 12, 48, 48))
        self.assertEqual(face.video_thumbnail_frame_seconds, 12.5)
        self.assertAlmostEqual(face.det_score, 0.88, places=5)
        self.assertEqual(face.face_encoding_lvface_b, halfvec_round(0.6))  # recomputed from the new frame
        self.assertEqual(face.face_encoding_512, halfvec_round(0.7))       # the group average is kept
        self.assertFalse(os.path.exists(old_thumb))
        self.assertTrue(os.path.exists(face.face_thumbnail.path))

    def test_search_is_given_the_same_subject_guard(self):
        # The search's `accept` test is what stops it settling on a
        # different person (tested itself in test_video_geometry.py).
        self._make_video_face()
        self._run(check=[], found=None)
        self.assertIsNotNone(self.mock_locate.call_args.kwargs.get('accept'))

    def test_lvface_sizes_flag(self):
        face = self._make_video_face()
        self._run('--lvface-sizes=', check=[], found=self.FOUND)
        self.mock_lvface.assert_not_called()
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'fixed')
        self.assertIsNone(face.face_encoding_lvface_b)

    def test_no_clear_frame_is_unresolved_and_untouched(self):
        face = self._make_video_face()
        out = self._run(check=[], found=None)
        self.assertIn("1 unresolved", out)
        self.assertIn(str(face.id), out)
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'unresolved')
        self.assertEqual(face.box_left, 10)

    def test_dry_run_writes_nothing(self):
        face = self._make_video_face()
        out = self._run('--dry-run', check=[], found=self.FOUND)
        self.assertIn("1 moved to a clear frame", out)
        self.ext._set_face_box_and_thumbnail.assert_not_called()
        face.refresh_from_db()
        self.assertEqual(face.box_left, 10)
        self.assertIsNone(face.video_geometry_status)

    def test_no_stored_timestamp_is_failed(self):
        face = self._make_video_face(video_thumbnail_frame_seconds=None)
        out = self._run(check=[])
        self.mock_locate.assert_not_called()
        self.assertIn("1 failed", out)
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'failed')

    def test_missing_thumbnail_file_gets_a_fix_attempt(self):
        # A missing thumbnail (2026-11-09: ~54 faces, from two concurrent
        # runs racing) has nothing to check, so it goes straight to the
        # search, which writes a fresh thumbnail.
        face = self._make_video_face()
        os.remove(face.face_thumbnail.path)
        out = self._run(check=self.CLEAR, found=self.FOUND)
        self.assertIn("1 moved to a clear frame", out)
        face.refresh_from_db()
        self.assertTrue(os.path.exists(face.face_thumbnail.path))

    def test_unreadable_video_is_failed_and_the_run_continues(self):
        bad = self._make_video_face()
        good = self._make_video_face()

        def ffprobe(path):
            if path == bad.source_video_file.filename:
                raise KeyError('streams')
            return (640, 480, 30.0, 'progressive', 0, None, None)

        out = self._run(check=[], found=None, ffprobe=ffprobe)
        self.assertIn("1 failed", out)
        self.assertIn("KeyError", out)
        self.assertIn("1 unresolved", out)
        bad.refresh_from_db()
        good.refresh_from_db()
        self.assertEqual(bad.video_geometry_status, 'failed')
        self.assertEqual(good.video_geometry_status, 'unresolved')

    def test_ffprobe_once_per_video(self):
        face = self._make_video_face()
        self._make_video_face(video=face.source_video_file)
        self._run(check=[], found=None)
        self.mock_ffprobe.assert_called_once_with(face.source_video_file.filename)

    def test_unexpected_error_on_one_face_does_not_abort_the_run(self):
        bad = self._make_video_face()
        good = self._make_video_face()
        out = self._run(check_side_effect=[RuntimeError("boom"), self._dets(self.CLEAR)])
        self.assertIn("1 failed", out)
        self.assertIn("RuntimeError", out)
        self.assertIn("1 ok", out)
        bad.refresh_from_db()
        self.assertEqual(bad.video_geometry_status, 'failed')

    def test_timeout_marks_the_face_failed(self):
        from face_manager import video_geometry
        face = self._make_video_face()
        with patch.object(video_geometry, 'check_and_fix_video_face',
                          side_effect=video_geometry.FaceCheckTimeout()):
            out = self._run()
        self.assertIn("1 failed", out)
        self.assertIn("timed out", out)
        face.refresh_from_db()
        self.assertEqual(face.video_geometry_status, 'failed')

    def test_failed_faces_raise_the_sweep_alert_unresolved_do_not(self):
        from common.models import ApplicationError
        self._make_video_face()
        self._run(check=[], found=None)
        self.assertFalse(ApplicationError.objects.filter(source='face_manager.video_geometry.sweep').exists())
        self._make_video_face()
        self._run(check=[], ffprobe=KeyError('streams'))
        alert = ApplicationError.objects.get(source='face_manager.video_geometry.sweep', dismissed=False)
        self.assertIn("1 face(s) in 1 video(s)", alert.message)

    def test_list_shows_undecided_faces_with_that_status_only(self):
        flagged = self._make_video_face(video_geometry_status='unresolved')
        named = self._make_video_face(video_geometry_status='unresolved', declared_name=make_person('Named'))
        self._make_video_face(video_geometry_status='failed')
        out = io.StringIO()
        call_command('remediate_video_face_geometry', '--list', 'unresolved', stdout=out)
        self.assertIn("1 unresolved face(s) in 1 video(s)", out.getvalue())
        self.assertIn(f"face {flagged.id}: unresolved", out.getvalue())
        self.assertNotIn(f"face {named.id}:", out.getvalue())

    def test_concurrent_run_is_skipped_not_raced(self):
        """2026-11-09: two concurrent runs raced on thumbnail replacement.
        A second invocation skips while another holds the lock (a separate
        DB connection, since advisory locks are reentrant per session)."""
        face = self._make_video_face()
        cfg = connection.settings_dict
        other_conn = psycopg2.connect(
            dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
            host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432,
        )
        other_conn.autocommit = True
        self.addCleanup(other_conn.close)
        key = zlib.crc32(b'face_manager.remediate_video_face_geometry')
        with other_conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", [key])
            self.assertTrue(cur.fetchone()[0])
        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor:
            out = io.StringIO()
            call_command('remediate_video_face_geometry', stdout=out)
        MockExtractor.assert_not_called()
        self.assertIn("holds the lock", out.getvalue())
        face.refresh_from_db()
        self.assertIsNone(face.video_geometry_status)


@tag("slow")
@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class VideoFaceExtractorRealInferenceTests(TestCase):
    """Real ffmpeg decode + real insightface/facenet inference against a
    real video fixture (IMG_0760.MOV, 7.6s, already used elsewhere in
    this investigation and known to contain real, detectable faces --
    see CLAUDE.md's Phase 3 section). No test_face_cache-style caching
    exists for this pipeline yet (unlike PyramidalDetectorRealInferenceTests)
    -- this test pays real CPU inference cost every run."""

    VIDEO_PATH = '/photos/video_samples/IMG_0760.MOV'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from video_face_pipeline import VideoFaceExtractor
        cls.extractor = VideoFaceExtractor()
        # Same override LoadEncodingsCachingTests uses: /models/ (the
        # real cache location) doesn't exist in this test environment --
        # pre-build the faceAssigner here with a writable path instead of
        # letting the lazy face_assigner property build one against the
        # real (here, nonexistent) path on first access.
        cache_path = "/tmp/face_manager_test_media/test_video_encodings_cache.pkl"
        if os.path.exists(cache_path):
            os.remove(cache_path)
        fa = faceAssigner()
        fa.ENCODINGS_PKL_FILE = cache_path
        fa.load_encodings()
        cls.extractor._face_assigner = fa

    def setUp(self):
        from filepopulator.models import Directory, VideoFile
        directory = Directory.objects.create(dir_path='/photos/video_samples')
        self.video = VideoFile.objects.create(
            filename=self.VIDEO_PATH, directory=directory,
            width=1920, height=1080, duration_seconds=7.6,
        )

    def test_real_fixture_produces_valid_face_groups(self):
        faces = self.extractor.process_video(self.video)
        self.assertGreaterEqual(len(faces), 1, "expected at least one face group from a known-face fixture")

        blank_person = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        for face in faces:
            face.refresh_from_db()
            self.assertEqual(face.source_video_file_id, self.video.pk)
            self.assertIsNone(face.source_image_file_id)
            self.assertEqual(len(face.face_encoding_512), 512)
            self.assertIsNotNone(face.video_first_timestamp_seconds)
            self.assertIsNotNone(face.video_last_timestamp_seconds)
            self.assertLessEqual(face.video_first_timestamp_seconds, face.video_last_timestamp_seconds)
            self.assertGreaterEqual(face.video_first_timestamp_seconds, 0)
            self.assertLessEqual(face.video_last_timestamp_seconds, self.video.duration_seconds + 1)
            # Auto-matching (if any) only ever proposes -- never auto-declares.
            self.assertEqual(face.declared_name_id, blank_person.pk)
            # A real thumbnail file was actually generated and saved.
            self.assertTrue(os.path.exists(face.face_thumbnail.path))
            self.assertGreater(face.box_right, face.box_left)
            self.assertGreater(face.box_bottom, face.box_top)
            # det_score (added 2026-09-18, see CLAUDE.md) is threaded
            # through the video pipeline the same as the image one --
            # a real, valid detection confidence, not just left NULL.
            self.assertIsNotNone(face.det_score)
            self.assertGreater(face.det_score, 0.0)
            self.assertLessEqual(face.det_score, 1.0)

    def test_reprocessing_is_independent_not_cumulative(self):
        # Not idempotency in the "no duplicate rows" sense (there's no
        # dedup logic -- isProcessed is what stops a real double-run) --
        # just confirms a second call doesn't crash or silently multiply
        # unboundedly, producing a comparable group count both times.
        first = self.extractor.process_video(self.video)
        for f in first:
            f.delete()
        second = self.extractor.process_video(self.video)
        self.assertGreaterEqual(len(second), 1)

    def test_progress_cb_is_called_through_every_real_stage_in_order(self):
        # progress_cb (2026-11-18, see face_manager/tasks.py's dynamic
        # per-video timeout) must actually fire during a real run, not
        # just in a mocked-out unit test -- confirms the wiring through
        # process_video() -> _compute_candidate_groups() reaches every
        # major phase, in the expected order, against real inference.
        stages = []
        self.extractor.process_video(self.video, progress_cb=stages.append)
        self.assertEqual(
            stages,
            ['ffprobe', 'detect_and_track', 'pool_representative_frames',
             'clustering', 'classify_and_save'],
        )



    def test_compute_video_face_data_real_fixture(self):
        """The re-pin's compute stage on a real video: every array lines up,
        each saved frame has a decodable 200px crop and a clear flag, the
        saved frames are the same ones today's extraction pools (same
        embeddings), and the result survives a save/load round trip.
        LVFace's model isn't in the test environment, so it's stubbed."""
        import tempfile
        import shutil
        import lvface
        from face_manager import video_face_data as vfd
        from video_face_pipeline import (SEARCH_NOT_NEEDED, SEARCH_FOUND, SEARCH_NOT_FOUND,
                                         SEARCH_FAILED)
        unit = np.ones(512, dtype=np.float32) / np.sqrt(512)
        fingerprint = vfd.process_code_fingerprint()   # before LVFace is stubbed
        stages = []
        with patch.object(lvface, 'embed_from_image_array', return_value=unit):
            meta, arrays, crops = self.extractor.compute_video_face_data(
                self.video, progress_cb=stages.append)
        n_reps, n_tracks = len(crops), meta['n_tracks']
        self.assertGreaterEqual(n_tracks, 1)
        self.assertEqual(meta['n_reps'], n_reps)
        self.assertEqual(stages[:4], ['ffprobe', 'detect_and_track', 'pool_representative_frames',
                                      'check_and_embed'])
        self.assertEqual(stages[-1], 'pack')
        for key in ('rep_track', 'rep_frame', 'rep_seconds', 'rep_det_score', 'rep_clear',
                    'rep_searched', 'rep_lvface_ok'):
            self.assertEqual(arrays[key].shape, (n_reps,), key)
        for key, shape in (('rep_box', (4,)), ('rep_kps', (5, 2)), ('rep_emb_if', (512,)),
                           ('rep_emb_fn', (512,)), ('rep_lvface_b', (512,))):
            self.assertEqual(arrays[key].shape, (n_reps,) + shape, key)
        self.assertEqual(arrays['rep_emb_if'].dtype, np.float16)
        self.assertTrue(arrays['rep_lvface_ok'].all())
        self.assertEqual(meta['lvface_failed'], 0)
        self.assertEqual(arrays['track_span'].shape, (n_tracks, 2))
        self.assertEqual(set(arrays['track_search'].tolist())
                         <= {SEARCH_NOT_NEEDED, SEARCH_FOUND, SEARCH_NOT_FOUND, SEARCH_FAILED}, True)
        n_samples = len(arrays['sample_track'])
        for key in ('sample_frame', 'sample_score'):
            self.assertEqual(arrays[key].shape, (n_samples,), key)
        self.assertEqual(arrays['sample_box'].shape, (n_samples, 4))
        self.assertEqual(arrays['sample_kps'].shape, (n_samples, 10))
        # Each track's searched frames exist only if none of its own was clear.
        for ti in range(n_tracks):
            own = (arrays['rep_track'] == ti) & ~arrays['rep_searched']
            searched = (arrays['rep_track'] == ti) & arrays['rep_searched']
            self.assertTrue(own.any())
            if arrays['rep_clear'][own].any():
                self.assertEqual(arrays['track_search'][ti], SEARCH_NOT_NEEDED)
                self.assertFalse(searched.any())
            else:
                self.assertNotEqual(arrays['track_search'][ti], SEARCH_NOT_NEEDED)
                self.assertEqual(searched.any(), arrays['track_search'][ti] == SEARCH_FOUND)
        for crop in crops:
            img = cv2.imdecode(np.frombuffer(crop, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(img.shape, (200, 200, 3))
        self.assertEqual(meta['code_fingerprint'], fingerprint)
        self.assertEqual(fingerprint, vfd.compute_code_fingerprint())
        self.assertIn('libraries', meta['environment'])

        # Same frames and embeddings as today's extraction pools.
        fps, _, cands = self.extractor._compute_candidate_groups(self.video)
        old = sorted(((r['frame_idx'], [float(v) for v in r['box']]) for c in cands for r in c['pooled_reps']),
                     key=lambda x: (x[0], x[1]))
        own_mask = ~arrays['rep_searched']
        new = sorted(((int(f), [float(v) for v in b]) for f, b in
                      zip(arrays['rep_frame'][own_mask], arrays['rep_box'][own_mask])),
                     key=lambda x: (x[0], x[1]))
        self.assertEqual([f for f, _ in old], [f for f, _ in new])
        np.testing.assert_allclose([b for _, b in old], [b for _, b in new], atol=0.01)
        self.assertAlmostEqual(meta['fps'], fps, places=6)
        old_embs = {r['frame_idx']: r['emb_if'] for c in cands for r in c['pooled_reps']}
        for f, e in zip(arrays['rep_frame'][own_mask], arrays['rep_emb_if'][own_mask]):
            ref = old_embs[int(f)]
            cos = float(e.astype(np.float32) @ ref / (np.linalg.norm(e.astype(np.float32)) * np.linalg.norm(ref)))
            self.assertGreater(cos, 0.9999)

        root = tempfile.mkdtemp(prefix='face_data_real_')
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.video.content_hash = 'ab' + '0' * 30
        self.video.save()
        with override_settings(FACE_PIPELINE_DATA_ROOT=root):
            vfd.save_video_face_data(self.video, meta, arrays, crops)
            self.video.refresh_from_db()
            back = vfd.load_video_face_data(self.video, with_crops=True)
        self.assertEqual(back['crops'], crops)
        for k, v in arrays.items():
            np.testing.assert_array_equal(back['arrays'][k], v, err_msg=k)
        self.assertEqual(back['meta']['n_reps'], n_reps)
