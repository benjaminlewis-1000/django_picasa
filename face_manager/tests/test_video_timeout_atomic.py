"""Audit item S1 (2026-12-22): a video that times out partway through
saving its faces must not leave them behind, or the retry creates a
second copy. Plus the cleanup command for copies made before the fix.

Run with: manage.py test face_manager.tests.test_video_timeout_atomic
"""
import io
import os
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
from django.core.files.base import ContentFile
from django.core.management import call_command
from django.test import TestCase, override_settings

from face_manager.models import Face, get_default_blank_person
from face_manager.tests import _tiny_jpeg_bytes, make_person
from face_manager.video_timeout import VideoProcessingTimeout
from filepopulator.models import Directory, VideoFile

MEDIA = "/tmp/face_manager_test_media"


def _video(name='a'):
    directory, _ = Directory.objects.get_or_create(dir_path='/videos/s1_test')
    return VideoFile.objects.create(
        filename=f'/videos/s1_test/{name}.mp4', directory=directory,
        width=640, height=480, duration_seconds=60, isProcessed=False,
    )


def _candidate(i):
    box = [20 + 100 * i, 20, 80 + 100 * i, 80]
    cx, cy = (box[0] + box[2]) / 2, 50.0
    rep = {'frame_idx': 0, 'box': box, 'kps': [[cx, cy]] * 5, 'det_score': 0.9}
    return {
        'provisional': rep, 'pooled_reps': [rep],
        'centroid': np.full(512, 0.1 * (i + 1)), 'first_sample': 0, 'last_sample': 30,
    }


@override_settings(MEDIA_ROOT=MEDIA)
class ProcessVideoAllOrNothingTests(TestCase):
    """VideoFaceExtractor.process_video() with detection mocked out: the
    save stage runs for real, so faces and thumbnail files are real."""

    def setUp(self):
        from video_face_pipeline import VideoFaceExtractor
        self.video = _video()
        self.extractor = VideoFaceExtractor.__new__(VideoFaceExtractor)
        self.extractor._face_assigner = MagicMock()
        self.extractor._written_thumbnail_names = None
        self.extractor.blank_face_person = get_default_blank_person()
        # The clear-thumbnail check (face_manager/video_geometry.py) sees a
        # confident face centred in every thumbnail.
        self.extractor.check_det_model = MagicMock()
        self.extractor.check_det_model.detect.return_value = (
            np.array([[70, 70, 130, 130, 0.9]], dtype=np.float32), None)
        frames = [np.full((480, 640, 3), 100, dtype=np.uint8)]
        self.candidates = [_candidate(i) for i in range(3)]
        patcher = patch.object(
            VideoFaceExtractor, '_compute_candidate_groups',
            return_value=(30.0, frames, self.candidates),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_video_that_already_has_faces_is_refused(self):
        # H7: extracting a video again without clearing its faces added a
        # second set of them.
        from video_face_pipeline import VideoAlreadyHasFaces
        self.extractor.process_video(self.video)
        with self.assertRaises(VideoAlreadyHasFaces):
            self.extractor.process_video(self.video)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 3)

    def test_a_video_with_no_faces_reports_none_flagged(self):
        # flagged_face_ids is reset before the early return, so the task
        # can't re-raise the previous video's alert for this one.
        from video_face_pipeline import VideoFaceExtractor
        self.extractor.flagged_face_ids = [999]
        with patch.object(VideoFaceExtractor, '_compute_candidate_groups', return_value=(30.0, [], [])):
            self.assertEqual(self.extractor.process_video(self.video), [])
        self.assertEqual(self.extractor.flagged_face_ids, [])

    def test_success_saves_every_face(self):
        faces = self.extractor.process_video(self.video)
        self.assertEqual(len(faces), 3)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 3)
        for f in faces:
            self.assertTrue(os.path.exists(f.face_thumbnail.path))

    def test_timeout_partway_leaves_no_faces_and_no_thumbnail_files(self):
        from video_face_pipeline import VideoFaceExtractor
        written = []
        real_discard = VideoFaceExtractor.discard_unreferenced_thumbnails

        def discard_and_record(self_):
            written.extend(self_._written_thumbnail_names or [])
            return real_discard(self_)

        calls = {'n': 0}

        def classify(face, *args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 2:  # the first face is already saved by now
                raise VideoProcessingTimeout("budget exceeded")

        with patch.object(type(self.extractor), '_classify_and_pick_thumbnail', side_effect=classify), \
             patch.object(VideoFaceExtractor, 'discard_unreferenced_thumbnails', autospec=True,
                          side_effect=discard_and_record):
            with self.assertRaises(VideoProcessingTimeout):
                self.extractor.process_video(self.video)

        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 0)
        self.assertGreaterEqual(len(written), 2)  # thumbnails really were written...
        storage = Face._meta.get_field('face_thumbnail').storage
        for name in written:
            self.assertFalse(os.path.exists(storage.path(name)), name)  # ...and are gone

    def test_timeout_during_a_faces_save_is_not_swallowed_as_a_bad_candidate(self):
        # Each candidate's save has its own "skip a bad candidate" handler;
        # a timeout raised in there must still end the video.
        from video_face_pipeline import VideoFaceExtractor
        real = VideoFaceExtractor._set_face_box_and_thumbnail
        calls = {'n': 0}

        def set_box(self_, *args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 2:
                raise VideoProcessingTimeout("budget exceeded")
            return real(self_, *args, **kwargs)

        with patch.object(VideoFaceExtractor, '_set_face_box_and_thumbnail', autospec=True, side_effect=set_box), \
             patch.object(VideoFaceExtractor, '_classify_and_pick_thumbnail'):
            with self.assertRaises(VideoProcessingTimeout):
                self.extractor.process_video(self.video)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 0)

    def test_an_ordinary_bad_candidate_is_still_just_skipped(self):
        from video_face_pipeline import VideoFaceExtractor
        real = VideoFaceExtractor._set_face_box_and_thumbnail
        calls = {'n': 0}

        def set_box(self_, *args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 2:
                raise ValueError("odd box")
            return real(self_, *args, **kwargs)

        with patch.object(VideoFaceExtractor, '_set_face_box_and_thumbnail', autospec=True, side_effect=set_box), \
             patch.object(VideoFaceExtractor, '_classify_and_pick_thumbnail'):
            faces = self.extractor.process_video(self.video)
        self.assertEqual(len(faces), 2)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 2)


class ProcessVideoFacesRetryTests(TestCase):
    """process_video_faces() end to end with the extractor mocked: the
    mock's process_video creates a real Face row, then (first run) times
    out -- exactly what used to leave a copy behind."""

    def setUp(self):
        self.video = _video('retry')
        self.person = make_person("Anyone")

    def _make_face(self):
        face = Face(
            declared_name=get_default_blank_person(), source_video_file=self.video,
            box_left=10, box_top=10, box_right=50, box_bottom=50, kps=[30.0, 30.0] * 5,
            video_first_timestamp_seconds=1.0, video_last_timestamp_seconds=2.0,
            video_thumbnail_frame_seconds=1.5,
        )
        face.face_thumbnail.save("s1.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        face.save()
        return face

    @override_settings(MEDIA_ROOT=MEDIA)
    def test_a_timed_out_attempt_leaves_nothing_and_the_retry_makes_one_set(self):
        from face_manager.tasks import process_video_faces

        def times_out(video, **kwargs):
            self._make_face()
            raise VideoProcessingTimeout("budget exceeded")

        def succeeds(video, **kwargs):
            return [self._make_face()]

        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor:
            MockExtractor.return_value.process_video.side_effect = times_out
            process_video_faces()
        self.video.refresh_from_db()
        self.assertFalse(self.video.isProcessed)
        self.assertEqual(self.video.face_extraction_timeout_count, 1)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 0)

        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor:
            MockExtractor.return_value.process_video.side_effect = succeeds
            process_video_faces()
        self.video.refresh_from_db()
        self.assertTrue(self.video.isProcessed)
        self.assertEqual(self.video.face_extraction_timeout_count, 0)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 1)

    def test_classifier_is_loaded_before_the_per_video_timer_starts(self):
        from face_manager.tasks import process_video_faces
        order = []
        real_setitimer = __import__('signal').setitimer

        def record_setitimer(which, seconds, interval=0.0):
            if seconds:
                order.append('timer armed')
            return real_setitimer(which, 0, 0)  # never actually fire in a test

        with patch('video_face_pipeline.VideoFaceExtractor') as MockExtractor, \
             patch('face_manager.tasks.signal.setitimer', side_effect=record_setitimer):
            type(MockExtractor.return_value).face_assigner = PropertyMock(
                side_effect=lambda: order.append('classifier loaded'),
            )
            MockExtractor.return_value.process_video.return_value = []
            process_video_faces()
        self.assertEqual(order[:2], ['classifier loaded', 'timer armed'])


@override_settings(MEDIA_ROOT=MEDIA)
class DedupeVideoFaceCopiesTests(TestCase):

    def setUp(self):
        self.video = _video('dedupe')
        self.nathaniel = make_person("Nathaniel")
        self.other = make_person("Someone Else")

    def _copy(self, declared_name=None, box_left=10, embedding=0.5, validated=False, rejected=None,
              at=1.5, first=1.0, last=2.0, video=None):
        face = Face(
            declared_name=declared_name or get_default_blank_person(), source_video_file=video or self.video,
            box_left=box_left, box_top=10, box_right=box_left + 40, box_bottom=50,
            kps=[box_left + 20.0, 30.0] * 5,
            video_first_timestamp_seconds=first, video_last_timestamp_seconds=last,
            video_thumbnail_frame_seconds=at, validated=validated, rejected_fields=rejected,
        )
        face.set_embedding('face_encoding_512', embedding if isinstance(embedding, list) else [embedding] * 512)
        face.face_thumbnail.save("copy.jpg", ContentFile(_tiny_jpeg_bytes(size=(30, 30))), save=False)
        face.save()
        return face

    def _run(self, *args):
        out = io.StringIO()
        call_command('dedupe_video_face_copies', *args, stdout=out)
        return out.getvalue()

    def test_keeps_the_tagged_copy_and_deletes_the_rest_with_their_files(self):
        blank = self._copy(rejected=[self.other.id])
        tagged = self._copy(declared_name=self.nathaniel, validated=True)
        blank_thumb = blank.face_thumbnail.path

        self._run('--yes')

        self.assertTrue(Face.objects.filter(pk=tagged.pk).exists())
        self.assertFalse(Face.objects.filter(pk=blank.pk).exists())
        self.assertFalse(os.path.exists(blank_thumb))
        tagged.refresh_from_db()
        self.assertEqual(tagged.rejected_fields, [self.other.id])  # rejection carried over

    def test_dry_run_deletes_nothing(self):
        self._copy()
        self._copy()
        out = self._run('--dry-run')
        self.assertIn('1 to collapse (1 copies to delete)', out)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 2)

    def test_copies_tagged_to_different_people_are_left_alone(self):
        self._copy(declared_name=self.nathaniel)
        self._copy(declared_name=self.other)
        out = self._run('--yes')
        self.assertIn('tagged to different people', out)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 2)

    def test_same_box_but_different_embedding_is_left_alone(self):
        self._copy(embedding=0.5)
        f = self._copy(embedding=0.5)
        Face.objects.filter(pk=f.pk).update(face_encoding_512=[0.5] * 256 + [-0.5] * 256)
        out = self._run('--yes')
        self.assertIn("embeddings differ", out)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 2)

    def _ignore(self):
        from face_manager.models import Person
        return Person.objects.get(person_name='.ignore')

    def _without_embedding(self, face):
        Face.objects.filter(pk=face.pk).update(face_encoding_512=None)
        return face

    def test_copies_all_named_the_same_merge_even_if_embeddings_differ(self):
        self._copy(declared_name=self.nathaniel, embedding=0.5)
        f = self._copy(declared_name=self.nathaniel, embedding=0.5)
        Face.objects.filter(pk=f.pk).update(face_encoding_512=[0.5] * 256 + [-0.5] * 256)
        self._run('--yes')
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 1)

    def test_an_unreviewed_copy_that_looks_different_still_holds_a_named_set_back(self):
        self._copy(declared_name=self.nathaniel, embedding=0.5)
        f = self._copy(embedding=0.5)
        Face.objects.filter(pk=f.pk).update(face_encoding_512=[0.5] * 256 + [-0.5] * 256)
        out = self._run('--yes')
        self.assertIn('embeddings differ', out)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 2)

    def test_an_ignore_decision_beats_an_unreviewed_copy(self):
        unreviewed = self._copy()  # created first: lowest id alone would keep it
        ignored = self._without_embedding(self._copy(declared_name=self._ignore()))
        self._run('--yes')
        self.assertTrue(Face.objects.filter(pk=ignored.pk).exists())
        self.assertFalse(Face.objects.filter(pk=unreviewed.pk).exists())

    def test_a_name_and_an_ignore_on_copies_is_left_for_a_human(self):
        # Conflicting decisions; the user decides (2026-12-23).
        ignored = self._without_embedding(self._copy(declared_name=self._ignore(), validated=True))
        tagged = self._copy(declared_name=self.nathaniel)
        out = self._run('--yes')
        self.assertIn('named Nathaniel on one copy and ignored on another', out)
        self.assertTrue(Face.objects.filter(pk=tagged.pk).exists())
        self.assertTrue(Face.objects.filter(pk=ignored.pk).exists())

    def test_once_the_copies_agree_they_merge(self):
        ignored = self._without_embedding(self._copy(declared_name=self._ignore()))
        tagged = self._copy(declared_name=self.nathaniel)
        Face.objects.filter(pk=ignored.pk).update(declared_name=self.nathaniel)  # someone decided
        self._run('--yes')
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 1)

    def test_ignored_copies_without_embeddings_still_collapse(self):
        a = self._without_embedding(self._copy(declared_name=self._ignore()))
        self._without_embedding(self._copy(declared_name=self._ignore()))
        self._run('--yes')
        self.assertEqual(list(Face.objects.filter(source_video_file=self.video).values_list('id', flat=True)), [a.id])

    def test_faces_that_are_not_copies_are_untouched(self):
        self._copy(box_left=10, at=1.5)
        self._copy(box_left=10, at=1.6)      # a different frame
        self._copy(box_left=100, at=1.5)     # a different face in the same frame
        self._copy(box_left=10, at=1.5, video=_video('dedupe_other'))  # another video
        out = self._run('--yes')
        self.assertIn('0 group(s)', out)
        self.assertEqual(Face.objects.count(), 4)

    def test_near_copies_collapse_and_the_survivor_covers_both_spans(self):
        # H7: same frame, overlapping (not identical) box, different spans
        # -- a brief second track snapped onto the face, or a second run.
        long = self._copy(box_left=10, at=1.50, first=0.5, last=52.0)
        brief = self._copy(declared_name=self.nathaniel, box_left=14, at=1.52, first=1.0, last=1.6)
        self._run('--yes')
        self.assertFalse(Face.objects.filter(pk=long.pk).exists())
        brief.refresh_from_db()
        self.assertEqual((brief.video_first_timestamp_seconds, brief.video_last_timestamp_seconds), (0.5, 52.0))

    def test_same_person_embeddings_need_not_be_identical(self):
        # Two groups' averages of the same face differ a little.
        a = [0.5] * 512
        b = [0.5] * 448 + [0.2] * 64
        self._copy(embedding=a)
        self._copy(embedding=b, box_left=12)
        self._run('--yes')
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 1)

    def test_copies_chain_into_one_set(self):
        # 1.50 ~ 1.54 ~ 1.58: each pair within 0.05 s of the next.
        for at in (1.50, 1.54, 1.58):
            self._copy(at=at)
        out = self._run('--yes')
        self.assertIn('1 group(s)', out)
        self.assertEqual(Face.objects.filter(source_video_file=self.video).count(), 1)
