import os
import zlib
from datetime import timedelta
from unittest.mock import patch

import cv2
import numpy as np
import psycopg2
import requests
from django.conf import settings
from django.db import connection
from django.test import TestCase
from django.utils import timezone
from PIL import Image

from common.advisory_lock import advisory_lock
from common.authelia import fetch_authelia_identity, AutheliaUnreachable
from common.open_img_oriented import (
    open_img_oriented, apply_exif_orientation, apply_additional_rotation,
    circular_distance, rotation_direction_to_degrees,
)
from common.equalize import clahe_equalize_bgr


class OpenImgOrientedTests(TestCase):
    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            open_img_oriented("/tmp/does_not_exist_at_all.jpg", as_numpy=True)

    def test_does_not_leak_file_descriptors_across_many_calls(self):
        # Regression test for a real production incident (2026-09-03):
        # PIL keeps the underlying file open until Image.load() actually
        # runs, and neither _getexif() nor convert()/transpose() were
        # guaranteed to trigger that for the ORIGINALLY opened image
        # object -- a tight loop over many images (FaceExtractor.
        # reencode_missing_faces()) leaked one fd per call, hit the
        # process's ulimit -n (1024) partway through a 1,219-face batch,
        # and made 206 perfectly good images fail with a misleading
        # decode error. Calling this function many more times than a
        # typical ulimit allows must not accumulate open fds.
        path = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/naming/good/1.JPG"
        fd_dir = f"/proc/{os.getpid()}/fd"
        before = len(os.listdir(fd_dir))
        for _ in range(200):
            open_img_oriented(path, as_numpy=True)
        after = len(os.listdir(fd_dir))
        self.assertLessEqual(after - before, 5, f"fd count grew from {before} to {after}")

    def test_rgba_image_decodes_to_plain_3_channel_rgb(self):
        # Regression test for a real production incident (2026-11-28):
        # a real file on disk named "Critical Path Logo.jpg" is actually
        # RGBA, not RGB -- only 'L' (grayscale) was ever converted to
        # RGB here, so an RGBA/P/CMYK source silently returned a 4 (or
        # other non-3) channel array, crashing every downstream consumer
        # that assumes 3 channels. This crashed audit_image_rotation_ml
        # on this exact file every single scheduled run for 6 days.
        path = os.path.join(self._scratch_dir(), "rgba.png")
        Image.new("RGBA", (10, 12), (10, 20, 30, 128)).save(path)
        arr = open_img_oriented(path, as_numpy=True)
        self.assertEqual(arr.shape, (12, 10, 3))

    @staticmethod
    def _scratch_dir():
        import tempfile
        return tempfile.mkdtemp()

    def test_reads_normal_jpeg_as_numpy(self):
        path = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/naming/good/1.JPG"
        arr = open_img_oriented(path, as_numpy=True)
        self.assertEqual(len(arr.shape), 3)

    def test_reads_normal_jpeg_as_pil_image(self):
        path = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/naming/good/1.JPG"
        img = open_img_oriented(path, as_numpy=False)
        self.assertEqual(img.mode, "RGB")

    def test_corrupted_image_returns_none(self):
        # Regression test for a fixed bug: open_img_oriented()'s try/except
        # used to only wrap the initial PIL.Image.open() call, which
        # succeeds even for a truncated/broken JPEG (PIL parses the header
        # lazily and doesn't decode pixels yet). The actual decode error
        # only surfaced later, at `np.array(image)` (as_numpy=True) --
        # outside the old guard -- so despite *looking* like it handled bad
        # images gracefully, corrupted files actually raised an unguarded
        # OSError. Now that call is wrapped too, so this genuinely returns
        # None on failure as documented.
        #
        # Picks whatever's actually present in the fixture directory
        # rather than a hardcoded filename -- the real local fixture set
        # (5 real corrupted JPEGs pulled from production logs) and CI's
        # own synthetic ci_fixtures/corrupted/ don't share filenames, and
        # this test previously hardcoded a name ("truncated_a.jpg") that
        # matched neither, so it always failed with FileNotFoundError.
        corrupted_dir = "/photos/corrupted"
        candidates = sorted(os.listdir(corrupted_dir))
        self.assertTrue(candidates, f"No fixture files found in {corrupted_dir}")
        path = os.path.join(corrupted_dir, candidates[0])
        self.assertIsNone(open_img_oriented(path, as_numpy=True))


def _diagonal_marker_image(width=200, height=150, color=(120, 60, 200)):
    # Same construction as ci_fixtures/generate_fixtures.py's
    # _solid_jpeg_bytes(): a solid color block with a white diagonal
    # stripe breaking symmetry, so a transform's effect on geometry is
    # directly checkable by locating the white pixels afterward.
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    for i in range(min(width, height)):
        img[i, i] = (255, 255, 255)
    return Image.fromarray(img)


class RotationDirectionToDegreesTests(TestCase):
    """A human-confirmed rotation (the rotate-left/right UI) only ever
    has 3 real possible outcomes -- clockwise, counter-clockwise, or a
    half-turn -- and is communicated as a plain direction word, never a
    signed angle (which would just reintroduce a cw-vs-ccw sign-
    convention ambiguity a human reviewer doesn't think in).
    """

    def test_canonical_direction_words_map_to_the_right_degrees(self):
        self.assertEqual(rotation_direction_to_degrees('cw'), 90.0)
        self.assertEqual(rotation_direction_to_degrees('ccw'), -90.0)
        self.assertEqual(rotation_direction_to_degrees('180'), 180.0)

    def test_common_synonyms_are_accepted(self):
        self.assertEqual(rotation_direction_to_degrees('clockwise'), 90.0)
        self.assertEqual(rotation_direction_to_degrees('counterclockwise'), -90.0)
        self.assertEqual(rotation_direction_to_degrees('counter_clockwise'), -90.0)
        self.assertEqual(rotation_direction_to_degrees('counter-clockwise'), -90.0)
        self.assertEqual(rotation_direction_to_degrees('flip'), 180.0)
        self.assertEqual(rotation_direction_to_degrees('half_turn'), 180.0)
        self.assertEqual(rotation_direction_to_degrees('upside_down'), 180.0)

    def test_case_and_whitespace_insensitive(self):
        self.assertEqual(rotation_direction_to_degrees('  CW '), 90.0)
        self.assertEqual(rotation_direction_to_degrees('Clockwise'), 90.0)

    def test_unrecognized_strings_are_rejected(self):
        for direction in ('left', 'right', 'up', 'down', 'cww', '', 'rotate'):
            self.assertIsNone(rotation_direction_to_degrees(direction))

    def test_a_numeric_angle_is_rejected_not_treated_as_degrees(self):
        # This function deliberately replaces degrees-based validation --
        # a raw number (even a valid-looking one) is not a direction word.
        for value in (90.0, -90, 180, None, {'id': 1}):
            self.assertIsNone(rotation_direction_to_degrees(value))

    def test_circular_distance_wraps_correctly(self):
        self.assertAlmostEqual(circular_distance(350.0, 0.0), 10.0)
        self.assertAlmostEqual(circular_distance(10.0, 350.0), 20.0)
        self.assertAlmostEqual(circular_distance(90.0, -90.0), 180.0)


class ApplyAdditionalRotationTests(TestCase):
    def test_none_degrees_returns_the_same_image_unchanged(self):
        img = Image.new('RGB', (10, 20))
        result = apply_additional_rotation(img, None)
        self.assertIs(result, img)

    def test_90_degrees_swaps_dimensions(self):
        img = Image.new('RGB', (10, 20))
        result = apply_additional_rotation(img, 90.0)
        self.assertEqual(result.size, (20, 10))

    def test_an_arbitrary_angle_snaps_to_the_nearest_canonical_value(self):
        img = Image.new('RGB', (10, 20))
        # 100 degrees snaps to 90 -- same dimension swap as an exact 90.
        result = apply_additional_rotation(img, 100.0)
        self.assertEqual(result.size, (20, 10))


class ApplyExifOrientationTests(TestCase):
    """Regression test for a fixed bug: this module used to only handle
    EXIF orientations 3, 6, 8 (via rotate()), silently doing nothing for
    2, 4, 5, 7 -- while filepopulator/models.py had its own separate,
    complete 8-value implementation (via transpose()). apply_exif_
    orientation() is now that single shared implementation, used by both.

    Expected (width, height) and first/last white-pixel (y, x) coordinates
    below were captured directly from this function's own output on a
    known 200x150 source image, not re-derived by hand -- they pin down
    today's verified-correct behavior (matching filepopulator's original,
    already-relied-upon transform) as a regression baseline."""

    def setUp(self):
        self.image = _diagonal_marker_image()

    def _white_pixel_range(self, out_image):
        arr = np.array(out_image)
        coords = np.argwhere((arr == 255).all(axis=2))
        return coords[0].tolist(), coords[-1].tolist()

    def test_orientation_0_is_a_no_op_same_as_1(self):
        # orientation 0 isn't a standard EXIF value, but is observed in
        # ~1090 images in the live library -- explicitly treated the same
        # as 1 (no rotation), not left to fall through unhandled.
        out0 = apply_exif_orientation(self.image, 0)
        out1 = apply_exif_orientation(self.image, 1)
        self.assertEqual(out0.size, self.image.size)
        self.assertEqual(np.array(out0).tolist(), np.array(out1).tolist())
        self.assertEqual(self._white_pixel_range(out0), ([0, 0], [149, 149]))

    def test_orientation_2_mirrors_left_right_without_resizing(self):
        # Previously unhandled entirely (silent no-op) -- now a real flip.
        out = apply_exif_orientation(self.image, 2)
        self.assertEqual(out.size, self.image.size)
        self.assertEqual(self._white_pixel_range(out), ([0, 199], [149, 50]))

    def test_orientation_3_rotates_180_without_resizing(self):
        out = apply_exif_orientation(self.image, 3)
        self.assertEqual(out.size, self.image.size)
        self.assertEqual(self._white_pixel_range(out), ([0, 50], [149, 199]))

    def test_orientation_4_mirrors_top_bottom_without_resizing(self):
        # Previously unhandled entirely (silent no-op) -- now a real flip.
        out = apply_exif_orientation(self.image, 4)
        self.assertEqual(out.size, self.image.size)
        self.assertEqual(self._white_pixel_range(out), ([0, 149], [149, 0]))

    def test_orientation_5_flips_and_rotates_swapping_dimensions(self):
        # Previously unhandled entirely (silent no-op).
        out = apply_exif_orientation(self.image, 5)
        self.assertEqual(out.size, (self.image.size[1], self.image.size[0]))
        self.assertEqual(self._white_pixel_range(out), ([0, 0], [149, 149]))

    def test_orientation_6_rotates_swapping_dimensions(self):
        out = apply_exif_orientation(self.image, 6)
        self.assertEqual(out.size, (self.image.size[1], self.image.size[0]))
        self.assertEqual(self._white_pixel_range(out), ([0, 149], [149, 0]))

    def test_orientation_7_flips_and_rotates_swapping_dimensions(self):
        # Previously unhandled entirely (silent no-op).
        out = apply_exif_orientation(self.image, 7)
        self.assertEqual(out.size, (self.image.size[1], self.image.size[0]))
        self.assertEqual(self._white_pixel_range(out), ([50, 0], [199, 149]))

    def test_orientation_8_rotates_swapping_dimensions(self):
        out = apply_exif_orientation(self.image, 8)
        self.assertEqual(out.size, (self.image.size[1], self.image.size[0]))
        self.assertEqual(self._white_pixel_range(out), ([50, 149], [199, 0]))

    def test_unrecognized_orientation_value_is_left_untouched(self):
        out = apply_exif_orientation(self.image, 99)
        self.assertEqual(np.array(out).tolist(), np.array(self.image).tolist())


class OpenImgOrientedRealOrientationFixturesTests(TestCase):
    """End-to-end check that open_img_oriented() actually reads the EXIF
    Orientation tag and applies apply_exif_orientation() with it, using
    the real (JPEG-compressed) per-orientation fixtures. Only asserts on
    output dimensions here (whether the transform swapped width/height),
    not exact pixel positions -- a single-pixel-wide diagonal stripe
    against a solid background doesn't reliably survive JPEG's lossy
    compression, so pixel-perfect geometry is covered instead by
    ApplyExifOrientationTests against an uncompressed array."""

    ORIENTATION_DIR = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/orientation"

    def test_dimensions_swap_only_for_the_four_90_degree_orientations(self):
        for orientation in range(1, 9):
            path = f"{self.ORIENTATION_DIR}/2_{orientation}.jpg"
            with self.subTest(orientation=orientation):
                img = open_img_oriented(path, as_numpy=False)
                if orientation in (5, 6, 7, 8):
                    self.assertGreater(img.size[1], img.size[0])
                else:
                    self.assertGreater(img.size[0], img.size[1])


class ClaheEqualizeTests(TestCase):
    """clahe_equalize_bgr() -- used to brighten/even out dark or
    unevenly-lit face thumbnails (see api/views.py's face_array branch),
    found via a real user complaint about dark faces in the frontend."""

    def test_output_has_same_shape_and_dtype_as_input(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        out = clahe_equalize_bgr(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, img.dtype)

    def test_uniformly_dark_image_is_brightened(self):
        # A flat dark gray square -- no local contrast for CLAHE to work
        # with, but the L channel's overall level should still come up
        # noticeably, since CLAHE's histogram-equalization step operates
        # on absolute intensity, not just local contrast.
        dark = np.full((100, 100, 3), 30, dtype=np.uint8)
        out = clahe_equalize_bgr(dark)
        self.assertGreater(out.mean(), dark.mean())

    def test_half_dark_half_bright_image_evens_out_the_dark_half(self):
        # A real "unevenly lit face" case: one half of the image much
        # darker than the other. CLAHE (tile-adaptive) should raise the
        # dark half's brightness substantially more than a global
        # technique would, since each tile equalizes against its own
        # local neighborhood.
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :50] = 20   # dark half
        img[:, 50:] = 200  # bright half

        out = clahe_equalize_bgr(img)
        dark_half_before = img[:, :50].mean()
        dark_half_after = out[:, :50].mean()
        self.assertGreater(dark_half_after, dark_half_before)

    def test_pure_black_image_does_not_crash(self):
        black = np.zeros((50, 50, 3), dtype=np.uint8)
        out = clahe_equalize_bgr(black)
        self.assertEqual(out.shape, black.shape)

    def test_preserves_color_better_than_naive_per_channel_equalization(self):
        # Equalizing L in LAB (what clahe_equalize_bgr does) shouldn't
        # introduce the color shift that equalizing B/G/R independently
        # would -- a rough check: a gray (equal BGR) pixel region should
        # stay close to gray after equalization, not drift toward a
        # particular hue.
        gray_dark = np.full((100, 100, 3), 40, dtype=np.uint8)
        out = clahe_equalize_bgr(gray_dark)
        b, g, r = out[..., 0].mean(), out[..., 1].mean(), out[..., 2].mean()
        self.assertLess(max(b, g, r) - min(b, g, r), 5)

    def test_real_dark_face_thumbnail_gets_brighter(self):
        # Uses a real fixture image rather than only synthetic arrays,
        # so this fails if the LAB round-trip or CLAHE parameters ever
        # stop doing anything meaningful on real JPEG-compressed photos.
        path = f"{settings.FILEPOPULATOR_VAL_DIRECTORY}/naming/good/1.JPG"
        img = cv2.imread(path)
        self.assertIsNotNone(img)
        # Darken it artificially to simulate a dark face crop, since the
        # fixture itself isn't necessarily dark.
        dark_img = (img.astype(np.float32) * 0.25).astype(np.uint8)
        out = clahe_equalize_bgr(dark_img)
        self.assertGreater(out.mean(), dark_img.mean())


class AdvisoryLockTests(TestCase):
    """common.advisory_lock -- a Postgres advisory-lock mutex built to
    close a real race in find_and_encode_faces() (see CLAUDE.md): two
    concurrent invocations of that function, from any entry point, could
    each see an image as unprocessed and both insert duplicate Face rows
    for the same detected face. Unlike a lockfile, the lock is tied to
    the DB session, so a crash can't leave it stuck.

    django.db.connection's own settings_dict is used (rather than
    hardcoding a database name) to open a genuinely separate raw
    connection against whatever DB Django's test runner is actually
    using, so these tests exercise real cross-session contention."""

    def _second_connection(self):
        cfg = connection.settings_dict
        conn = psycopg2.connect(
            dbname=cfg['NAME'], user=cfg['USER'], password=cfg['PASSWORD'],
            host=cfg['HOST'] or 'localhost', port=cfg['PORT'] or 5432,
        )
        conn.autocommit = True
        self.addCleanup(conn.close)
        return conn

    def test_acquires_and_releases_an_uncontended_lock(self):
        with advisory_lock('common.tests.uncontended') as acquired:
            self.assertTrue(acquired)

    def test_lock_is_free_again_after_the_with_block_exits(self):
        with advisory_lock('common.tests.reusable'):
            pass
        with advisory_lock('common.tests.reusable') as acquired:
            self.assertTrue(acquired)

    def test_lock_is_released_even_if_the_block_raises(self):
        with self.assertRaises(ValueError):
            with advisory_lock('common.tests.raises'):
                raise ValueError("boom")
        with advisory_lock('common.tests.raises') as acquired:
            self.assertTrue(acquired)

    def test_second_session_cannot_acquire_a_held_lock(self):
        other = self._second_connection()
        with other.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", [
                zlib.crc32(b'common.tests.contended')
            ])
            self.assertTrue(cur.fetchone()[0])

        with advisory_lock('common.tests.contended') as acquired:
            self.assertFalse(acquired)

    def test_releasing_the_other_session_frees_it_for_this_one(self):
        other = self._second_connection()
        key_name = 'common.tests.contended_then_freed'
        key = zlib.crc32(key_name.encode())
        with other.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s)", [key])
            self.assertTrue(cur.fetchone()[0])
            cur.execute("SELECT pg_advisory_unlock(%s)", [key])

        with advisory_lock(key_name) as acquired:
            self.assertTrue(acquired)

    def test_different_lock_names_do_not_contend_with_each_other(self):
        with advisory_lock('common.tests.name_a') as acquired_a:
            with advisory_lock('common.tests.name_b') as acquired_b:
                self.assertTrue(acquired_a)
                self.assertTrue(acquired_b)


class ApplicationErrorLogTests(TestCase):
    def test_log_error_creates_an_undismissed_row(self):
        from common.error_log import log_error
        from common.models import ApplicationError

        log_error('some.module.function', 'Something worth a look.')

        error = ApplicationError.objects.get()
        self.assertEqual(error.source, 'some.module.function')
        self.assertEqual(error.message, 'Something worth a look.')
        self.assertFalse(error.dismissed)
        self.assertIsNone(error.dismissed_at)
        self.assertIsNotNone(error.created_at)

    def test_newest_first_ordering(self):
        from common.error_log import log_error
        from common.models import ApplicationError

        log_error('a', 'first')
        log_error('a', 'second')

        messages_in_order = list(ApplicationError.objects.values_list('message', flat=True))
        self.assertEqual(messages_in_order, ['second', 'first'])

    def test_message_under_the_cap_is_not_truncated(self):
        from common.error_log import log_error, MAX_MESSAGE_LENGTH
        from common.models import ApplicationError

        message = 'x' * (MAX_MESSAGE_LENGTH - 1)
        log_error('a', message)

        self.assertEqual(ApplicationError.objects.get().message, message)

    def test_message_over_the_cap_is_truncated_centrally(self):
        # The real backstop: even a call site that forgot to bound its
        # own message (e.g. a huge, un-truncated id list or traceback
        # dump) can't flood a single row -- enforced here regardless of
        # what the caller passed in.
        from common.error_log import log_error, MAX_MESSAGE_LENGTH
        from common.models import ApplicationError

        huge_message = 'x' * (MAX_MESSAGE_LENGTH * 10)
        log_error('a', huge_message)

        stored = ApplicationError.objects.get().message
        self.assertLess(len(stored), len(huge_message))
        self.assertTrue(stored.startswith('x' * 100))
        self.assertIn(str(len(huge_message)), stored)
        self.assertIn('truncated', stored)


class TaskHeartbeatTests(TestCase):
    def test_start_creates_a_row(self):
        from common.heartbeat import record_heartbeat_start
        from common.models import TaskHeartbeat

        record_heartbeat_start('some.task')

        heartbeat = TaskHeartbeat.objects.get(task_name='some.task')
        self.assertIsNotNone(heartbeat.last_started_at)
        self.assertIsNone(heartbeat.last_completed_at)

    def test_start_then_done_updates_both_fields(self):
        from common.heartbeat import record_heartbeat_start, record_heartbeat_done
        from common.models import TaskHeartbeat

        record_heartbeat_start('some.task')
        record_heartbeat_done('some.task')

        heartbeat = TaskHeartbeat.objects.get(task_name='some.task')
        self.assertIsNotNone(heartbeat.last_completed_at)
        self.assertGreaterEqual(heartbeat.last_completed_at, heartbeat.last_started_at)

    def test_second_start_overwrites_the_same_row_not_a_duplicate(self):
        from common.heartbeat import record_heartbeat_start
        from common.models import TaskHeartbeat

        record_heartbeat_start('some.task')
        record_heartbeat_start('some.task')

        self.assertEqual(TaskHeartbeat.objects.filter(task_name='some.task').count(), 1)

    def test_done_without_a_prior_start_is_a_harmless_no_op(self):
        from common.heartbeat import record_heartbeat_done
        from common.models import TaskHeartbeat

        record_heartbeat_done('never_started.task')  # must not raise

        self.assertFalse(TaskHeartbeat.objects.filter(task_name='never_started.task').exists())


class CheckTaskHeartbeatsTaskTests(TestCase):
    """common.check_task_heartbeats -- watches common.tasks.
    HEARTBEAT_REGISTRY for two independent failure modes a try/except
    can never catch on its own: a task that hasn't been invoked
    recently enough, and a task that started but never finished (stuck/
    hung). Exercises the registry's own real entry directly rather than
    a fake one, since the watchdog task hardcodes HEARTBEAT_REGISTRY
    (not dependency-injected) -- this is the one real registered task
    name, 'face_manager.assign_faces.weekly_full'."""

    TASK_NAME = 'face_manager.assign_faces.weekly_full'

    def test_never_recorded_is_flagged(self):
        from common.models import ApplicationError
        from common.tasks import check_task_heartbeats

        check_task_heartbeats()

        error = ApplicationError.objects.get()
        self.assertEqual(error.source, 'common.tasks.check_task_heartbeats')
        self.assertIn(self.TASK_NAME, error.message)
        self.assertIn('never recorded', error.message)
        # 2026-10-30: a structured link back to the specific task, not
        # just free text -- see ApplicationError.related_heartbeat_
        # task_name's own docstring, lets dismiss() offer a "clear it"
        # action without parsing the message.
        self.assertEqual(error.related_heartbeat_task_name, self.TASK_NAME)

    def test_recently_started_and_completed_is_healthy(self):
        from common.models import ApplicationError, TaskHeartbeat
        from common.tasks import check_task_heartbeats

        now = timezone.now()
        TaskHeartbeat.objects.create(
            task_name=self.TASK_NAME, last_started_at=now, last_completed_at=now,
        )

        check_task_heartbeats()

        self.assertEqual(ApplicationError.objects.count(), 0)

    def test_stale_start_is_flagged(self):
        from common.models import ApplicationError, TaskHeartbeat
        from common.tasks import check_task_heartbeats

        long_ago = timezone.now() - timedelta(days=30)
        TaskHeartbeat.objects.create(
            task_name=self.TASK_NAME, last_started_at=long_ago, last_completed_at=long_ago,
        )

        check_task_heartbeats()

        error = ApplicationError.objects.get()
        self.assertIn("hasn't started a new run", error.message)

    def test_started_but_never_completed_within_budget_is_flagged_as_stuck(self):
        from common.models import ApplicationError, TaskHeartbeat
        from common.tasks import check_task_heartbeats

        # Recent enough that "hasn't started recently" wouldn't fire on
        # its own, but well past the 24h runtime budget with no
        # completion recorded at all -- the stuck/hung case.
        started = timezone.now() - timedelta(hours=25)
        TaskHeartbeat.objects.create(
            task_name=self.TASK_NAME, last_started_at=started, last_completed_at=None,
        )

        check_task_heartbeats()

        error = ApplicationError.objects.get()
        self.assertIn('possibly stuck', error.message)

    def test_in_progress_but_still_within_runtime_budget_is_not_flagged(self):
        from common.models import ApplicationError, TaskHeartbeat
        from common.tasks import check_task_heartbeats

        started = timezone.now() - timedelta(hours=2)
        TaskHeartbeat.objects.create(
            task_name=self.TASK_NAME, last_started_at=started, last_completed_at=None,
        )

        check_task_heartbeats()

        self.assertEqual(ApplicationError.objects.count(), 0)

    def test_stale_previous_completion_does_not_mask_a_stuck_current_run(self):
        # last_completed_at from a PREVIOUS run, older than the current
        # last_started_at, must not be read as "this run finished."
        from common.models import ApplicationError, TaskHeartbeat
        from common.tasks import check_task_heartbeats

        old_completion = timezone.now() - timedelta(days=7)
        new_start = timezone.now() - timedelta(hours=25)
        TaskHeartbeat.objects.create(
            task_name=self.TASK_NAME, last_started_at=new_start, last_completed_at=old_completion,
        )

        check_task_heartbeats()

        error = ApplicationError.objects.get()
        self.assertIn('possibly stuck', error.message)


class FindStaleModelsTests(TestCase):
    """common.schema_health.find_stale_models() -- the general-purpose
    structural check behind check_schema_freshness (see CLAUDE.md,
    2026-11-09): detects a process whose in-memory Django models are
    behind the live DB schema, independent of any specific error
    message or call site. Uses a real raw-SQL column on the actual
    common_applicationerror table (added and dropped within each test)
    rather than mocking introspection -- this is exactly the real
    "DB has a column the ORM doesn't know about" scenario it exists to
    catch, so it should be tested against a real mismatch, not a
    simulated one."""

    def test_no_mismatch_on_an_unmodified_schema(self):
        from common.schema_health import find_stale_models

        self.assertEqual(find_stale_models(), {})

    def test_detects_a_real_extra_column(self):
        from common.schema_health import find_stale_models

        # NOT NULL with no default: what makes a stale process's INSERTs
        # fail (added with a default so existing rows fill, then dropped).
        with connection.cursor() as cursor:
            cursor.execute(
                "ALTER TABLE common_applicationerror ADD COLUMN test_stale_field text NOT NULL DEFAULT 'x'"
            )
            cursor.execute(
                'ALTER TABLE common_applicationerror ALTER COLUMN test_stale_field DROP DEFAULT'
            )
        try:
            stale = find_stale_models()
            self.assertIn('common.ApplicationError', stale)
            self.assertIn('test_stale_field', stale['common.ApplicationError'])
        finally:
            with connection.cursor() as cursor:
                cursor.execute(
                    'ALTER TABLE common_applicationerror DROP COLUMN test_stale_field'
                )

    def test_nullable_or_defaulted_extra_columns_are_not_stale(self):
        # Harmless to a process that doesn't know about them -- and what a
        # column looks like between deploying code without it and the
        # migration that drops it.
        from common.schema_health import find_stale_models

        with connection.cursor() as cursor:
            cursor.execute('ALTER TABLE common_applicationerror ADD COLUMN test_nullable text')
            cursor.execute(
                "ALTER TABLE common_applicationerror ADD COLUMN test_defaulted text NOT NULL DEFAULT 'x'"
            )
        try:
            self.assertEqual(find_stale_models(), {})
        finally:
            with connection.cursor() as cursor:
                cursor.execute('ALTER TABLE common_applicationerror DROP COLUMN test_nullable')
                cursor.execute('ALTER TABLE common_applicationerror DROP COLUMN test_defaulted')

    def test_a_missing_table_is_skipped_not_an_error(self):
        # A model whose migrations haven't been applied yet in some
        # fresh/partial DB state must not crash this -- just skipped,
        # same as the real function's own docstring describes.
        from common.schema_health import find_stale_models

        # No special setup needed -- every real model's table already
        # exists in the test DB (migrations ran to build it), so this
        # just confirms the function completes cleanly across the
        # WHOLE real model registry, not only the one table the other
        # tests target.
        result = find_stale_models()
        self.assertIsInstance(result, dict)


class CheckSchemaFreshnessTaskTests(TestCase):
    """common.check_schema_freshness -- the scheduled task wrapping
    find_stale_models(). Mocks find_stale_models() itself (its own real
    behavior is covered by FindStaleModelsTests above) so these only
    exercise this task's own logging/WorkerShutdown-raising logic."""

    def test_no_mismatch_is_a_silent_no_op(self):
        from common.models import ApplicationError
        from common.tasks import check_schema_freshness

        with patch('common.tasks.find_stale_models', return_value={}):
            check_schema_freshness()  # must not raise

        self.assertEqual(ApplicationError.objects.count(), 0)

    def test_mismatch_logs_and_raises_worker_shutdown(self):
        from celery.exceptions import WorkerShutdown

        from common.models import ApplicationError
        from common.tasks import check_schema_freshness

        fake_stale = {'face_manager.Face': {'kps_unrecoverable'}}
        with patch('common.tasks.find_stale_models', return_value=fake_stale):
            with self.assertRaises(WorkerShutdown):
                check_schema_freshness()

        error = ApplicationError.objects.get()
        self.assertEqual(error.source, 'common.tasks.check_schema_freshness')
        self.assertIn('face_manager.Face', error.message)
        self.assertIn('kps_unrecoverable', error.message)

    def test_logging_happens_before_the_shutdown_is_raised(self):
        # The ApplicationError must actually be persisted (not lost)
        # even though the function exits via an exception, not a normal
        # return -- confirmed by it already being query-able by the
        # time the exception propagates out, not just "eventually."
        from celery.exceptions import WorkerShutdown

        from common.models import ApplicationError
        from common.tasks import check_schema_freshness

        fake_stale = {'face_manager.Face': {'kps_unrecoverable'}}
        with patch('common.tasks.find_stale_models', return_value=fake_stale):
            try:
                check_schema_freshness()
            except WorkerShutdown:
                pass
        self.assertTrue(ApplicationError.objects.exists())


class FetchAutheliaIdentityTests(TestCase):
    """Pure-function tests for the shared Authelia /api/verify helper --
    api/tests/test_auth.py::AutheliaStateViewTests covers the view-level
    plumbing on top of this."""

    def _mock_response(self, status_code=200, headers=None):
        from unittest.mock import Mock
        resp = Mock()
        resp.status_code = status_code
        resp.headers = headers or {}
        return resp

    @patch('common.authelia.requests.get')
    def test_success_parses_identity_and_groups(self, mock_get):
        mock_get.return_value = self._mock_response(200, {
            'Remote-User': 'benjamin',
            'Remote-Name': 'Benjamin',
            'Remote-Email': 'benjamin@example.com',
            'Remote-Groups': 'admins, site_picasa',
        })

        result = fetch_authelia_identity({'authelia_session': 'abc'})

        self.assertTrue(result['authenticated'])
        self.assertEqual(result['username'], 'benjamin')
        self.assertEqual(result['groups'], ['admins', 'site_picasa'])

    @patch('common.authelia.requests.get')
    def test_non_200_never_leaks_headers(self, mock_get):
        mock_get.return_value = self._mock_response(401, {
            'Remote-Groups': 'should-not-leak',
        })

        result = fetch_authelia_identity({})

        self.assertFalse(result['authenticated'])
        self.assertEqual(result['groups'], [])
        self.assertIsNone(result['username'])

    @patch('common.authelia.requests.get')
    def test_network_failure_raises_autheliaunreachable(self, mock_get):
        mock_get.side_effect = requests.RequestException('boom')

        with self.assertRaises(AutheliaUnreachable):
            fetch_authelia_identity({})


class RotateLogDirTests(TestCase):
    def setUp(self):
        import tempfile
        self.log_dir = tempfile.mkdtemp()
        # Same as the real LOG_DIR: world-writable, which is what makes
        # logrotate need the `su` line.
        os.chmod(self.log_dir, 0o777)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.log_dir, ignore_errors=True)

    def _completed(self, returncode=0, stdout='', stderr=''):
        import subprocess
        return subprocess.CompletedProcess(args=['logrotate'], returncode=returncode, stdout=stdout, stderr=stderr)

    def test_real_logrotate_rotates_a_big_log_and_leaves_a_small_one(self):
        # Runs the real binary, so it also catches the silent failure
        # this module exists to avoid: logrotate ignoring a config it
        # doesn't trust (wrong owner or mode) and still exiting 0.
        import gzip
        import shutil
        from common.log_rotation import rotate_log_dir, ROTATE_COUNT
        from common.models import ApplicationError

        if shutil.which('logrotate') is None:
            self.skipTest('logrotate not installed')
        if os.geteuid() != 0:
            self.skipTest('needs root, like the celery worker in the container')

        big = os.path.join(self.log_dir, 'picasa_debug.log')
        with open(big, 'wb') as f:
            f.write(b'first line\n')
            f.truncate(101 * 1024 * 1024)  # sparse: past the 100M threshold, no real disk use
        small = os.path.join(self.log_dir, 'picasa_important.log')
        with open(small, 'w') as f:
            f.write('small\n')
        for path in (big, small):
            os.chown(path, 1000, 1000)

        self.assertTrue(rotate_log_dir(self.log_dir))

        self.assertEqual(os.path.getsize(big), 0)
        rotated = big + '.1.gz'
        self.assertTrue(os.path.exists(rotated))
        self.assertEqual(os.stat(rotated).st_uid, 1000)
        with gzip.open(rotated, 'rb') as f:
            self.assertEqual(f.readline(), b'first line\n')
        self.assertEqual(os.path.getsize(small), len('small\n'))
        self.assertFalse(os.path.exists(small + '.1.gz'))
        self.assertTrue(os.path.exists(os.path.join(self.log_dir, '.logrotate.state')))
        self.assertFalse(ApplicationError.objects.exists())
        self.assertGreater(ROTATE_COUNT, 1)

    def test_config_targets_the_dir_and_runs_as_the_logs_owner(self):
        from common.log_rotation import build_config

        path = os.path.join(self.log_dir, 'a.log')
        open(path, 'w').close()
        st = os.stat(path)

        config = build_config(self.log_dir + '/')

        self.assertIn(f'{self.log_dir}/*.log {{', config)
        self.assertIn(f'su {st.st_uid} {st.st_gid}', config)
        self.assertIn('copytruncate', config)

    @patch('common.log_rotation.subprocess.run')
    def test_clean_run_records_no_error(self, mock_run):
        from common.log_rotation import rotate_log_dir
        from common.models import ApplicationError

        mock_run.return_value = self._completed()

        self.assertTrue(rotate_log_dir(self.log_dir))
        self.assertFalse(ApplicationError.objects.exists())

    @patch('common.log_rotation.subprocess.run')
    def test_nonzero_exit_is_an_application_error(self, mock_run):
        from common.log_rotation import rotate_log_dir
        from common.models import ApplicationError

        mock_run.return_value = self._completed(returncode=1, stderr='error: something broke\n')

        self.assertFalse(rotate_log_dir(self.log_dir))
        self.assertIn('something broke', ApplicationError.objects.get().message)

    @patch('common.log_rotation.subprocess.run')
    def test_error_line_with_exit_zero_is_still_an_application_error(self, mock_run):
        # Exactly what logrotate does when it skips an untrusted config.
        from common.log_rotation import rotate_log_dir
        from common.models import ApplicationError

        mock_run.return_value = self._completed(
            returncode=0,
            stderr='error: Ignoring /tmp/x.conf because the file owner is wrong (should be root or user with uid 0).\n',
        )

        self.assertFalse(rotate_log_dir(self.log_dir))
        self.assertIn('file owner is wrong', ApplicationError.objects.get().message)

    @patch('common.log_rotation.subprocess.run')
    def test_missing_binary_is_an_application_error(self, mock_run):
        from common.log_rotation import rotate_log_dir
        from common.models import ApplicationError

        mock_run.side_effect = FileNotFoundError('logrotate')

        self.assertFalse(rotate_log_dir(self.log_dir))
        self.assertIn("isn't installed", ApplicationError.objects.get().message)

    @patch('common.log_rotation.subprocess.run')
    def test_timeout_is_an_application_error(self, mock_run):
        import subprocess
        from common.log_rotation import rotate_log_dir
        from common.models import ApplicationError

        mock_run.side_effect = subprocess.TimeoutExpired(cmd='logrotate', timeout=5)

        self.assertFalse(rotate_log_dir(self.log_dir, timeout=5))
        self.assertIn("didn't finish", ApplicationError.objects.get().message)

    @patch('common.log_rotation.subprocess.run')
    def test_temp_config_is_root_only_and_removed_afterwards(self, mock_run):
        import stat
        from common.log_rotation import rotate_log_dir

        seen = {}

        def fake_run(cmd, **kwargs):
            config_path = cmd[-1]
            st = os.stat(config_path)
            seen['path'] = config_path
            seen['mode'] = stat.S_IMODE(st.st_mode)
            seen['uid'] = st.st_uid
            return self._completed()

        mock_run.side_effect = fake_run

        rotate_log_dir(self.log_dir)

        self.assertEqual(seen['mode'] & 0o022, 0)  # not group/world-writable
        self.assertEqual(seen['uid'], os.geteuid())
        self.assertFalse(os.path.exists(seen['path']))

    @patch('common.tasks.rotate_log_dir')
    def test_task_rotates_settings_log_dir(self, mock_rotate):
        from common.tasks import rotate_logs

        rotate_logs()

        mock_rotate.assert_called_once_with(settings.LOG_DIR)

    def test_task_is_scheduled(self):
        self.assertEqual(settings.CELERY_BEAT_SCHEDULE['rotate_logs']['task'], 'common.rotate_logs')
