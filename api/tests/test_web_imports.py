import subprocess
import sys
from unittest import mock

from django.test import SimpleTestCase

from common.task_by_name import TaskByName


class TaskByNameTests(SimpleTestCase):
    def test_names_used_by_the_web_side_are_registered_tasks(self):
        import face_manager.tasks  # noqa: F401 -- registers the tasks
        from picasa import celery_app
        from api import rotation_review_views, views
        for dispatcher in (views.process_video_faces, rotation_review_views.correct_image_rotation_ids_task):
            self.assertIn(dispatcher.name, celery_app.tasks, dispatcher)

    def test_delay_sends_by_name_with_the_same_arguments(self):
        from picasa import celery_app
        with mock.patch.object(celery_app, 'send_task') as send:
            TaskByName('face_manager.video_face_extraction').delay(max_runtime_seconds=5, video_ids=[1])
            TaskByName('face_manager.correct_image_rotation_ids').delay([3, 4])
        self.assertEqual(send.call_args_list, [
            mock.call('face_manager.video_face_extraction', args=(), kwargs={'max_runtime_seconds': 5, 'video_ids': [1]}),
            mock.call('face_manager.correct_image_rotation_ids', args=([3, 4],), kwargs={}),
        ])


class WebImportsStayLightTests(SimpleTestCase):
    """Audit P7: the URL conf (what every gunicorn worker imports) and the
    video-frame helpers face_source uses must not load the ML stack. Checked
    in a fresh interpreter, since this test process has it loaded already."""

    HEAVY = ('torch', 'torchvision', 'sklearn', 'insightface', 'face_manager.tasks')

    def _loaded_after(self, code):
        script = (
            "import django, sys\n"
            "django.setup()\n"
            f"{code}\n"
            f"print(','.join(m for m in {self.HEAVY!r} if m in sys.modules))\n"
        )
        out = subprocess.run(
            [sys.executable, '-c', script], capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ''

    def test_url_conf_does_not_load_the_ml_stack(self):
        self.assertEqual(self._loaded_after("import api.urls"), '')

    def test_face_source_video_helpers_do_not_load_the_ml_stack(self):
        self.assertEqual(self._loaded_after(
            "from video_face_pipeline import ffprobe_info, extract_frame_near_timestamp, build_vf_filter"
        ), '')
