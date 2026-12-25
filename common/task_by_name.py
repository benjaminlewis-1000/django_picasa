"""Queue a Celery task by its registered name, without importing the module
that defines it.

The web workers (gunicorn) only ever queue a couple of tasks, but importing
face_manager.tasks to get at them loaded the whole ML stack (torch,
torchvision, sklearn, insightface: about 730 MB per worker) into every web
process (audit P7, 2026-12-19). send_task() needs only the name.

TaskByName('face_manager.video_face_extraction').delay(...) behaves like the
task's own .delay() for these call sites (no routing options or eager mode
are configured in this project). test_task_by_name checks that every name
used through this is a real registered task, so a rename fails a test.
"""


class TaskByName:
    def __init__(self, name):
        self.name = name

    def delay(self, *args, **kwargs):
        from picasa import celery_app
        return celery_app.send_task(self.name, args=args, kwargs=kwargs)

    def __repr__(self):
        return f'TaskByName({self.name!r})'
