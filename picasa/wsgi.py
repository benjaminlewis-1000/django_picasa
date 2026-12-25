"""
WSGI config for picasa project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/2.2/howto/deployment/wsgi/
"""

import os

# One thread per native thread pool in the web workers (audit R1/P7,
# 2026-12-24). Left unset, numpy's OpenBLAS copies, OpenCV and torch each
# start a pool sized to every core (28) the first time they're used: a
# worker started with 56 threads and reached ~118 within a day, and the
# long-lived workers with the most threads were the ones that ignored
# SIGTERM on a graceful reload. Each gunicorn worker already serves 8
# requests at once, so per-request parallel image work buys nothing.
# Must be set before numpy/cv2 are imported (django.setup() imports them);
# only gunicorn loads this file -- celery keeps its multi-threaded pools.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
    os.environ.setdefault(_var, '1')

from django.core.wsgi import get_wsgi_application  # noqa: E402

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'picasa.settings')

application = get_wsgi_application()
