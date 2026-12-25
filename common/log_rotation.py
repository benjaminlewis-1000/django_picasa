"""Rotates the app's log files (settings.LOG_DIR/*.log) with logrotate,
run from a daily Celery beat task inside the container (audit L1,
2026-12-25). picasa_debug.log had reached ~1 GB with nothing rotating it.

Why this shape:
- copytruncate, not logrotate's default rename-and-create: gunicorn
  workers, celery children, beat and `docker exec` jobs all hold these
  files open through plain logging.FileHandler, so a renamed file would
  keep receiving their writes. They append (O_APPEND), so truncating in
  place is safe; the cost is possibly losing a few lines written during
  the copy. Python's own RotatingFileHandler isn't an option either: each
  of the ~30 writing processes would rotate on its own.
- The config is written to a fresh temp file on every run, not kept in
  the repo: run as root, logrotate skips a config file that isn't owned
  by root or is group/world-writable -- and everything under /code is
  owned by the host user. It skips it with exit code 0, so an `error:`
  line in its output counts as a failure here, not just a non-zero exit.
- `su <uid> <gid>`: the log directory is world-writable, and logrotate
  refuses to rotate in such a directory without it. It runs as the logs'
  own owner (the host user), so the rotated copies are owned the same.
- Size-based: picasa_debug.log grows about 20 MB/day, so it rotates every
  ~5 days and the 8 compressed copies hold about 6 weeks. Docker's own
  container logs are capped separately in docker-compose.yaml.
"""
import glob
import os
import subprocess
import tempfile

from django.conf import settings

from common.error_log import log_error

ROTATE_SIZE = '100M'
ROTATE_COUNT = 8
LOGROTATE_TIMEOUT_SECONDS = 30 * 60
STATE_FILE_NAME = '.logrotate.state'

CONFIG_TEMPLATE = """\
{log_dir}/*.log {{
    su {uid} {gid}
    size {size}
    rotate {count}
    compress
    copytruncate
    missingok
    notifempty
}}
"""


def _log_owner(log_dir):
    """uid/gid owning the log files (the first one, sorted); this process's
    own if there are none yet."""
    for path in sorted(glob.glob(os.path.join(log_dir, '*.log'))):
        st = os.stat(path)
        return st.st_uid, st.st_gid
    return os.getuid(), os.getgid()


def build_config(log_dir):
    uid, gid = _log_owner(log_dir)
    return CONFIG_TEMPLATE.format(
        log_dir=log_dir.rstrip('/'), uid=uid, gid=gid, size=ROTATE_SIZE, count=ROTATE_COUNT,
    )


def _fail(message):
    settings.LOGGER.error(f"rotate_log_dir: {message}")
    log_error('common.log_rotation.rotate_log_dir', message)
    return False


def rotate_log_dir(log_dir, timeout=LOGROTATE_TIMEOUT_SECONDS):
    """Runs logrotate once over log_dir/*.log. Returns True on success;
    on failure logs an ApplicationError and returns False."""
    fd, config_path = tempfile.mkstemp(prefix='logrotate_picasa_', suffix='.conf')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(build_config(log_dir))
        # mkstemp already creates it 0600 and owned by this process (root
        # in the container), which is what logrotate requires.
        cmd = ['logrotate', '--state', os.path.join(log_dir, STATE_FILE_NAME), config_path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return _fail("logrotate isn't installed in this container, so the log files aren't being rotated.")
        except subprocess.TimeoutExpired:
            return _fail(f"logrotate didn't finish within {timeout}s over {log_dir}.")

        output = (result.stderr or '') + (result.stdout or '')
        error_lines = [line for line in output.splitlines() if line.startswith('error:')]
        if result.returncode != 0 or error_lines:
            detail = '\n'.join(error_lines) or output.strip()[-2000:]
            return _fail(f"logrotate exited {result.returncode} over {log_dir}: {detail}")
        settings.LOGGER.info(f"rotate_log_dir: logrotate ran over {log_dir}")
        return True
    finally:
        try:
            os.remove(config_path)
        except FileNotFoundError:
            pass
