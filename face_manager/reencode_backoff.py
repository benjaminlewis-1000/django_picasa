"""Retry cap for FaceExtractor.reencode_missing_faces() (audit G1, 2026-12-19).

The hourly re-encode picks up every face still missing an embedding, so a
face whose image or video can't be read was retried every hour forever: in
one week, 13 faces (7 on 3 photos that fail strict decoding, 6 on videos
whose frames can't be extracted) logged about 180 failures each.

Each failure now counts in the cache. After MAX_FAILURES the face is skipped
for BACKOFF_SECONDS, and one ApplicationError per run lists the faces that
gave up and why. After that it gets MAX_FAILURES more tries.

A missing source file doesn't count: that's the removal pass's job, and a
dropped mount would otherwise back off every face at once.

The counts live in the cache (Redis), not the database, so this needs no
schema change; losing them (a Redis wipe) only means a few extra retries.
Cache errors never stop a re-encode run -- the face is just retried as before.
"""
from django.conf import settings
from django.core.cache import cache

MAX_FAILURES = 5
BACKOFF_SECONDS = 30 * 24 * 3600

_KEY = 'face_manager.reencode_failures.{}'


def gave_up(face_id):
    """True if this face has failed MAX_FAILURES times and is backing off."""
    try:
        return (cache.get(_KEY.format(face_id)) or 0) >= MAX_FAILURES
    except Exception as e:
        settings.LOGGER.warning(f"reencode_backoff: cache read failed ({e}); not skipping Face {face_id}")
        return False


def note_failure(face_id):
    """Count one failed attempt. Returns True if this one reached the cap."""
    key = _KEY.format(face_id)
    try:
        cache.add(key, 0, BACKOFF_SECONDS)
        try:
            count = cache.incr(key)
        except ValueError:  # expired between add() and incr()
            cache.set(key, 1, BACKOFF_SECONDS)
            count = 1
        if count == MAX_FAILURES:
            cache.touch(key, BACKOFF_SECONDS)  # the full backoff starts now
            return True
    except Exception as e:
        settings.LOGGER.warning(f"reencode_backoff: cache write failed ({e}) for Face {face_id}")
    return False


def report(gave_up_now):
    """One ApplicationError for the faces that reached the cap this run.
    gave_up_now: list of (face_id, reason)."""
    if not gave_up_now:
        return
    from common.error_log import log_error
    days = BACKOFF_SECONDS // 86400
    listed = '; '.join(f'Face {face_id}: {reason}' for face_id, reason in gave_up_now[:50])
    more = f' (and {len(gave_up_now) - 50} more)' if len(gave_up_now) > 50 else ''
    log_error(
        'face_manager.reencode_missing_faces',
        f"Re-encode gave up on {len(gave_up_now)} face(s) after {MAX_FAILURES} failed attempts "
        f"each; they'll be retried in {days} days. {listed}{more}",
    )
