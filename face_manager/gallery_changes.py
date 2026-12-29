"""People whose gallery of declared faces changed wholesale - a merge moves a
whole gallery onto its target - so the classifier rebuilds their part of its
embedding cache on its next run instead of trusting the cached copy for up
to CACHE_MAX_AGE_DAYS (face_manager/assign_faces.py load_encodings).

Kept in the shared cache (Redis) as {person_id: time marked}. Best effort:
if the cache is lost, the classifier just goes back to its usual refresh.
The read-modify-write isn't atomic; merges are rare, deliberate actions by
one person, so two landing in the same instant isn't a real case.
"""
import time

from django.core.cache import cache

KEY = 'face_manager.galleries_changed'
# Long enough to outlast a classifier that's down for a while.
KEEP_SECONDS = 14 * 24 * 60 * 60


def mark(person_ids):
    try:
        changed = cache.get(KEY) or {}
        now = time.time()
        for pid in person_ids:
            changed[int(pid)] = now
        cache.set(KEY, changed, KEEP_SECONDS)
    except Exception:
        pass


def changed_since_marked():
    """{person_id: time marked} - what's waiting to be rebuilt."""
    try:
        return dict(cache.get(KEY) or {})
    except Exception:
        return {}


def clear(person_ids, built_at):
    """Forget the people rebuilt from data read at `built_at` (a time.time()
    value) - unless they were marked again after that."""
    try:
        changed = cache.get(KEY) or {}
        for pid in person_ids:
            if changed.get(pid, float('inf')) <= built_at:
                del changed[pid]
        cache.set(KEY, changed, KEEP_SECONDS)
    except Exception:
        pass
