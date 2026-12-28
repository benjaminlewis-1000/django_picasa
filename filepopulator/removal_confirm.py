"""Confirming a deletion the removal pass is holding off on
(removal_guard.py), from the app's notification bell or the
confirm_removed_files command (frontend audit F1, 2026-12-28).

Only database rows go: a photo or video whose file is already gone from
disk, its faces, and the app's own files made from them (thumbnails, face
crops, video transcodes, video face data -- see ImageFile/VideoFile/
Face.delete()). The library itself is mounted read-only in the container.

- build_report(folder, root): what would go -- photos, videos, faces, how
  many are tagged to a real person and to whom, which subfolders, a few
  sample paths -- plus a fingerprint of exactly which rows.
- A deletion holds both scan locks, so a scan can't be part-way through
  re-pointing moved files at their new paths. It rebuilds the list and
  refuses if it no longer matches the fingerprint that was confirmed, and
  checks each file once more right before its row goes: one that's back
  is kept.
- Deleting most of a root -- the root missing or empty, or more than
  REMOVAL_BLOCK_FRACTION of its photos or videos -- is a "whole-root"
  deletion. That usually means a disk that didn't mount, so the app asks
  for the root's path and the file count to be typed in, and only allows
  it WHOLE_ROOT_WAIT after the scan first raised a whole-root alert for
  that root (the guard dismisses those once the root is usable again, so
  a stale one can't skip the wait). The command asks for --whole-root.

From the app the deletion runs as a Celery task, since it can take
minutes (each row is deleted one at a time so its files go too), and
reports progress in the cache, keyed by the alert.
"""
import hashlib
import posixpath
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta

from django.conf import settings
from django.core.cache import cache
from django.db.models import Count
from django.utils import timezone

import common
from face_manager.models import Face

from . import removal_guard
from .models import ImageFile, VideoFile
from .removal_guard import (BAD_DISK_WORDING, MASS_MISSING_SOURCE, MISSING, ROOT_UNAVAILABLE_SOURCE,
                            UNKNOWN, file_status)

MODELS = ((ImageFile, 'photo'), (VideoFile, 'video'))
FACE_FK = {'photo': 'source_image_file_id', 'video': 'source_video_file_id'}

PHOTO_SCAN_LOCK = 'filepopulator.add_from_root_dir'
VIDEO_SCAN_LOCK = 'filepopulator.add_videos_from_root_dir'

# Alerts that hold deletions back. (unreadable_files doesn't: nothing can
# be deleted while a file can't be checked.)
HELD_SOURCES = (MASS_MISSING_SOURCE, ROOT_UNAVAILABLE_SOURCE)
FAILURE_SOURCE = 'filepopulator.removal_confirm'

WHOLE_ROOT_WAIT = timedelta(hours=24)

ID_CHUNK = 5000
MAX_SUBFOLDERS = 50
MAX_SAMPLES = 8
MAX_PEOPLE = 10

JOB_TTL_SECONDS = 2 * 24 * 3600
ACTIVE_STATES = ('queued', 'waiting', 'running')
# A job that hasn't moved for this long is treated as dead (the worker was
# restarted mid-run), so it can be confirmed again. A running job saves
# progress every PROGRESS_EVERY rows and a waiting one every WAIT_SECONDS.
STALE_AFTER = timedelta(minutes=30)
PROGRESS_EVERY = 25
WAIT_SECONDS = 60
MAX_WAITS = 6 * 60  # give up after about six hours of scans holding the locks


# --- folders and roots -------------------------------------------------

def normalize_folder(folder):
    """`folder` as a normalized absolute path, or None if it isn't one."""
    if not isinstance(folder, str) or not folder.startswith('/') or '\x00' in folder:
        return None
    return '/' + posixpath.normpath(folder).lstrip('/')


def _prefix(folder):
    return folder if folder.endswith('/') else folder + '/'


def is_within(folder, root):
    return folder == root or folder.startswith(_prefix(root))


def configured_roots():
    """Every root the scans walk, normalized, longest first."""
    return removal_guard._normalize_roots(removal_guard.image_roots() + removal_guard.video_roots())


def root_containing(folder, roots=None):
    for root in (configured_roots() if roots is None else roots):
        if is_within(folder, root):
            return root
    return None


def alert_root(source, message, roots=None):
    """The configured root a held-deletion alert is about, found with the
    same text the guard uses to find its own alerts, or None."""
    if source not in HELD_SOURCES:
        return None
    for root in (configured_roots() if roots is None else roots):
        if source == MASS_MISSING_SOURCE:
            keys = [removal_guard.mass_missing_alert_key(label, root) for _, label in MODELS]
        else:
            keys = [removal_guard.root_alert_key(root)]
        if any(key in message for key in keys):
            return root
    return None


def is_whole_root_alert(source, message):
    """The root is missing or empty, or most of it went at once."""
    return source == ROOT_UNAVAILABLE_SOURCE or (source == MASS_MISSING_SOURCE and BAD_DISK_WORDING in message)


def _open_held_alerts(root, roots=None):
    from common.models import ApplicationError
    roots = configured_roots() if roots is None else roots
    return [e for e in ApplicationError.objects.filter(source__in=HELD_SOURCES, dismissed=False)
            if alert_root(e.source, e.message, roots) == root]


# --- what would go -----------------------------------------------------

class Scan:
    """The photo and video rows under a folder whose file is gone."""

    def __init__(self, folder):
        self.folder = folder
        prefix = _prefix(folder)
        self.missing = {}
        self.unreadable = 0
        for model, label in MODELS:
            rows = []
            for pk, filename in model.objects.filter(filename__startswith=prefix).values_list('id', 'filename').iterator():
                status = file_status(filename)
                if status == MISSING:
                    rows.append((pk, filename))
                elif status == UNKNOWN:
                    self.unreadable += 1
            self.missing[label] = rows

    def ids(self, label):
        return sorted(pk for pk, _ in self.missing[label])

    def count(self, label):
        return len(self.missing[label])

    @property
    def total(self):
        return sum(len(rows) for rows in self.missing.values())

    @property
    def fingerprint(self):
        text = ';'.join(f"{label}:" + ','.join(map(str, self.ids(label))) for _, label in MODELS)
        return hashlib.sha256(text.encode()).hexdigest()[:32]


def face_counts(scan, labels=('photo', 'video')):
    """(faces, Counter of person name -> tagged faces) for the scan's rows.
    Tagged means declared to a real person, not Unassigned or an ignore
    bucket."""
    not_tagged = list(settings.IGNORED_NAMES) + [settings.BLANK_FACE_NAME]
    faces = 0
    people = Counter()
    for label in labels:
        ids = scan.ids(label)
        for i in range(0, len(ids), ID_CHUNK):
            qs = Face.objects.filter(**{f'{FACE_FK[label]}__in': ids[i:i + ID_CHUNK]})
            faces += qs.count()
            tagged = (qs.exclude(declared_name__isnull=True)
                      .exclude(declared_name__person_name__in=not_tagged)
                      .order_by().values_list('declared_name__person_name').annotate(n=Count('id')))
            for name, n in tagged:
                people[name] += n
    return faces, people


def whole_root_reason(scan, root):
    """Why deleting the scan's rows counts as deleting a whole root, or None."""
    if not scan.total:
        return None
    problem = removal_guard.root_problem(root)
    if problem:
        return f"'{root}' {problem}"
    for model, label in MODELS:
        n = scan.count(label)
        if n < settings.REMOVAL_BLOCK_MIN_COUNT:
            continue
        total = model.objects.filter(filename__startswith=_prefix(root)).count()
        if n > settings.REMOVAL_BLOCK_FRACTION * total:
            return f"it would delete {n:,} of the {total:,} {label}s under '{root}'"
    return None


def build_report(folder, root):
    """(scan, report dict) for the rows under `folder`, which is `root` or
    a folder inside it."""
    scan = Scan(folder)
    faces, people = face_counts(scan)
    prefix = _prefix(folder)
    subfolders = Counter()
    direct = 0
    paths = []
    for rows in scan.missing.values():
        for _, filename in rows:
            paths.append(filename)
            rest = filename[len(prefix):]
            if '/' in rest:
                subfolders[rest.split('/', 1)[0]] += 1
            else:
                direct += 1
    biggest = sorted(subfolders.items(), key=lambda kv: (-kv[1], kv[0]))
    report = {
        'root': root,
        'folder': folder,
        'parent': None if folder == root else posixpath.dirname(folder),
        'photos': scan.count('photo'),
        'videos': scan.count('video'),
        'faces': faces,
        'tagged_faces': sum(people.values()),
        'people': [{'name': name, 'faces': n} for name, n in people.most_common(MAX_PEOPLE)],
        'more_people': max(0, len(people) - MAX_PEOPLE),
        'subfolders': [{'path': prefix + name, 'name': name, 'files': n} for name, n in biggest[:MAX_SUBFOLDERS]],
        'more_subfolders': max(0, len(biggest) - MAX_SUBFOLDERS),
        'files_directly_in_folder': direct,
        'samples': sorted(paths)[:MAX_SAMPLES],
        'unreadable': scan.unreadable,
        'fingerprint': scan.fingerprint,
        'whole_root': whole_root_reason(scan, root),
    }
    return scan, report


# --- what it takes to confirm it in the app ---------------------------

def whole_root_unlock_at(root, roots=None):
    """WHOLE_ROOT_WAIT after the oldest open whole-root alert for `root`,
    or None if there isn't one."""
    flagged = [e.created_at for e in _open_held_alerts(root, roots) if is_whole_root_alert(e.source, e.message)]
    return min(flagged) + WHOLE_ROOT_WAIT if flagged else None


def confirm_rules(report, now=None):
    """How the app lets this report be confirmed:
    {'kind': 'none', 'reason'} -- it can't be;
    {'kind': 'simple'} -- type "delete";
    {'kind': 'whole_root', 'root', 'count', 'unlock_at', 'locked', 'reason'}
      -- type the root's path and the number of files, once unlocked."""
    now = now or timezone.now()
    if report['unreadable']:
        return {'kind': 'none', 'reason': (
            f"{report['unreadable']:,} file(s) under this folder couldn't be checked (a permission or "
            f"I/O error). That looks like a disk problem, not a deletion, so nothing can be deleted here."
        )}
    if not (report['photos'] or report['videos']):
        return {'kind': 'none', 'reason': "No photo or video under this folder is missing, so there's nothing to delete."}
    if not report['whole_root']:
        return {'kind': 'simple'}
    unlock_at = whole_root_unlock_at(report['root'])
    rule = {
        'kind': 'whole_root',
        'root': report['root'],
        'count': report['photos'] + report['videos'],
        'unlock_at': unlock_at.isoformat() if unlock_at else None,
        'locked': unlock_at is None or now < unlock_at,
        'reason': None,
    }
    if unlock_at is None:
        rule['reason'] = (
            "The scan hasn't flagged this root as missing, empty or mostly gone, so a deletion this big "
            "can't be confirmed here. Narrow it to a smaller folder, or use the command line."
        )
    elif rule['locked']:
        rule['reason'] = (
            f"A deletion this big can only be confirmed {WHOLE_ROOT_WAIT.total_seconds() / 3600:.0f} hours "
            f"after the scan first flagged it."
        )
    return rule


def confirmation_problem(rule, confirm_root=None, confirm_count=None):
    """Why this confirmation isn't enough for the rule, or None."""
    if rule['kind'] == 'none':
        return rule['reason']
    if rule['kind'] == 'simple':
        return None
    if rule['locked']:
        return rule['reason']
    typed_root = (confirm_root or '').strip() if isinstance(confirm_root, str) else ''
    typed_count = str(confirm_count if confirm_count is not None else '').replace(',', '').strip()
    if typed_root.rstrip('/') != rule['root'].rstrip('/') or typed_count != str(rule['count']):
        return f"To delete a whole root, type its path ({rule['root']}) and the number of files ({rule['count']:,})."
    return None


# --- deleting ----------------------------------------------------------

@contextmanager
def scan_locks():
    """True if this holds both scan locks (no scan or removal pass running)."""
    with common.advisory_lock(PHOTO_SCAN_LOCK) as photos, common.advisory_lock(VIDEO_SCAN_LOCK) as videos:
        yield photos and videos


def delete_missing_rows(scan, progress=None):
    """Delete the scan's rows one at a time, so ImageFile/VideoFile.delete()
    clean up their files, checking each file once more first: one that's
    back (or can't be checked) since the scan is kept.
    Returns {'photo': deleted, 'video': deleted, 'kept': n}."""
    done = {'photo': 0, 'video': 0, 'kept': 0}
    seen = 0
    for model, label in MODELS:
        ids = scan.ids(label)
        for i in range(0, len(ids), ID_CHUNK):
            for obj in model.objects.filter(pk__in=ids[i:i + ID_CHUNK]).iterator():
                if file_status(obj.filename) == MISSING:
                    obj.delete()
                    done[label] += 1
                else:
                    done['kept'] += 1
                seen += 1
                if progress and seen % PROGRESS_EVERY == 0:
                    progress(done)
    return done


def finish(root):
    """After a deletion: if nothing under `root` is missing any more,
    dismiss its held-deletion alerts and forget the guard's first
    sightings. Returns how many alerts were dismissed."""
    left = Scan(root)
    if left.total or left.unreadable:
        return 0
    now = timezone.now()
    dismissed = 0
    for alert in _open_held_alerts(root):
        alert.dismissed = True
        alert.dismissed_at = now
        alert.save(update_fields=['dismissed', 'dismissed_at'])
        dismissed += 1
    for _, label in MODELS:
        cache.delete(removal_guard.mass_missing_pending_key(label, root))
    return dismissed


# --- the app's background job -----------------------------------------

def _job_key(alert_id):
    return f'removal_confirm.job.{alert_id}'


def get_job(alert_id):
    return cache.get(_job_key(alert_id))


def job_is_active(job, now=None):
    if not job or job.get('state') not in ACTIVE_STATES:
        return False
    try:
        updated = datetime.fromisoformat(job['updated_at'])
    except (KeyError, TypeError, ValueError):
        return False
    return (now or timezone.now()) - updated < STALE_AFTER


def start_removal(alert_id, folder, scan, requested_by):
    """Queue the deletion of the scan's rows. Returns the job, or None if
    one is already under way for this alert."""
    key = _job_key(alert_id)
    current = cache.get(key)
    if job_is_active(current):
        return None
    job = {
        'id': uuid.uuid4().hex,
        'state': 'queued',
        'folder': folder,
        'photos': scan.count('photo'),
        'videos': scan.count('video'),
        'deleted_photos': 0,
        'deleted_videos': 0,
        'kept': 0,
        'alert_dismissed': False,
        'requested_by': requested_by,
        'message': '',
        'updated_at': timezone.now().isoformat(),
    }
    if current is not None:
        cache.delete(key)
    if not cache.add(key, job, JOB_TTL_SECONDS):
        return None  # another request got there first
    from .tasks import confirm_removed_files_task
    confirm_removed_files_task.delay(alert_id, job['id'], folder, scan.fingerprint, requested_by)
    return job


def run_confirmed_removal(alert_id, job_id, folder, fingerprint, requested_by, waits=0):
    """The Celery task's body (tasks.confirm_removed_files_task)."""
    key = _job_key(alert_id)

    def save(**changes):
        # Only ever update this job's own record: if it has been replaced
        # (or lost), a newer request owns the alert now.
        job = cache.get(key)
        if not job or job.get('id') != job_id:
            return False
        job.update(changes, updated_at=timezone.now().isoformat())
        cache.set(key, job, JOB_TTL_SECONDS)
        return True

    def counts(done):
        return {'deleted_photos': done['photo'], 'deleted_videos': done['video'], 'kept': done['kept']}

    try:
        with scan_locks() as acquired:
            if not acquired:
                if waits >= MAX_WAITS:
                    message = (f"The deletion you confirmed under '{folder}' never started: a photo or video scan "
                               f"held the library for {MAX_WAITS * WAIT_SECONDS // 3600} hours. Nothing was deleted; "
                               f"confirm it again from the alert.")
                    save(state='failed', message=message)
                    common.log_error(FAILURE_SOURCE, message)
                    return
                if not save(state='waiting', message='Waiting for a photo or video scan to finish.'):
                    return
                from .tasks import confirm_removed_files_task
                confirm_removed_files_task.apply_async(
                    args=[alert_id, job_id, folder, fingerprint, requested_by],
                    kwargs={'waits': waits + 1}, countdown=WAIT_SECONDS,
                )
                return

            scan = Scan(folder)
            if scan.unreadable or scan.fingerprint != fingerprint:
                save(state='changed', message=(
                    "The files under this folder changed after the report you confirmed, so nothing was "
                    "deleted. Look at the new report and confirm again."))
                return
            if not save(state='running', message=''):
                return
            settings.LOGGER.warning(
                f"removal confirm: {requested_by} confirmed deleting {scan.count('photo')} photo(s) and "
                f"{scan.count('video')} video(s) under '{folder}' whose files are gone.")
            done = delete_missing_rows(scan, progress=lambda d: save(**counts(d)))
            dismissed = finish(root_containing(folder) or folder)
            save(state='done', alert_dismissed=dismissed > 0, **counts(done))
            settings.LOGGER.warning(
                f"removal confirm: deleted {done['photo']} photo(s) and {done['video']} video(s) under "
                f"'{folder}'; kept {done['kept']} whose file came back; dismissed {dismissed} alert(s).")
    except Exception as e:
        settings.LOGGER.exception(f"removal confirm: deleting under '{folder}' failed")
        message = (f"The deletion {requested_by} confirmed under '{folder}' stopped part-way: {e}. What was "
                   f"already deleted stays deleted; open the alert's report again to see what's left.")
        save(state='failed', message=message)
        common.log_error(FAILURE_SOURCE, message)
