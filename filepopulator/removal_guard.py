"""Safety checks around deleting ImageFile/VideoFile rows whose file is
gone from disk (delete_removed_photos() / delete_removed_videos()).

Added 2026-12-20 (audit item H1). Before this, the only protection was
MISSING_FILE_GRACE_PERIOD: a row was marked missing on the first pass
and deleted 24h later. Every library root is on one disk, so a disk that
failed to mount (Docker then bind-mounts empty directories) would have
deleted every row and every tagged Face a day later.

The rules, per configured root:
1. The root must exist, be readable and not be empty -- otherwise none
   of its rows are touched.
2. If settings.REMOVAL_CONFIRM_COUNT or more of its rows go missing in
   one pass, or more than REMOVAL_BLOCK_FRACTION of them (and at least
   REMOVAL_BLOCK_MIN_COUNT), nothing under it is marked or deleted until
   a human confirms (confirm_removed_files) or the files come back.
   Moves don't count toward this: the scheduled task
   only runs the pass right after a complete scan, by which point
   create_image_file()/create_video_file() have already re-pointed a
   moved row at its new path.
3. Only "file not found" counts as missing. Permission and I/O errors
   (os.path.isfile() used to return False for those too) are treated as
   unknown and left alone.
4. Each problem raises one ApplicationError per outage, not one per run.
   A rule-2 block alerts only when two passes in a row see it (2026-12-24):
   a move that straddles a scan (files leave the old folder after the walk
   has passed the new one) looks exactly like a mass disappearance for one
   pass and resolves on the next. Nothing is marked or deleted while it
   waits. When a later pass no longer sees it, its alert is dismissed.
5. Rows outside every configured root are never touched.

A genuine removal the guards block (a whole folder deleted on purpose)
is handled by `manage.py confirm_removed_files --root <path>`, which
deletes the confirmed-missing rows directly after showing what goes.
"""
import os
import stat

from django.conf import settings
from django.core.cache import cache
from django.utils import timezone

import common

PRESENT = 'present'
MISSING = 'missing'
UNKNOWN = 'unknown'

ALERT_SOURCE = 'filepopulator.removal_guard'

# How long a first sighting of a rule-2 block is remembered while waiting
# for the next pass (the shared Redis cache; if it's lost, the alert just
# comes one pass later).
MASS_MISSING_PENDING_SECONDS = 2 * 24 * 3600


def _mass_missing_pending_key(label, root):
    return f'removal_guard.mass_missing_pending.{label}.{root}'


def _mass_missing_alert_key(label, root):
    # Text every mass_missing alert for this label and root contains, so a
    # photo alert and a video alert for the same root are told apart.
    return f"{label}s tracked under '{root}'"


def file_status(path):
    """PRESENT / MISSING / UNKNOWN for one tracked file. Only a genuine
    "not there" is MISSING; any other OSError (EIO from a failing disk,
    EACCES, a stale mount) is UNKNOWN, since it says nothing about
    whether the file still exists."""
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return MISSING
    except OSError:
        return UNKNOWN
    return PRESENT if stat.S_ISREG(st.st_mode) else MISSING


def root_problem(root):
    """None if the root looks usable, otherwise a short reason."""
    try:
        with os.scandir(root) as entries:
            for _ in entries:
                return None
        return 'is empty'
    except FileNotFoundError:
        return 'does not exist'
    except NotADirectoryError:
        return 'is not a directory'
    except OSError as e:
        return f'could not be read ({e.strerror or e})'


def alert_once(source, key, message):
    """log_error(), unless an undismissed ApplicationError from the same
    source already contains `key` -- so an outage that lasts days raises
    one alert, not one every scheduled run. Returns True if it logged."""
    from common.models import ApplicationError
    if ApplicationError.objects.filter(source=source, dismissed=False, message__contains=key).exists():
        return False
    common.log_error(source, message)
    return True


def image_roots():
    """Every root the photo scan walks: each PhotoCollection's root."""
    from .models import PhotoCollection
    return [c.root_directory for c in PhotoCollection.objects.all()]


def video_roots():
    """Every root the video scan walks: each collection's root plus its
    extra_video_roots (see load_videos_into_db())."""
    from .models import PhotoCollection
    roots = []
    for c in PhotoCollection.objects.all():
        roots.append(c.root_directory)
        roots.extend(c.extra_video_roots or [])
    return roots


def _top_folders(paths, limit=3):
    """'/a/b (520), /a/c (40)' -- where a batch of missing files lives,
    so the alert says which folder to confirm."""
    counts = {}
    for path in paths:
        folder = os.path.dirname(path)
        counts[folder] = counts.get(folder, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:limit]
    text = ', '.join(f"{folder} ({n})" for folder, n in top)
    if len(counts) > limit:
        text += f", and {len(counts) - limit} other folder(s)"
    return text


def _normalize_roots(roots):
    # Longest first, so a nested root claims its own rows rather than
    # its parent.
    cleaned = {r.rstrip('/') or '/' for r in roots if r}
    return sorted(cleaned, key=len, reverse=True)


def _root_for(path, roots):
    for root in roots:
        prefix = root if root.endswith('/') else root + '/'
        if path.startswith(prefix):
            return root
    return None


def rows_by_root(model, roots):
    """({root: [(pk, filename, missing_since), ...]}, count outside every
    root), with roots normalized and nested roots claiming their own rows."""
    roots = _normalize_roots(roots)
    by_root = {root: [] for root in roots}
    outside = 0
    for pk, filename, missing_since in model.objects.values_list('id', 'filename', 'missing_since').iterator():
        root = _root_for(filename, roots)
        if root is None:
            outside += 1
        else:
            by_root[root].append((pk, filename, missing_since))
    return by_root, outside


def run_removal_pass(model, roots, *, label, now=None):
    """Mark/clear/delete rows of `model` (ImageFile or VideoFile) under
    `roots`, applying the rules in this module's docstring.

    label: 'photo' or 'video', only used in messages.

    Returns a summary dict, mostly for tests.
    """
    now = now or timezone.now()
    grace = settings.MISSING_FILE_GRACE_PERIOD
    by_root, outside = rows_by_root(model, roots)

    summary = {
        'outside_roots': outside,
        'skipped_roots': {},
        'marked': 0, 'cleared': 0, 'deleted': 0, 'unknown': 0,
    }
    if outside:
        settings.LOGGER.warning(
            f"removal pass: {outside} {label} row(s) are outside every configured root; left untouched."
        )

    for root, rows in by_root.items():
        if not rows:
            continue

        problem = root_problem(root)
        if problem:
            summary['skipped_roots'][root] = problem
            message = (
                f"{label.capitalize()} root '{root}' {problem}, but {len(rows)} {label} row(s) are "
                f"tracked under it. Nothing under it will be marked missing or deleted until it's "
                f"back. If the disk or share isn't mounted, remount it; if the folder really was "
                f"removed on purpose, run: manage.py confirm_removed_files --root '{root}'"
            )
            settings.LOGGER.error(f"removal pass: {message}")
            alert_once(f'{ALERT_SOURCE}.root_unavailable', f"'{root}'", message)
            continue

        present, missing, unknown = [], [], []
        newly_missing_files = []
        for pk, filename, missing_since in rows:
            status = file_status(filename)
            if status == PRESENT:
                present.append((pk, missing_since))
            elif status == MISSING:
                missing.append((pk, missing_since))
                if missing_since is None:
                    newly_missing_files.append(filename)
            else:
                unknown.append(pk)

        # Clearing a stale missing_since is always safe -- the file is
        # demonstrably there -- so it happens even for a blocked root.
        reappeared = [pk for pk, missing_since in present if missing_since is not None]
        if reappeared:
            summary['cleared'] += model.objects.filter(pk__in=reappeared).update(missing_since=None)

        if unknown:
            summary['unknown'] += len(unknown)
            message = (
                f"{len(unknown)} {label} file(s) under '{root}' couldn't be checked (permission or "
                f"I/O error -- possibly a failing disk). They were left alone, not marked missing."
            )
            settings.LOGGER.error(f"removal pass: {message}")
            alert_once(f'{ALERT_SOURCE}.unreadable_files', f"'{root}'", message)

        # Only rows that weren't already marked count: this is about a
        # sudden disappearance. Rows marked on an earlier pass carry on
        # through the grace period.
        newly_missing = [pk for pk, missing_since in missing if missing_since is None]
        n_new = len(newly_missing)
        looks_like_bad_disk = (
            n_new >= settings.REMOVAL_BLOCK_MIN_COUNT
            and n_new > settings.REMOVAL_BLOCK_FRACTION * len(rows)
        )
        needs_confirmation = n_new >= settings.REMOVAL_CONFIRM_COUNT
        pending_key = _mass_missing_pending_key(label, root)
        if looks_like_bad_disk or needs_confirmation:
            summary['skipped_roots'][root] = f'{n_new} of {len(rows)} files newly missing at once'
            if cache.get(pending_key) is None:
                # First pass to see it: hold off, alert only if the next one does too.
                cache.set(pending_key, now.isoformat(), MASS_MISSING_PENDING_SECONDS)
                settings.LOGGER.warning(
                    f"removal pass: {n_new} of the {len(rows)} {label}s under '{root}' went missing at "
                    f"once; nothing marked. Alerting if the next pass still sees it (a move in "
                    f"progress resolves itself). Mostly under: {_top_folders(newly_missing_files)}."
                )
                continue
            if looks_like_bad_disk:
                why = (
                    f"more than {settings.REMOVAL_BLOCK_FRACTION:.0%} of them, which looks like the "
                    f"wrong disk or an emptied folder"
                )
            else:
                why = f"{settings.REMOVAL_CONFIRM_COUNT} or more at once needs a human to confirm it"
            message = (
                f"{n_new} of the {len(rows)} {label}s tracked under '{root}' went missing at once -- "
                f"{why}. Nothing under it will be marked missing or deleted until you confirm, or the "
                f"files come back (a move inside the library resolves itself on the next scan). Mostly "
                f"under: {_top_folders(newly_missing_files)}. If they really were removed on purpose, "
                f"run: manage.py confirm_removed_files --root '<folder>' (use one of the folders above, "
                f"or '{root}' for all of them)."
            )
            settings.LOGGER.error(f"removal pass: {message}")
            alert_once(f'{ALERT_SOURCE}.mass_missing', _mass_missing_alert_key(label, root), message)
            continue

        # Not (or no longer) a mass disappearance: forget a first sighting,
        # and dismiss an alert this resolved (files back, moved, or confirmed).
        cache.delete(pending_key)
        from common.models import ApplicationError
        resolved = ApplicationError.objects.filter(
            source=f'{ALERT_SOURCE}.mass_missing', dismissed=False,
            message__contains=_mass_missing_alert_key(label, root),
        ).update(dismissed=True, dismissed_at=now)
        if resolved:
            settings.LOGGER.info(
                f"removal pass: '{root}' no longer has a mass disappearance of {label}s; "
                f"dismissed {resolved} alert(s).")

        if newly_missing:
            summary['marked'] += model.objects.filter(pk__in=newly_missing).update(missing_since=now)

        expired = [
            pk for pk, missing_since in missing
            if missing_since is not None and now - missing_since >= grace
        ]
        # Per-instance delete(), not a queryset delete, so ImageFile/
        # VideoFile.delete()'s overrides clean up thumbnails and each
        # Face's own thumbnail file.
        for obj in model.objects.filter(pk__in=expired).iterator():
            obj.delete()
            summary['deleted'] += 1

    return summary
