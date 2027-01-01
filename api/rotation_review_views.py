#! /usr/bin/env python

# Human-review surface for face_manager.rotation_audit's FLAGGED images --
# list proposed rotation corrections with a live-rotated preview URL
# (KeyedImageView's 'rotation_preview' type), and bulk confirm/dismiss them.
#
# Confirming is a cheap DB write ONLY -- the image already shows correctly
# everywhere the instant rotation_scan_state flips to CONFIRMED, via the
# shared decode chokepoint (ImageFile.confirmed_rotation_override_degrees,
# common.open_img_oriented). What still needs real (if now lightweight --
# no model inference) background work is the one-time Face box/kps
# geometry migration (face_manager.rotation_correction.
# run_rotation_correction()) -- dispatched here as an immediate on-demand
# Celery task (face_manager.correct_image_rotation_ids_task) for fast
# turnaround, with a separate, much-less-frequent scheduled sweep
# (face_manager.correct_image_rotation_task) as a safety net for whatever
# that dispatch ever misses. See CLAUDE.md's 2026-11-03/11-05/11-06
# orientation-detection write-up.

import json
import re

from django.conf import settings
from django.core import signing
from django.db import transaction
from django.db.models import Count, Q
from django.db.models.expressions import RawSQL
from django.http import HttpResponse
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

import common
from api import bulk_faces
from api.mobile_views import _clamped_limit
from api.views import _bad_request_id, _cached_reply, _reply_and_remember
from common.task_by_name import TaskByName
from face_manager.models import Face
from filepopulator.models import ROTATION_REVIEW_FIELDS, ImageFile

# By name, not imported from face_manager.tasks: importing that module loads
# the ML stack into every web worker (see common/task_by_name.py).
correct_image_rotation_ids_task = TaskByName('face_manager.correct_image_rotation_ids')

# Undo tokens for rotation-review commits (RotationReviewRestoreView). Their
# own salt, so a face undo token is refused here and the other way round.
ROTATION_UNDO_SALT = 'api.rotation_review.undo'
ROTATION_UNDO_VERSION = 1

# A seed is only ever used inside a parameterized RawSQL value, never
# string-formatted into the SQL itself -- this whitelist is just to keep
# a malformed/huge value from doing anything weird, not a SQL-injection
# guard.
_SEED_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')


def _preview_url(host_url, image):
    return (
        f"{host_url}/keyed_image/rotation_preview/?id={image.id}"
        f"&access_key={settings.RANDOM_ACCESS_KEY}"
    )


def _parse_seeded_cursor(after):
    """`after` for the seeded (shuffled) ordering is "<shuffle_key>:<id>"
    -- the id is needed as a tiebreaker since md5 collisions, while
    astronomically unlikely, aren't impossible. Returns None for a
    missing/malformed cursor (-> first page), never raises."""
    if not after or ':' not in after:
        return None
    key, _, id_part = after.rpartition(':')
    if not key:
        return None
    try:
        return key, int(id_part)
    except ValueError:
        return None


def _parse_plain_cursor(after):
    """`after` for the id-order fallback is just the last id seen."""
    try:
        return int(after)
    except (TypeError, ValueError):
        return None


class RotationReviewListView(APIView):
    """Lists ImageFiles currently FLAGGED for human rotation review.

    GET /api/rotation_review/?limit=&after=&seed=
    Returns {count, results: [{id, filename, proposed_rotation_degrees,
    face_count, preview_url, sort_key}, ...], next_after}.

    Ordering (2026-11-20): shuffled, but *stably* -- per `seed` (any
    string the frontend generates once per review session and resends
    on every page of that session), each row sorts by md5(id || seed),
    a value fixed for that id/seed pair regardless of which other rows
    are still in the FLAGGED queryset. No `seed` -> falls back to plain
    `order_by('id')` (also what an invalid/out-of-pattern seed gets,
    rather than erroring).

    Pagination (2026-12-17, replacing offset/count): keyset, not
    OFFSET. `after` is the exact `sort_key` of the last row the caller
    already has (omit it for the first page); the next page is
    "WHERE sort_key > after", via real index/value comparisons, never
    a re-derived "skip N rows" count. Each result carries its own
    `sort_key` so the frontend just echoes the last row's value back
    as `after` -- no separate running offset to track. `next_after` is
    the cursor for the next page, or null once there's nothing left.

    This replaces an earlier OFFSET-based design that was provably
    broken: offset re-derives "position N" from a COUNT every single
    request, so a new image getting FLAGGED by the background rotation
    audit *while someone is paging through the grid* (a realistic,
    continuous occurrence, not an edge case -- see CLAUDE.md's
    2026-11-06 write-up) shifts every row after it forward by one.
    That replays an already-seen row on the very next page instead of
    skipping it -- confirmed as the real cause of image 464396
    appearing twice in the grid. A keyset cursor is immune to this: it
    only ever asks "what sorts after this specific value", regardless
    of how many rows were inserted or removed anywhere else in the
    set, whether ahead of or behind the cursor.
    """

    permission_classes = (IsAuthenticated,)

    def get(self, request, *args, **kwargs):
        limit = _clamped_limit(request, default=25, maximum=200)
        seed = request.query_params.get('seed', '')
        after = request.query_params.get('after', '')

        host_url = f'https://{request.get_host()}/api'
        base_queryset = ImageFile.objects.filter(
            rotation_scan_state=ImageFile.RotationScanState.FLAGGED,
        )
        total = base_queryset.count()

        seeded = bool(_SEED_RE.match(seed))
        if seeded:
            queryset = base_queryset.annotate(
                _shuffle_key=RawSQL("md5(id::text || %s)", (seed,)),
            ).order_by('_shuffle_key', 'id')
            cursor = _parse_seeded_cursor(after)
            if cursor is not None:
                after_key, after_id = cursor
                queryset = queryset.filter(
                    Q(_shuffle_key__gt=after_key) | Q(_shuffle_key=after_key, id__gt=after_id)
                )
        else:
            queryset = base_queryset.order_by('id')
            after_id = _parse_plain_cursor(after)
            if after_id is not None:
                queryset = queryset.filter(id__gt=after_id)

        # Fetch one extra row so "is there a next page" is a real check
        # against the data, not just "was this page full" -- a page
        # that happens to end exactly at the last row must report
        # next_after=None, not a cursor pointing at nothing.
        page = list(queryset[:limit + 1])
        has_more = len(page) > limit
        page = page[:limit]

        # Every row's face count in one query, not one query per row
        # (dev_facewire AUDIT.md E8).
        face_counts = dict(
            Face.objects.filter(source_image_file_id__in=[image.id for image in page])
            .order_by()
            .values('source_image_file_id')
            .annotate(n=Count('id'))
            .values_list('source_image_file_id', 'n')
        )

        def sort_key_for(image):
            return f"{image._shuffle_key}:{image.id}" if seeded else str(image.id)

        results = [
            {
                'id': image.id,
                'filename': image.filename,
                'proposed_rotation_degrees': image.proposed_rotation_degrees,
                'face_count': face_counts.get(image.id, 0),
                'preview_url': _preview_url(host_url, image),
                'sort_key': sort_key_for(image),
            }
            for image in page
        ]
        next_after = results[-1]['sort_key'] if (has_more and results) else None
        return Response({'count': total, 'results': results, 'next_after': next_after})


def _signed_undo(user_pk, entries):
    """The undo_token for a commit's entries ([image_id, before, after] per
    image it changed, before/after holding ROTATION_REVIEW_FIELDS), or None
    if it changed nothing. Signed like api/bulk_faces.py's face bundles, with
    a salt of its own so neither restore endpoint takes the other's."""
    if not entries:
        return None
    return signing.dumps({'v': ROTATION_UNDO_VERSION, 'user': user_pk, 'images': entries},
                         salt=ROTATION_UNDO_SALT, compress=True)


def _read_undo(token, user_pk):
    """The entries of a token made by _signed_undo for this user. Raises
    bulk_faces.UndoRefused if it's expired, altered, or someone else's."""
    try:
        data = signing.loads(token, salt=ROTATION_UNDO_SALT, max_age=bulk_faces.UNDO_MAX_AGE)
    except signing.SignatureExpired:
        raise bulk_faces.UndoRefused('That action is more than a day old, so it can no longer be undone.')
    except signing.BadSignature:
        raise bulk_faces.UndoRefused("The undo information for that action isn't valid.")
    if not isinstance(data, dict) or data.get('v') != ROTATION_UNDO_VERSION or not isinstance(data.get('images'), list):
        raise bulk_faces.UndoRefused("The undo information for that action isn't valid.")
    if data.get('user') != user_pk:
        raise bulk_faces.UndoRefused('That action was made by someone else.', status=403)
    return data['images']


def _dispatch_face_moves(image_ids):
    """Once this transaction commits, start the on-demand job for the images
    whose faces are no longer in the rotation the image is shown at."""
    if not image_ids:
        return

    # The change is already saved when this runs, so a failure here (Redis
    # down, say) mustn't turn the reply into an error: the client would
    # retry, find nothing left to change, and get no undo token back
    # (AUDIT.md L28). The hourly sweep (face_manager.correct_image_rotation)
    # moves the faces instead.
    def dispatch():
        try:
            pending = [image.id for image in ImageFile.objects.filter(id__in=image_ids).order_by('id')
                       if image.face_rotation_pending]
            if pending:
                correct_image_rotation_ids_task.delay(pending)
        except Exception as e:
            settings.LOGGER.error(
                f"Couldn't start moving the faces of images {sorted(image_ids)} after a Rotation Review "
                f"change ({e!r}); the hourly correction sweep will do it."
            )
    transaction.on_commit(dispatch)


def _error_reply(message, status_code):
    return HttpResponse(json.dumps({'error': message}), content_type='application/json', status=status_code)


def _reply(kind, request, request_id, result):
    """The reply, remembered under request_id (api/views.py's reply cache) so
    a retry gets it back instead of running again."""
    _reply_and_remember(kind, request, request_id, result)
    return Response(result)


class RotationReviewBulkActionView(APIView):
    """Bulk-resolve a batch of images -- not restricted to ones the audit
    actually FLAGGED: a human can confirm a rotation the audit never
    detected at all (no faces to measure from, a wrong/missed proposal),
    as long as it isn't already confirmed with its correction applied --
    see rotation_signal_source.HUMAN.

      - `confirm`: [{"id": int, "direction": str}, ...] -- `direction` is
        the human's FINAL chosen correction (always explicit, even if it
        happens to match what the audit proposed -- there's no implicit
        "just accept the proposal" shorthand, so the frontend's rotate-
        left/right UI has one single code path regardless of whether the
        reviewer touched those buttons). Must be "cw", "ccw", or "180"
        (case-insensitive; "clockwise"/"counterclockwise"/"flip" etc also
        accepted -- see common.ROTATION_DIRECTION_TO_DEGREES for the full
        list) -- a plain direction word, never a signed angle, since a
        human reviewer doesn't think in degrees and a float just
        reintroduces a cw-vs-ccw sign-convention ambiguity. Anything else
        is rejected outright -- use `dismiss_ids` for "no rotation
        needed". Stored internally as the exact canonical degrees value
        (90.0/-90.0/180.0). Overwrites proposed_rotation_degrees with
        that value and sets
        rotation_scan_state -> CONFIRMED; an on-demand Celery task is
        then dispatched for exactly the ids that succeeded, to migrate
        their existing Faces' box/kps into the new coordinate space --
        not applied here, synchronously, inside this HTTP request.
      - `dismiss_ids`: rotation_scan_state -> DISMISSED_NOT_ROTATED,
        proposed_rotation_degrees cleared (the image isn't rotated at
        all, whether or not the audit ever proposed otherwise).

    Either action is rejected per-id (reported in `rejected`, never a
    silent no-op) for an image already CONFIRMED with its correction
    applied -- changing a finished correction isn't offered. An image
    whose confirm was undone is fine, even while its faces are still on
    their way back (the job moves them to wherever the image ends up).

    The reply carries `undo_token` (null if nothing changed): what
    RotationReviewRestoreView needs to undo or redo this commit.
    `request_id` (optional): a retry with the same one gets the first
    reply back rather than running again.
    """

    permission_classes = (IsAuthenticated,)

    def patch(self, request, *args, **kwargs):
        confirm_entries = request.data.get('confirm') or []
        dismiss_ids = request.data.get('dismiss_ids') or []
        request_id = request.data.get('request_id')
        if _bad_request_id(request_id):
            return _error_reply('request_id, if given, must be a string of 1-64 characters.', 400)
        if not isinstance(confirm_entries, list) or not isinstance(dismiss_ids, list):
            return _error_reply('confirm and dismiss_ids must be lists.', 400)
        cached = _cached_reply('rotation_review_bulk_action', request, request_id)
        if cached:
            return cached

        ScanState = ImageFile.RotationScanState
        HUMAN = ImageFile.RotationSignalSource.HUMAN

        wanted = {}  # image id -> the ROTATION_REVIEW_FIELDS to write, in request order
        rejected = []
        for entry in confirm_entries:
            try:
                image_id = int(entry['id'])
                direction = entry['direction']
            except (KeyError, TypeError, ValueError):
                rejected.append({'id': entry.get('id') if isinstance(entry, dict) else None,
                                  'reason': 'missing or invalid id/direction'})
                continue

            canonical_degrees = common.rotation_direction_to_degrees(direction)
            if canonical_degrees is None:
                rejected.append({
                    'id': image_id,
                    'reason': (
                        'direction must be "cw", "ccw", or "180" -- use dismiss_ids for '
                        '"no rotation needed"'
                    ),
                })
                continue
            wanted[image_id] = ('confirm', {
                'rotation_scan_state': ScanState.CONFIRMED,
                'proposed_rotation_degrees': canonical_degrees,
                'rotation_signal_source': HUMAN,
            })

        dismiss_targets = []
        for raw in dismiss_ids:
            try:
                dismiss_targets.append(int(raw))
            except (TypeError, ValueError):
                continue

        confirmed_ids, dismissed_count, entries = [], 0, []
        with transaction.atomic():
            ids = set(wanted) | set(dismiss_targets)
            rows = {
                row['id']: row for row in ImageFile.objects.select_for_update()
                .filter(id__in=ids).order_by('id')
                .values('id', 'rotation_applied_degrees', *ROTATION_REVIEW_FIELDS)
            }

            def settled(row):
                # Confirmed, and the job has moved its faces there.
                return (row['rotation_scan_state'] == ScanState.CONFIRMED
                        and row['proposed_rotation_degrees'] is not None
                        and row['rotation_applied_degrees']
                        == common.snap_to_canonical_rotation(row['proposed_rotation_degrees']))

            def write(image_id, row, after):
                before = {f: row[f] for f in ROTATION_REVIEW_FIELDS}
                if before != after:
                    ImageFile.objects.filter(id=image_id).update(**after)
                    entries.append([image_id, before, after])
                    # An id named in both lists is confirmed, then dismissed.
                    row.update(after)

            for image_id, (_, after) in wanted.items():
                row = rows.get(image_id)
                if row is None or settled(row):
                    rejected.append({'id': image_id, 'reason': 'no such image, or already corrected'})
                    continue
                write(image_id, row, after)
                confirmed_ids.append(image_id)

            for image_id in dict.fromkeys(dismiss_targets):
                row = rows.get(image_id)
                if row is None or settled(row):
                    continue
                # Keeps the image's signal source, as the dismiss always has.
                write(image_id, row, {
                    'rotation_scan_state': ScanState.DISMISSED_NOT_ROTATED,
                    'proposed_rotation_degrees': None,
                    'rotation_signal_source': row['rotation_signal_source'],
                })
                dismissed_count += 1

            _dispatch_face_moves([entry[0] for entry in entries])

        result = {
            'confirmed': len(confirmed_ids),
            'dismissed': dismissed_count,
            'rejected': rejected,
            'undo_token': _signed_undo(request.user.pk, entries),
        }
        return _reply('rotation_review_bulk_action', request, request_id, result)


class RotationReviewRestoreView(APIView):
    """Undo or redo one rotation-review commit (RotationReviewBulkActionView's
    undo_token).

    PATCH /api/rotation_review/restore/ {undo_token, direction: 'undo' |
    'redo', request_id (optional, as for bulk_action)}

    Same rule as undoing a face action (api/bulk_faces.py restore_faces):
    an image is put back only if its review state is still exactly what the
    commit left (undo) or found (redo); otherwise it's skipped, as
    'changed_since' or 'not_found' (deleted). One already in the state being
    restored counts as applied, with no change. The faces of an image whose
    correction this changes are moved by the same background job a confirm
    uses, right after this commits.

    Reply: {direction, applied: [image ids], skipped: [{id, reason}]}.
    """

    permission_classes = (IsAuthenticated,)

    def patch(self, request, *args, **kwargs):
        token = request.data.get('undo_token')
        direction = request.data.get('direction')
        request_id = request.data.get('request_id')
        if type(token) is not str or not token:
            return _error_reply('undo_token must be a string.', 400)
        if direction not in ('undo', 'redo'):
            return _error_reply("direction must be 'undo' or 'redo'.", 400)
        if _bad_request_id(request_id):
            return _error_reply('request_id, if given, must be a string of 1-64 characters.', 400)
        try:
            entries = _read_undo(token, request.user.pk)
        except bulk_faces.UndoRefused as e:
            return _error_reply(e.message, e.status)
        cached = _cached_reply('rotation_review_restore', request, request_id)
        if cached:
            return cached

        applied, skipped = [], []
        with transaction.atomic():
            rows = {
                row['id']: row for row in ImageFile.objects.select_for_update()
                .filter(id__in=[entry[0] for entry in entries]).order_by('id')
                .values('id', *ROTATION_REVIEW_FIELDS)
            }
            changed = []
            # An undo walks the commit's images newest first, a redo oldest
            # first (one commit names each image once, so this only matters
            # if that ever changes).
            for image_id, before, after in (reversed(entries) if direction == 'undo' else entries):
                expect, target = (after, before) if direction == 'undo' else (before, after)
                row = rows.get(image_id)
                if row is None:
                    skipped.append({'id': image_id, 'reason': 'not_found'})
                    continue
                current = {f: row[f] for f in ROTATION_REVIEW_FIELDS}
                if current == {f: target[f] for f in ROTATION_REVIEW_FIELDS}:
                    applied.append(image_id)
                    continue
                if current != {f: expect[f] for f in ROTATION_REVIEW_FIELDS}:
                    skipped.append({'id': image_id, 'reason': 'changed_since'})
                    continue
                writes = {f: target[f] for f in ROTATION_REVIEW_FIELDS}
                ImageFile.objects.filter(id=image_id).update(**writes)
                row.update(writes)
                applied.append(image_id)
                changed.append(image_id)
            _dispatch_face_moves(changed)

        result = {'direction': direction, 'applied': applied, 'skipped': skipped}
        return _reply('rotation_review_restore', request, request_id, result)
