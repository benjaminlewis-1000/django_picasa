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

import re

from django.conf import settings
from django.db.models import Count, Q
from django.db.models.expressions import RawSQL
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

import common
from api.mobile_views import _clamped_limit
from common.task_by_name import TaskByName
from face_manager.models import Face
from filepopulator.models import ImageFile

# By name, not imported from face_manager.tasks: importing that module loads
# the ML stack into every web worker (see common/task_by_name.py).
correct_image_rotation_ids_task = TaskByName('face_manager.correct_image_rotation_ids')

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


class RotationReviewBulkActionView(APIView):
    """Bulk-resolve a batch of images -- not restricted to ones the audit
    actually FLAGGED: a human can confirm a rotation the audit never
    detected at all (no faces to measure from, a wrong/missed proposal),
    as long as it hasn't already been baked in (rotation_correction_
    applied=False) -- see rotation_signal_source.HUMAN.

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
    silent no-op) once rotation_correction_applied=True for that image --
    re-correcting an already-corrected image isn't supported yet.
    """

    permission_classes = (IsAuthenticated,)

    def patch(self, request, *args, **kwargs):
        confirm_entries = request.data.get('confirm') or []
        dismiss_ids = request.data.get('dismiss_ids') or []
        ScanState = ImageFile.RotationScanState

        confirmed_ids = []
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

            updated = (
                ImageFile.objects
                .filter(id=image_id, rotation_correction_applied=False)
                .update(
                    rotation_scan_state=ScanState.CONFIRMED,
                    proposed_rotation_degrees=canonical_degrees,
                    rotation_signal_source=ImageFile.RotationSignalSource.HUMAN,
                )
            )
            if updated:
                confirmed_ids.append(image_id)
            else:
                rejected.append({
                    'id': image_id,
                    'reason': 'no such image, or already corrected',
                })

        dismissed = (
            ImageFile.objects
            .filter(id__in=dismiss_ids, rotation_correction_applied=False)
            .update(rotation_scan_state=ScanState.DISMISSED_NOT_ROTATED, proposed_rotation_degrees=None)
        )

        if confirmed_ids:
            correct_image_rotation_ids_task.delay(confirmed_ids)

        return Response({'confirmed': len(confirmed_ids), 'dismissed': dismissed, 'rejected': rejected})
