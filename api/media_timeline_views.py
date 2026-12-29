#! /usr/bin/env python

# Tools-tab "Media Timeline" feature: how many distinct images/videos of a
# chosen set of people were taken per week/month/year. Deliberately counts
# distinct source media items, not Face rows -- one video or one busy photo
# can carry several faces of the same person (a background photo on a wall,
# a person appearing more than once in a video track-group union-merge),
# and that shouldn't inflate the count past 1 per media item per bucket.
#
# Two endpoints:
#   - MediaTimelinePeopleView: the person-picker's default sort order
#     (earliest *valid* date, trimmed).
#   - MediaTimelineCountsView: the actual bar-chart data for a chosen set
#     of people + granularity + range.

from datetime import datetime, timedelta

from django.conf import settings
from django.core.cache import cache
from django.db import connection
from django.db.models import Count
from django.db.models.functions import TruncMonth, TruncWeek, TruncYear
from django.utils import timezone
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api.views import render_404
from face_manager.models import Face, Person
from filepopulator.models import ImageFile, VideoFile

GRANULARITY_TRUNC = {
    'week': TruncWeek,
    'month': TruncMonth,
    'year': TruncYear,
}

# Hard cap on how many periods a single request can ask for -- this is a
# UI chart, not an export; keeps one bad client-side input from asking for
# a 50-year weekly series.
MAX_PERIODS = 520

# Declared-face composition across the whole library changes slowly
# (a handful of confirms/reassignments at a time, not a firehose) -- a
# short go-stale window is a fine tradeoff against repaying the people
# query's real cost (measured ~2s for 895 people even after switching it
# to a single GROUP BY) on every single tool open. Shared across all
# viewers/devices (Redis-backed CACHES, see picasa/settings.py) -- no
# explicit invalidation; it just expires.
PEOPLE_CACHE_KEY = 'media_timeline:people:v2'
PEOPLE_CACHE_TTL_SECONDS = 600
COUNTS_CACHE_TTL_SECONDS = 300

# How many of a person's earliest valid-dated faces to discard as
# potential outliers (a stuck camera clock, a bad scan date) before
# taking the minimum of what's left.
#
# Originally this used PERCENTILE_CONT(0.05) -- trim the earliest 5% of
# the person's *entire* gallery. That's wrong for exactly the case it
# was meant to guard against: it trims proportionally to gallery size,
# not to how many outliers actually exist. Found 2026-11-28 on real
# data -- Benjamin Lewis has a genuine, real cluster of 1990-93 scanned
# baby photos (dozens of faces per batch, clearly real captures, not
# noise), but they're under 5% of his ~30k total valid-dated faces
# (most of which are from 2002 onward) -- the 5th-percentile cutoff
# discarded that entire real cluster and landed in late 2002 instead.
# Jessica Lewis has far fewer total faces, so her 5th-percentile cutoff
# landed earlier in absolute terms even though her real earliest photos
# are later than Benjamin's -- an artifact of gallery size, not history,
# and exactly the "Jessica shows before Benjamin" bug the user reported.
#
# A small FIXED count instead of a percentage doesn't have this
# failure mode: a real batch of dozens of scanned photos survives
# trimming 5 regardless of how large the rest of the gallery is, while
# a handful of genuinely isolated bad-clock dates (the actual target)
# still gets removed.
OUTLIER_TRIM_COUNT = 5


class MediaTimelinePeopleView(APIView):
    """GET /api/media_timeline/people/ -- every person with at least one
    declared (confirmed) face, plus an outlier-trimmed "earliest valid
    date" (Unix seconds) computed only from faces whose source file's
    dateTakenValid is True -- a junk EXIF/placeholder date (e.g. the 1899
    default) shouldn't be able to drag the estimate around, so it's
    excluded outright rather than just trimmed by rank. See
    OUTLIER_TRIM_COUNT above for why this is a fixed count, not a
    percentile. earliest_valid_date_utc is null for a person with fewer
    than 1 valid-dated declared face -- frontend sorts those last.

    Raw SQL (a window-function ROW_NUMBER/COUNT per person, then a
    single GROUP BY MIN over the untrimmed rows) rather than a Django
    ORM Subquery-per-row annotation -- a correlated Subquery runs once
    per outer row (895 real people -> 895 separate executions, measured
    at ~4.7s on real data). This is one query, measured ~0.1-0.2s."""
    permission_classes = (IsAuthenticated,)

    def get(self, request):
        data = cache.get(PEOPLE_CACHE_KEY)
        if data is None:
            data = self._compute(request)
            cache.set(PEOPLE_CACHE_KEY, data, PEOPLE_CACHE_TTL_SECONDS)
        return Response(data)

    def _compute(self, request):
        ignored_names = tuple(settings.IGNORED_NAMES)
        with connection.cursor() as cursor:
            cursor.execute("""
                WITH ranked AS (
                    SELECT f.declared_name_id,
                           f."dateTakenUTC",
                           ROW_NUMBER() OVER (
                               PARTITION BY f.declared_name_id ORDER BY f."dateTakenUTC" ASC
                           ) AS rn,
                           COUNT(*) OVER (PARTITION BY f.declared_name_id) AS cnt
                    FROM face_manager_face f
                    INNER JOIN face_manager_person per ON f.declared_name_id = per.id
                    LEFT OUTER JOIN filepopulator_imagefile img ON f.source_image_file_id = img.id
                    LEFT OUTER JOIN filepopulator_videofile vid ON f.source_video_file_id = vid.id
                    WHERE f.declared_name_id IS NOT NULL
                      AND (img."dateTakenValid" OR vid."dateTakenValid")
                      AND NOT (per.person_name = ANY(%s))
                )
                SELECT declared_name_id, MIN("dateTakenUTC") AS earliest
                FROM ranked
                WHERE rn > LEAST(%s, cnt - 1)
                GROUP BY declared_name_id
            """, [list(ignored_names), OUTLIER_TRIM_COUNT])
            earliest_by_person = {row[0]: row[1] for row in cursor.fetchall()}

        people = (
            Person.objects.active().annotate(declared_count=Count('face_declared'))
            .filter(declared_count__gt=0)
            .exclude(person_name__in=settings.IGNORED_NAMES)
            .order_by('person_name')
            .values('id', 'person_name')
        )

        return [
            {
                'id': p['id'],
                'person_name': p['person_name'],
                'earliest_valid_date_utc': earliest_by_person.get(p['id']),
            }
            for p in people
        ]


def _period_delta(granularity, n):
    if granularity == 'week':
        return timedelta(weeks=n)
    if granularity == 'year':
        return timedelta(days=366 * n)
    # month: approximate is fine here -- only used to pick a start bound,
    # the actual bucket boundaries come from TruncMonth on real dates.
    return timedelta(days=31 * n)


def _bucket_label(granularity, dt):
    if granularity == 'week':
        return dt.date().isoformat()
    if granularity == 'year':
        return str(dt.year)
    return f"{dt.year:04d}-{dt.month:02d}"


def _build_bucket_list(granularity, start, end):
    """Canonical, data-independent list of (label, bucket_start) pairs
    covering [start, end] -- computed once so every person's series lines
    up against the same x-axis even if a person has zero media in some
    bucket."""
    buckets = []
    cur = start
    while cur <= end:
        buckets.append((_bucket_label(granularity, cur), cur))
        if granularity == 'week':
            cur = cur + timedelta(weeks=1)
        elif granularity == 'year':
            cur = cur.replace(year=cur.year + 1)
        else:
            if cur.month == 12:
                cur = cur.replace(year=cur.year + 1, month=1)
            else:
                cur = cur.replace(month=cur.month + 1)
    return buckets


def _counts_by_bucket(file_model, person_id, granularity, start, end):
    trunc = GRANULARITY_TRUNC[granularity]
    rows = (
        file_model.objects.filter(
            dateTakenValid=True,
            face__declared_name_id=person_id,
            dateTaken__gte=start,
            dateTaken__lte=end,
        )
        .annotate(bucket=trunc('dateTaken'))
        .values('bucket')
        .annotate(cnt=Count('id', distinct=True))
    )
    return {_bucket_label(granularity, r['bucket']): r['cnt'] for r in rows}


class MediaTimelineCountsView(APIView):
    """GET /api/media_timeline/counts/?person_ids=3,7,12&granularity=month&n_periods=12
    (or &start=2025-01-01&end=2026-01-01 instead of n_periods).

    Counts distinct ImageFile/VideoFile rows that have >=1 Face declared to
    the given person, bucketed by the file's own dateTaken, restricted to
    dateTakenValid=True files on both the counting query and the bucket
    boundaries -- a junk-dated file neither inflates a bucket nor forces a
    bogus bucket into existence.
    """
    permission_classes = (IsAuthenticated,)

    def get(self, request):
        granularity = request.query_params.get('granularity', 'month')
        if granularity not in GRANULARITY_TRUNC:
            return render_404(request, 'granularity must be one of: week, month, year.')

        raw_ids = request.query_params.get('person_ids', '')
        try:
            person_ids = [int(x) for x in raw_ids.split(',') if x.strip()]
        except ValueError:
            return render_404(request, 'person_ids must be a comma-separated list of integers.')
        if not person_ids:
            return render_404(request, 'person_ids is required.')

        end_str = request.query_params.get('end')
        start_str = request.query_params.get('start')
        if start_str and end_str:
            start = timezone.make_aware(datetime.fromisoformat(start_str))
            end = timezone.make_aware(datetime.fromisoformat(end_str))
        else:
            n_periods = int(request.query_params.get('n_periods', 12))
            if n_periods <= 0 or n_periods > MAX_PERIODS:
                return render_404(request, f'n_periods must be between 1 and {MAX_PERIODS}.')
            end = timezone.now()
            start = end - _period_delta(granularity, n_periods)

        # Keyed on the exact resolved params (not raw query string) so a
        # cosmetically different request (different id order, n_periods
        # vs. an equivalent explicit start/end) doesn't needlessly miss.
        cache_key = (
            f"media_timeline:counts:v1:{','.join(str(i) for i in sorted(person_ids))}:"
            f"{granularity}:{start.isoformat()}:{end.isoformat()}"
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return Response(cached)

        bucket_list = _build_bucket_list(granularity, start, end)
        labels = [b[0] for b in bucket_list]

        people = {p.id: p.person_name for p in Person.objects.filter(id__in=person_ids)}

        series = []
        for person_id in person_ids:
            if person_id not in people:
                continue
            img_counts = _counts_by_bucket(ImageFile, person_id, granularity, start, end)
            vid_counts = _counts_by_bucket(VideoFile, person_id, granularity, start, end)
            counts = [img_counts.get(label, 0) + vid_counts.get(label, 0) for label in labels]
            series.append({
                'person_id': person_id,
                'person_name': people[person_id],
                'counts': counts,
            })

        result = {'buckets': labels, 'series': series}
        cache.set(cache_key, result, COUNTS_CACHE_TTL_SECONDS)
        return Response(result)
