"""API views backing the frontend's Tools-tab "Fix Geocoding" screen -
letting a person review/correct find_nearest_metro()'s offline guess
(filepopulator/geocode.py) against a photo's precise reverse-geocoded
locality, and either confirm it or point it at a different real place.

Kept in its own module rather than api/views.py (already large) - same
reasoning as mobile_views.py being separate.
"""

import json

from geopy.exc import GeocoderRateLimited
from django.db.models import Count, Q
from rest_framework.permissions import IsAuthenticated
from rest_framework.views import APIView
from django.http import HttpResponse

from filepopulator.geocode import _haversine_km, resolve_correction, search_major_places
from filepopulator.models import GeocodeCache, MetroAdjudication


# GeocodeCache is keyed per-coordinate (rounded to ~11m - see its own
# ROUND_DECIMALS), not per place, so a "row per city" review table doesn't
# exist in the data as-is - it has to be built by grouping. Grouped by
# (locality, country, nearest_metro_name) rather than by nearest_metro_name
# alone: the same metro name can legitimately be the correct pick for a
# totally different, unrelated locality elsewhere, so a name-only group
# would let a correction for one place silently "fix" an unrelated
# already-correct one that happens to share a metro name.
def _group_key(row):
    return (row['locality'], row['country'], row['nearest_metro_name'])


def _build_review_groups():
    """Groups every GeocodeCache row with a metro pick by (locality,
    country, nearest_metro_name), computing image/video counts via two
    separate grouped queries rather than combining two Count(..., distinct)
    aggregates over two different to-many relations (images, videos) in
    one annotate() call -- that combination is a known Django ORM
    correctness trap (the join against each relation multiplies the other
    relation's rows, inflating both counts) rather than just a perf
    concern. Three queries total regardless of how many groups there are,
    with the actual grouping/merging done in Python."""
    base_rows = list(
        GeocodeCache.objects
        .filter(nearest_metro_name__isnull=False)
        .values('locality', 'state', 'country', 'locality_is_approximate', 'nearest_metro_name', 'lat', 'lon',
                 'nearest_metro_distance_km', 'metro_validated', 'metro_override')
    )
    image_counts = {
        _group_key(r): r['c'] for r in
        GeocodeCache.objects.filter(nearest_metro_name__isnull=False)
        .values('locality', 'country', 'nearest_metro_name')
        .annotate(c=Count('images', distinct=True))
    }
    video_counts = {
        _group_key(r): r['c'] for r in
        GeocodeCache.objects.filter(nearest_metro_name__isnull=False)
        .values('locality', 'country', 'nearest_metro_name')
        .annotate(c=Count('videos', distinct=True))
    }

    groups = {}
    for row in base_rows:
        key = _group_key(row)
        if key not in groups:
            # Best-effort US state for the metro pick itself - looked up
            # against the same offline gazetteer a correction would use
            # (nearest match if the name exists more than once worldwide),
            # not persisted anywhere. Only major_places.csv's US rows have
            # a human-readable admin1_code (the 2-letter state, e.g. "CA")
            # - every other country's admin1_code is a bare GeoNames
            # number, not worth showing. Silently None for a metro name
            # that came from a Nominatim-resolved correction not in the
            # gazetteer at all (a small hometown, a park) - nothing to
            # look up in that case.
            metro_state = _major_place_state(row['nearest_metro_name'], row['lat'], row['lon'])
            groups[key] = {
                'locality': row['locality'],
                'locality_is_approximate': row['locality_is_approximate'],
                'state': row['state'],
                'country': row['country'],
                'metro_name': row['nearest_metro_name'],
                'metro_state': metro_state,
                'metro_distance_km': row['nearest_metro_distance_km'],
                'lat': row['lat'],
                'lon': row['lon'],
                # Tentative - downgraded below the moment ANY row in this
                # group isn't validated. Fixed 2026-12-15: this used to
                # just be the first-encountered row's own flag, which made
                # a group's displayed validated status arbitrary (depended
                # on DB scan order, which Postgres gives zero guarantee for
                # without an ORDER BY) the moment a group had a mix of
                # validated and unvalidated rows - exactly the shape a
                # newly-arrived, not-yet-reviewed photo in an
                # already-validated locality produces. See CLAUDE.md's
                # "Beavercreek" writeup.
                'metro_validated': True,
                'metro_override': row['metro_override'],
                'num_coords': 0,
                'num_images': image_counts.get(key, 0) + video_counts.get(key, 0),
            }
        group = groups[key]
        if not row['metro_validated']:
            group['metro_validated'] = False
        group['metro_override'] = group['metro_override'] or row['metro_override']
        group['num_coords'] += 1

    # Sort key, in priority order: validated sinks to the bottom; within
    # "not yet validated", a row with no precise locality at all (a
    # failed/empty reverse-geocode - see CLAUDE.md's note on this) sinks
    # below every row that actually has one to compare the metro pick
    # against, since there's nothing to usefully compare there; then
    # alphabetical.
    return sorted(
        groups.values(),
        key=lambda g: (g['metro_validated'], g['locality'] is None, g['locality'] or '', g['country'] or ''),
    )


def _group_filter(locality, country, metro_name):
    # locality is nullable (failed precise lookups still get a metro
    # pick) - Q(locality=None) matches NULL correctly via Django's ORM,
    # same as the explicit __isnull checks used elsewhere in this app.
    return (
        Q(locality=locality) & Q(country=country) & Q(nearest_metro_name=metro_name)
    )


class GeocodeReviewListView(APIView):
    permission_classes = (IsAuthenticated,)

    def get(self, request, *args, **kwargs):
        results = _build_review_groups()
        validated_count = sum(1 for g in results if g['metro_validated'])

        js = {
            'metrics': {'total': len(results), 'validated': validated_count},
            'results': results,
        }
        return HttpResponse(json.dumps(js), content_type='application/json')


class GeocodeReviewSearchPlacesView(APIView):
    permission_classes = (IsAuthenticated,)

    def get(self, request, *args, **kwargs):
        query = request.query_params.get('q', '')
        matches = search_major_places(query, limit=10)
        js = {'results': [
            {
                'name': m['name'], 'country_code': m['country_code'], 'population': m['population'],
                # Human-readable only for US rows - see _major_place_state's
                # own comment. Frontend falls back to showing country_code
                # for everything else.
                'state': m['admin1_code'] if m['country_code'] == 'US' else None,
            }
            for m in matches
        ]}
        return HttpResponse(json.dumps(js), content_type='application/json')


class GeocodeReviewActionView(APIView):
    permission_classes = (IsAuthenticated,)

    def patch(self, request, *args, **kwargs):
        data = request.data
        locality = data.get('locality')
        country = data.get('country')
        metro_name = data.get('metro_name')
        action = data.get('action')

        if action not in ('validate', 'correct', 'use_locality'):
            return HttpResponse(
                json.dumps({'success': False, 'error': "action must be 'validate', 'correct', or 'use_locality'"}),
                content_type='application/json', status=400,
            )

        rows = list(GeocodeCache.objects.filter(_group_filter(locality, country, metro_name)))
        if not rows:
            return HttpResponse(
                json.dumps({'success': False, 'error': 'No matching geocode group found - it may have already been edited.'}),
                content_type='application/json', status=404,
            )

        if action == 'validate':
            for row in rows:
                row.metro_validated = True
                row.save(update_fields=['metro_validated'])
            # Persisted separately from the per-row stamp above - this is
            # what lets a brand-new coordinate landing in this same
            # locality later inherit "already reviewed, trust the
            # algorithm's pick" instead of showing up unreviewed again
            # (see geocode.py's _apply_metro_adjudication). Upsert: a
            # locality previously corrected and now re-validated as-is
            # clears any stale override.
            MetroAdjudication.objects.update_or_create(
                locality=locality, country=country,
                defaults={
                    'use_locality_as_metro': False,
                    'override_metro_name': None, 'override_metro_lat': None, 'override_metro_lon': None,
                },
            )
            return HttpResponse(json.dumps({'success': True}), content_type='application/json')

        if action == 'use_locality':
            # "Just use the precise reverse-geocoded locality itself as
            # the metro" (per the user's own request, 2026-12-15) - e.g.
            # locality "Bothell" with the algorithm proposing metro
            # "Seattle": lets a reviewer say "no, just Bothell" instead of
            # either accepting Seattle or typing in a specific
            # replacement. Only makes sense when there IS a precise
            # locality to fall back to - a failed/approximate reverse-geocode
            # has nothing more precise to offer than the metro guess itself.
            if not locality:
                return HttpResponse(
                    json.dumps({'success': False, 'error': 'No precise locality known for this group to fall back to.'}),
                    content_type='application/json', status=400,
                )

            for row in rows:
                row.nearest_metro_name = locality
                row.nearest_metro_distance_km = 0.0
                row.metro_validated = True
                row.metro_override = True
                row.save(update_fields=[
                    'nearest_metro_name', 'nearest_metro_distance_km', 'metro_validated', 'metro_override',
                ])

            # use_locality_as_metro=True rather than
            # override_metro_name=locality - the distance here is always 0
            # by definition (the metro IS the coordinate's own precise
            # place), never a haversine computed against some other
            # reference point, so there's no lat/lon to resolve or cache.
            MetroAdjudication.objects.update_or_create(
                locality=locality, country=country,
                defaults={
                    'use_locality_as_metro': True,
                    'override_metro_name': None, 'override_metro_lat': None, 'override_metro_lon': None,
                },
            )
            return HttpResponse(json.dumps({
                'success': True, 'metro_name': locality, 'metro_state': None, 'metro_distance_km': 0.0,
            }), content_type='application/json')

        # action == 'correct'
        corrected_name = (data.get('metro_name_correction') or '').strip()
        if not corrected_name:
            return HttpResponse(
                json.dumps({'success': False, 'error': 'metro_name_correction is required to correct a place.'}),
                content_type='application/json', status=400,
            )

        try:
            resolved = resolve_correction(corrected_name, rows[0].lat, rows[0].lon)
        except GeocoderRateLimited:
            # Confirmed for real 2026-09-10: Nominatim's public instance
            # rate-limits/temporarily blocks a server's IP for a cooldown
            # period (observed lasting way longer than our own 2s
            # between-request delay would suggest) once it decides a
            # client has sent too much traffic - a single heavy backfill
            # batch is enough to trigger it. There's no Retry-After we can
            # rely on (Nominatim returned "0" during the actual incident),
            # so this is a rough, honest estimate rather than a promise -
            # better than the generic "try again in a moment" this used to
            # say, which was actively misleading for what's usually a
            # much longer wait than "a moment".
            return HttpResponse(
                json.dumps({'success': False, 'error': "Likely hit Nominatim's rate limit - please wait about an hour and try again."}),
                content_type='application/json', status=429,
            )
        except Exception as e:
            # Some other real Nominatim failure (timeout/network) -
            # swallow_exceptions=False on the forward-geocode RateLimiter
            # (see geocode.py) means this now actually reaches here
            # instead of silently looking identical to "not a real place"
            # below. Distinct status/message so the frontend can tell a
            # user "try again" rather than "that place doesn't exist".
            return HttpResponse(
                json.dumps({'success': False, 'error': f'Could not reach the geocoding service - try again in a moment. ({e})'}),
                content_type='application/json', status=503,
            )
        if resolved is None:
            return HttpResponse(
                json.dumps({'success': False, 'error': f'"{corrected_name}" isn\'t a place we could recognize.'}),
                content_type='application/json', status=400,
            )

        for row in rows:
            row.nearest_metro_name = resolved['name']
            row.nearest_metro_distance_km = _haversine_km(row.lat, row.lon, resolved['lat'], resolved['lon'])
            row.metro_validated = True
            row.metro_override = True
            row.save(update_fields=[
                'nearest_metro_name', 'nearest_metro_distance_km', 'metro_validated', 'metro_override',
            ])

        # Same reasoning as the validate branch above - persists the
        # correction keyed on locality/country (never rewritten by a
        # correction, unlike nearest_metro_name) so a future coordinate in
        # this locality is born already pointed at the corrected place.
        MetroAdjudication.objects.update_or_create(
            locality=locality, country=country,
            defaults={
                'use_locality_as_metro': False,
                'override_metro_name': resolved['name'],
                'override_metro_lat': resolved['lat'],
                'override_metro_lon': resolved['lon'],
            },
        )

        return HttpResponse(json.dumps({
            'success': True,
            'metro_name': resolved['name'],
            'metro_state': resolved['state'],
            'metro_distance_km': _haversine_km(rows[0].lat, rows[0].lon, resolved['lat'], resolved['lon']),
        }), content_type='application/json')


def _exact_major_place_matches(name):
    return [p for p in search_major_places(name, limit=1000) if p['name'].lower() == name.lower()]


def _major_place_state(name, lat, lon):
    """US-only best-effort state lookup for a name already known to be a
    major_places.csv entry (major_places.csv's admin1_code is only a
    human-readable state abbreviation for US rows - every other country's
    is a bare GeoNames number). Returns None if the name isn't in the
    gazetteer at all, or the nearest match isn't in the US."""
    if not name:
        return None
    matches = _exact_major_place_matches(name)
    if not matches:
        return None
    best = min(matches, key=lambda p: _haversine_km(lat, lon, p['lat'], p['lon']))
    return best['admin1_code'] if best['country_code'] == 'US' else None
