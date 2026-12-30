"""Reverse geocoding: a precise lookup (Nominatim, rate-limited, cached by
coordinate) and an independent, offline nearest-metro-area fallback.

The two are deliberately separate. Nominatim resolves a coordinate to the
actual place it's in, however small or unrecognizable ("Bothell, WA");
the nearest-metro lookup instead answers "what's the closest place someone
would actually recognize" ("Seattle, WA") by searching a static, offline
dataset of populated places -- no network call, no rate limit, safe to
run for every image at ingestion time rather than just once per unique
coordinate.
"""

import csv
import math
import os
import time

from django.conf import settings
from django.db import IntegrityError, transaction
from django.db.models.functions import Round
from django.utils import timezone

MAJOR_PLACES_CSV = os.path.join(os.path.dirname(__file__), 'data', 'major_places.csv')

# Search radius bands, in km, tried in order -- the first band with any
# candidate wins (picking the largest-population place in that band),
# rather than a single flat cutoff. This is what gives "Bothell -> Seattle
# or Bellevue" (both well within the first band or two) while correctly
# leaving somewhere genuinely remote (nothing populous within the last,
# widest band) with no metro-area match at all.
SEARCH_RADIUS_BANDS_KM = [25, 50, 80]

_major_places_cache = None


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _surely_farther_than(lat, lon, plat, plon, radius_km):
    """Cheap test, before the real _haversine_km, that (plat, plon) is
    certainly more than radius_km from (lat, lon). A degree of latitude is
    ~111km everywhere, but a degree of longitude is only 111*cos(latitude)
    km: the old test used 111 for both, so places due east or west in the
    outer quarter to third of the radius (40-47N) were thrown out before the
    real distance was ever checked (dev_facewire AUDIT.md B1). The
    longitude allowance uses the most poleward latitude the circle reaches
    (where a degree is shortest), plus 10%, so this can only ever let too
    much through, never too little. Handles the +-180 meridian."""
    dlat_max = radius_km / 111.0
    if abs(plat - lat) > dlat_max:
        return True
    far_lat = min(89.0, abs(lat) + dlat_max)
    dlon_max = 1.1 * dlat_max / max(math.cos(math.radians(far_lat)), 0.01)
    dlon = abs(plon - lon) % 360.0
    dlon = min(dlon, 360.0 - dlon)
    return dlon > dlon_max


def _load_major_places():
    global _major_places_cache
    if _major_places_cache is not None:
        return _major_places_cache

    places = []
    with open(MAJOR_PLACES_CSV, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            places.append({
                'name': row['name'],
                'lat': float(row['lat']),
                'lon': float(row['lon']),
                'country_code': row['country_code'],
                'admin1_code': row['admin1_code'],
                'population': int(row['population']),
            })
    _major_places_cache = places
    return places


def search_major_places(query, limit=10):
    """Type-ahead over the offline major_places.csv gazetteer -- case-
    insensitive substring match, largest-population-first. Backs the
    geocode-review tool's editable metro field while typing; unlike
    resolve_named_place below, this is purely offline and cheap enough to
    call on every keystroke (no rate limit to respect)."""
    query = query.strip().lower()
    if not query:
        return []
    places = _load_major_places()
    matches = [p for p in places if query in p['name'].lower()]
    matches.sort(key=lambda p: p['population'], reverse=True)
    return matches[:limit]


def _exact_major_place_matches(name):
    return [p for p in search_major_places(name, limit=1000) if p['name'].lower() == name.lower()]


def resolve_correction(corrected_name, lat, lon):
    """Tier 1: exact (case-insensitive) match against the offline
    major_places.csv gazetteer, nearest-to-this-group if the name matches
    more than one place worldwide - fast, no network, covers the common
    case of correcting to another well-known metro. Tier 2: Nominatim
    forward-geocode (resolve_named_place) for anything not in that curated
    list - a smaller hometown, a national park, a landmark. Returns
    {'name', 'lat', 'lon', 'state'} (state is US-only, same reasoning as
    api/geocode_views.py's _major_place_state - Nominatim's own 'state' is
    a real name for any country, so tier 2 doesn't have that same
    limitation) or None if neither tier resolves it.

    Lives here (not api/geocode_views.py, which calls this as
    resolve_correction too) so filepopulator's own
    reconcile_metro_adjudications/run_geocoding_backfill can resolve an
    override place's coordinates without a cross-app import from
    filepopulator into api."""
    exact_matches = _exact_major_place_matches(corrected_name)
    if exact_matches:
        best = min(exact_matches, key=lambda p: _haversine_km(lat, lon, p['lat'], p['lon']))
        state = best['admin1_code'] if best['country_code'] == 'US' else None
        return {'name': best['name'], 'lat': best['lat'], 'lon': best['lon'], 'state': state}

    resolved = resolve_named_place(corrected_name)
    if resolved is None:
        return None
    return {'name': resolved['name'], 'lat': resolved['lat'], 'lon': resolved['lon'], 'state': resolved['state']}


def find_nearest_metro(lat, lon):
    """Returns (name, distance_km) for the largest populated place within
    the nearest radius band that has any candidate at all, or (None, None)
    if nothing in the dataset is within SEARCH_RADIUS_BANDS_KM[-1]."""
    places = _load_major_places()

    best_by_band = None
    for radius_km in SEARCH_RADIUS_BANDS_KM:
        candidates = []
        for place in places:
            if _surely_farther_than(lat, lon, place['lat'], place['lon'], radius_km):
                continue
            dist = _haversine_km(lat, lon, place['lat'], place['lon'])
            if dist <= radius_km:
                candidates.append((place, dist))

        if candidates:
            best_by_band = max(candidates, key=lambda c: c[0]['population'])
            break

    if best_by_band is None:
        return None, None

    place, dist = best_by_band
    return place['name'], dist


# Last-resort fallback for reverse_geocode_precise/run_geocoding_backfill
# when Nominatim genuinely has nothing usable for a coordinate (no
# city/town/village/hamlet/suburb tag, and none of the weaker
# municipality/county/state_district/borough tags either) - "the nearest
# real, named place we know of" rather than leaving it permanently
# unknown. Deliberately generous (200km) since this only ever fires when
# every other option has already failed - some real answer, even a
# distant one, communicates more than nothing, as long as the caller
# marks it approximate (GeocodeCache.locality_is_approximate) rather than
# presenting it as the actual place a photo was taken.
NAMED_PLACE_FALLBACK_RADIUS_KM = 200


def find_nearest_named_place(lat, lon, max_radius_km=NAMED_PLACE_FALLBACK_RADIUS_KM):
    """Unlike find_nearest_metro above (largest place within the nearest
    of several fixed radius bands), this picks the single NEAREST place
    in the gazetteer regardless of population, capped at max_radius_km.
    Returns (name, country_code, distance_km), or (None, None, None) if
    nothing in the dataset is within range."""
    places = _load_major_places()
    best = None
    best_dist = None
    for place in places:
        if _surely_farther_than(lat, lon, place['lat'], place['lon'], max_radius_km):
            continue
        dist = _haversine_km(lat, lon, place['lat'], place['lon'])
        if dist <= max_radius_km and (best_dist is None or dist < best_dist):
            best, best_dist = place, dist

    if best is None:
        return None, None, None
    return best['name'], best['country_code'], best_dist


# Nominatim's usage policy (operations.osmfoundation.org/policies/nominatim)
# singles out "scripts running continuously or at regular intervals" for a
# stricter cap than its general ~1/sec guidance: max 4 requests/minute,
# results cached locally. Our own traffic - a recurring hourly batch task
# (run_geocoding_backfill) plus this tool's occasional interactive
# corrections, both from the same server IP - fits exactly that
# description, and we already cache every result (GeocodeCache, keyed
# per-coordinate) as required. Applied to both RateLimiters below.
NOMINATIM_MIN_DELAY_SECONDS = 15.0  # 60s / 4 requests-per-minute

# Built once per process and reused - see the comment inside
# _get_nominatim_geocode below for why that reuse is the actual fix, not
# just an optimization.
_reverse_rate_limiter = None
_forward_rate_limiter = None


def _get_nominatim_geocode():
    global _reverse_rate_limiter
    if _reverse_rate_limiter is not None:
        return _reverse_rate_limiter

    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter

    # geopy's own default timeout is a mere 1 second, far too aggressive
    # for a real round trip to a public geocoding server -- found via a
    # real backfill run spuriously failing every lookup with
    # ReadTimeoutError (never surfaced in tests, which mock the network
    # call entirely).
    geolocator = Nominatim(user_agent=settings.NOMINATIM_USER_AGENT, timeout=10)
    # swallow_exceptions=False (geopy's RateLimiter default is True) -
    # found real, live production data 2026-09-10: a real, transient
    # failure (timeout/429/network blip) after exhausting max_retries
    # used to be silently converted to a plain `None` return, which
    # reverse_geocode_precise treats identically to "Nominatim
    # successfully found nothing here" - the two are NOT the same
    # (one is worth retrying, the other isn't), but were indistinguishable
    # in the stored data. With this off, a real failure now raises and
    # gets caught by run_geocoding_backfill's own try/except, which
    # already correctly records lookup_failed/lookup_error - that
    # handling existed from the start, it just never actually ran for
    # this specific failure mode.
    #
    # Built ONCE per process (the module-level global above) rather than
    # fresh on every call, which is what this used to do (a new
    # RateLimiter was constructed inside every reverse_geocode_precise()
    # call, i.e. once per coordinate inside run_geocoding_backfill's own
    # loop). That was a real, previously-undiscovered bug, not just a
    # missed optimization: min_delay_seconds is enforced via *instance*
    # state (RateLimiter._last_call) - a fresh instance has never made a
    # call before, so every single coordinate looked like this limiter's
    # first-ever request and got waved through with zero delay. The
    # "2 seconds between requests" this used to claim was never actually
    # happening across a batch run at all, which goes a long way toward
    # explaining how much harder we were getting rate-limited than a 2s
    # gap should cause (found investigating that 2026-09-10). Reusing one
    # instance for the process's lifetime is what makes min_delay_seconds
    # mean anything across more than a single call.
    _reverse_rate_limiter = RateLimiter(
        geolocator.reverse, min_delay_seconds=NOMINATIM_MIN_DELAY_SECONDS,
        max_retries=2, error_wait_seconds=NOMINATIM_MIN_DELAY_SECONDS,
        swallow_exceptions=False,
    )
    return _reverse_rate_limiter


def _get_nominatim_forward_geocode():
    global _forward_rate_limiter
    if _forward_rate_limiter is not None:
        return _forward_rate_limiter

    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter

    geolocator = Nominatim(user_agent=settings.NOMINATIM_USER_AGENT, timeout=10)
    # swallow_exceptions=False - same reasoning as _get_nominatim_geocode
    # above: a real failure here (this is the interactive, on-submit path
    # behind the geocode-review tool's "Save correction" button) shouldn't
    # look identical to "not a real place" - api/geocode_views.py's
    # GeocodeReviewActionView catches this specifically to tell a user
    # "try again" apart from "that isn't a place we recognize".
    #
    # max_retries=0 (unlike the reverse/batch RateLimiter above, which
    # retries twice) - confirmed for real 2026-09-10: a rate-limited (429)
    # call retrying twice, 15s apart (see NOMINATIM_MIN_DELAY_SECONDS),
    # would take 30s+ to finally raise, well past axios's 15s client-side
    # timeout in the frontend - so the specific, useful error message
    # never even arrived; the request just looked like a plain network
    # timeout with no response body at all. Retrying against an *active*
    # rate limit is futile anyway (it will almost certainly 429 again
    # seconds later) - this is a single, latency-sensitive, on-submit call
    # with a real user waiting on it, not a patient background batch job.
    # Fail fast and let the "wait about an hour" message
    # (GeocodeReviewActionView) do its job instead of silently eating the
    # time budget first. error_wait_seconds is passed anyway (unused with
    # 0 retries) only because RateLimiter's constructor asserts it's >=
    # min_delay_seconds.
    #
    # Also built once per process, same reasoning as the reverse limiter
    # above - a rapid-fire sequence of manual corrections (unlikely, but
    # possible) should still be spaced out rather than each looking like
    # this limiter's first-ever call.
    _forward_rate_limiter = RateLimiter(
        geolocator.geocode, min_delay_seconds=NOMINATIM_MIN_DELAY_SECONDS,
        max_retries=0, error_wait_seconds=NOMINATIM_MIN_DELAY_SECONDS,
        swallow_exceptions=False,
    )
    return _forward_rate_limiter


def resolve_named_place(query):
    """Forward-geocodes an arbitrary place name via Nominatim -- the
    geocode-review tool's fallback for a correction that isn't in the
    offline major_places.csv gazetteer (a hometown too small to be
    "major", a national park, a landmark, anything OSM has a name for).
    Nominatim actually resolving it *is* the realness check: there's no
    separate list of "valid" places to maintain, since a match is by
    definition real, named OSM data, not free text.

    Unlike search_major_places above, this is a single on-submit network
    call (rate-limited the same as reverse_geocode_precise), not something
    to call on every keystroke.

    Returns {'name', 'lat', 'lon', 'country', 'state', 'display_name'}, or
    None if Nominatim found nothing, or found something with no resolvable
    country (not a real place we can trust), or -- when the resolved
    country is the United States specifically -- no resolvable state
    (the one extra check the user asked for: "valid state if USA").
    """
    forward = _get_nominatim_forward_geocode()
    # addressdetails=True is NOT geopy's default for forward geocode()
    # (unlike reverse(), which returns the structured breakdown either
    # way) - without it, location.raw has no 'address' key at all, so
    # every real, correctly-resolved place (e.g. "Bremerton, WA") looked
    # like it had no resolvable country and got rejected as unrecognized.
    location = forward(query, exactly_one=True, language='en', addressdetails=True)

    if location is None:
        return None

    address = location.raw.get('address', {})
    country = address.get('country')
    state = address.get('state')

    if not country:
        return None
    if country == 'United States' and not state:
        return None

    # Nominatim has no single "the name of this place" field for a mix of
    # settlements, parks, and landmarks the way `address.city` does for a
    # settlement specifically -- `location.raw['name']` is the resolved
    # feature's own name when set (a national park, a named landmark),
    # falling back to the query text itself (a settlement's `name` is
    # often blank in the raw response even though `address.city` isn't).
    name = location.raw.get('name') or query

    return {
        'name': name,
        'lat': location.latitude,
        'lon': location.longitude,
        'country': country,
        'state': state,
        'display_name': location.address,
    }


def _extract_locality(address):
    """The locality-extraction tier logic, pulled out of
    reverse_geocode_precise so a one-off remediation pass can re-run it
    against already-cached raw_response data (see the 2026-09-10 backfill
    migration/cleanup) without needing a fresh Nominatim call - the
    address dict was already fetched and cached once; there's nothing new
    to learn from calling Nominatim again for the SAME coordinate, only
    from extracting more out of what's already there.

    First tier: an actual settlement-level tag. Second, weaker tier
    (relaxed 2026-09-10, real production data): a real Nominatim tag
    still, just a coarser one - a rural landmark/attraction/plantation
    often has an address with no city/town/etc at all, but does have a
    county or municipality, which is still a genuine, useful answer
    rather than nothing. Both tiers are real reverse-geocoded data; only
    find_nearest_named_place (run_geocoding_backfill) is an offline
    approximation, and that's the true last resort."""
    return (
        address.get('city') or address.get('town') or address.get('village')
        or address.get('hamlet') or address.get('suburb')
        or address.get('municipality') or address.get('county')
        or address.get('state_district') or address.get('borough')
    )


def reverse_geocode_precise(lat, lon):
    """Queries Nominatim for the precise place at (lat, lon). Returns a
    dict of the fields GeocodeCache stores, or raises on failure -- callers
    are expected to catch and record lookup_failed/lookup_error, same
    pattern as the rest of this app's failure handling."""
    reverse = _get_nominatim_geocode()
    location = reverse(f"{lat}, {lon}", exactly_one=True, language='en')

    if location is None:
        return {
            'locality': None, 'county': None, 'state': None, 'country': None,
            'display_name': None, 'raw_response': None,
        }

    address = location.raw.get('address', {})
    return {
        'locality': _extract_locality(address),
        'county': address.get('county'),
        'state': address.get('state'),
        'country': address.get('country'),
        'display_name': location.address,
        'raw_response': location.raw,
    }


# Reuse radius for the proximity check below -- deliberately much wider
# than GeocodeCache.ROUND_DECIMALS' ~11m grid cell (that's a cache *key*
# granularity, not a "these are close enough to share a locality"
# judgment). 150m is tight enough to be confident it's still the same
# address/block (not just "same neighborhood"), which is what actually
# matters here: many of a real photo library's still-uncached coordinates
# are someone wandering the same building/block across separate visits,
# each landing in a different ~11m cell. Confirmed against real
# production data 2026-09-10: of 1278 then-uncached coordinates, 1059
# were within this radius of an already-successful precise geocode.
GEOCODE_REUSE_RADIUS_KM = 0.15

# run_geocoding_backfill()'s own run-level failure-rate check (see its
# own comment) -- a minimum sample size avoids flagging a tiny batch
# where 1-2 failures look like a high percentage but aren't meaningful,
# and a >50% threshold is well above ordinary single-coordinate noise.
GEOCODE_FAILURE_RATE_MIN_ATTEMPTS = 5
GEOCODE_FAILURE_RATE_THRESHOLD = 0.5


def _find_nearby_precise_geocode(lat, lon, candidates, radius_km=GEOCODE_REUSE_RADIUS_KM):
    """candidates: a list of (lat, lon, dict) tuples for already-known
    PRECISE (real Nominatim tag, not the offline nearest-named-place
    fallback) geocode results -- either loaded from the DB once at the
    start of a run, or appended to during the run as new coordinates
    resolve via a REAL Nominatim call, so a later coordinate in the same
    run can reuse an earlier one too, not just rows that predate this run.
    Returns the nearest match's dict within radius_km, or None.

    Deliberately excludes locality_is_approximate rows (the offline
    fallback) as reuse sources -- propagating an already-approximate guess
    to a second, different coordinate would compound the imprecision
    rather than share a genuine answer.

    Just as deliberately, a coordinate that itself only got its answer
    via THIS reuse check (rather than a real Nominatim call) is never
    added as a candidate either -- see run_geocoding_backfill's own
    comment at its append site for why: letting reused results chain
    would let a sequence of points spaced just under radius_km apart each
    individually pass the check while drifting arbitrarily far, hop by
    hop, from the one real geocode the whole chain traces back to. Every
    candidate here is always a genuine, Nominatim-confirmed result, so
    the actual distance from any coordinate to the reason it got its
    answer is always <= radius_km, never a multi-hop accumulation."""
    best = None
    best_dist = None
    for clat, clon, data in candidates:
        if _surely_farther_than(lat, lon, clat, clon, radius_km):
            continue
        dist = _haversine_km(lat, lon, clat, clon)
        if dist <= radius_km and (best_dist is None or dist < best_dist):
            best, best_dist = data, dist
    return best


def _apply_metro_adjudication(cache_entry):
    """If this coordinate's (locality, country) has already been reviewed
    (api/geocode_views.py's GeocodeReviewActionView, or the one-time
    reconcile_metro_adjudications() cleanup below), stamp the new/retried
    row with that decision immediately so it never resurfaces for review -
    the actual fix for the "Beavercreek" bug (new coordinates landing in an
    already-validated place kept reopening the whole group for review,
    since there was nothing for a brand-new row to inherit a prior
    decision from). Only called once cache_entry.locality/country are set
    and lookup_failed is known False - a failed lookup isn't a real place
    to key an adjudication lookup on."""
    from filepopulator.models import MetroAdjudication

    adjudication = (
        MetroAdjudication.objects
        .filter(locality=cache_entry.locality, country=cache_entry.country)
        .first()
    )
    if adjudication is None:
        return
    if adjudication.use_locality_as_metro:
        cache_entry.nearest_metro_name = cache_entry.locality
        cache_entry.nearest_metro_distance_km = 0.0
        cache_entry.metro_override = True
    elif adjudication.override_metro_name:
        cache_entry.nearest_metro_name = adjudication.override_metro_name
        if adjudication.override_metro_lat is not None and adjudication.override_metro_lon is not None:
            cache_entry.nearest_metro_distance_km = _haversine_km(
                cache_entry.lat, cache_entry.lon,
                adjudication.override_metro_lat, adjudication.override_metro_lon,
            )
        cache_entry.metro_override = True
    cache_entry.metro_validated = True


def reconcile_metro_adjudications():
    """One-time cleanup (also run as a migration data step - see
    filepopulator/migrations/0038_populate_metro_adjudications.py) for data
    that predates MetroAdjudication, and safe to re-run any time as a sanity
    sweep. For every (locality, country) with at least one
    metro_validated=True GeocodeCache row: if every validated row agrees on
    the same (nearest_metro_name, metro_override) outcome, persists that as
    a MetroAdjudication row (creating or updating it, so future coordinates
    in that locality inherit it via _apply_metro_adjudication above). If
    validated rows for the same locality disagree - the exact symptom of
    the bug this exists to clean up, where a mixed group's displayed
    validated/override fields were effectively arbitrary - there's no way
    to tell which was the real human decision, so this clears
    metro_validated/metro_override on every row in that locality/country
    back to False instead of guessing, so it surfaces for a clean
    re-review.

    Returns a dict of counts for the caller/migration to log.
    """
    from filepopulator.models import GeocodeCache, MetroAdjudication

    rows = list(
        GeocodeCache.objects.filter(nearest_metro_name__isnull=False)
        .values('id', 'locality', 'country', 'nearest_metro_name', 'metro_validated', 'metro_override', 'lat', 'lon')
    )
    by_locality_country = {}
    for row in rows:
        by_locality_country.setdefault((row['locality'], row['country']), []).append(row)

    created = 0
    updated = 0
    cleared_groups = 0
    cleared_rows = 0
    for (locality, country), group_rows in by_locality_country.items():
        validated_rows = [r for r in group_rows if r['metro_validated']]
        if not validated_rows:
            continue

        signatures = {(r['nearest_metro_name'], r['metro_override']) for r in validated_rows}
        if len(signatures) > 1:
            ids = [r['id'] for r in group_rows]
            GeocodeCache.objects.filter(id__in=ids).update(metro_validated=False, metro_override=False)
            cleared_groups += 1
            cleared_rows += len(ids)
            continue

        metro_name, is_override = next(iter(signatures))
        # A validated group whose metro name already equals its own
        # locality is "use locality as metro" in effect, whether it got
        # there via the dedicated action or an old-style correction that
        # happened to type in the same name as the locality - treat it the
        # same way going forward (use_locality_as_metro=True) rather than
        # freezing it as a fixed override name: saves a pointless
        # Nominatim/gazetteer re-resolution below, and distance for this
        # mode is always 0 by definition, never a haversine computed
        # against some other reference point.
        use_locality = is_override and metro_name == locality
        override_lat = override_lon = None
        if is_override and not use_locality:
            sample = validated_rows[0]
            resolved = resolve_correction(metro_name, sample['lat'], sample['lon'])
            if resolved is not None:
                override_lat, override_lon = resolved['lat'], resolved['lon']
            # If re-resolution fails (place no longer resolvable, Nominatim
            # down, etc.) fall through with null lat/lon - a future new
            # coordinate here still inherits the override NAME via
            # _apply_metro_adjudication, just without a recomputed
            # distance; better than blocking this whole cleanup pass on a
            # live geocoding call for one historical group.

        _, was_created = MetroAdjudication.objects.update_or_create(
            locality=locality, country=country,
            defaults={
                'use_locality_as_metro': use_locality,
                'override_metro_name': metro_name if (is_override and not use_locality) else None,
                'override_metro_lat': override_lat,
                'override_metro_lon': override_lon,
            },
        )
        created += int(was_created)
        updated += int(not was_created)

    return {
        'created': created, 'updated': updated,
        'cleared_groups': cleared_groups, 'cleared_rows': cleared_rows,
    }


def run_geocoding_backfill(limit=None, dry_run=False, log=print):
    """Geocodes every distinct (rounded) GPS coordinate among ImageFiles
    that doesn't already have a GeocodeCache entry, then links matching
    ImageFile rows to it. Shared by the one-time backfill management
    command and the small recurring Celery task that picks up newly
    ingested images -- both just want "catch up whatever's uncached",
    differing only in how large a batch (`limit`) makes sense to run at
    once.

    Before calling Nominatim for a coordinate, checks for an already-known
    PRECISE geocode (this run's own results so far, plus everything
    already in GeocodeCache) within GEOCODE_REUSE_RADIUS_KM and copies its
    locality/county/state/country/display_name directly if found -- no
    network call, no rate-limit consumption. This is what keeps a large
    backlog from costing one Nominatim call per coordinate: real photo
    libraries have a lot of "wandered the same block across visits" GPS
    noise that the ~11m cache-key rounding alone doesn't catch.

    Also retries every existing lookup_failed=True row (real, previously-
    recorded failures -- timeout/429/network blip, NOT "Nominatim found
    nothing here", which is a different, non-failure outcome -- see
    swallow_exceptions=False's comment above). Found real production data
    2026-09-10: a coordinate that once failed had no path back to being
    retried at all -- the "what's missing" query below only checks whether
    a coordinate has ANY GeocodeCache row, so a failed one looked
    permanently "already cached" forever, even after whatever caused the
    failure (e.g. the rate-limit cooldown this session diagnosed) was long
    since resolved. Retries are processed before brand-new coordinates
    (already-known real places worth fixing first) and update the
    existing row in place rather than creating a new one.

    Safe to interrupt and re-run: a coordinate is only ever processed once
    it has no GeocodeCache row, so a partial run just picks up where it
    left off. A failure geocoding one coordinate is recorded
    (lookup_failed/lookup_error) rather than raised, so it can't abort the
    run for every other coordinate queued behind it.

    Returns a dict of counts: distinct, already_cached, remaining,
    retry_eligible, succeeded, failed, reused_nearby (a subset of
    succeeded that were resolved via the proximity check rather than a
    real Nominatim call), retried (how many of this run's attempts were
    retries of a previous failure), retried_succeeded, relinked_from_cache
    (see below).
    """
    from filepopulator.models import GeocodeCache, ImageFile

    has_gps = ImageFile.objects.exclude(gps_lat_decimal=-999).exclude(gps_lon_decimal=-999)

    # Standing self-heal, runs on EVERY call (not just the Nominatim-bound
    # work below) -- links any ImageFile with real GPS but no geocode FK
    # whose (rounded) coordinate is ALREADY fully resolved in
    # GeocodeCache. Without this, a second photo from an already-geocoded
    # place (ingested after a first photo from that same spot already
    # cached+linked it) sits with geocode=NULL forever: the per-
    # coordinate loop below only ever revisits a coordinate that's
    # missing from the cache or lookup_failed=True, so an
    # already-resolved coordinate is otherwise never looked at again by
    # ANY future run, no matter how many more photos land on it -- real,
    # confirmed production gap (2026-10-21): 784 of 785 distinct
    # unlinked coordinates in the Default collection were already sitting
    # in GeocodeCache, just never linked to the newer photos that shared
    # them. Pure DB lookup/update, no Nominatim calls, so it's not
    # subject to `limit` and runs in full every time.
    relink_qs = (
        has_gps.filter(geocode__isnull=True)
        .annotate(rlat=Round('gps_lat_decimal', GeocodeCache.ROUND_DECIMALS),
                  rlon=Round('gps_lon_decimal', GeocodeCache.ROUND_DECIMALS))
    )
    cache_pk_by_coord = {
        (lat, lon): pk
        for lat, lon, pk in GeocodeCache.objects.filter(lookup_failed=False).values_list('lat', 'lon', 'pk')
    }
    relinked_from_cache = 0
    for lat, lon in set(relink_qs.values_list('rlat', 'rlon')):
        cache_pk = cache_pk_by_coord.get((lat, lon))
        if cache_pk is None:
            continue
        if dry_run:
            relinked_from_cache += relink_qs.filter(rlat=lat, rlon=lon).count()
        else:
            relinked_from_cache += relink_qs.filter(rlat=lat, rlon=lon).update(geocode_id=cache_pk)
    log(f"{'Would link' if dry_run else 'Linked'} {relinked_from_cache} image(s) to an "
        f"already-cached coordinate (no Nominatim call needed).")

    coords = (
        has_gps
        .annotate(rlat=Round('gps_lat_decimal', GeocodeCache.ROUND_DECIMALS),
                  rlon=Round('gps_lon_decimal', GeocodeCache.ROUND_DECIMALS))
        .values_list('rlat', 'rlon')
        .distinct()
    )

    existing = set(GeocodeCache.objects.values_list('lat', 'lon'))
    new_coords_todo = [(lat, lon) for lat, lon in coords if (lat, lon) not in existing]
    retry_todo = list(GeocodeCache.objects.filter(lookup_failed=True).values_list('lat', 'lon'))

    log(f"Distinct coordinates with GPS: {coords.count()}")
    log(f"Already cached: {len(existing)}")
    log(f"Remaining to geocode: {len(new_coords_todo)}")
    log(f"Previously-failed coordinates eligible for retry: {len(retry_todo)}")

    result = {
        'distinct': coords.count(), 'already_cached': len(existing),
        'remaining': len(new_coords_todo), 'retry_eligible': len(retry_todo),
        'succeeded': 0, 'failed': 0, 'reused_nearby': 0,
        'retried': 0, 'retried_succeeded': 0,
        'relinked_from_cache': relinked_from_cache,
    }

    if dry_run:
        log("Dry run -- no changes written.")
        return result

    # Retries first -- these are already-known real places that hit a
    # transient failure, not brand-new unknowns; worth fixing before
    # spending the same run's budget on new coordinates. `limit` (the
    # hourly task's small-batch cap) applies to the combined queue, same
    # as it always has for new_coords_todo alone.
    todo = [(lat, lon, True) for lat, lon in retry_todo] + \
           [(lat, lon, False) for lat, lon in new_coords_todo]
    if limit is not None:
        todo = todo[:limit]

    # Loaded once, up front -- every already-cached PRECISE (real
    # Nominatim tag, not the offline fallback) result is a candidate reuse
    # source for the proximity check below. Grown in-place as this run
    # resolves its own coordinates, so a later coordinate in the same run
    # can chain off an earlier one too, not just off what predates this
    # run.
    reuse_candidates = [
        (lat, lon, {'locality': locality, 'county': county, 'state': state,
                    'country': country, 'display_name': display_name})
        for lat, lon, locality, county, state, country, display_name in
        GeocodeCache.objects.filter(lookup_failed=False, locality_is_approximate=False)
        .values_list('lat', 'lon', 'locality', 'county', 'state', 'country', 'display_name')
    ]

    start = time.time()

    for i, (lat, lon, is_retry) in enumerate(todo):
        metro_name, metro_distance = find_nearest_metro(lat, lon)

        if is_retry:
            result['retried'] += 1
            # Update the existing failed row in place rather than
            # constructing a new instance -- a fresh GeocodeCache(lat=,
            # lon=) here would be an unsaved instance with no pk, and
            # .save() would attempt an INSERT that collides with this
            # coordinate's existing row under the unique (lat, lon)
            # constraint.
            cache_entry = GeocodeCache.objects.get(lat=lat, lon=lon)
            cache_entry.lookup_failed = False
            cache_entry.lookup_error = None
        else:
            cache_entry = GeocodeCache(lat=lat, lon=lon)
        cache_entry.nearest_metro_name = metro_name
        cache_entry.nearest_metro_distance_km = metro_distance

        nearby = _find_nearby_precise_geocode(lat, lon, reuse_candidates)
        if nearby is not None:
            cache_entry.locality = nearby['locality']
            cache_entry.county = nearby['county']
            cache_entry.state = nearby['state']
            cache_entry.country = nearby['country']
            cache_entry.display_name = nearby['display_name']
            cache_entry.geocoded_at = timezone.now()
            result['succeeded'] += 1
            result['reused_nearby'] += 1
            if is_retry:
                result['retried_succeeded'] += 1
            # Deliberately NOT appended to reuse_candidates -- this result
            # was itself only ever within GEOCODE_REUSE_RADIUS_KM of its
            # own (real) anchor, not independently confirmed by Nominatim.
            # Letting a reused result seed further reuse would let a chain
            # of points spaced just under the radius apart (a real shape
            # for GPS traces along a street/metro area) each individually
            # pass the "close to the previous point" check while drifting
            # arbitrarily far, hop by hop, from the one real geocode the
            # whole chain traces back to. Every reuse must measure
            # distance directly against a genuine Nominatim result.
        else:
            try:
                precise = reverse_geocode_precise(lat, lon)
                cache_entry.locality = precise['locality']
                cache_entry.county = precise['county']
                cache_entry.state = precise['state']
                cache_entry.country = precise['country']
                cache_entry.display_name = precise['display_name']
                cache_entry.raw_response = precise['raw_response']
                cache_entry.geocoded_at = timezone.now()
                # Nominatim genuinely had nothing usable (not a failure -
                # see swallow_exceptions=False's comment above for the
                # failure case) - fall back to the nearest named place we
                # know of offline, rather than leaving this permanently
                # "unknown". Marked approximate so nothing mistakes it for
                # the actual place a photo was taken.
                if not cache_entry.locality:
                    fallback_name, fallback_country, _ = find_nearest_named_place(lat, lon)
                    if fallback_name:
                        cache_entry.locality = fallback_name
                        cache_entry.locality_is_approximate = True
                        if not cache_entry.country:
                            cache_entry.country = fallback_country
                else:
                    # A genuine, precise result -- available for later
                    # coordinates in this same run to reuse.
                    reuse_candidates.append((lat, lon, {
                        'locality': cache_entry.locality, 'county': cache_entry.county,
                        'state': cache_entry.state, 'country': cache_entry.country,
                        'display_name': cache_entry.display_name,
                    }))
                result['succeeded'] += 1
                if is_retry:
                    result['retried_succeeded'] += 1
            except Exception as e:
                cache_entry.lookup_failed = True
                cache_entry.lookup_error = str(e)
                result['failed'] += 1
                log(f"Failed to geocode ({lat}, {lon}): {e}")

        # New/retried coordinate landing in an already-reviewed locality
        # (api/geocode_views.py's GeocodeReviewActionView, or the one-time
        # reconcile_metro_adjudications cleanup) inherits that decision
        # immediately - see _apply_metro_adjudication's own comment for
        # why this is the actual fix for places resurfacing for review
        # just because new photos landed there. Skipped for a failed
        # lookup - not a real place to key an adjudication lookup on.
        if not cache_entry.lookup_failed:
            _apply_metro_adjudication(cache_entry)

        try:
            with transaction.atomic():
                cache_entry.save()
        except IntegrityError:
            # Another concurrent run already inserted this exact
            # coordinate between our "what's missing" query (computed
            # once, up front) and this save -- the recurring hourly task
            # and the one-time backfill command can genuinely run at the
            # same time. Benign: adopt the winning row instead of letting
            # an unhandled IntegrityError crash the entire batch over one
            # coordinate, the same anti-pattern this session already
            # fixed elsewhere (face_extraction, assign_faces).
            log(f"Coordinate ({lat}, {lon}) already cached by a concurrent run -- reusing it.")
            cache_entry = GeocodeCache.objects.get(lat=lat, lon=lon)

        matching = (
            has_gps
            .annotate(rlat=Round('gps_lat_decimal', GeocodeCache.ROUND_DECIMALS),
                      rlon=Round('gps_lon_decimal', GeocodeCache.ROUND_DECIMALS))
            .filter(rlat=lat, rlon=lon)
        )
        matching.update(geocode=cache_entry)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            log(f"{i + 1}/{len(todo)} coordinates processed ({elapsed:.0f}s elapsed)")

    log(f"Done. {result['succeeded']} succeeded ({result['reused_nearby']} via nearby reuse, "
        f"no Nominatim call), {result['failed']} failed, {time.time() - start:.0f}s total. "
        f"Retries: {result['retried']} attempted, {result['retried_succeeded']} now succeeded. "
        f"Also relinked {result['relinked_from_cache']} image(s) to an already-cached coordinate.")

    # Run-level failure-rate check, not per-coordinate -- a single failed
    # coordinate is routine (self-heals via the retry path above), but a
    # real outage/rate-limit event (confirmed real, 2026-09-10: Nominatim
    # temporarily blocked this server's IP after a heavy batch) fails
    # most or all of a run's real calls at once. Reused-nearby results
    # never call Nominatim at all, so they're excluded from the
    # denominator -- only real attempts count.
    real_attempts = (result['succeeded'] - result['reused_nearby']) + result['failed']
    if real_attempts >= GEOCODE_FAILURE_RATE_MIN_ATTEMPTS:
        failure_rate = result['failed'] / real_attempts
        if failure_rate > GEOCODE_FAILURE_RATE_THRESHOLD:
            message = (
                f"{result['failed']}/{real_attempts} real Nominatim call(s) failed this run "
                f"({failure_rate:.0%}) -- possible rate-limit or outage."
            )
            settings.LOGGER.error(f"run_geocoding_backfill: {message}")
            from common.error_log import log_error
            log_error('filepopulator.geocode.run_geocoding_backfill', message)

    return result
