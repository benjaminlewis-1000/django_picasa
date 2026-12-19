# throttles.py
#
# Rate limits for the public, slideshow-key-gated endpoints (image_list,
# keyed_image/slideshow, keyed_video). These are the only endpoints
# reachable with nothing but the low-trust slideshow key baked into
# net_slideshow's public JS bundle - so unlike the rest of the API
# (which requires a real Authelia session), there's no real identity
# behind a request here, just an IP. Keyed by IP rather than the
# slideshow key itself, since the key is a single shared secret everyone
# with the bundle has - throttling by key alone would mean one scraper's
# activity could rate-limit the actual kiosk too.
#
# Real session-authenticated requests never get throttled at all --
# get_cache_key() returning None is DRF's documented "skip this
# throttle entirely" signal. This was previously only a claim in this
# comment, not actually implemented (confirmed real 2026-10-26: a
# session-authenticated frontend burst-loading face thumbnails via
# KeyedImageView's access_key-gated types was getting 429'd exactly
# like an anonymous caller would, since get_cache_key() never checked
# request.user.is_authenticated at all) -- now it's real.
import ipaddress

from rest_framework.throttling import SimpleRateThrottle


def _valid_ip(value):
    value = (value or '').strip()
    if not value:
        return None
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return None


def client_ip(request):
    """The caller's real IP, for rate limiting.

    DRF's default get_ident() (with NUM_PROXIES unset, as here) uses the
    ENTIRE X-Forwarded-For header verbatim -- and that header starts with
    whatever the client itself sent. Confirmed live 2026-12-19: a request
    through the public Cloudflare URL carrying "X-Forwarded-For: <fake>"
    was throttled under the identity "<fake>,<real IP>", so sending a new
    fake value per request got a fresh bucket every time and no throttle
    ever applied.

    Order of trust:
    1. CF-Connecting-IP -- set by Cloudflare's edge and overwritten if a
       client sends its own, so it's authoritative for tunnel traffic.
    2. The LAST X-Forwarded-For entry -- the one the nearest proxy
       (Cloudflare) appended; anything before it is client-supplied.
    3. REMOTE_ADDR -- a direct connection with no proxy in front.

    (1) and (2) are only trustworthy because the public path is
    Cloudflare -> cloudflared -> gunicorn. Anything that can reach
    gunicorn directly (published port 44480) can forge them, which is why
    that port should only listen on localhost.
    """
    ip = _valid_ip(request.META.get('HTTP_CF_CONNECTING_IP'))
    if ip:
        return ip
    xff = request.META.get('HTTP_X_FORWARDED_FOR', '')
    if xff:
        ip = _valid_ip(xff.split(',')[-1])
        if ip:
            return ip
    return _valid_ip(request.META.get('REMOTE_ADDR')) or 'unknown'


class _AnonymousOnlyIpThrottle(SimpleRateThrottle):
    """Skips authenticated users entirely; keys anonymous callers by
    client_ip() rather than DRF's spoofable default."""

    def get_cache_key(self, request, view):
        if request.user.is_authenticated:
            return None
        return self.cache_format % {
            'scope': self.scope,
            'ident': client_ip(request),
        }


class SlideshowListThrottle(_AnonymousOnlyIpThrottle):
    scope = 'slideshow_list'


class SlideshowMediaThrottle(_AnonymousOnlyIpThrottle):
    """The sig-gated media path (KeyedImageView's type='slideshow',
    KeyedVideoView) -- a per-photo/per-video, time-boxed token, not a
    shared secret. This is the real slideshow kiosk's own normal,
    continuous traffic, so it gets the more generous rate."""
    scope = 'slideshow_media'


class AccessKeyMediaThrottle(_AnonymousOnlyIpThrottle):
    """KeyedImageView's other types (face_array/face_source/
    face_highlight/full_small) when accessed unauthenticated, via the
    shared, unscoped RANDOM_ACCESS_KEY rather than a per-item sig --
    lower trust than the sig-gated path above (one leaked key grants
    access to every face/image, not just one), so a tighter rate."""
    scope = 'access_key_media'
