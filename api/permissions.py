# permissions.py
import hmac

from rest_framework import permissions
from django.conf import settings


class HasSlideshowKeyOrAuthenticated(permissions.BasePermission):
    """A real authenticated user gets through for any method. A caller
    holding only the slideshow key gets READ-ONLY access (GET/HEAD/
    OPTIONS), never a write.

    The slideshow key is compiled into net_slideshow's JS bundle, so it
    has to be treated as public: whatever it unlocks, anyone who can load
    the slideshow page can do. Until 2026-12-19 this class never looked at
    the HTTP method, and VideoViewSet (then a full ModelViewSet) used it --
    so the key alone could PATCH or DELETE any VideoFile, and a DELETE
    cascades to every Face on that video. The kiosk only ever reads.
    """

    def has_permission(self, request, view):
        # 1. Authenticated session/bearer users.
        if request.user and request.user.is_authenticated:
            return True

        # 2. Slideshow key: read-only regardless of what the view allows.
        if request.method not in permissions.SAFE_METHODS:
            return False

        # Header first (X-Slideshow-Key -> HTTP_X_SLIDESHOW_KEY), with a
        # ?key= query-param fallback for direct raw <img> URLs.
        provided_key = request.META.get('HTTP_X_SLIDESHOW_KEY') or request.query_params.get('key')
        expected_key = getattr(settings, 'SLIDESHOW_API_KEY', None)
        if not expected_key or not provided_key:
            return False
        # Constant-time comparison -- a plain == leaks, via response
        # timing, how many leading characters matched.
        return hmac.compare_digest(str(provided_key), str(expected_key))
