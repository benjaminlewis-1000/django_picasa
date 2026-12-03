"""Shared helper for cross-checking a request's Authelia session.

Authelia's own /api/verify endpoint is the single source of truth for
both session validity AND group membership -- called the exact same way
a reverse proxy would for forward-auth, forwarding whatever cookies the
browser already sent us (Authelia's own session cookie is shared across
*.exploretheworld.tech subdomains, so it's already present on requests
hitting this app). On success, Authelia echoes the session's identity
back as Remote-* response headers, Remote-Groups in particular -- so
nothing in this app ever needs its own separate copy of who's in which
group; it's always read live from Authelia.

Used by api.views.AutheliaStateView (an on-demand status check the
frontend can poll) and picasa.adapters (to keep User.is_staff in sync
with Authelia's admin group at login time). Kept in common/, not api/,
so picasa/adapters.py -- loaded as part of Django's auth app setup,
before every app is necessarily ready -- can import it without pulling
in the whole api app.
"""
import requests

AUTHELIA_VERIFY_URL = 'https://auth.exploretheworld.tech/api/verify'


class AutheliaUnreachable(Exception):
    """Authelia couldn't be reached at all (timeout, connection error) --
    distinct from a clean "not authenticated" answer. Callers decide how
    to degrade (AutheliaStateView surfaces it as a 502; the login-time
    group sync just logs and leaves is_staff unchanged rather than
    blocking login over a transient Authelia hiccup)."""


def fetch_authelia_identity(cookies, timeout=5):
    """Returns {'authenticated': bool, 'username', 'name', 'email',
    'groups': [...]}. The identity fields are None/empty whenever
    authenticated is False -- never populated from a non-200 response,
    even if a header happened to be present on it."""
    try:
        resp = requests.get(
            AUTHELIA_VERIFY_URL,
            cookies=cookies,
            headers={
                'X-Forwarded-Host': 'facewire.exploretheworld.tech',
                'X-Forwarded-Uri': '/',
                'X-Forwarded-Proto': 'https',
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise AutheliaUnreachable(str(exc)) from exc

    authenticated = resp.status_code == 200
    username = name = email = None
    groups = []
    if authenticated:
        username = resp.headers.get('Remote-User') or None
        name = resp.headers.get('Remote-Name') or None
        email = resp.headers.get('Remote-Email') or None
        raw_groups = resp.headers.get('Remote-Groups') or ''
        groups = [g.strip() for g in raw_groups.split(',') if g.strip()]

    return {
        'authenticated': authenticated,
        'username': username,
        'name': name,
        'email': email,
        'groups': groups,
    }
