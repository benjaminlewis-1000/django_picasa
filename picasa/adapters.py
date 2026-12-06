# adapters.py
import logging
import re
from urllib.parse import urlparse

from allauth.account.adapter import DefaultAccountAdapter
from django.conf import settings

from common.authelia import fetch_authelia_identity, AutheliaUnreachable

logger = logging.getLogger("__main__")

# Matches http:// or https:// for any exploretheworld.tech subdomain --
# same pattern picasa/settings.py's CORS_ALLOWED_ORIGIN_REGEXES uses.
_ALLOWED_REDIRECT_HOST_RE = re.compile(r'^([a-zA-Z0-9_-]+\.)*exploretheworld\.tech$')


class SubdomainRedirectAdapter(DefaultAccountAdapter):
    def add_message(self, request, level, message_template=None, message_context=None,
                     extra_tags="", message=None):
        # Every real client authenticating through this OIDC flow
        # (dev_facewire/facewires_frontend, PhotoVerify, net_slideshow) is
        # a separate app on its own subdomain that never renders Django's
        # messages template -- but the session cookie is shared across
        # all of *.exploretheworld.tech (SESSION_COOKIE_DOMAIN) and
        # SESSION_SAVE_EVERY_REQUEST keeps refreshing it, so a "Successfully
        # signed in" message added here just sits undisplayed in the
        # session indefinitely, across every subsequent login, until
        # someone happens to open /admin/ directly -- which dumps every
        # queued-up login message at once as a wall of identical banners.
        # Nothing in this deployment is meant to consume this message, so
        # don't queue it at all.
        if message_template == "account/messages/logged_in.txt":
            return
        super().add_message(request, level, message_template, message_context, extra_tags, message)

    def post_login(self, request, user, **kwargs):
        # Keep User.is_staff in sync with Authelia's own admin group
        # (settings.AUTHELIA_ADMIN_GROUP) on every login -- the single
        # source of truth for who's an admin lives in Authelia/LLDAP,
        # never a hardcoded username here. Safe to persist immediately:
        # allauth's own perform_login() flow calls adapter.login()
        # (the real django_login()) before post_login(), so `user` is
        # already the real, saved, just-authenticated account, not a
        # not-yet-connected stub.
        try:
            identity = fetch_authelia_identity(request.COOKIES)
        except AutheliaUnreachable as exc:
            logger.warning(
                "Could not reach Authelia to sync admin-group membership "
                "for %s at login: %s", user, exc,
            )
        else:
            is_admin = settings.AUTHELIA_ADMIN_GROUP in identity['groups']
            if user.is_staff != is_admin:
                user.is_staff = is_admin
                user.save(update_fields=['is_staff'])

        return super().post_login(request, user, **kwargs)

    def get_login_redirect_url(self, request):
        # Look for the dynamic ?next= parameter provided by React
        next_param = request.GET.get('next') or request.POST.get('next')

        if next_param:
            parsed = urlparse(next_param)
            # A relative path (no scheme/host) can only ever resolve
            # against this same origin -- safe by construction.
            if not parsed.netloc:
                return next_param
            # An absolute URL must resolve to a real exploretheworld.tech
            # subdomain. This checks the actual parsed hostname, not
            # whether the string contains the domain name anywhere --
            # `next=https://evil.example/?x=facewire.exploretheworld.tech`
            # used to pass the old plain substring check and redirect a
            # freshly-authenticated user to an attacker-controlled host.
            if parsed.scheme in ('http', 'https') and _ALLOWED_REDIRECT_HOST_RE.match(parsed.hostname or ''):
                return next_param

        return super().get_login_redirect_url(request)
