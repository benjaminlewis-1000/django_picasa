"""Regression tests for the 2026-12-19 access-key / throttle fixes.

- RANDOM_ACCESS_KEY used to be random.choice() right after
  random.seed(<today's date>) in settings.py, so anyone who read the
  (public) code could compute it. It's now an HMAC of SECRET_KEY.
- KeyedImageView print()ed the real key on every invalid-key attempt.
- Every throttle keyed callers by DRF's default get_ident(), which (with
  NUM_PROXIES unset) is the whole client-supplied X-Forwarded-For header,
  so a fresh fake value per request dodged every rate limit. Confirmed
  live against production before the fix.

Run with: manage.py test api.tests.test_access_key_and_throttle
"""
import contextlib
import datetime
import hashlib
import hmac
import io
import random
import string
from unittest import mock

from django.conf import settings
from django.core.cache import cache
from django.test import RequestFactory
from rest_framework import status
from rest_framework.test import APIClient

from api.throttles import AccessKeyMediaThrottle, client_ip

from api.tests import ApiTestCase


class RandomAccessKeyDerivationTests(ApiTestCase):

    def test_key_is_an_hmac_of_secret_key(self):
        expected = hmac.new(
            settings.SECRET_KEY.encode(), b'django_picasa.random_access_key.v1', hashlib.sha256,
        ).hexdigest()[:32]
        self.assertEqual(settings.RANDOM_ACCESS_KEY, expected)
        self.assertEqual(len(settings.RANDOM_ACCESS_KEY), 32)

    def test_key_is_not_derivable_from_the_date(self):
        # Exactly what the old code computed. Checked for a window of
        # days, since the old key depended on whichever day the process
        # happened to start.
        alphabet = string.ascii_letters + string.digits
        today = datetime.date.today()
        state = random.getstate()
        try:
            for offset in range(-7, 8):
                d = today + datetime.timedelta(days=offset)
                random.seed(d.year * 10000 + d.month * 100 + d.day)
                old_style = ''.join(random.choice(alphabet) for _ in range(32))
                self.assertNotEqual(settings.RANDOM_ACCESS_KEY, old_style, d)
        finally:
            random.setstate(state)


class KeyedImageViewAccessKeyTests(ApiTestCase):

    def setUp(self):
        super().setUp()
        cache.clear()
        self.image = self.make_image()
        self.face = self.make_face(self.image)

    def test_invalid_key_is_rejected_without_logging_the_real_key(self):
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            resp = self.anon_client.get(
                f'/api/keyed_image/face_array/?id={self.face.id}&access_key=wrong-key',
            )
        self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND)
        self.assertNotIn(settings.RANDOM_ACCESS_KEY, captured.getvalue())
        self.assertNotIn(settings.RANDOM_ACCESS_KEY, resp.content.decode())

    def test_valid_key_still_works(self):
        resp = self.anon_client.get(
            f'/api/keyed_image/face_array/?id={self.face.id}&access_key={settings.RANDOM_ACCESS_KEY}',
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)

    def test_mobile_endpoint_urls_use_the_current_key(self):
        # PhotoVerify only ever uses URLs the server hands it, so those
        # must carry the (new) key, or every mobile thumbnail 404s.
        resp = self.client.get(f'/api/mobile/unlabeled_instance/{self.face.id}/')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertIn(f'access_key={settings.RANDOM_ACCESS_KEY}', resp.json()['face_img_url'])


class ClientIpTests(ApiTestCase):

    def _request(self, **meta):
        return RequestFactory().get('/', **meta)

    def test_cf_connecting_ip_wins_over_everything(self):
        req = self._request(
            HTTP_CF_CONNECTING_IP='198.51.100.9',
            HTTP_X_FORWARDED_FOR='203.0.113.7, 198.51.100.200',
            REMOTE_ADDR='172.18.0.3',
        )
        self.assertEqual(client_ip(req), '198.51.100.9')

    def test_last_forwarded_entry_is_used_not_the_client_supplied_ones(self):
        # The shape seen live: "<whatever the client sent>,<real IP>".
        req = self._request(HTTP_X_FORWARDED_FOR='203.0.113.7,198.51.100.200', REMOTE_ADDR='172.18.0.3')
        self.assertEqual(client_ip(req), '198.51.100.200')

    def test_garbage_headers_fall_back_to_remote_addr(self):
        req = self._request(
            HTTP_CF_CONNECTING_IP='not-an-ip', HTTP_X_FORWARDED_FOR='also, junk',
            REMOTE_ADDR='172.18.0.3',
        )
        self.assertEqual(client_ip(req), '172.18.0.3')

    def test_no_proxy_headers_uses_remote_addr(self):
        self.assertEqual(client_ip(self._request(REMOTE_ADDR='192.0.2.5')), '192.0.2.5')

    def test_ipv6_is_normalized(self):
        req = self._request(HTTP_CF_CONNECTING_IP='2001:DB8::1')
        self.assertEqual(client_ip(req), '2001:db8::1')


class ThrottleSpoofingTests(ApiTestCase):
    """End to end through KeyedImageView's access-key path at 2/min."""

    def setUp(self):
        super().setUp()
        cache.clear()
        self.image = self.make_image()
        self.face = self.make_face(self.image)
        self.url = (
            f'/api/keyed_image/face_array/?id={self.face.id}'
            f'&access_key={settings.RANDOM_ACCESS_KEY}'
        )

    @mock.patch.object(AccessKeyMediaThrottle, 'THROTTLE_RATES', {'access_key_media': '2/min'})
    def test_rotating_a_fake_forwarded_for_no_longer_dodges_the_limit(self):
        client = APIClient()
        codes = [
            client.get(self.url, HTTP_X_FORWARDED_FOR=f'203.0.113.{i}, 198.51.100.200').status_code
            for i in range(1, 4)
        ]
        self.assertEqual(codes, [200, 200, 429])

    @mock.patch.object(AccessKeyMediaThrottle, 'THROTTLE_RATES', {'access_key_media': '2/min'})
    def test_rotating_forwarded_for_behind_a_fixed_cf_ip_is_still_throttled(self):
        client = APIClient()
        codes = [
            client.get(
                self.url, HTTP_CF_CONNECTING_IP='198.51.100.200',
                HTTP_X_FORWARDED_FOR=f'203.0.113.{i}',
            ).status_code
            for i in range(1, 4)
        ]
        self.assertEqual(codes, [200, 200, 429])

    @mock.patch.object(AccessKeyMediaThrottle, 'THROTTLE_RATES', {'access_key_media': '2/min'})
    def test_different_real_clients_get_separate_buckets(self):
        client = APIClient()
        for real_ip in ('198.51.100.1', '198.51.100.2', '198.51.100.3'):
            resp = client.get(self.url, HTTP_CF_CONNECTING_IP=real_ip)
            self.assertEqual(resp.status_code, status.HTTP_200_OK, real_ip)
