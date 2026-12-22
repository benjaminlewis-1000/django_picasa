"""KeyedImageView output size cap (2026-12-20).

?height= used to be unbounded and upscaled to whatever was asked, so
anyone with the public slideshow key could pull full-resolution originals
(or allocate a multi-GB image and kill the worker), and ?height=0 fell
through to the unresized original. Output now fits the requested box but
never exceeds a 4K screen's worth of pixels in either orientation.

Run with: manage.py test api.tests.test_render_size
"""
from io import BytesIO
from unittest import mock

from django.conf import settings
from django.core.cache import cache
from PIL import Image
from rest_framework import status
from rest_framework.test import APIClient

from api.tests import ApiTestCase
from api.views import NATIVE_SIZE, _render_size, _requested_render_box, _slideshow_current_sig

LONG = settings.MAX_RENDER_LONG_EDGE
PIXELS = settings.MAX_RENDER_PIXELS


class RenderSizeTests(ApiTestCase):

    def assert_within_caps(self, size):
        self.assertLessEqual(max(size), LONG, size)
        self.assertLessEqual(size[0] * size[1], PIXELS, size)

    def test_default_box_is_a_4k_landscape_screen(self):
        box = (settings.DEFAULT_RESOLUTION_WIDTH, settings.DEFAULT_RESOLUTION_HEIGHT)
        self.assertEqual(_render_size(4032, 3024, *box), (2880, 2160))  # 4:3, same as before
        self.assertEqual(_render_size(1920, 1080, *box), (3840, 2160))  # 16:9, same as before
        self.assertEqual(_render_size(3024, 4032, *box), (1620, 2160))  # portrait, same as before
        self.assertEqual(_render_size(8000, 2000, *box), (3840, 960))   # panorama: was 8640 wide

    def test_small_images_are_still_upscaled_to_fit(self):
        self.assertEqual(_render_size(640, 480, 3840, 2160), (2880, 2160))

    def test_huge_requests_are_capped(self):
        for w, h in ((4032, 3024), (3024, 4032), (10000, 1000), (1000, 10000), (500, 500)):
            self.assert_within_caps(_render_size(w, h, 100000, 100000))

    def test_portrait_screen_box_is_allowed(self):
        self.assertEqual(_render_size(3024, 4032, 2160, 3840), (2160, 2880))

    def test_a_4k_screen_gets_exactly_its_own_size(self):
        # No double scaling: a photo with the screen's own aspect ratio,
        # from any source size, comes back at exactly the screen size.
        for src in ((1920, 1080), (4000, 2250), (5472, 3078), (7680, 4320)):
            self.assertEqual(_render_size(*src, 3840, 2160), (3840, 2160), src)   # UHD
            self.assertEqual(_render_size(src[1], src[0], 2160, 3840), (2160, 3840), src)  # portrait UHD
        for src in ((2048, 1080), (4096, 2160), (8192, 4320)):
            self.assertEqual(_render_size(*src, 4096, 2160), (4096, 2160), src)   # DCI 4K

    def test_cap_sits_just_above_4k(self):
        self.assertEqual((LONG, PIXELS), (4096, 4096 * 2160))
        # An 8K request gets the DCI pixel budget in the photo's own shape:
        # just over UHD for a 16:9 photo, exactly DCI for a DCI-shaped one.
        self.assertEqual(_render_size(1920, 1080, 7680, 4320), (3965, 2230))
        self.assertEqual(_render_size(2048, 1080, 8192, 4320), (4096, 2160))

    def test_face_types_stay_700_tall_but_capped(self):
        self.assertEqual(_render_size(4032, 3024, float('inf'), 700), (933, 700))
        self.assertEqual(_render_size(10000, 1000, float('inf'), 700), (4096, 409))


class KeyedImageSizeCapTests(ApiTestCase):
    """End to end through KeyedImageView, with the decoded photo mocked to
    a real-camera size so the output size is meaningful."""

    def setUp(self):
        super().setUp()
        cache.clear()
        self.image = self.make_image()

    def _get(self, query, client=None, w=4032, h=3024):
        photo = Image.new('RGB', (w, h), (10, 120, 200))
        with mock.patch('api.views.common.open_img_oriented', return_value=photo):
            return (client or self.client).get(
                f"/api/keyed_image/slideshow/?id={self.image.id}{query}"
            )

    def _size(self, resp):
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content[:200])
        return Image.open(BytesIO(resp.content)).size

    def test_default_is_unchanged_for_a_normal_photo(self):
        self.assertEqual(self._size(self._get('')), (2880, 2160))

    def test_oversized_height_is_capped(self):
        size = self._size(self._get('&height=5000'))
        self.assertLessEqual(max(size), LONG)
        self.assertLessEqual(size[0] * size[1], PIXELS)

    def test_width_parameter_is_honored(self):
        self.assertEqual(self._size(self._get('&width=1920')), (1920, 1440))

    def test_4k_screens_requesting_their_own_size_get_exactly_it(self):
        self.assertEqual(self._size(self._get('&width=3840&height=2160', w=4000, h=2250)), (3840, 2160))
        self.assertEqual(self._size(self._get('&width=4096&height=2160', w=4096, h=2160)), (4096, 2160))

    def test_portrait_screen_request(self):
        self.assertEqual(self._size(self._get('&width=2160&height=3840', w=3024, h=4032)), (2160, 2880))

    ZERO_OR_NEGATIVE = ('&height=0', '&height=-1', '&height=-5', '&width=0', '&width=1920&height=0')
    NOT_WHOLE_NUMBERS = ('&height=abc', '&width=1.5', '&height=', '&width=0&height=abc')

    def test_zero_or_negative_gives_the_photo_at_its_own_size_capped_at_4k(self):
        # No error response: a big photo comes back shrunk to the cap...
        expected_big = _render_size(4032, 3024, 4032, 3024)
        self.assertLessEqual(expected_big[0] * expected_big[1], PIXELS)
        self.assertLess(expected_big[0], 4032)
        # ...and a small one at exactly its own size, not upscaled.
        for query in self.ZERO_OR_NEGATIVE:
            self.assertEqual(self._size(self._get(query)), expected_big, query)
            self.assertEqual(self._size(self._get(query, w=800, h=600)), (800, 600), query)

    def test_non_numbers_are_an_error(self):
        for query in self.NOT_WHOLE_NUMBERS:
            resp = self._get(query)
            self.assertEqual(resp.status_code, status.HTTP_404_NOT_FOUND, query)
            self.assertNotEqual(resp.get('Content-Type'), 'image/jpeg', query)

    def test_requested_render_box_parsing(self):
        self.assertEqual(_requested_render_box({}), (3840, 2160))
        self.assertEqual(_requested_render_box({'width': '1920'}), (1920, 2160))
        self.assertEqual(_requested_render_box({'height': '1080'}), (3840, 1080))
        for params in ({'height': '0'}, {'height': '-1'}, {'width': '1920', 'height': '0'}):
            self.assertEqual(_requested_render_box(params), NATIVE_SIZE, params)
        for params in ({'width': 'abc'}, {'height': ''}, {'height': '1.5'}, {'width': '0', 'height': 'x'}):
            with self.assertRaises(ValueError, msg=params):
                _requested_render_box(params)

    def test_cap_applies_to_the_public_sig_path(self):
        sig = _slideshow_current_sig('image', self.image.id)
        size = self._size(self._get(f'&sig={sig}&height=5000', client=APIClient()))
        self.assertLessEqual(max(size), LONG)
        self.assertLessEqual(size[0] * size[1], PIXELS)

    def test_full_small_is_served_at_its_own_size(self):
        resp = self.client.get(f"/api/keyed_image/full_small/?id={self.image.id}")
        expected = Image.open(self.image.thumbnail_small.path).size
        self.assertEqual(self._size(resp), expected)

    def test_face_source_is_still_700_tall(self):
        face = self.make_face(self.image)
        photo = Image.new('RGB', (4032, 3024))
        with mock.patch('api.views.common.open_img_oriented', return_value=photo):
            resp = self.client.get(f"/api/keyed_image/face_source/?id={face.id}")
        self.assertEqual(self._size(resp), (933, 700))
