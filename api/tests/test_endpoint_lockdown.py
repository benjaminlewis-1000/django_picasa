"""Regression tests for the 2026-12-19 write-endpoint lockdown.

Before this, several generic DRF routes allowed writes they never should
have:
- /api/videos/ was a full ModelViewSet reachable with just the slideshow
  key (which ships in net_slideshow's public JS bundle), so anyone who
  could load the slideshow page could PATCH or DELETE any video -- and a
  DELETE cascades to every Face on it.
- /api/images/, /api/directories/, /api/faces/ were full ModelViewSets
  for any logged-in user (delete rows, repoint ImageFile.filename,
  upload an arbitrary face_thumbnail, set declared_name directly).
- /api/users/ and /api/mygroups/ were full CRUD for any logged-in user,
  so a non-admin could change another account's email.

None of the real clients ever used those generic write routes, only
list/retrieve and the custom @action routes, which these tests also
check still work.

Run with: manage.py test api.tests.test_endpoint_lockdown
"""
from django.contrib.auth.models import Group, User
from django.test import override_settings
from rest_framework import status
from rest_framework.request import Request
from rest_framework.test import APIClient, APIRequestFactory

from api.permissions import HasSlideshowKeyOrAuthenticated
from face_manager.models import Face, Person
from filepopulator.models import Directory, ImageFile, PhotoCollection, VideoFile

from api.tests import ApiTestCase, _ensure_default_photo_collection

TEST_SLIDESHOW_KEY = 'test-slideshow-key-for-lockdown-tests'


def _make_video(name='lockdown.mp4'):
    _ensure_default_photo_collection()
    collection = PhotoCollection.objects.get(is_default=True)
    directory, _ = Directory.objects.get_or_create(
        dir_path='/videos/lockdown_test', defaults={'collection': collection},
    )
    return VideoFile.objects.create(
        filename=f'/videos/lockdown_test/{name}', directory=directory,
        width=100, height=100, duration_seconds=10, isProcessed=True,
    )


class HasSlideshowKeyOrAuthenticatedUnitTests(ApiTestCase):
    """The permission class directly, independent of any one view."""

    def _has_permission(self, method, key=None, user=None):
        factory = APIRequestFactory()
        headers = {'HTTP_X_SLIDESHOW_KEY': key} if key is not None else {}
        django_request = getattr(factory, method)('/anything/', **headers)
        request = Request(django_request)
        if user is not None:
            request.user = user
        return HasSlideshowKeyOrAuthenticated().has_permission(request, view=None)

    @override_settings(SLIDESHOW_API_KEY=TEST_SLIDESHOW_KEY)
    def test_key_allows_safe_methods(self):
        for method in ('get', 'head', 'options'):
            self.assertTrue(self._has_permission(method, key=TEST_SLIDESHOW_KEY), method)

    @override_settings(SLIDESHOW_API_KEY=TEST_SLIDESHOW_KEY)
    def test_key_never_allows_unsafe_methods(self):
        for method in ('post', 'put', 'patch', 'delete'):
            self.assertFalse(self._has_permission(method, key=TEST_SLIDESHOW_KEY), method)

    @override_settings(SLIDESHOW_API_KEY=TEST_SLIDESHOW_KEY)
    def test_wrong_or_missing_key_denied(self):
        self.assertFalse(self._has_permission('get', key='not-the-key'))
        self.assertFalse(self._has_permission('get', key=''))
        self.assertFalse(self._has_permission('get'))

    @override_settings(SLIDESHOW_API_KEY='')
    def test_unset_server_key_denies_even_an_empty_provided_key(self):
        self.assertFalse(self._has_permission('get', key=''))

    def test_authenticated_user_still_allowed_any_method(self):
        for method in ('get', 'post', 'put', 'patch', 'delete'):
            self.assertTrue(self._has_permission(method, user=self.user), method)


@override_settings(SLIDESHOW_API_KEY=TEST_SLIDESHOW_KEY)
class SlideshowKeyCannotWriteVideosTests(ApiTestCase):

    def setUp(self):
        super().setUp()
        self.video = _make_video()
        self.key_client = APIClient()
        self.key_client.credentials(HTTP_X_SLIDESHOW_KEY=TEST_SLIDESHOW_KEY)

    def test_key_can_still_read_videos(self):
        resp = self.key_client.get('/api/videos/')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        resp = self.key_client.get(f'/api/videos/{self.video.id}/')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)

    def test_key_cannot_delete_a_video(self):
        resp = self.key_client.delete(f'/api/videos/{self.video.id}/')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertTrue(VideoFile.objects.filter(pk=self.video.pk).exists())

    def test_key_cannot_modify_a_video(self):
        for method in ('patch', 'put'):
            resp = getattr(self.key_client, method)(
                f'/api/videos/{self.video.id}/', {'filename': '/etc/evil.mp4'}, format='json',
            )
            self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN, method)
        self.video.refresh_from_db()
        self.assertEqual(self.video.filename, '/videos/lockdown_test/lockdown.mp4')

    def test_key_cannot_create_a_video(self):
        before = VideoFile.objects.count()
        resp = self.key_client.post('/api/videos/', {'filename': '/videos/x/new.mp4'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(VideoFile.objects.count(), before)

    def test_query_param_key_is_also_read_only(self):
        anon = APIClient()
        self.assertEqual(
            anon.get(f'/api/videos/?key={TEST_SLIDESHOW_KEY}').status_code, status.HTTP_200_OK,
        )
        resp = anon.delete(f'/api/videos/{self.video.id}/?key={TEST_SLIDESHOW_KEY}')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertTrue(VideoFile.objects.filter(pk=self.video.pk).exists())


class GenericWriteRoutesRemovedTests(ApiTestCase):
    """Even an admin gets 405 on the generic create/update/destroy routes
    now -- they're gone, not just permission-gated. self.client is
    is_staff=True (see ApiTestCase.setUp)."""

    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.face = self.make_face(self.image)
        self.video = _make_video()
        self.directory = self.image.directory

    def _assert_detail_writes_rejected(self, url):
        for method in ('put', 'patch'):
            resp = getattr(self.client, method)(url, {}, format='json')
            self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED, f'{method} {url}')
        resp = self.client.delete(url)
        self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED, f'delete {url}')

    def test_image_detail_writes_rejected_and_row_untouched(self):
        original_filename = self.image.filename
        self._assert_detail_writes_rejected(f'/api/images/{self.image.id}/')
        resp = self.client.patch(
            f'/api/images/{self.image.id}/', {'filename': '/etc/passwd.jpg'}, format='json',
        )
        self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED)
        self.image.refresh_from_db()
        self.assertEqual(self.image.filename, original_filename)
        self.assertTrue(Face.objects.filter(pk=self.face.pk).exists())

    def test_face_detail_writes_rejected_and_row_untouched(self):
        original_name_id = self.face.declared_name_id
        self._assert_detail_writes_rejected(f'/api/faces/{self.face.id}/')
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name_id, original_name_id)

    def test_video_and_directory_detail_writes_rejected(self):
        self._assert_detail_writes_rejected(f'/api/videos/{self.video.id}/')
        self._assert_detail_writes_rejected(f'/api/directories/{self.directory.id}/')
        self.assertTrue(VideoFile.objects.filter(pk=self.video.pk).exists())
        self.assertTrue(Directory.objects.filter(pk=self.directory.pk).exists())

    def test_list_creates_rejected(self):
        counts_before = (
            ImageFile.objects.count(), Face.objects.count(),
            VideoFile.objects.count(), Directory.objects.count(),
        )
        for url in ('/api/images/', '/api/faces/', '/api/videos/', '/api/directories/'):
            resp = self.client.post(url, {}, format='json')
            self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED, url)
        counts_after = (
            ImageFile.objects.count(), Face.objects.count(),
            VideoFile.objects.count(), Directory.objects.count(),
        )
        self.assertEqual(counts_before, counts_after)

    def test_reads_still_work(self):
        for url in (
            '/api/images/', f'/api/images/{self.image.id}/',
            '/api/faces/', f'/api/faces/{self.face.id}/',
            '/api/videos/', f'/api/videos/{self.video.id}/',
            '/api/directories/', f'/api/directories/{self.directory.id}/',
        ):
            self.assertEqual(self.client.get(url).status_code, status.HTTP_200_OK, url)

    def test_face_detail_serializes_person_fields_as_ids(self):
        # Regression: these used to be hyperlinks to a "person-detail"
        # route that no longer exists, so this endpoint 500'd.
        resp = self.client.get(f'/api/faces/{self.face.id}/')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data['declared_name'], self.face.declared_name_id)
        self.assertEqual(resp.data['face_name'], self.face.declared_name.person_name)
        self.assertIsNone(resp.data['poss_ident1'])

    def test_custom_face_actions_are_still_routed(self):
        # The real clients' write paths -- must survive the switch to
        # ReadOnlyModelViewSet (DRF routes @action independently).
        target, _ = Person.objects.get_or_create(person_name='Lockdown Target')
        resp = self.client.patch(
            f'/api/faces/{self.face.id}/assign_face_to_person/',
            {'declared_name_key': target.id}, format='json',
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.face.refresh_from_db()
        self.assertEqual(self.face.declared_name_id, target.id)

        resp = self.client.patch(f'/api/faces/{self.face.id}/verify_face/', {}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.face.refresh_from_db()
        self.assertTrue(self.face.validated)


class UserAndGroupEndpointsAdminOnlyTests(ApiTestCase):

    def setUp(self):
        super().setUp()
        self.user.email = 'admin@example.com'
        self.user.save()
        self.non_admin = User.objects.create_user(
            username='plain_user', email='plain@example.com', password='pw123456',
        )
        self.non_admin_client = APIClient()
        self.non_admin_client.force_authenticate(user=self.non_admin)
        self.group = Group.objects.create(name='lockdown-test-group')

    def test_non_admin_cannot_list_users_or_groups(self):
        self.assertEqual(self.non_admin_client.get('/api/users/').status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(self.non_admin_client.get('/api/mygroups/').status_code, status.HTTP_403_FORBIDDEN)

    def test_non_admin_cannot_change_another_users_email(self):
        # The original escalation path: set the admin's email to your own,
        # then sign in as them via the email-mapped mobile bearer token.
        resp = self.non_admin_client.patch(
            f'/api/users/{self.user.id}/', {'email': 'plain@example.com'}, format='json',
        )
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.user.refresh_from_db()
        self.assertEqual(self.user.email, 'admin@example.com')

    def test_non_admin_cannot_create_or_delete_users_or_groups(self):
        users_before = User.objects.count()
        resp = self.non_admin_client.post('/api/users/', {'username': 'new'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        resp = self.non_admin_client.delete(f'/api/users/{self.user.id}/')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(User.objects.count(), users_before)

        resp = self.non_admin_client.delete(f'/api/mygroups/{self.group.id}/')
        self.assertEqual(resp.status_code, status.HTTP_403_FORBIDDEN)
        self.assertTrue(Group.objects.filter(pk=self.group.pk).exists())

    def test_admin_can_read_but_not_write(self):
        self.assertEqual(self.client.get('/api/users/').status_code, status.HTTP_200_OK)
        self.assertEqual(self.client.get(f'/api/users/{self.non_admin.id}/').status_code, status.HTTP_200_OK)
        self.assertEqual(self.client.get('/api/mygroups/').status_code, status.HTTP_200_OK)

        resp = self.client.patch(
            f'/api/users/{self.non_admin.id}/', {'email': 'changed@example.com'}, format='json',
        )
        self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED)
        self.non_admin.refresh_from_db()
        self.assertEqual(self.non_admin.email, 'plain@example.com')
        resp = self.client.post('/api/mygroups/', {'name': 'x'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_405_METHOD_NOT_ALLOWED)

    def test_anonymous_cannot_read_users(self):
        self.assertIn(
            self.anon_client.get('/api/users/').status_code,
            (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN),
        )
