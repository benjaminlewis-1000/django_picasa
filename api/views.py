#! /usr/bin/env python 

# Authentication: https://simpleisbetterthancomplex.com/tutorial/2018/11/22/how-to-implement-token-authentication-using-django-rest-framework.html
#from api.serializers import UserSerializer, GroupSerializer, ImageFileSerializer, DirectorySerializer, ParameterSerializer
from django.conf import settings
from django.contrib.auth import logout as django_logout
from django.contrib.auth.models import User, Group
from django.core.cache import cache
from django.core.files.base import ContentFile
from django.core.paginator import Paginator
from django.db import connections
from django.db import transaction
from django.db.models import Case
from django.db.models import Count
from django.db.models import IntegerField
from django.db.models import Q
from django.db.models import Value
from django.db.models import When
from django.http import HttpResponse, Http404, FileResponse
from django.shortcuts import render
from django.shortcuts import render
from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from django_filters.rest_framework import DjangoFilterBackend
from face_manager.models import Person, Face
from face_manager.live_counts import compute_live_face_counts
from filepopulator.models import (
    ImageFile, Directory, VideoFile, PhotoCollection, below_collection_floor_q,
    visible_collection_ids_for_user,
)
from api.collection_access import (
    face_visibility_q, filter_images_by_user_access, filter_videos_by_user_access,
    filter_directories_by_user_access, filter_faces_by_user_access, filter_people_by_user_access,
)
from io import BytesIO
from PIL import Image, ExifTags, ImageDraw
from queue import Queue
from rest_framework import viewsets, filters
from rest_framework.authentication import SessionAuthentication
from rest_framework.decorators import action
from rest_framework.exceptions import ParseError
from rest_framework.parsers import BaseParser
from rest_framework.permissions import IsAuthenticated, AllowAny, IsAdminUser
from rest_framework.response import Response
from rest_framework.reverse import reverse, reverse_lazy
from rest_framework.views import APIView
from django.utils.functional import SimpleLazyObject
from common.task_by_name import TaskByName
from time import sleep
import api.serializers as api_ser
from api.models import FrontendSetting, ScheduleRule, SlideshowConfig, resolve_active_slideshow_config
from api import bulk_faces, person_merge
from queue import Queue
import base64
import common
from common.authelia import fetch_authelia_identity, AutheliaUnreachable
import cv2
import subprocess
from datetime import datetime, timedelta
import hashlib
import hmac
import json
import math
import numpy as np
import mimetypes
import os
import PIL
import random
import secrets
import re
import requests
import string
from .permissions import HasSlideshowKeyOrAuthenticated
from .throttles import SlideshowListThrottle, SlideshowMediaThrottle, AccessKeyMediaThrottle
import threading
import threading
import time
from filters.mixins import (
    FiltersMixin,
)


# By name, not imported from face_manager.tasks: importing that module loads
# the ML stack into every web worker (see common/task_by_name.py).
process_video_faces = TaskByName('face_manager.video_face_extraction')

# How much extra room to leave around a face's own bounding box when
# generating a person's highlight image (FaceViewSet.highlight_from_face).
# 1.0 = crop tight to the face, 1.5 = 50% more space on each side.
HIGHLIGHT_PADDING_FACTOR = 1.6

def render_404(request, message):

    response = render(request, '404.html', context = {'error': message})
    response.status_code = 404
    return response


# A face action naming a person hidden for removal (api/person_merge.py) -
# merged into someone else, or created by an action that was then undone;
# typically a page that was open from before.
HIDDEN_PERSON_MESSAGE = ('That person was merged into someone else or removed. '
                         'Reload the page to see the current list of people.')


class LargeJSONParser(BaseParser):
    """JSON, for a body bigger than Django's DATA_UPLOAD_MAX_MEMORY_SIZE
    (2.5MB). DRF's own JSONParser reads request.body, which enforces that
    limit; DRF hands any other parser the raw stream. Used only for
    /people/undo_merge/: a merge's undo token is about 35 bytes per face it
    changed (1.7MB for the biggest person on prod, 2026-12-29), so the limit
    would leave a bigger merge done but not undoable. DRF checks the user and
    permissions before it parses, so only a signed-in user gets this far."""
    media_type = 'application/json'
    MAX_BYTES = 64 * 1024 * 1024

    def parse(self, stream, media_type=None, parser_context=None):
        if stream is None:
            return {}
        data = stream.read(self.MAX_BYTES + 1)
        if len(data) > self.MAX_BYTES:
            raise ParseError('Request body too large.')
        try:
            return json.loads(data)
        except ValueError as e:
            raise ParseError(f'JSON parse error - {e}')


# --- Shared by bulk_operation and restore (FaceViewSet) ---------------------

def _render_error(request, message, status_code):
    response = render(request, '404.html', context={'error': message})
    response.status_code = status_code
    return response


def _bad_request_id(request_id):
    return request_id is not None and (type(request_id) is not str or not 0 < len(request_id) <= 64)


def _faces_outside_user_collections(request, face_ids):
    """A 403 response if a non-admin asks to act on a face outside their own
    collections, else None. These actions reach the Face rows themselves
    (api/bulk_faces.py), not through get_queryset(), so this is checked
    explicitly. Compared against the faces that exist (a deleted one is
    reported as not_found by the action, not refused here), counting
    distinct ids: the visibility filter joins through collections, so a
    photo in two of the user's collections used to count twice and refuse
    the whole request (backend AUDIT_FINDINGS M4)."""
    if visible_collection_ids_for_user(request.user) is None:
        return None
    requested = Face.objects.filter(id__in=face_ids)
    allowed_count = requested.filter(face_visibility_q(request.user)).values('id').distinct().count()
    if allowed_count != requested.count():
        return _render_error(request, "One or more of the requested faces is not in a "
                                      "collection you have access to.", 403)
    return None


# A retry of a request whose reply was lost (the client sends the same
# request_id) gets the original reply back instead of re-running it -
# re-running would report "no change" for every face (or, for an undo,
# "changed since") and lose the reply the client needs. Best-effort: if the
# cache is down, the request just runs.
REPLY_CACHE_SECONDS = 600


def _cached_reply(kind, request, request_id):
    if not request_id:
        return None
    try:
        body = cache.get(f'{kind}:{request.user.pk}:{request_id}')
    except Exception:
        return None
    return HttpResponse(body, content_type='application/json') if body is not None else None


def _reply_and_remember(kind, request, request_id, result):
    body = json.dumps(result)
    if request_id:
        try:
            cache.set(f'{kind}:{request.user.pk}:{request_id}', body, REPLY_CACHE_SECONDS)
        except Exception:
            pass
    return HttpResponse(body, content_type='application/json')

# Read-only viewsets below (2026-12-19): none of the real clients (web
# frontends, PhotoVerify, net_slideshow) ever used the generic create/
# update/destroy routes these used to expose as full ModelViewSets -- only
# list/retrieve and the custom @action routes. Those generic routes let any
# logged-in user delete images/directories/faces (cascading to Face rows),
# repoint ImageFile.filename at any file on the server, or upload arbitrary
# files as a face thumbnail. Custom @actions are unaffected by this: DRF
# routes them independently of which CRUD mixins a viewset includes.


class UserViewSet(viewsets.ReadOnlyModelViewSet):
    """Admin-only, read-only. Previously full CRUD for ANY logged-in user,
    which let a non-admin change another account's email -- and since
    AutheliaOIDCAuthentication maps a mobile bearer token to a Django user
    by email, that was a path to signing in as the admin. User management
    belongs in Django admin / Authelia, not this API."""
    permission_classes = (IsAdminUser,)
    queryset = User.objects.all().order_by('id')
    serializer_class = api_ser.UserSerializer

class GroupViewSet(viewsets.ReadOnlyModelViewSet):
    """Admin-only, read-only -- same reasoning as UserViewSet."""
    permission_classes = (IsAdminUser,)
    queryset = Group.objects.all().order_by('id')
    serializer_class = api_ser.GroupSerializer

class ImageViewSet(FiltersMixin, viewsets.ReadOnlyModelViewSet):
    """Read-only ImageFile list/detail."""
    permission_classes = (IsAuthenticated,)

    queryset = ImageFile.objects.all()

    def get_queryset(self):
        # Scoped to the current user's own assigned collections unless
        # they're an admin -- see api.collection_access/filepopulator.
        # models.visible_collection_ids_for_user for the "no restriction"
        # rule (admin or anonymous).
        return filter_images_by_user_access(ImageFile.objects.all(), self.request.user)

    serializer_class = api_ser.ImageFileSerializer

    filter_backends = (filters.OrderingFilter,)

    ordering_fields = ('id', 'filename')
    ordering = ('id')
    
    filter_mappings = {
        'id': 'id',
        'filename': 'filename__icontains',
    }


class VideoViewSet(FiltersMixin, viewsets.ReadOnlyModelViewSet):
    """Phase 4 (slideshow serving) -- mirrors ImageViewSet. Slideshow-
    reachable (not just IsAuthenticated) since the slideshow client has
    no session auth, same reasoning as filteredImagesView/KeyedImageView
    below. Read-only: as a full ModelViewSet this let the (public)
    slideshow key PATCH or DELETE any video and its faces."""
    permission_classes = (HasSlideshowKeyOrAuthenticated,)

    queryset = VideoFile.objects.all()

    def get_queryset(self):
        # visible_collection_ids_for_user() returns None (no restriction)
        # for an anonymous caller, so a slideshow-key request -- which
        # has no session/user at all -- is naturally left unrestricted
        # here, same as before this feature existed.
        return filter_videos_by_user_access(VideoFile.objects.all(), self.request.user)

    serializer_class = api_ser.VideoFileSerializer

    filter_backends = (filters.OrderingFilter,)

    ordering_fields = ('id', 'filename')
    ordering = ('id')

    filter_mappings = {
        'id': 'id',
        'filename': 'filename__icontains',
    }

# Use URL filters https://github.com/manjitkumar/drf-url-filters
class DirectoryViewSet(FiltersMixin, viewsets.ReadOnlyModelViewSet):

    permission_classes = (IsAuthenticated,)

    queryset = Directory.objects.all()

    def get_queryset(self):
        return filter_directories_by_user_access(Directory.objects.all(), self.request.user)

    serializer_class = api_ser.DirectorySerializer
    filter_backends = (filters.OrderingFilter,)

    ordering_fields = ('id', 'dir_path', 'mean_datesec')
    ordering = ('id')

    filter_mappings = {
        'id': 'id',
        'dir_path': 'dir_path__icontains',
        'mean_datesec': 'mean_datesec',
        'mean_datesec__lte': 'mean_datesec__lte',
        'mean_datesec__gte': 'mean_datesec__gte',
        'time': 'mean_datesec',
    }
        
class PersonViewSet(viewsets.GenericViewSet):
    # Deliberately NOT a ModelViewSet -- no list/create/retrieve/update/
    # destroy. PersonSerializer (removed) used to expose face_declared as
    # a fully nested list of hyperlinked Face URLs, which for a
    # large-gallery person (the blank sentinel, ~99k faces; .ignore,
    # ~131k faces) meant building six-figure numbers of URLs in pure
    # Python on a single request -- no DB query involved, just CPU/RAM,
    # confirmed hanging 85+ seconds and using 7GB+ RSS on a real request
    # before being killed. This was always latent but never actually
    # reachable: PersonSerializer.get_num_possibilities was commented out
    # while still declared as a SerializerMethodField, so every list/
    # retrieve request 500'd on AttributeError before ever reaching
    # face_declared. Fixing that crash (see live_counts.py) would have
    # made this landmine reachable, so the generic CRUD actions are
    # removed instead -- GenericViewSet keeps get_object()/get_queryset()
    # (used by the two real actions below) without auto-registering any
    # of them.
    permission_classes = (IsAuthenticated,)
    queryset = Person.objects.all()

    @action(detail=True, methods=['put'])
    def toggle_further_unlikely(self, request, pk=None):
        # PUT <root>/api/people/<person_id>/toggle_further_unlikely/
        # Body {"value": true|false} sets further_images_unlikely to that,
        # so a retried request can't flip it back (dev_facewire AUDIT.md
        # M11/L4). With no body it toggles, as it always did.
        # Reply: {success, further_images_unlikely}.
        person = self.get_object()

        if 'value' in request.data:
            value = request.data['value']
            if type(value) is not bool:
                js = {'success': False, 'error': 'value must be true or false.'}
                return HttpResponse(json.dumps(js), content_type='application/json', status=400)
        else:
            value = not person.further_images_unlikely

        person.further_images_unlikely = value
        person.save()
        # The people list carries this; a re-read within its 25s cache would
        # otherwise show the old value (dev_facewire AUDIT.md L26).
        transaction.on_commit(person_merge.clear_person_list_cache)

        js = {'success': True, 'further_images_unlikely': value}
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['put'])
    def rename(self, request, pk=None):
        # Accessible as <root>/api/people/<person_id>/rename/
        # Accept: HTML PUT, body: {"person_name": "New Name"}
        person = self.get_object()

        if person.person_name in ('_NO_FACE_ASSIGNED_', 'Unassigned', '.ignore'):
            js = {'success': False, 'error': 'This person cannot be renamed.'}
            return HttpResponse(json.dumps(js), content_type='application/json', status=400)

        new_name = (request.data.get('person_name') or '').strip()
        if not new_name:
            js = {'success': False, 'error': 'Name cannot be empty.'}
            return HttpResponse(json.dumps(js), content_type='application/json', status=400)

        # People hidden for removal (merged away) don't hold on to their name.
        # Case-insensitive, like creating a person (face_to_new_person) and
        # bulk_faces.name_taken (dev_facewire AUDIT.md L24): "bob" next to
        # "Bob" is two sidebar rows nobody can tell apart in the search.
        # Changing only the case of this person's own name is still fine.
        if Person.objects.active().filter(person_name__iexact=new_name).exclude(pk=person.pk).exists():
            js = {'success': False, 'error': 'A person with that name already exists.'}
            return HttpResponse(json.dumps(js), content_type='application/json', status=400)

        person.person_name = new_name
        person.save()
        transaction.on_commit(person_merge.clear_person_list_cache)  # AUDIT.md L26

        js = {'success': True, 'person_name': person.person_name}
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['put'])
    def set_birth_date(self, request, pk=None):
        # Accessible as <root>/api/people/<person_id>/set_birth_date/
        # Accept: HTML PUT, body: {"birth_date": "YYYY-MM-DD"} or
        # {"birth_date": null} to clear it. Optional/manually-entered
        # (Person.birth_date's own docstring) - clearing is a normal,
        # supported action, not an error case.
        person = self.get_object()

        raw_value = request.data.get('birth_date')
        if raw_value in (None, ''):
            person.birth_date = None
        else:
            try:
                person.birth_date = datetime.strptime(raw_value, '%Y-%m-%d').date()
            except ValueError:
                js = {'success': False, 'error': 'birth_date must be in YYYY-MM-DD format.'}
                return HttpResponse(json.dumps(js), content_type='application/json', status=400)

        person.save()
        transaction.on_commit(person_merge.clear_person_list_cache)  # AUDIT.md L26

        js = {'success': True, 'birth_date': person.birth_date.isoformat() if person.birth_date else None}
        return HttpResponse(json.dumps(js), content_type='application/json')

    # --- Merging (api/person_merge.py; dev_facewire AUDIT.md H3/M9) ---
    # Admin only: a merge moves faces across every collection.

    @staticmethod
    def _merge_error(message, status_code):
        return HttpResponse(json.dumps({'error': message}), content_type='application/json', status=status_code)

    @action(detail=True, methods=['get'])
    def merge_preview(self, request, pk=None):
        # GET <root>/api/people/<person_id>/merge_preview/
        # -> {faces, verified, suggestions, rejections}: what a merge would move.
        if not request.user.is_staff:
            return self._merge_error('Only an admin can merge people.', 403)
        person = self.get_object()
        return HttpResponse(json.dumps(person_merge.preview(person.id)), content_type='application/json')

    @action(detail=True, methods=['post'])
    def merge(self, request, pk=None):
        # POST <root>/api/people/<source_id>/merge/
        # Body: {target_id, request_id?}. Reply: person_merge.merge_people().
        if not request.user.is_staff:
            return self._merge_error('Only an admin can merge people.', 403)
        try:
            source_id = int(pk)
        except (TypeError, ValueError):
            return self._merge_error('Unknown person.', 404)
        target_id = request.data.get('target_id')
        if type(target_id) is not int:
            return self._merge_error('target_id must be a person id.', 400)
        request_id = request.data.get('request_id')
        if _bad_request_id(request_id):
            return self._merge_error('request_id, if given, must be a string of 1-64 characters.', 400)

        cached = _cached_reply('person_merge', request, request_id)
        if cached:
            return cached
        try:
            result = person_merge.merge_people(source_id, target_id, request.user.pk)
        except person_merge.MergeRefused as e:
            return self._merge_error(e.message, e.status)
        except bulk_faces.FacesBusy:
            return self._merge_error('Some of these faces are being updated by a background job. '
                                     'Try again in a moment.', 503)
        return _reply_and_remember('person_merge', request, request_id, result)

    @action(detail=False, methods=['post'], parser_classes=[LargeJSONParser])
    def undo_merge(self, request, pk=None):
        # POST <root>/api/people/undo_merge/
        # Body: {undo_token (the merge's), request_id?}.
        # Reply: {source, target, applied (count), skipped: [{id, reason}]}.
        if not request.user.is_staff:
            return self._merge_error('Only an admin can merge people.', 403)
        token = request.data.get('undo_token')
        if type(token) is not str:
            return self._merge_error('undo_token must be a string.', 400)
        request_id = request.data.get('request_id')
        if _bad_request_id(request_id):
            return self._merge_error('request_id, if given, must be a string of 1-64 characters.', 400)

        cached = _cached_reply('person_undo_merge', request, request_id)
        if cached:
            return cached
        try:
            bundle = bulk_faces.read_undo_bundle(token, request.user.pk)
            result = person_merge.undo_merge(bundle)
        except bulk_faces.UndoRefused as e:
            return self._merge_error(e.message, e.status)
        except bulk_faces.FacesBusy:
            return self._merge_error('Some of these faces are being updated by a background job. '
                                     'Try again in a moment.', 503)
        return _reply_and_remember('person_undo_merge', request, request_id, result)

class PersonListView(APIView):
    permission_classes = (IsAuthenticated,)

    # Real incident, 2026-12-14 (see django_picasa's CLAUDE.md): this
    # view's default (no ?search=) branch does a 4-thread DB fan-out
    # (compute_live_face_counts, below) that's a genuine win under
    # normal load but became a real amplifier during a host-wide CPU
    # contention burst (heavy face/video celery tasks oversubscribing
    # every core) - each request, including the frontend's own retries
    # while a previous call was timing out, piled 4 more real threads
    # onto an already-saturated host, extending the outage. Short TTL is
    # safe: the frontend never re-fetches this after an action, it
    # applies count deltas client-side instead (gallery.jsx's
    # buildCountDeltas - see dev_facewire's CLAUDE.md "Sidebar counts
    # reflect the active media filter, live" section), so a ~25s-stale
    # baseline is invisible in practice.
    PERSON_LIST_CACHE_TTL_SECONDS = 25

    # Default (no ?search=) branch's page size, 2026-12-14 - per the
    # user's own request to get real counts incrementally instead of one
    # big all-at-once fetch. Picked as a middle ground between request
    # count (915 people / 50 = ~18 requests, 5 concurrent per
    # dev_facewire's PAGINATION_CONCURRENCY - a handful of round trips)
    # and per-request latency (computing live counts for 50 people via
    # compute_live_face_counts is a small fraction of the ~0.2-1s the
    # full-table version benchmarked at).
    DEFAULT_PAGE_SIZE = 50

    def get(self, request, *args, **kwargs):
        params = self.request.query_params

        # ?lightweight=true - net_slideshow's settings page People picker
        # (autocomplete sorted by face count) is the only caller of this
        # branch. The full response below computes num_possibilities/
        # num_unverified_faces/video-image splits via a threaded live-
        # count fan-out plus extra per-sentinel queries, purpose-built
        # for the facewires admin sidebar - none of which this picker
        # uses. This is one plain annotate(Count(...)) aggregate query
        # instead, excludes the blank/.ignore sentinel rows (meaningless
        # as slideshow filters), and skips straight to returning, so it
        # can't regress anything the default (unparemeterized) response
        # already does for existing callers.
        if params.get('lightweight', '').lower() == 'true':
            people = (
                Person.objects.active().exclude(person_name__in=settings.IGNORED_NAMES)
                .annotate(num_faces=Count('face_declared'))
                .order_by('-num_faces', 'person_name')
                .values('person_name', 'num_faces')
            )
            results = [{'person_name': p['person_name'], 'num_faces': p['num_faces']} for p in people]
            js = {'count': len(results), 'next': None, 'previous': None, 'results': results}
            return HttpResponse(json.dumps(js), content_type='application/json')

        # ?names_only=true - the sidebar's fast first pass (2026-12-14,
        # per the user's own request to "segment people out so the list
        # populates quickly, then we get counts as they are available").
        # Same access-control scoping as the default view below (a
        # non-admin still only gets their own visible-collection people
        # by default), but skips compute_live_face_counts' 4-thread fan-out
        # and every sentinel-only query entirely - just id/name/birth_date/
        # further_images_unlikely plus ONE cheap joined Count(), which is
        # all dev_facewire's picasaScreen.jsx needs to render the sidebar
        # list, pick the initial selection, and locate the Unassigned/
        # .ignore sentinel ids. The frontend fetches this first, renders
        # immediately with every other count defaulted to 0, then fetches
        # the default (full) response below in the background and swaps
        # it in once ready - same "merge counts in later" shape as the
        # periodic reconciliation poll already uses, no new merge logic
        # needed on either side.
        if params.get('names_only', '').lower() == 'true':
            scope_ids = visible_collection_ids_for_user(request.user)
            scope_key = 'all' if scope_ids is None else ','.join(str(i) for i in sorted(scope_ids))
            cache_key = f'person_list:names_only:v1:{scope_key}'
            cached_body = cache.get(cache_key)
            if cached_body is not None:
                return HttpResponse(cached_body, content_type='application/json')

            people_qs = filter_people_by_user_access(Person.objects.active(), request.user)
            people = (
                people_qs
                .annotate(num_faces=Count('face_declared'))
                .order_by('person_name')
                .values('id', 'person_name', 'further_images_unlikely', 'birth_date', 'num_faces')
            )
            domain_name = 'https://' + os.environ['API_DOMAIN'] + '/api/people'
            results = [{
                'id': p['id'],
                'url': f'{domain_name}/{p["id"]}/',
                'person_name': p['person_name'],
                'further_images_unlikely': p['further_images_unlikely'],
                'birth_date': p['birth_date'].isoformat() if p['birth_date'] else None,
                'num_faces': p['num_faces'],
            } for p in people]
            js = {'count': len(results), 'next': None, 'previous': None, 'results': results}
            response_body = json.dumps(js)
            cache.set(cache_key, response_body, self.PERSON_LIST_CACHE_TTL_SECONDS)
            return HttpResponse(response_body, content_type='application/json')

        # Default (no ?search=) sidebar view: a non-admin only sees
        # people with a declared face somewhere in a collection they can
        # see -- a real cross-collection person (someone who only shows
        # up in a library this user hasn't been given) isn't hidden
        # outright, just not offered by default; passing ?search=<text>
        # bypasses this and searches everyone, so a non-admin can still
        # explicitly find and assign a face to them (cross-collection
        # identity assignment is allowed on purpose, see
        # api.collection_access.filter_people_by_user_access).
        search_term = params.get('search', '').strip() or None

        # Real pagination (2026-12-14, per the user's own request to get
        # counts incrementally rather than one all-at-once fetch) only
        # applies to this default branch - search results are already a
        # small, name-filtered set (mutableSelect.jsx's own person-search
        # doesn't even call this branch - it filters an already-fetched
        # list client-side), so there's no "huge list" problem to solve
        # there.
        limit = None
        offset = 0
        if search_term is None:
            try:
                limit = int(params.get('limit', self.DEFAULT_PAGE_SIZE))
            except (TypeError, ValueError):
                limit = self.DEFAULT_PAGE_SIZE
            try:
                offset = int(params.get('offset', 0))
            except (TypeError, ValueError):
                offset = 0
            limit = max(1, limit)
            offset = max(0, offset)

        # Cache key now includes limit/offset for the paginated default
        # branch - each page is its own cached entry, so dev_facewire's
        # PAGINATION_CONCURRENCY=5 fan-out across pages doesn't thrash a
        # single shared key, and one already-cached page doesn't force
        # every other page to recompute too.
        cache_key = None
        if search_term is None:
            scope_ids = visible_collection_ids_for_user(request.user)
            scope_key = 'all' if scope_ids is None else ','.join(str(i) for i in sorted(scope_ids))
            cache_key = f'person_list:v1:{scope_key}:{offset}:{limit}'
            cached_body = cache.get(cache_key)
            if cached_body is not None:
                return HttpResponse(cached_body, content_type='application/json')

        # .active(): a person hidden for removal (merged away) isn't listed.
        people_qs = filter_people_by_user_access(Person.objects.active(), request.user, search=search_term)
        if search_term:
            people_qs = people_qs.filter(person_name__icontains=search_term)

        if search_term is None:
            # Unassigned/.ignore deliberately sort after every real person
            # (2026-12-14) - they're the two biggest galleries in the app,
            # so their own count computation tends to be the slowest part
            # of any one page; this way they land in the LAST page(s)
            # instead of mixed in early, and whoever actually has
            # something to review shows up in the sidebar first.
            people_qs = people_qs.annotate(
                _sidebar_sort_priority=Case(
                    When(person_name__in=[settings.BLANK_FACE_NAME, settings.SOFT_IGNORE_NAME], then=Value(1)),
                    default=Value(0),
                    output_field=IntegerField(),
                )
            ).order_by('_sidebar_sort_priority', 'person_name')
            total_people = people_qs.count()
            all_people = list(people_qs[offset:offset + limit])
        else:
            all_people = list(people_qs)
            total_people = len(all_people)

        num_people = len(all_people)
        domain_name = 'https://' + os.environ['API_DOMAIN'] + '/api/people'

        # num_faces/num_possibilities/num_unverified_faces are computed
        # live (no cached columns -- see face_manager/live_counts.py),
        # split across a few DB connections in parallel: each Postgres
        # connection is its own backend process, so this gets genuine
        # multi-core speedup rather than fighting Python's GIL.
        # Benchmarked against real production data (915 people): ~0.2s
        # at 4 threads with the two covering indexes in place, vs. ~1s
        # single-threaded and ~4.5s for a naive per-person query loop.
        live_counts = compute_live_face_counts([p.id for p in all_people], n_threads=4)

        result_list = []
        for p in all_people:
            counts = live_counts[p.id]
            p_dict = {}
            p_dict['num_faces'] = counts['num_faces']
            p_dict['url'] = f'{domain_name}/{p.id}/'
            p_dict['id'] = p.id
            p_dict['person_name'] = p.person_name
            p_dict['further_images_unlikely'] = p.further_images_unlikely
            p_dict['birth_date'] = p.birth_date.isoformat() if p.birth_date else None

            if p.person_name == settings.BLANK_FACE_NAME:
                # Below-floor exclusion only (2026-11-12, per the user's own
                # call) - originally (2026-10-21) this also required
                # poss_ident1__isnull=False, excluding every face the
                # classifier never produced a guess for. That was a crude
                # proxy for "too tiny/low-quality to be worth reviewing,"
                # which below_collection_floor_q() now tests directly and
                # correctly - so the poss_ident1 split (and the separate
                # "No proposal yet" audit row it backed, now removed) is
                # redundant: a face either belongs in Unassigned's review
                # queue (above the floor) or it doesn't, regardless of
                # whether a candidate guess exists for it. This population
                # isn't static (the backend's own pipeline keeps assigning
                # faces over time), so it's excluded here at display/count
                # time rather than deleted or permanently reclassified -
                # scoped to this web-facing count/listing only;
                # mobile_views.py/assign_faces.py's own Unassigned-population
                # queries are untouched, since they need the true full
                # population to do their jobs.
                blanks_qs = Face.objects.filter(
                    declared_name__person_name=settings.BLANK_FACE_NAME,
                ).filter(face_visibility_q(request.user)).exclude(below_collection_floor_q())
                num_blanks = blanks_qs.count()
                p_dict['num_possibilities'] = num_blanks
                p_dict['num_unverified_faces'] = num_blanks
                p_dict['num_faces'] = num_blanks
                # Unassigned specifically - one extra targeted query
                # (not a per-person loop, see live_counts.py's own
                # reasoning for why that matters) for the frontend's
                # "Confirm from" sidebar split (personSidebar.jsx).
                num_blanks_video = blanks_qs.filter(source_video_file__isnull=False).count()
                p_dict['num_possibilities_video'] = num_blanks_video
                p_dict['num_possibilities_image'] = num_blanks - num_blanks_video
            else:
                p_dict['num_possibilities'] = counts['num_possibilities']
                p_dict['num_possibilities_video'] = counts['num_possibilities_video']
                p_dict['num_possibilities_image'] = counts['num_possibilities'] - counts['num_possibilities_video']
                p_dict['num_unverified_faces'] = counts['num_unverified_faces']

            # Backs the "ignore review" gallery group on every person's own
            # screen (personSidebar.jsx/gallery.jsx) - the classifier's
            # next-best guess (poss_ident2) for a face that's actually
            # sitting flagged on .ignore. Computed for every person
            # (unlike num_review_flagged below, which is .ignore-only) -
            # see live_counts.py's poss2_sq for the exact scope/floor
            # exclusion. The .ignore person itself is never a meaningful
            # target here (poss_ident2 is always a real candidate person,
            # never the .ignore sentinel), so this naturally comes back 0
            # for .ignore without needing a special case.
            p_dict['num_ignore_review'] = counts['num_ignore_review']
            p_dict['num_ignore_review_video'] = counts['num_ignore_review_video']
            p_dict['num_ignore_review_image'] = counts['num_ignore_review'] - counts['num_ignore_review_video']

            # Count backing the frontend's ".ignore" sidebar subordinate
            # row ("Flagged for review") - see PersonParamView's
            # `flagged` param above for what this actually counts.
            # Only meaningful for .ignore; every other person gets 0
            # rather than an extra query.
            if p.person_name == settings.SOFT_IGNORE_NAME:
                num_flagged = Face.objects.filter(
                    poss_ident1=p, mobile_review_hidden=True
                ).count()
                p_dict['num_review_flagged'] = num_flagged
                # The main ".ignore" unlabeled screen and its "Flagged
                # for review" subordinate row are a complementary
                # partition of the same poss_ident1 candidates now
                # (see PersonParamView's `flagged` param) - flagged
                # ones are excluded from the main screen's own query,
                # so its sidebar count needs the same exclusion or it
                # would overcount relative to what's actually shown
                # there.
                p_dict['num_possibilities'] = max(0, p_dict['num_possibilities'] - num_flagged)
                # Same exclusion, applied to the video split specifically -
                # num_possibilities_image is derived as the remainder
                # rather than queried separately, so the two always sum
                # back to the already-adjusted num_possibilities above
                # exactly, with no separate rounding/drift risk.
                num_flagged_video = Face.objects.filter(
                    poss_ident1=p, mobile_review_hidden=True, source_video_file__isnull=False
                ).count()
                p_dict['num_possibilities_video'] = max(0, p_dict['num_possibilities_video'] - num_flagged_video)
                p_dict['num_possibilities_image'] = max(0, p_dict['num_possibilities'] - p_dict['num_possibilities_video'])
                # Frontend's "Confirm from" media filter (personSidebar.jsx)
                # needs the "Flagged for review" row's own count split the
                # same way the main possibility count already is - reuses
                # num_flagged_video computed just above rather than a new
                # query.
                p_dict['num_review_flagged_video'] = num_flagged_video
                p_dict['num_review_flagged_image'] = num_flagged - num_flagged_video
                # Backs the verify screen's "Flagged & unverified"
                # subordinate row - faces already confirmed to .ignore,
                # not yet verified, that were ALSO flagged at some point
                # (mobile_review_hidden survives confirm - see
                # PersonParamView's face_declared/do_only_unverified
                # branch). Same complementary-partition reasoning as
                # num_possibilities' adjustment just above, but against
                # num_unverified_faces instead - the main verify screen's
                # own query excludes these, so its sidebar count needs the
                # same exclusion.
                num_flagged_unverified = Face.objects.filter(
                    declared_name=p, validated=False, mobile_review_hidden=True
                ).count()
                p_dict['num_review_flagged_unverified'] = num_flagged_unverified
                p_dict['num_unverified_faces'] = max(0, p_dict['num_unverified_faces'] - num_flagged_unverified)
                # Backs the sidebar's ".ignore" "Flagged, lost proposal"
                # subordinate row (2026-11-10) - faces that WERE flagged for
                # review but currently have no poss_ident1 at all, as
                # opposed to having been legitimately reassigned to a real
                # person (not surfaced here - see PersonParamView's
                # `no_proposal` param comment). Same quality-floor exclusion
                # reasoning as below_collection_floor_q() elsewhere.
                # (Unassigned's own equivalent "No proposal yet" row was
                # removed 2026-11-12, per the user - redundant with
                # Unassigned's main view once the floor fix landed. This
                # row stays: it's a distinct population, mobile-flagged
                # faces specifically, not just "any Unassigned face".)
                # Real bug, found and fixed 2026-11-12: mobile_review_hidden
                # alone doesn't scope this to "not yet adjudicated" - it's
                # set by the mobile app on ANY person's queue, and survives
                # every subsequent declared_name change (by design - it's a
                # permanent audit trail, see the "Flagged & unverified" row).
                # declared_name IS the adjudication signal: Unassigned means
                # no decision has been made yet; .ignore means a human (or
                # the pipeline) already decided this face belongs there,
                # same as any other real person - so only Unassigned
                # belongs here. (A first attempt at this fix also allowed
                # declared_name=.ignore through, reasoning it was "not yet
                # reassigned to a real person" - wrong, per the user: being
                # declared .ignore already IS the adjudication, which is
                # also why Q/close_unassigned resolving a face here was
                # resurfacing it on reload - its declared_name became
                # .ignore, which the old filter still allowed through.)
                p_dict['num_review_flagged_no_proposal'] = Face.objects.filter(
                    mobile_review_hidden=True, poss_ident1__isnull=True,
                    declared_name__person_name=settings.BLANK_FACE_NAME,
                ).filter(face_visibility_q(request.user)).exclude(below_collection_floor_q()).count()
            else:
                p_dict['num_review_flagged'] = 0
                p_dict['num_review_flagged_video'] = 0
                p_dict['num_review_flagged_image'] = 0
                p_dict['num_review_flagged_unverified'] = 0
                p_dict['num_review_flagged_no_proposal'] = 0

            result_list.append(p_dict)

        if search_term is None:
            # dev_facewire's compile_api_list only checks `next` for
            # truthiness and builds subsequent limit/offset URLs itself
            # from `count`/the page size it actually got back - a real
            # URL string isn't needed here, just a truthy/falsy marker.
            has_more = (offset + num_people) < total_people
            js = {
                'count': total_people,
                'next': 'true' if has_more else None,
                'previous': 'true' if offset > 0 else None,
                'results': result_list,
            }
        else:
            js = {'count': total_people, 'next': None, 'previous': None, 'results': result_list}

        response_body = json.dumps(js)
        if cache_key is not None:
            cache.set(cache_key, response_body, self.PERSON_LIST_CACHE_TTL_SECONDS)
        return HttpResponse(response_body, content_type='application/json')

class FolderListView(APIView):
    permission_classes = (IsAuthenticated,) 
    def get(self, request, *args, **kwargs):
        params = self.request.query_params

        all_folders = filter_directories_by_user_access(Directory.objects.all(), request.user)
        f_queue = Queue()

        for f in all_folders:
            f_queue.put(f)

        result_list = []
        domain_name = 'https://' + os.environ['API_DOMAIN'] + '/api/directories'

        def worker():
            while not f_queue.empty():
                fold = f_queue.get()
                f_dict = {}
                f_dict['id'] = fold.id
                f_dict['url'] = f'{domain_name}/{fold.id}/'
                f_dict['top_level_name'] = fold.dir_path.split('/')[-1]
                f_dict['first_datesec'] = fold.first_datesec
                f_dict['mean_datesec'] = fold.mean_datesec
                f_dict['num_images'] = fold.num_images
                f_dict['year'] = datetime.fromtimestamp(fold.first_datesec).year
                result_list.append(f_dict)
                f_queue.task_done()

        for i in range(4):
            threading.Thread(target=worker).start()
        f_queue.join()

        # /directories/?fields=id,url,top_level_name,first_datesec,mean_datesec,num_images,year&limit=2000

        js = {'count': len(all_folders), 'next': None, 'previous': None, 'results': result_list,}

        return HttpResponse(json.dumps(js), content_type='application/json')

class PersonParamView(APIView):
    permission_classes = (IsAuthenticated,) 
    def get(self, request, *args, **kwargs):

        params = self.request.query_params
        
        if 'page' in params.keys():
            try:
                page = int(params['page'])
            except:
                return render_404(request, 'Page requested is not an integer.')
        else:
            page = 1
        page = max(page, 1)

        # Real pagination (this `page` param used to be parsed and then
        # never actually used - the response always contained the entire
        # matching id list). For a queue the size of .ignore (~100k faces)
        # that meant one request returning a ~100k-element JSON array,
        # taking several seconds to query/serialize/download/iterate
        # before the frontend would show a single tile - see CLAUDE.md's
        # write-up. FACE_PAGE_SIZE-sized slices fix that; the frontend
        # (imageScreen.jsx) renders page 1 immediately and streams the
        # rest in behind it.
        page_size = settings.FACE_PAGE_SIZE
        start = (page - 1) * page_size
        end = start + page_size

        if 'only_unverified' in params.keys():
            value = params['only_unverified']
            # Invert it for the DB query.
            do_only_unverified = (value.lower() == 'true')
        else:
            do_only_unverified = False

        # face_poss branch only (below) - lets the frontend's sort-order
        # toggle (imageScreen.jsx) invert the weight_1 ranking. Default
        # 'desc' preserves the original behavior (highest-confidence
        # candidate first).
        sort_ascending = params.get('order', 'desc').lower() == 'asc'

        # face_poss branch only (below) - 'image'/'video' restrict the
        # confirm queue to faces sourced from ordinary photos vs video
        # frames respectively; anything else (including the default,
        # unset) means no restriction.
        media_filter = params.get('media', 'all').lower()

        # Frontend's ".ignore" sidebar subordinate row ("Flagged for
        # review") - faces still proposed as .ignore (poss_ident1) that
        # were reviewed once already via the mobile app's ignore-review
        # flow and marked mobile_review_hidden=True instead of being
        # confirmed as .ignore outright (see api/mobile_views.py's
        # BulkConfirmIgnore) - i.e. "looked at, might actually be
        # someone." Only meaningful on the face_poss branch below.
        do_flagged_only = params.get('flagged', '').lower() == 'true'

        # (2026-11-10, per the user's own request while running a fresh
        # classification pass; narrowed 2026-11-12 once the quality floor
        # fix made Unassigned's own split redundant - see that branch's own
        # comment below.) Still meaningful on face_poss for .ignore's
        # flagged sub-view: faces that WERE flagged for review but have
        # since lost their .ignore proposal entirely, rather than being
        # legitimately reassigned/adjudicated (that case is correct and
        # intentionally not surfaced here - see no_proposal_lost_flagged
        # below).
        no_proposal_only = params.get('no_proposal', '').lower() == 'true'

        # Populated only for field == 'face_declared' with
        # only_unverified=true - see there for what this is.
        cluster_groups = {}
        # Populated for both face_declared and face_poss (not directory,
        # whose id_list is ImageFile ids, not Face ids) - lets the
        # frontend gate its fast/accurate video-frame double-fetch
        # (api/views.py's face_source `fast` param) to only the faces
        # that actually need it, rather than either always double-
        # fetching (wasteful for the image-sourced majority) or never
        # doing the accurate-frame swap at all.
        video_face_ids = []
        # face_poss, page 1 only - the true total matching this exact
        # filter (media/flagged), for the frontend's sidebar count to
        # display while a non-default media filter is active (see
        # imageScreen.jsx/personSidebar.jsx). None everywhere else - a
        # real COUNT(*) query is only worth paying for once per filter
        # change, not on every background page request.
        total_matching = None

        id_key = kwargs['id']
        field = kwargs['field']

        if field not in ['face_declared', 'face_poss', 'face_ignore_review', 'directory']:
            return render_404(
                request,
                f"Requested type '{field}' not in "
                "['face_declared', 'face_poss', 'face_ignore_review', 'directory']",
            )

        if field in ['face_declared', 'face_poss', 'face_ignore_review']:
            try:
                person_obj = Person.objects.get(id=id_key)
            except Exception as e:
                return render_404(request, f"Error: Requested ID {id_key} not available in database.")

            if field == 'face_declared':

                default_query = Q(declared_name=person_obj) & face_visibility_q(request.user)
                # Keep this in sync with PersonListView's own BLANK_FACE_NAME
                # count override above - same reasoning (2026-11-12, replacing
                # the original 2026-10-21/2026-11-10 poss_ident1-based split):
                # a face either belongs in Unassigned's review queue (above
                # its collection's quality floor) or it doesn't, regardless
                # of whether the classifier produced a candidate guess for
                # it - no_proposal_only no longer applies to Unassigned (it's
                # still used below for .ignore's distinct "Flagged, lost
                # proposal" row).
                exclude_below_floor = False
                if person_obj.person_name == settings.BLANK_FACE_NAME:
                    exclude_below_floor = True
                unverified_query = Q(validated=False)
                # verification_cluster_group (face_manager/
                # verification_clustering.py's nightly job) only ever gets
                # set on faces this exact query already targets when
                # do_only_unverified is true (validated=False, declared to
                # a real person) - grouping information the frontend's
                # verify-screen "Group by cluster" mode uses to review a
                # whole visually-coherent batch at once instead of one
                # face at a time. Only clusters of size >=2 get a group id
                # (see that module); a face with no group id is a
                # singleton, always still verified individually.
                if do_only_unverified:
                    faces_qs = Face.objects.filter(default_query & unverified_query)
                    if exclude_below_floor:
                        faces_qs = faces_qs.exclude(below_collection_floor_q())
                    # Frontend's ".ignore" sidebar subordinate row on the
                    # verify screen ("Flagged & unverified") - faces
                    # already confirmed to .ignore but not yet verified,
                    # that were ALSO flagged at some point by the mobile
                    # app's ignore-review flow (mobile_review_hidden).
                    # Nothing clears that flag on confirm (Face.
                    # associate_person et al - checked, none of them touch
                    # it), so a flagged candidate that later gets manually
                    # confirmed as .ignore still carries it. Same
                    # complementary-partition shape as the face_poss
                    # branch's own `flagged` handling below: the main
                    # verify screen and this subordinate row split
                    # .ignore's unverified faces with no overlap either
                    # way, same reasoning (a mobile-skipped candidate
                    # shouldn't just vanish from the person's own gallery -
                    # see the face_poss branch's real-person carve-out).
                    if person_obj.person_name == settings.SOFT_IGNORE_NAME:
                        if do_flagged_only:
                            faces_qs = faces_qs.filter(mobile_review_hidden=True)
                        else:
                            faces_qs = faces_qs.filter(
                                Q(mobile_review_hidden__isnull=True) | Q(mobile_review_hidden=False)
                            )
                    # .order_by('id') -- pagination needs a stable, explicit
                    # order (an unordered queryset isn't guaranteed to come
                    # back in the same order across separate LIMIT/OFFSET
                    # requests, which could silently duplicate or skip ids
                    # between pages). Cluster groups are fetched in the same
                    # sliced query as the ids themselves, rather than a
                    # second scan over the whole queryset like before - both
                    # now cost only as much as one page, not the whole set.
                    page_rows = list(
                        faces_qs.order_by('id')
                        .values_list('id', 'verification_cluster_group')[start:end]
                    )
                    cluster_groups = {
                        str(fid): group for fid, group in page_rows if group is not None
                    }
                    faces = [fid for fid, _ in page_rows]
                else:
                    declared_qs = Face.objects.filter(default_query)
                    if exclude_below_floor:
                        declared_qs = declared_qs.exclude(below_collection_floor_q())
                    faces = list(
                        declared_qs.order_by('id').values_list('id', flat=True)[start:end]
                    )
            elif field == 'face_ignore_review':
                # Every real person's own "ignore review" gallery group
                # (2026-11-16): faces sitting flagged on .ignore whose
                # classifier-ranked next-best guess (poss_ident2) is THIS
                # person - reviewed in the context of their own gallery
                # instead of anonymously from .ignore's queue. Scoped to
                # poss_ident1 actually being the .ignore sentinel (not just
                # "any flagged face") and excluded by the same quality
                # floor as every other review population - see
                # live_counts.py's matching poss2_sq subquery, which backs
                # this same population's sidebar count (num_ignore_review).
                # Declining a guess here (close_assigned) doesn't remove
                # the face from .ignore - it shifts poss_ident3->poss_ident2
                # etc. server-side (Face.reject_association()), so this
                # face may still appear here (now via a newly-promoted
                # poss_ident2) or under a different person entirely on the
                # next fetch - no client-side slot tracking needed.
                ignore_review_query = Q(
                    poss_ident2=person_obj, mobile_review_hidden=True,
                    poss_ident1__person_name=settings.SOFT_IGNORE_NAME,
                ) & face_visibility_q(request.user)
                if media_filter == 'image':
                    ignore_review_query &= Q(source_video_file__isnull=True)
                elif media_filter == 'video':
                    ignore_review_query &= Q(source_video_file__isnull=False)
                ignore_review_qs = Face.objects.filter(ignore_review_query).exclude(below_collection_floor_q())
                faces = list(
                    ignore_review_qs.order_by('-weight_2', 'id').values_list('id', flat=True)[start:end]
                )
                if page == 1:
                    total_matching = ignore_review_qs.count()
            else:

                # .ignore's "Flagged, lost proposal" sub-view (2026-11-10):
                # faces that WERE flagged for review (mobile_review_hidden=
                # True) but whose poss_ident1 is no longer .ignore AT ALL -
                # as opposed to having been legitimately reassigned to a
                # real person, which this deliberately does NOT surface.
                # Structurally distinct from the ordinary poss_query below
                # (which always requires poss_ident1=person_obj, i.e. a
                # non-null value) - there is no "poss_ident1 is null" case
                # reachable through that shape, so this replaces it
                # entirely rather than ANDing onto it.
                no_proposal_lost_flagged = (
                    person_obj.person_name == settings.SOFT_IGNORE_NAME
                    and do_flagged_only and no_proposal_only
                )
                if no_proposal_lost_flagged:
                    # mobile_review_hidden alone isn't enough to scope this to
                    # "not yet adjudicated" - it's a general-purpose flag the
                    # mobile app sets on ANY person's queue, and survives
                    # every subsequent declared_name change by design (a
                    # permanent audit trail - see the "Flagged & unverified"
                    # row). declared_name IS the adjudication signal:
                    # Unassigned means no decision has been made; .ignore
                    # means a human (or the pipeline) already decided this
                    # face belongs there, same as any real person - so only
                    # Unassigned belongs here (confirmed live, 2026-11-12:
                    # 133 distinct real people's faces were wrongly showing
                    # up before this was scoped at all; a first attempt at
                    # scoping it also wrongly allowed .ignore through, which
                    # was why Q/close_unassigned here kept resurfacing the
                    # same face on reload - resolving it sets declared_name
                    # to .ignore, which that looser filter still matched).
                    poss_query = Q(
                        mobile_review_hidden=True, poss_ident1__isnull=True,
                        declared_name__person_name=settings.BLANK_FACE_NAME,
                    ) & face_visibility_q(request.user)
                    faces = list(
                        Face.objects.filter(poss_query)
                        .exclude(below_collection_floor_q())
                        .order_by('id').values_list('id', flat=True)[start:end]
                    )
                    if page == 1:
                        total_matching = (
                            Face.objects.filter(poss_query).exclude(below_collection_floor_q()).count()
                        )
                else:
                    poss_query = Q(poss_ident1=person_obj) & face_visibility_q(request.user)
                    # mobile_review_hidden is a general-purpose "hide from the
                    # mobile app's own queues" flag - set not just by the
                    # .ignore-review flow this `flagged` param models, but also
                    # by the mobile app's plain "Skip" action on any *real*
                    # person's suggestion queue (HideFromMobile/
                    # LabelingGroupsView, api/mobile_views.py). Only .ignore
                    # has a frontend view that actually surfaces flagged faces
                    # (the "Flagged for review" sidebar row) - filtering by it
                    # for every other person made a mobile-skipped candidate
                    # disappear from their gallery entirely, with nowhere to
                    # find it again, while their sidebar count (a separately
                    # stored field, untouched by this query) still included
                    # it. Scope the filtering to .ignore specifically instead
                    # of applying it to every person's face_poss query.
                    if person_obj.person_name == settings.SOFT_IGNORE_NAME:
                        if do_flagged_only:
                            poss_query &= Q(mobile_review_hidden=True)
                        else:
                            # Complementary to the flagged branch above - a
                            # face already pulled aside for closer review
                            # shouldn't also keep showing up in .ignore's own
                            # main candidate list. Together these two branches
                            # partition .ignore's poss_ident1 set with no
                            # overlap either way.
                            poss_query &= (Q(mobile_review_hidden__isnull=True) | Q(mobile_review_hidden=False))

                    # Frontend's confirm-queue media filter (imageScreen.jsx,
                    # 2026-09-18) - lets a person confirm image-sourced faces,
                    # video-sourced faces, or both, separately. source_video_file
                    # is null for an ordinary photo-sourced face, set for one
                    # extracted from a video frame.
                    if media_filter == 'image':
                        poss_query &= Q(source_video_file__isnull=True)
                    elif media_filter == 'video':
                        poss_query &= Q(source_video_file__isnull=False)

                    # Was: fetch every matching row, then sort descending by
                    # weight_1 in Python - fine when the whole set was always
                    # returned anyway, but that meant materializing and sorting
                    # the entire queryset (all of .ignore's ~100k rows) on
                    # every single request regardless of how much was actually
                    # shown. weight_1 is a plain column, so Postgres can do
                    # this ordering directly, which is also what makes real
                    # LIMIT/OFFSET slicing possible here.
                    weight_order = 'weight_1' if sort_ascending else '-weight_1'
                    faces = list(
                        Face.objects.filter(poss_query).order_by(weight_order).values_list('id', flat=True)[start:end]
                    )
                    if page == 1:
                        total_matching = Face.objects.filter(poss_query).count()

            id_list = list(faces)
            video_face_ids = list(
                Face.objects.filter(id__in=id_list, source_video_file__isnull=False)
                .values_list('id', flat=True)
            )
        else:
            try:
                dir_obj = Directory.objects.get(id=id_key)
            except Exception as e:
                return render_404(request, f"Error: Requested ID {id_key} not available in database.")


            # Newest first - this id_list is what the frontend's Folders tab
            # walks straight through for both tile order and modal prev/next
            # paging, so ordering has to happen here rather than client-side.
            image_set = filter_images_by_user_access(
                ImageFile.objects.filter(directory=dir_obj), request.user
            ).order_by('-dateTaken').values_list('id', flat=True)
            id_list = list(image_set[start:end])

        # A full page came back -> assume there's more rather than running
        # a separate COUNT(*) query to know for certain. The only cost of
        # being wrong is one extra request landing on an empty next page,
        # when the true total happens to be an exact multiple of
        # page_size - cheap and rare enough not to be worth a second query
        # on every single page request.
        has_more = len(id_list) == page_size

        js = {
            'num_results': len(id_list), 'type': field, 'id_list': id_list,
            'has_more': has_more, 'total_matching': total_matching,
            'cluster_groups': cluster_groups, 'video_face_ids': video_face_ids,
        }

        return HttpResponse(json.dumps(js), content_type='application/json')


class FaceViewSet(viewsets.ReadOnlyModelViewSet):
    # Read-only for the generic routes -- every real write goes through the
    # @action methods below (assign_face_to_person, bulk_operation, etc.),
    # which keep Face's own bookkeeping (rejected_fields, cluster group,
    # validated flags) consistent. A generic PUT/PATCH could set
    # declared_name directly, bypassing all of that, and upload any file
    # as face_thumbnail.
    permission_classes = (IsAuthenticated,)

    queryset = Face.objects.all()
    serializer_class = api_ser.FaceSerializer

    def get_queryset(self):
        # Scopes list/retrieve/update/destroy -- a non-admin's
        # get_object() lookup for a face outside their own collections
        # 404s rather than succeeding, since it's filtered out of the
        # base queryset entirely. bulk_operation() below is a separate,
        # hand-rolled action that doesn't go through get_queryset() at
        # all and needs its own equivalent check.
        return filter_faces_by_user_access(Face.objects.all(), self.request.user)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


    def get_serializer_context(self):
        context = super(FaceViewSet, self).get_serializer_context()
        # print("Context for face: ", context, dir(context['request']))
        context.update({"request": self.request})
        return context


    def highlight_from_face(self, face, person_name):
        # Helper method to extract a 500x500 pixel highlight
        # image from the face. Uses the source_image_file
        # of the face to get the original image, extracts the
        # highlight given the face borders, and resizes. Returns
        # the face as a ContentFile, which is used in the 
        # save method for the person.highlight_image
        #
        # A video face has no source_image_file (that used to 500 here,
        # backend AUDIT_FINDINGS M12): crop from the face's own video frame
        # instead (_extract_video_face_frame, the same frame face_source
        # serves, ~1-2s), or, if the video can't be read, use the face's
        # own thumbnail enlarged.

        # Get the borders
        r_left = face.box_left
        r_right = face.box_right
        r_bot = face.box_bottom
        r_top = face.box_top

        # Make the borders a square
        top_to_bot = r_bot - r_top
        left_to_right = r_right - r_left
        lr_cent = r_left + left_to_right // 2
        tb_cent = r_top + top_to_bot // 2

        extent = min(top_to_bot, left_to_right) // 2

        # Pad the crop out beyond the tight face box so the highlight
        # image shows some surrounding context instead of being zoomed
        # in on just the face.
        extent = int(extent * HIGHLIGHT_PADDING_FACTOR)

        r_left = lr_cent - extent
        r_right = lr_cent + extent
        r_top = tb_cent - extent
        r_bot = tb_cent + extent

        if face.source_video_file_id is not None:
            video = face.source_video_file
            source_key = video.content_hash or f'video{video.id}'
            image = _extract_video_face_frame(face)
            if image is None:
                with Image.open(face.face_thumbnail.path) as thumb:
                    image = thumb.convert('RGB')
                # The thumbnail is already the face crop.
                r_left, r_top, r_right, r_bot = 0, 0, image.size[0], image.size[1]
        else:
            # Extract the source file, oriented.
            source_file = face.source_image_file.filename
            source_key = face.source_image_file.pixel_hash
            image = common.open_img_oriented(
                source_file, as_numpy=False,
                extra_rotation_degrees=face.source_image_file.confirmed_rotation_override_degrees,
            )

        # Clamp the padded box to the source image's bounds - a face
        # near an edge would otherwise crop out of range.
        img_width, img_height = image.size
        r_left = max(0, r_left)
        r_top = max(0, r_top)
        r_right = min(img_width, r_right)
        r_bot = min(img_height, r_bot)

        # Crop out the image, resize, encode in ByteIO, etc.
        img_thmb = image.crop((r_left, r_top, r_right, r_bot))
        img_thmb = np.array(img_thmb)
        img_thmb = cv2.resize(img_thmb, (500, 500))
        # Convert color space
        img_thmb = cv2.cvtColor(img_thmb, cv2.COLOR_BGR2RGB)

        is_success, person_buff = cv2.imencode(".jpg", img_thmb)

        # Save thumbnail to in-memory file as BytesIO
        person_byte_thumbnail = BytesIO(person_buff)

        # The name is typed by the user: keep it out of the path ("AC/DC"
        # would otherwise become a subdirectory).
        safe_name = re.sub(r'[^\w.-]+', '_', person_name)[:100]
        person_thumb_filename = f'{source_key}_{safe_name}.jpg'
        
        person_byte_thumbnail.seek(0)
        person_content_file = ContentFile(person_byte_thumbnail.read())

        # Return the filename to write and the content file.
        return person_thumb_filename, person_content_file


    # Need to set detail=False to enable a URL without a <face_id> value. 
    @action(detail=False, methods=['get'])
    def random_face(self, request):
        # Accessible as <root>/api/faces/random_face/

        # This method is supporting an app to do bite-sized verification.
        # You have to be logged in with JSON web token. It gets a 
        # random unassigned face, then gets up to the top five possible 
        # identities that it can be associated with and its ID. You can
        # then use further requests to query for the face's image
        # at <api_url>/keyed_image/face_array/?id={image_id}, then interact
        # to verify one of the names or none of them. Or have a skip option
        # I guess. 

        unassigned = Q(declared_name__person_name=settings.BLANK_FACE_NAME)
        random_face = Face.objects.filter(unassigned).order_by('?')[0]

        js = {'id': random_face.id}
        
        if random_face.poss_ident1 is not None:
            js['poss_ident1'] = random_face.poss_ident1.person_name
            js['poss_ident1_id'] = random_face.poss_ident1_id
        else:
            js['poss_ident1'] = None
            js['poss_ident1_id'] = None

        if random_face.poss_ident2 is not None:
            js['poss_ident2'] = random_face.poss_ident2.person_name
            js['poss_ident2_id'] = random_face.poss_ident2_id
        else:
            js['poss_ident2'] = None
            js['poss_ident2_id'] = None
            
        if random_face.poss_ident3 is not None:
            js['poss_ident3'] = random_face.poss_ident3.person_name
            js['poss_ident3_id'] = random_face.poss_ident3_id
        else:
            js['poss_ident3'] = None
            js['poss_ident3_id'] = None

        if random_face.poss_ident4 is not None:
            js['poss_ident4'] = random_face.poss_ident4.person_name
            js['poss_ident4_id'] = random_face.poss_ident4_id
        else:
            js['poss_ident4'] = None
            js['poss_ident4_id'] = None

        if random_face.poss_ident5 is not None:
            js['poss_ident5'] = random_face.poss_ident5.person_name
            js['poss_ident5_id'] = random_face.poss_ident5_id
        else:
            js['poss_ident5'] = None
            js['poss_ident5_id'] = None

        # print(js)


        # js = {'num_results': len(id_list), 'type': field, 'id_list': id_list,}
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['patch'])
    def verify_face(self, request, pk=None):
        # Accessible as <root>/api/faces/<face_id>/verify_face/
        # Accept: HTML PATCH
        # Set the face's 'verified' status to True. 
        face = self.get_object()
        data = request.data

        # print('verify face', face, face.id)

        def err_404(message=""):
            msg_start = f'Invalid face update request. \n\n'
            msg_start += message
            err_404 = render_404(request, msg_start)
            return err_404
            
        face.verify_person_in_image()

        js = {'success': True}
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['patch'])
    def assign_face_to_person(self, request, pk=None):
        # Accessible as <root>/api/faces/<face_id>/assign_face_to_person/
        # Accept: HTML PATCH
        # Requires a declared_name_key parameter in the body which
        # has the pk for a desired person with which to associate
        # the face.
        # Given the face to set to a person, changes the face's 
        # declared_name to point to the person and zeros
        # out any possible identity fields and associated 
        # weights. 

        # Get the face object and the request data
        face = self.get_object()
        data = request.data

        def err_404(message=""):
            msg_start = f'Invalid face update request. \n\n'
            msg_start += message
            err_404 = render_404(request, msg_start)
            return err_404

        if 'declared_name_key' not in request.data.keys():
            return err_404("declared_name_key not set in body")

        # Get the person to associate and ensure the value
        # passed is an integer
        name_key = request.data['declared_name_key']
        # print(name_key)
        try:
            name_key = int(name_key)
        except:
            return err_404("declared_name_key passed was not an integer.")

        # Given the name key, try to find the appropriate person. 
        # Return a 404 if that person pk is not in the database. 
        try:
            identity = Person.objects.get(id=name_key)
        except:
            return err_404("Desired declared name key is not a key found in the database.")
        if identity.remove_after is not None:
            return HttpResponse(json.dumps({'success': False, 'error': HIDDEN_PERSON_MESSAGE}),
                                content_type='application/json', status=409)

        # Update the face object fields accordingly
        face.associate_person(name_key)

        # Return a json block with success=true, the new key (passed as
        # an argument), and the declared human-meaningful name. 
        js = {'success': True, 'new_key': name_key, 'new_name': face.declared_name.person_name}
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['put'])
    def face_to_new_person(self, request, pk=None):
        # Accessible as <root>/api/faces/<face_id>/face_to_new_person/
        # Accept: HTML PUT
        # Given face_id in the URL and person_name in the request
        # body, create a new person of name person_name. Extract
        # the face highlight image from the original source image
        # of face.source_image and resize it to 500 px. Save the
        # highlight image to the new person, assign the name
        # to the new person, and assign this face to the new person
        # and zero out all proposed images. 
        face = self.get_object()
        data = request.data

        def err_404(message=""):
            msg_start = f'Invalid face update request. \n\n'
            msg_start += message
            err_404 = render_404(request, msg_start)
            return err_404

        if 'person_name' not in data.keys():
            return err_404("person_name not set in body")
        person_name = data['person_name']

        # Refuse a blank name, an over-long one (the column is 256), and one
        # that's already taken - including the special names like '.ignore',
        # which every lookup by name assumes are unique (backend
        # AUDIT_FINDINGS M12).
        def bad_request(message):
            return HttpResponse(json.dumps({'success': False, 'error': message}),
                                content_type='application/json', status=400)
        if type(person_name) is not str or not person_name.strip():
            return bad_request("A new person needs a name.")
        person_name = person_name.strip()
        if len(person_name) > Person._meta.get_field('person_name').max_length:
            return bad_request("That name is too long.")
        # A person hidden for removal (merged away, or emptied by an undo)
        # doesn't hold on to their name; bringing them back is refused
        # instead if the name's been taken (bulk_faces.unhide_person).
        if Person.objects.active().filter(person_name__iexact=person_name).exists():
            return bad_request(f'Someone named "{person_name}" already exists.')

        new_person = Person(person_name = person_name)
        
        filename, person_content_file = self.highlight_from_face(face, person_name)
        # Load a ContentFile into the thumbnail field so it gets saved
        new_person.highlight_img.save(filename, person_content_file) 

        new_person.save()

        # Re-read the face under a lock right before assigning it (the
        # highlight crop above can take a second or two), and record its
        # review state on either side for the undo bundle.
        with transaction.atomic():
            face = Face.objects.select_for_update().get(id=face.id)
            before = Face.objects.filter(id=face.id).values(*bulk_faces.STATE_FIELDS).get()
            face.associate_person(new_person.id)
            after = Face.objects.filter(id=face.id).values(*bulk_faces.STATE_FIELDS).get()
        entry = bulk_faces.undo_entry(face.id, before, after)

        # new_person: undoing this hides the new person again if it leaves
        # them with no faces (bulk_faces.restore_faces).
        js = {
            'success': True, 'new_id': new_person.id, 'new_name': person_name,
            'undo_token': bulk_faces.make_undo_token(request.user.pk, [entry] if entry else [],
                                                     extra={'new_person': new_person.id}),
        }
        return HttpResponse(json.dumps(js), content_type='application/json')

    @action(detail=True, methods=['put'])
    def set_as_person_thumbnail(self, request, pk=None):
        # Accessible as <root>/api/faces/<face_id>/set_as_person_thumbnail/
        # Accept: HTML PUT
        # No body parameters
        # Given the face, sets the associated person's thumbnail to be
        # that face. 
        # print("Thumb")
        face = self.get_object()
        person = face.declared_name

        # Capture the OLD highlight file's path before overwriting it --
        # Django's FieldFile never deletes the file it's replacing on a
        # plain reassignment, so every time someone picks a new
        # representative photo for a person, the old one was silently
        # orphaned. Found 2026-10-08 while root-causing a real orphaned-
        # file backlog (323 of 1238 face_highlights files, ~26%, were
        # exactly this).
        try:
            old_highlight_path = person.highlight_img.path
        except ValueError:
            old_highlight_path = None

        # print(person.person_name)
        filename, person_content_file = self.highlight_from_face(face, person.person_name)
        person.highlight_img.save(filename, person_content_file)

        person.save()

        if old_highlight_path:
            try:
                os.remove(old_highlight_path)
            except FileNotFoundError:
                pass

        js = {'success': True}
        return HttpResponse(json.dumps(js), content_type='application/json')


    @action(detail=True, methods=['patch', 'put'])
    def ignore_face(self, request, pk=None):
        # Accessible as <root>/api/faces/<face_id>/ignore_face/
        # Accept: HTML PATCH
        # Body parameter : ignore_type in ['soft', 'hard']
        # Given the face, set the assigned name to '.ignore'
        def err_404(message=""):
            msg_start = f'Invalid face ignore request. \n\n'
            msg_start += message
            err_404 = render_404(request, msg_start)
            return err_404

        if 'ignore_type' not in request.data.keys():
            return err_404("ignore_type not set in body")
        else:
            ignore_type = request.data['ignore_type']

        if ignore_type.lower() not in ['soft', 'hard']:
            return err_404("ignore_type body parameter must be either 'soft' or 'hard'.")

        face = self.get_object()

        # print('ignore face', face, face.id)
        if ignore_type == 'soft':
            ignore_person = Person.objects.filter(person_name='.ignore')
        else:
            soft_person = Person.objects.filter(person_name='.ignore')[0]
            hard_person = Person.objects.filter(person_name='.realignore')[0]
            if face.declared_name == soft_person or face.declared_name == hard_person or face.poss_ident1 == soft_person:
                pass
            else:
                #print("Not good")
                js = {'success': False}
                #return HttpResponse(json.dumps(js), content_type='application/json')
                return err_404("Person currently assigned is not .ignore or .realignore.")
            
            ignore_person = Person.objects.filter(person_name='.realignore')
            

        face.associate_person(ignore_person[0].id)

        js = {'success': True}
        return HttpResponse(json.dumps(js), content_type='application/json')



    @action(detail=False, methods=['patch', 'put'])
    def bulk_operation(self, request, pk=None):
        # Accessible as <root>/api/faces/bulk_operation/

        payload = request.data

        if 'face_id_list' not in payload.keys():
            message = 'The key "face_id_list" was not in the keys of the dictionary passed in this request.'
            return render_404(request, message)
        if 'operation' not in payload.keys():
            message = 'The key "operation" was not in the keys of the dictionary passed in this request.'
            return render_404(request, message)
        if 'current_person_id' not in payload.keys():
            message = 'The key "current_person_id" was not in the keys of the dictionary passed in this request.'
            return render_404(request, message)
        if type(payload['face_id_list']) is not list:
            message = 'The type of face_id_list was not a list.'
            return render_404(request, message)
        if type(payload['current_person_id']) is not int:
            message = 'The type of current_person_id was not an int.'
            return render_404(request, message)
        if payload['operation'] not in bulk_faces.OPERATIONS:
            message = f"Value in 'operation' key was not one of {list(bulk_faces.OPERATIONS)}, and is not implemented."
            return render_404(request, message)
        # type() rather than isinstance(): True/False are ints to isinstance().
        if any(type(i) is not int for i in payload['face_id_list']):
            message = 'Every entry in face_id_list must be an int.'
            return render_404(request, message)
        request_id = payload.get('request_id')
        if _bad_request_id(request_id):
            message = 'request_id, if given, must be a string of 1-64 characters.'
            return render_404(request, message)

        current_person_id = payload['current_person_id']

        person_row = Person.objects.filter(id=current_person_id).values('remove_after').first()
        if person_row is None:
            message = f"The 'current_person_id' value does not currently correspond to the ID of a person in the database."
            return _render_error(request, message, 400)
        if person_row['remove_after'] is not None:
            return HttpResponse(json.dumps({'error': HIDDEN_PERSON_MESSAGE}), content_type='application/json', status=409)

        # The faces must be in the user's collections; current_person_id
        # (who they're being assigned to) is deliberately unrestricted --
        # cross-collection identity assignment is allowed on purpose.
        refused = _faces_outside_user_collections(request, payload['face_id_list'])
        if refused:
            return refused

        cached = _cached_reply('bulk_operation', request, request_id)
        if cached:
            return cached

        try:
            result = bulk_faces.apply_bulk_operation(
                payload['operation'], payload['face_id_list'], current_person_id,
                undo_for_user=request.user.pk,
            )
        except bulk_faces.FacesBusy:
            message = "Some of these faces are being updated by a background job. Try again in a moment."
            return _render_error(request, message, 503)

        return _reply_and_remember('bulk_operation', request, request_id, result)

    @action(detail=False, methods=['patch'])
    def restore(self, request, pk=None):
        # Accessible as <root>/api/faces/restore/
        # Undo or redo face actions (dev_facewire AUDIT.md H1). Body:
        #   undo_tokens: the undo bundles of one user action, oldest first
        #     (bulk_operation's and face_to_new_person's undo_token)
        #   direction: 'undo' or 'redo'
        #   request_id: optional, as for bulk_operation
        # Reply: {direction, applied: [{id, before, after}], skipped:
        # [{id, reason}]} - see api/bulk_faces.py restore_faces().
        payload = request.data
        tokens = payload.get('undo_tokens')
        if (type(tokens) is not list or not 0 < len(tokens) <= bulk_faces.MAX_UNDO_BUNDLES
                or any(type(t) is not str for t in tokens)):
            return render_404(request, f'undo_tokens must be a list of 1-{bulk_faces.MAX_UNDO_BUNDLES} strings.')
        direction = payload.get('direction')
        if direction not in ('undo', 'redo'):
            return render_404(request, "direction must be 'undo' or 'redo'.")
        request_id = payload.get('request_id')
        if _bad_request_id(request_id):
            return render_404(request, 'request_id, if given, must be a string of 1-64 characters.')

        try:
            full = [bulk_faces.read_undo_bundle(t, request.user.pk) for t in tokens]
        except bulk_faces.UndoRefused as e:
            return HttpResponse(json.dumps({'error': e.message}), content_type='application/json', status=e.status)
        if any(b.get('kind') == person_merge.MERGE_KIND for b in full):
            return HttpResponse(json.dumps({'error': 'A merge is undone with /people/undo_merge/.'}),
                                content_type='application/json', status=400)
        bundles = [b['faces'] for b in full]
        new_people = [b['new_person'] for b in full if b.get('new_person') is not None]

        # Collection access can have changed since the bundle was made.
        refused = _faces_outside_user_collections(request, bulk_faces.bundle_face_ids(bundles))
        if refused:
            return refused

        cached = _cached_reply('face_restore', request, request_id)
        if cached:
            return cached

        try:
            result = bulk_faces.restore_faces(bundles, direction, new_people=new_people)
        except bulk_faces.UndoRefused as e:
            return HttpResponse(json.dumps({'error': e.message}), content_type='application/json', status=e.status)
        except bulk_faces.FacesBusy:
            message = "Some of these faces are being updated by a background job. Try again in a moment."
            return _render_error(request, message, 503)

        return _reply_and_remember('face_restore', request, request_id, result)

def _set_image_cache_headers(response, image_type=None):
    # Every image KeyedImageView serves is normally immutable for the
    # lifetime of the URL that names it: face_thumbnail/source/full_* files
    # are written once at ingestion time and never reassigned on an existing
    # row (confirmed - nothing outside face_extract_encode.py's initial
    # `new_face.face_thumbnail.save(...)` ever sets that field again), and
    # person.highlight_img is the one field that *can* change, but the
    # frontend already cache-busts that specific case itself via a
    # `&v=<highlightVersion>` query param (see imageScreen.jsx) rather than
    # reusing the same URL - so a long-lived cache is safe for all of these.
    # RANDOM_ACCESS_KEY is a stable server-wide constant too, not
    # per-session, so the URL doesn't change between requests for the same
    # image either. Previously this view set no cache headers at all, so
    # browsers re-fetched (and this view re-decoded/re-resized/re-encoded)
    # the same image on every single page load and re-scroll.
    #
    # Real exception found 2026-11-06: face_array/face_source/slideshow/
    # full_small ALL break the "immutable at this URL" assumption once the
    # rotation-review feature's apply_rotation_correction() runs -- it
    # regenerates a face's thumbnail file AND re-renders the full image at
    # the SAME id-keyed URL, so a browser's already-cached response for
    # that exact URL would keep serving the pre-correction bytes regardless
    # of what the backend would now return fresh. The confirming frontend
    # already knows which id(s) just changed and can self-bust its own
    # cache the same way it does for highlight_img -- but rather than
    # depend entirely on every caller remembering to do that, the default
    # cache duration here was shortened from a week to 3 days, capping how
    # long a missed self-bust (or a DIFFERENT viewer who never took any
    # confirming action at all) can show stale content, while still keeping
    # most of the real performance win for the overwhelming majority of
    # images a rotation correction never touches.
    #
    # rotation_preview has a DIFFERENT, unfixable-by-duration-alone problem:
    # its content at a fixed id can change from the backend's own scheduled
    # audit silently re-scoring a still-FLAGGED image, with no frontend
    # action to hang any cache-bust off of at all -- never cached.
    if image_type == 'rotation_preview':
        response['Cache-Control'] = 'no-cache'
    else:
        response['Cache-Control'] = 'public, max-age=259200, immutable'
    return response


def _extract_video_face_frame(face):
    """On-demand full (uncropped) frame extraction for a video-sourced
    Face -- the video equivalent of just opening an image-sourced face's
    source_image_file.filename directly. Deliberately not precomputed/
    stored (would cost real disk space across the whole video library,
    for something reviewed only occasionally) -- re-extracted at request
    time instead, from the exact timestamp the face's current thumbnail/
    box/kps came from (video_thumbnail_frame_seconds). Returns a PIL
    Image, or None if there's no video source, no stored timestamp, or
    extraction fails for any reason (missing file, corrupt video).

    Uses PyAV, not ffmpeg's -ss flag. Real benchmarking (2026-09-09, see
    CLAUDE.md) found -ss-based seeking has a genuine ~30% mismatch rate
    against the frame a face's stored thumbnail actually came from, even
    given the exact correct target timestamp -- ffmpeg's own post-seek
    frame selection doesn't always agree with true sequential decode
    order for some files in this library. video_face_pipeline.py's
    extract_frame_near_timestamp() fixes this by decoding a small window
    around the target and picking whichever frame's own box-crop best
    matches this face's already-stored thumbnail, rather than trusting
    any single seek/index computation to land on the right frame."""
    video = face.source_video_file
    if video is None or face.video_thumbnail_frame_seconds is None:
        return None
    # field_order is cached on VideoFile at ingestion time (from data
    # ffprobe already returns there, no extra call needed) -- falls back
    # to a live ffprobe call only for rows ingested before that field
    # existed (see backfill_video_field_order).
    from video_face_pipeline import ffprobe_info, extract_frame_near_timestamp
    field_order = video.field_order
    try:
        # rotation comes from THIS ffprobe call's own side_data_list
        # parse, not VideoFile.rotation -- that field is populated from
        # exiftool's Rotation tag (filepopulator/video_scripts.py), a
        # different tool with a different sign convention than ffprobe's
        # side_data rotation, which is what extract_frame_near_timestamp
        # (and ffmpeg's own raw-pipe auto-rotation elsewhere in this
        # pipeline) assumes. Confirmed via real production data
        # (2026-09-09): the two disagree in sign for real files (e.g.
        # cached 270 vs. this call's 90), silently rotating the wrong
        # direction if the cached field were used here instead.
        width, height, avg_fps, probed_field_order, rotation, color_transfer, sar_scale_width = (
            ffprobe_info(video.filename)
        )
    except Exception:
        return None
    if field_order is None:
        field_order = probed_field_order
    box = (face.box_left, face.box_top, face.box_right, face.box_bottom)
    try:
        face.face_thumbnail.open('rb')
        thumb_bytes = face.face_thumbnail.read()
    except Exception:
        return None
    finally:
        try:
            face.face_thumbnail.close()
        except Exception:
            pass
    reference_bgr = cv2.imdecode(np.frombuffer(thumb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    try:
        arr = extract_frame_near_timestamp(
            video.filename, face.video_thumbnail_frame_seconds, avg_fps,
            field_order, rotation, box, reference_bgr,
            width=(sar_scale_width or width), height=height, color_transfer=color_transfer,
            sar_scale_width=sar_scale_width,
        )
    except Exception:
        return None
    if arr is None:
        return None
    try:
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    except Exception:
        return None


def _extract_video_face_frame_fast(face):
    """Approximate, sub-second variant of _extract_video_face_frame --
    the original -ss-based implementation, kept as the `fast=true`
    branch of face_source's video path. Frontend contract: fetch this
    one first to show something immediately, then fetch the plain
    (accurate) endpoint and swap it in once that resolves -- same
    "placeholder, then real image" pattern as a blurred-thumbnail swap.
    Usually correct, but real benchmarking (2026-09-09, see CLAUDE.md)
    found ffmpeg's own -ss frame selection has a genuine ~30% mismatch
    rate against the frame a face's stored thumbnail actually came from
    -- that's the accurate endpoint's whole reason to exist. Returns a
    PIL Image, or None on any failure."""
    video = face.source_video_file
    if video is None or face.video_thumbnail_frame_seconds is None:
        return None
    field_order = video.field_order
    color_transfer = video.color_transfer
    sar_scale_width = video.sar_scale_width
    if field_order is None or color_transfer is None or sar_scale_width is None:
        from video_face_pipeline import ffprobe_info
        try:
            _, _, _, probed_field_order, _rotation, probed_color_transfer, probed_sar_scale_width = (
                ffprobe_info(video.filename)
            )
        except Exception:
            return None
        if field_order is None:
            field_order = probed_field_order
        if color_transfer is None:
            color_transfer = probed_color_transfer
        if sar_scale_width is None:
            sar_scale_width = probed_sar_scale_width or 0
    from video_face_pipeline import build_vf_filter
    cmd = ['ffmpeg', '-v', 'error',
           '-ss', str(face.video_thumbnail_frame_seconds), '-i', video.filename]
    vf_filter = build_vf_filter(field_order, color_transfer, sar_scale_width=sar_scale_width or None)
    if vf_filter:
        cmd += ['-vf', vf_filter]
    cmd += ['-frames:v', '1', '-f', 'image2', '-q:v', '2', 'pipe:1']
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    try:
        return Image.open(BytesIO(result.stdout)).convert('RGB')
    except Exception:
        return None


NATIVE_SIZE = 'native'


def _requested_render_box(params):
    """Box for KeyedImageView's slideshow/rotation_preview types:
    (width, height) from ?width= / ?height= if given, otherwise a 4K
    landscape screen.

    A width or height that's 0 or negative returns NATIVE_SIZE instead:
    the photo at its own size, shrunk to the 4K cap if it's bigger and
    never upscaled. Anything that isn't a whole number raises ValueError,
    which the view turns into an error response. (Both per the user,
    2026-12-20.)"""
    box = []
    for name, default in (
        ('width', settings.DEFAULT_RESOLUTION_WIDTH),
        ('height', settings.DEFAULT_RESOLUTION_HEIGHT),
    ):
        box.append(int(params[name]) if name in params else default)
    if any(value <= 0 for value in box):
        return NATIVE_SIZE
    return tuple(box)


def _render_size(w, h, box_w, box_h):
    """The largest w:h size that fits inside box_w x box_h (upscaling
    allowed), capped at a 4K screen's worth of pixels in either
    orientation: long edge <= MAX_RENDER_LONG_EDGE and area <=
    MAX_RENDER_PIXELS. Floored, so the caps hold exactly."""
    scale = min(
        box_w / w,
        box_h / h,
        settings.MAX_RENDER_LONG_EDGE / max(w, h),
        math.sqrt(settings.MAX_RENDER_PIXELS / (w * h)),
    )
    # The epsilon keeps float error (3840/4032*4032 = 3839.9999...) from
    # flooring a whole number down by one.
    return (
        max(1, math.floor(w * scale + 1e-6)),
        max(1, math.floor(h * scale + 1e-6)),
    )


class KeyedImageView(APIView):

    permission_classes = [AllowAny]

    def get_throttles(self):
        # type='slideshow' is sig-gated (a per-photo, time-boxed
        # token -- the real kiosk's own normal continuous traffic, see
        # SlideshowMediaThrottle's own docstring); every other type
        # here is gated by the shared, unscoped RANDOM_ACCESS_KEY when
        # unauthenticated, a lower-trust path that gets the tighter
        # AccessKeyMediaThrottle instead. self.kwargs is already
        # populated by dispatch() before get_throttles() is called
        # (DRF's initial() -> check_throttles() runs before get()
        # itself). Both throttle classes skip entirely for an
        # authenticated session regardless of type.
        if self.kwargs.get('type') == 'slideshow':
            return [SlideshowMediaThrottle()]
        return [AccessKeyMediaThrottle()]

    def get(self, request, *args, **kwargs):
        '''
        Call to get an image defined by a given key.
        Method: GET
        URL: /api/keyed_image/<key_value>/?id=<int>&access_key=<key>
        Valid types for key_value:
        face_highlight: key type - person. Gets the highlight image of that person
        face_array: key type - face. Gets the cropped image of just that face
        face_source: key type: face. Gets the full image containing that face.
          For a video-sourced face, also accepts &fast=true for an
          approximate, sub-second frame (see _extract_video_face_frame_fast) --
          intended as a placeholder to show immediately while a second,
          plain (accurate, ~1-2s) request is made and swapped in. The
          `video_face_ids` list returned by paginate_obj_ids tells the
          caller which face ids are video-sourced and need this two-step
          fetch at all; every other face_source request is unaffected by
          `fast` (image-sourced faces have no video path to begin with).
        slideshow: key type: image. Gets a reduced resolution image for the slideshow.
        full_small: key type: image. Gets the pre-generated small thumbnail
          (used by the Folders tab's grid view). full_big/full_medium were
          removed 2026-10-08 -- zero real consumers across every frontend/
          mobile client; every "show me the full photo" path goes through
          slideshow (live-resized from the original) instead. See
          CLAUDE.md.
        rotation_preview: key type: image. Live-rotates the original file by
          its own ImageFile.proposed_rotation_degrees (snapped to the same
          canonical 90-degree correction face_manager.rotation_correction.
          apply_rotation_correction() would actually apply) and resizes,
          same as slideshow -- lets a human reviewer see the corrected
          orientation before confirming, without pre-rendering/storing
          anything. 404s if the image has no proposed_rotation_degrees.
          A further rotation the reviewer dials in beyond this (rotate-
          left/right buttons) is a client-side transform on the already-
          fetched image, not a separate backend request -- only the
          FINAL chosen degrees is ever sent back, via the bulk_action
          endpoint's confirm param.
        '''

        params = self.request.query_params
        valid_types = [
            'face_highlight', 'face_array', 'face_source', 'slideshow', 'full_small',
            'rotation_preview',
        ]
        
        def err_404(message=""):
            msg_start = f'Invalid request. Url is of format (/keyed_image/<type>/?id=<int>&access_key=<string>). Valid types include {valid_types}. \n\n'
            msg_start += message
            err_404 = render_404(request, msg_start)
            return err_404

        if 'type' not in kwargs.keys():
            return err_404('You did not provide a type variable.')

        image_type = kwargs['type']
        if not image_type in valid_types:
            return err_404('You did not provide a valid type.')

        # The box the output is fit into; None means "don't resize"
        # (full_small, an already-small thumbnail). See _render_size().
        box = None
        if image_type in ('slideshow', 'rotation_preview'):
            try:
                box = _requested_render_box(params)
            except ValueError:
                return err_404('width and height must be whole numbers.')

        if 'id' not in params.keys():
            return err_404('ID key not passed as parameter.')
        else:
            id_key = params['id']

        if not request.user.is_authenticated:
            if image_type == 'slideshow':
                # Per-photo, time-boxed token instead of the shared global
                # access_key - see the "Slideshow media tokens" comment
                # above filteredImagesView for why. Minted there, not
                # guessable/reusable for any id other than this one.
                if not _slideshow_sig_valid('image', id_key, params.get('sig')):
                    return err_404('Invalid or expired sig.')
            elif 'access_key' not in params.keys():
                return err_404('Access key not provided.')
            else:
                # Constant-time compare, and never log the real key -- the
                # invalid-key branch used to print() it to stdout (i.e.
                # `docker logs`) on every failed attempt.
                if not hmac.compare_digest(str(params['access_key']), settings.RANDOM_ACCESS_KEY):
                    return err_404('Invalid access key.')

        def getAndCheckID(obj_type, id_key):
            # print(obj_type)
            if obj_type == 'person':
                obj = Person
            elif obj_type == 'face':
                obj = Face
            elif obj_type == 'image':
                obj = ImageFile
            # print(obj)
            try:
                instance = obj.objects.get(id=id_key)
            except:
                return None# err_404(f"Invalid object id of type {image_type}")

            # Per-user collection access control -- only meaningful for a
            # real authenticated-session request (an access-key/slideshow-
            # sig request has no user at all and stays unrestricted, same
            # as before this existed). 'person' is deliberately not
            # checked here -- Person/Face identity is never partitioned
            # by collection (see PhotoCollection's own docstring); only
            # which image/video/face content a non-admin can directly
            # fetch is restricted. Returning None here (rather than a
            # distinct error) deliberately reuses the exact same "bad id"
            # path the outer try/except below already 404s on.
            if request.user.is_authenticated and obj_type in ('face', 'image'):
                visible_ids = visible_collection_ids_for_user(request.user)
                if visible_ids is not None:
                    if obj_type == 'image':
                        if not instance.collections.filter(id__in=visible_ids).exists():
                            return None
                    elif obj_type == 'face':
                        if not Face.objects.filter(pk=instance.pk).filter(
                            face_visibility_q(request.user)
                        ).exists():
                            return None
            return instance

        try:
            if image_type == 'face_highlight':
                person = getAndCheckID('person', id_key)
                image = person.highlight_img
                box = (math.inf, 700)  # 700px tall, width follows the aspect ratio
            elif image_type == 'face_array':
                face = getAndCheckID('face', id_key)
                # face_thumbnail is a pre-generated, pre-cropped square
                # JPEG (created once at face-extraction time - see
                # face_extract_encode.py's get_square_face_img/
                # cv2.imencode(".jpg", ...)), not the full source photo.
                # Decoded, CLAHE-equalized (common.clahe_equalize_bgr --
                # brightens/evens out dark or unevenly-lit faces, a real
                # user complaint), and re-encoded on every request rather
                # than precomputed/cached at ingestion time: these are
                # tiny crops, so the decode+equalize+encode cost is
                # negligible even on this view's hottest path (one
                # request per gallery tile, every tile, every load), and
                # _set_image_cache_headers' long-lived immutable cache
                # means a browser only pays it once per face anyway.
                face.face_thumbnail.open('rb')
                try:
                    raw_bytes = face.face_thumbnail.read()
                finally:
                    face.face_thumbnail.close()

                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    equalized = common.clahe_equalize_bgr(img)
                    success, encoded = cv2.imencode('.jpg', equalized)
                    if success:
                        response = HttpResponse(encoded.tobytes(), content_type='image/jpeg')
                        return _set_image_cache_headers(response, image_type)

                # Decode/equalize/encode failed for some reason (e.g. a
                # corrupted thumbnail file) -- fall back to the original
                # bytes rather than a broken image.
                response = HttpResponse(raw_bytes, content_type='image/jpeg')
                return _set_image_cache_headers(response, image_type)
            elif image_type == 'face_source':
                face = getAndCheckID('face', id_key)
                box = (math.inf, 700)  # 700px tall, width follows the aspect ratio
                if face.source_video_file_id is not None:
                    # No stored full-context image exists for a video-
                    # sourced face (unlike an image-sourced one, where the
                    # original photo file already IS the full-context
                    # image) -- extracted on demand below instead, from
                    # the same timestamp the current thumbnail came from.
                    image = None
                else:
                    source = face.source_image_file
                    image = source.filename
            elif image_type == 'slideshow':
                img_obj = getAndCheckID('image', id_key)
                image = img_obj.filename
            elif image_type == 'full_small':
                img_obj = getAndCheckID('image', id_key)
                image = img_obj.thumbnail_small
            elif image_type == 'rotation_preview':
                img_obj = getAndCheckID('image', id_key)
                if img_obj.proposed_rotation_degrees is None:
                    return err_404('This image has no proposed_rotation_degrees.')
                image = img_obj.filename

        except:
            return err_404(f'Bad id for object of type {image_type}')

        # Frontend's full-size modal wants the photo's capture date
        # alongside the image itself - reuses this view's own id/type
        # resolution and access-key/auth check above rather than a
        # separate endpoint, and returns before the (comparatively
        # expensive) decode/resize/redraw below since nothing past this
        # point is needed for a date lookup. Also returns the full file
        # path (same `filename` field the image decode below actually
        # opens) for the frontend's filename label - bundled into this
        # same param/response rather than a separate one, since the
        # frontend always wants both together and the source object is
        # already loaded here either way.
        if params.get('date', '').lower() == 'true':
            if image_type in ('face_array', 'face_source'):
                src = face.source_image_file or face.source_video_file
                date_taken = src.dateTaken if src is not None else None
                filename = src.filename if src is not None else None
            elif image_type in ('slideshow', 'full_small', 'rotation_preview'):
                date_taken = img_obj.dateTaken
                filename = img_obj.filename
            else:
                date_taken = None
                filename = None
            js = {
                'date_taken': date_taken.isoformat() if date_taken else None,
                'filename': filename,
            }
            return HttpResponse(json.dumps(js), content_type='application/json')

        if image_type == 'face_source' and face.source_video_file_id is not None:
            # fast=true: approximate, sub-second placeholder (frontend
            # contract: show this immediately, then fetch the plain/
            # accurate response and swap it in). See
            # _extract_video_face_frame_fast's docstring.
            if params.get('fast', '').lower() == 'true':
                image = _extract_video_face_frame_fast(face)
            else:
                image = _extract_video_face_frame(face)
            if image is None:
                return err_404('Could not extract a context frame for this video-sourced face.')
        else:
            # print("Type of image is ", type(image), image_type, dir(image))
            # if type(image) ==
            if image_type == 'face_source':
                source_obj = face.source_image_file
            elif image_type in ('slideshow', 'full_small', 'rotation_preview'):
                source_obj = img_obj
            else:
                source_obj = None  # face_highlight -- no single source ImageFile

            extra_degrees = (
                source_obj.confirmed_rotation_override_degrees if source_obj is not None else None
            )
            image = common.open_img_oriented(image, as_numpy=False, extra_rotation_degrees=extra_degrees)

            if image_type == 'rotation_preview' and image is not None and extra_degrees is None:
                # Preview of a PROPOSED (not yet confirmed) correction --
                # confirmed_rotation_override_degrees (applied just above,
                # if set) only takes effect once CONFIRMED; before that,
                # show what confirming WOULD produce using
                # proposed_rotation_degrees directly. Applied BEFORE the
                # resize math below, since a 90/-90 correction swaps
                # width/height. The extra_degrees-is-None guard avoids
                # double-applying the rotation for an already-CONFIRMED
                # image (open_img_oriented already applied it above).
                image = common.apply_additional_rotation(image, img_obj.proposed_rotation_degrees)

        # Resize (upsampling allowed), never past a 4K screen's worth of
        # pixels. A failed resize is an error, not a silent fallback to
        # the full-size original.
        w, h = image.size[:2]
        if box == NATIVE_SIZE:
            box = (w, h)  # own size: only the cap can shrink it
        if box is not None:
            target = _render_size(w, h, *box)
            if target != (w, h):
                image = image.resize(target, resample=Image.Resampling.BICUBIC)

        # Unverified-faces modal ("R" send-to-other-person aside) wants a
        # box drawn around the specific face being reviewed, not just the
        # whole source photo - only meaningful for face_source (the one
        # type keyed by a Face id in the first place; slideshow/full_*
        # are keyed by ImageFile and have no single face in mind).
        # face.box_left/top/right/bottom are stored in the *original*
        # (pre-resize) image's pixel space, so they need scaling by
        # however much the image actually ended up resized - computed
        # from the real before/after sizes (w, h vs. image.size).
        if image_type == 'face_source' and params.get('highlight_box', '').lower() == 'true':
            if image.mode != 'RGB':
                image = image.convert('RGB')
            scale_x = image.width / w
            scale_y = image.height / h
            box_line_width = 4
            # Drawn flush against the actual detected box, the line itself
            # was covering the edges of the face rather than framing it -
            # push it outward by (at least) 3x its own width in each
            # direction so the box frames the face with room to spare,
            # clamped so it can't run off the image edge.
            box_margin = box_line_width * 3
            box = [
                max(0, face.box_left * scale_x - box_margin),
                max(0, face.box_top * scale_y - box_margin),
                min(image.width, face.box_right * scale_x + box_margin),
                min(image.height, face.box_bottom * scale_y + box_margin),
            ]
            ImageDraw.Draw(image).rectangle(box, outline=(255, 0, 0), width=box_line_width)

        FTYPE = 'JPEG'
        temp_thumb = BytesIO()

        # JPEG has no alpha channel -- a source file with an actual RGBA
        # (or palette-with-transparency) pixel mode, regardless of its own
        # filename extension (e.g. a PNG uploaded/saved as .jpg), crashes
        # here with "cannot write mode RGBA as JPEG" otherwise. Real
        # incident 2026-11-20 (ImageFile 414689, a PNG with alpha ingested
        # through the upload pipeline under a .jpg name) -- a 500 on every
        # slideshow/face_* request for that image.
        if image.mode not in ('RGB', 'L'):
            image = image.convert('RGB')

        # print(time.time()-s)
        image.save(temp_thumb, FTYPE)
        # print("Here")
        temp_thumb.seek(0)

        return _set_image_cache_headers(
            HttpResponse(temp_thumb.read(), content_type="image/jpeg"), image_type,
        )


# --- Slideshow media tokens -------------------------------------------------
#
# The 'slideshow' KeyedImageView type and KeyedVideoView used to accept any
# request carrying settings.RANDOM_ACCESS_KEY - a single secret shared by
# every unauthenticated caller, valid for the lifetime of the gunicorn
# process, and not scoped to any particular photo/video. That meant anyone
# who read the key out of net_slideshow's public JS bundle could fetch ANY
# id just by incrementing it, not only the ones actually shown to them -
# turning a slideshow into a full-library scraping endpoint.
#
# These tokens replace that for those two endpoints only (face_*/full_small
# KeyedImageView types, used by the mobile app and facewires_frontend, are
# untouched and keep using RANDOM_ACCESS_KEY). A token is derived from the
# specific (kind, id) it's for plus a coarse time bucket, using Django's own
# SECRET_KEY - so it's only ever valid for that one piece of media, and only
# for a limited window, without needing any server-side session/token
# storage. filteredImagesView mints one per id it actually hands back in a
# page; KeyedImageView/KeyedVideoView just recompute and compare.
SLIDESHOW_TOKEN_BUCKET_SECONDS = 20 * 60  # each token is good for ~20-40 min
SLIDESHOW_PAGE_SIZE_DEFAULT = 60
SLIDESHOW_PAGE_SIZE_MAX = 120


def _slideshow_token_buckets():
    now = int(time.time())
    current = now // SLIDESHOW_TOKEN_BUCKET_SECONDS
    # Also accept the previous bucket, so a token minted right before a
    # bucket boundary doesn't go stale mid-slideshow.
    return (current, current - 1)


def _slideshow_sig(kind, media_id, bucket):
    msg = f'{kind}:{media_id}:{bucket}'.encode()
    return hmac.new(settings.SECRET_KEY.encode(), msg, hashlib.sha256).hexdigest()[:16]


def _slideshow_current_sig(kind, media_id):
    return _slideshow_sig(kind, media_id, _slideshow_token_buckets()[0])


def _slideshow_sig_valid(kind, media_id, provided):
    if not provided:
        return False
    return any(
        hmac.compare_digest(_slideshow_sig(kind, media_id, bucket), provided)
        for bucket in _slideshow_token_buckets()
    )


class filteredImagesView(APIView):

    authentication_classes = [] # Optional: keeps session auth available
    permission_classes = [HasSlideshowKeyOrAuthenticated]
    # permission_classes = (HasSlideshowKeyOrAuthenticated,)
    throttle_classes = [SlideshowListThrottle]

    def get(self, request, *args, **kwargs):
        params = self.request.query_params

        # video_query mirrors p_query but built against VideoFile's own
        # reverse 'face' relation (source_video_file, not
        # source_image_file) -- same person/year filters, since
        # Face.declared_name is orthogonal to image-vs-video (see
        # CLAUDE.md's Phase 3 design note).
        if len(params.keys()) == 0 : # or 'people' not in params.keys():
            # Return all objects!
            obj = ImageFile.objects.all().order_by('dateTaken').values_list('id', 'dateTaken')
            video_obj = VideoFile.objects.all().order_by('dateTaken').values_list('id', 'dateTaken')
            # return render_404(request, "No parameters were passed. Must pass a combination of 'people', 'year_start', 'year_end'...")
        else:
            p_query = None
            years_query = None
            video_years_query = None
            if 'people' in params.keys():
                people = params['people'].split(',')
                if len(people) > 0:
                    people_query = Q(face__declared_name__person_name=people[0])
                for p in people[1:]:
                    people_query = people_query | Q(face__declared_name__person_name=p)

                # people_query = (people_query) & ~Q(face__declared_name__person_name='Charlotte Lewis')
                if p_query is None:
                    p_query = people_query

            if 'year_start' in params.keys():
                year_start = int(params['year_start'])
                year_start_query = Q(face__source_image_file__dateTaken__year__gte = year_start)
                video_year_start_query = Q(face__source_video_file__dateTaken__year__gte = year_start)
                if years_query is None:
                    years_query = year_start_query
                    video_years_query = video_year_start_query
                else:
                    years_query = years_query & year_start_query
                    video_years_query = video_years_query & video_year_start_query

            if 'year_end' in params.keys():
                year_end = int(params['year_end'])
                year_end_query = Q(face__source_image_file__dateTaken__year__lte = year_end)
                video_year_end_query = Q(face__source_video_file__dateTaken__year__lte = year_end)
                if years_query is None:
                    years_query = year_end_query
                    video_years_query = video_year_end_query
                else:
                    years_query = years_query & year_end_query
                    video_years_query = video_years_query & video_year_end_query


            if p_query is None:
                p_query = years_query
                video_query = video_years_query
            else:
                if years_query is not None:
                    p_query = p_query | years_query
                # 'people' filters against Face.declared_name, which is
                # source-agnostic -- the same people_query works
                # unchanged against VideoFile's own reverse 'face'
                # relation, no video-specific rebuild needed for that
                # half.
                video_query = people_query if 'people' in params.keys() else None
                if video_years_query is not None:
                    video_query = video_query | video_years_query if video_query is not None else video_years_query

            if p_query is None:
                # Query params were present but none were 'people'/
                # 'year_start'/'year_end' (e.g. just '?key=...') -- p_query
                # never got built. Fall back to "all images", same as the
                # no-params case above, rather than calling
                # ImageFile.objects.filter(None), which raises TypeError.
                obj = ImageFile.objects.all().order_by('dateTaken').values_list('id', 'dateTaken')
                video_obj = VideoFile.objects.all().order_by('dateTaken').values_list('id', 'dateTaken')
            else:
                obj = ImageFile.objects.filter(p_query).exclude(face__declared_name__person_name='Charlotte Lewis').distinct().order_by('dateTaken').values_list('id', 'dateTaken')
                if video_query is None:
                    video_obj = VideoFile.objects.none()
                else:
                    video_obj = VideoFile.objects.filter(video_query).exclude(face__declared_name__person_name='Charlotte Lewis').distinct().order_by('dateTaken').values_list('id', 'dateTaken')

        # Per-user collection access control -- a no-op for the slideshow-
        # key/sig path (no user at all, so visible_collection_ids_for_user
        # returns None, same as an admin) and for an admin session; a
        # non-admin SESSION user (this view is also HasSlideshowKeyOrAuth-
        # enticated-reachable from the web frontend, not just the kiosk)
        # only ever sees their own assigned collections here too.
        obj = filter_images_by_user_access(obj, request.user)
        video_obj = filter_videos_by_user_access(video_obj, request.user)

        # include_images/include_videos: dropping a whole kind up front
        # (rather than after full_data fetch) keeps the excluded kind from
        # ever touching ordering, pagination, or total_count.
        image_rows = list(obj) if params.get('include_images') != 'false' else []
        video_candidate_rows = list(video_obj) if params.get('include_videos') != 'false' else []

        # A video with no playable URL yet (still mid-transcode) used to be
        # filtered out client-side, AFTER the full, undisclosed id list had
        # already been handed over. Filtering it out here instead means it
        # never occupies a page/offset slot or counts toward total_count at
        # all - this used to run only when full_data was requested, but it
        # has to run unconditionally now since it affects which ids even
        # exist in the paginated sequence, not just what metadata comes back
        # for them. See VideoFile.get_playback_url's own docstring for what
        # "ready" means (transcoded, or a native codec with playback_path set).
        video_rows = []
        if video_candidate_rows:
            ready_ids = {
                v.id for v in VideoFile.objects.filter(
                    id__in=[row[0] for row in video_candidate_rows]
                )
                if v.get_playback_url() is not None
            }
            video_rows = [row for row in video_candidate_rows if row[0] in ready_ids]

        entries = [{'id': i, 'kind': 'image', 'date': d} for i, d in image_rows]
        entries += [{'id': i, 'kind': 'video', 'date': d} for i, d in video_rows]

        cronological = 'cronological' in params.keys()
        seed = None
        if cronological:
            entries.sort(key=lambda e: (e['date'] is None, e['date']))
        else:
            # A stable order across pages (so later pages don't repeat or
            # skip entries from earlier ones) without keeping any
            # server-side session state: the client generates a seed once
            # and resends it on every subsequent page request for this same
            # slideshow run. random.Random(seed) below is a separate,
            # private PRNG instance - this never touches (or is affected
            # by) any other random.* call elsewhere in the process.
            #
            # The seed STRING itself, though, must NOT be drawn from the
            # global `random` module - picasa/settings.py deliberately
            # reseeds that to today.year*10000+month*100+day at import
            # time (for unrelated reproducibility elsewhere), which is
            # constant for the whole day and gets re-run identically in
            # every gunicorn worker (no --preload, so each worker imports
            # settings.py independently at its own startup). That made
            # every worker's global PRNG start in lockstep, so two workers
            # that happened to reach this line after the same number of
            # prior random.* calls would mint the EXACT SAME "random"
            # seed - confirmed live (identical seeds on genuinely separate
            # requests seconds apart). secrets.choice draws from the OS's
            # CSPRNG, completely unaffected by that global reseed.
            seed = params.get('seed') or ''.join(
                secrets.choice(string.ascii_letters + string.digits) for _ in range(16)
            )
            random.Random(seed).shuffle(entries)

        total_count = len(entries)

        try:
            offset = max(0, int(params.get('offset', 0)))
        except (TypeError, ValueError):
            offset = 0
        try:
            limit = int(params.get('limit', SLIDESHOW_PAGE_SIZE_DEFAULT))
        except (TypeError, ValueError):
            limit = SLIDESHOW_PAGE_SIZE_DEFAULT
        # Hard-capped regardless of what's requested - this is what actually
        # stops a single call from ever disclosing the whole library, not
        # just a default a well-behaved client happens to respect.
        limit = max(1, min(limit, SLIDESHOW_PAGE_SIZE_MAX))

        page = entries[offset:offset + limit]

        js = {
            'items': [{'id': e['id'], 'kind': e['kind']} for e in page],
            'total_count': total_count,
            'offset': offset,
            'limit': limit,
        }
        if seed is not None:
            js['seed'] = seed

        if 'full_data' in params.keys():
            page_image_ids = [e['id'] for e in page if e['kind'] == 'image']
            page_video_ids = [e['id'] for e in page if e['kind'] == 'video']

            # Slideshow frontend's date/location overlay, and (new) each
            # id's signed media token - a second, separate query (rather
            # than folding this into the query above) so the common
            # no-full_data path never pays for the geocode join. Only
            # covers THIS page's ids now, not the whole filtered set.
            # Keyed by id (not a list) for O(1) frontend lookups per image.
            meta_rows = ImageFile.objects.filter(id__in=page_image_ids).values(
                'id', 'dateTaken', 'geocode__nearest_metro_name', 'geocode__locality'
            )
            full_data = {}
            for row in meta_rows:
                # nearest_metro_name is the human-reviewed, recognizable
                # pick (e.g. "Seattle") - preferred over the raw precise
                # locality (e.g. "Bothell"), which is only a fallback for
                # coordinates the metro backfill hasn't covered yet.
                # Omit location entirely (rather than sending an empty
                # string) when there's no geocode row for this image at
                # all.
                location = row['geocode__nearest_metro_name'] or row['geocode__locality'] or None
                full_data[row['id']] = {
                    'date': row['dateTaken'].isoformat() if row['dateTaken'] else None,
                    'location': location,
                    'sig': _slideshow_current_sig('image', row['id']),
                }
            js['full_data'] = full_data

            # video_data mirrors full_data, plus the fields a frontend
            # needs to actually play a video (image entries never need
            # these -- the plain 'slideshow' keyed_image type already
            # handles resizing/serving for images). Deliberately NO
            # playback_url here (unlike the Phase 4 design this
            # originally shipped with) -- that would be Apache's direct,
            # Basic-Auth-protected media URL, and this endpoint is
            # reachable with just the low-trust slideshow key, not a
            # real login. Shipping Apache's real media credentials
            # (api/parameters' img_server_user/img_server_pw) to a
            # client that only proves it holds the slideshow key would
            # leak them to anyone who can read that key out of the
            # frontend bundle. Instead the frontend builds a
            # /api/keyed_video/<id>/?sig=... URL itself, exactly like it
            # already does for images - KeyedVideoView below streams the
            # bytes straight from this container's own filesystem mounts,
            # so the real Apache password never needs to leave the
            # backend at all.
            # select_related('geocode'), not .values() -- get_playback_url()
            # needs a real model instance (see VideoFile.get_playback_url's
            # own comment for why this is the single source of truth
            # shared with VideoFileSerializer, rather than re-deriving the
            # transcoded-vs-original-vs-not-ready logic a second time here).
            video_rows_full = VideoFile.objects.filter(id__in=page_video_ids).select_related('geocode')
            video_data = {}
            for video in video_rows_full:
                location = None
                if video.geocode is not None:
                    location = video.geocode.nearest_metro_name or video.geocode.locality or None
                video_data[video.id] = {
                    'date': video.dateTaken.isoformat() if video.dateTaken else None,
                    'location': location,
                    'duration_seconds': video.duration_seconds,
                    'width': video.width,
                    'height': video.height,
                    # Already filtered to playable-only ids above, so every
                    # video that reaches this point is ready by definition.
                    'ready': True,
                    'sig': _slideshow_current_sig('video', video.id),
                }
            js['video_data'] = video_data
        response = HttpResponse(json.dumps(js), content_type='application/json')
        # Carries a fresh random shuffle (or the next page of one) on
        # every call with no explicit seed - nothing here is safe to
        # reuse from a cache. Without this, a plain F5/reload (not a
        # hard refresh) can get served a stale cached response by the
        # browser's own heuristics instead of hitting the network at
        # all, since this response previously had no cache directives
        # of any kind for a browser to go on - landing you on the exact
        # same shuffled order every reload instead of a fresh one.
        response['Cache-Control'] = 'no-store'
        return response


_RANGE_HEADER_RE = re.compile(r'bytes=(\d*)-(\d*)$')


class _LimitedReader:
    """Wraps an already-seeked, open file object so FileResponse's
    internal `iter(lambda: filelike.read(block_size), b"")` loop stops
    after exactly `limit` bytes - i.e. serves exactly one HTTP Range.
    Deliberately exposes neither seek/tell/seekable/name: FileResponse.
    set_headers() only tries to auto-compute Content-Length/Content-Type
    from those, and _ranged_file_response() below sets both explicitly
    instead (auto-computing from this wrapper would see the
    UNDERLYING file's full size/position, not the slice)."""

    def __init__(self, fileobj, limit):
        self._fileobj = fileobj
        self._remaining = limit

    def read(self, size=-1):
        if self._remaining <= 0:
            return b''
        if size < 0 or size > self._remaining:
            size = self._remaining
        chunk = self._fileobj.read(size)
        self._remaining -= len(chunk)
        return chunk

    def close(self):
        self._fileobj.close()


def _ranged_file_response(file_path, content_type, range_header):
    """Django has no built-in Range support for hand-written views -
    neither FileResponse nor even django.views.static.serve() implement
    it (confirmed by reading both; this surprised whoever wrote this
    view first, so it's documented here). Without this, every video
    request downloads the ENTIRE file regardless of what the <video>
    element actually asked for, defeating both seeking/scrubbing and
    Slideshow.jsx's next-video preload (which exists specifically to
    start streaming ahead of time without downloading clips that may
    never even be reached).

    Only a single `bytes=start-end` range is handled (what every real
    browser/media pipeline actually sends for progressive video - multi-
    range requests are vanishingly rare for this use case) - anything
    else (no header, multi-range, malformed) falls back to a plain full
    200 response rather than erroring, since a confused client will
    just re-request without Range anyway."""
    file_size = os.path.getsize(file_path)
    match = _RANGE_HEADER_RE.match((range_header or '').strip())
    if not match:
        response = FileResponse(open(file_path, 'rb'), content_type=content_type)
        response.headers['Accept-Ranges'] = 'bytes'
        return response

    start_str, end_str = match.groups()
    if start_str:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    else:
        # Suffix form, "bytes=-500" = "the last 500 bytes".
        start = max(file_size - int(end_str), 0)
        end = file_size - 1
    end = min(end, file_size - 1)

    if start > end or start >= file_size:
        response = HttpResponse(status=416)
        response.headers['Content-Range'] = f'bytes */{file_size}'
        return response

    length = end - start + 1
    f = open(file_path, 'rb')
    f.seek(start)
    response = FileResponse(_LimitedReader(f, length), content_type=content_type)
    response.status_code = 206
    response.headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'
    response.headers['Content-Length'] = str(length)
    response.headers['Accept-Ranges'] = 'bytes'
    return response


class KeyedVideoView(APIView):
    """GET /api/keyed_video/<id>/?access_key=<key> - streams a video's
    playable bytes straight from THIS container's own filesystem mounts
    (/videos read-only, /video_transcoded read-write - both already
    mounted here for the transcode pipeline), with hand-rolled Range-
    request support (see _ranged_file_response) so seeking/scrubbing and
    the slideshow's next-video preload both actually work.

    Deliberately NOT a redirect to Apache's direct media URL the way
    filteredImagesView's old playback_url field worked - that would
    require shipping Apache's real Basic Auth credentials
    (img_server_user/img_server_pw) to the browser, and this endpoint
    (like KeyedImageView) is reachable with just the low-trust slideshow
    key. Auth is a per-video, time-boxed `sig` (see the "Slideshow media
    tokens" comment above filteredImagesView), not the old shared,
    unscoped access_key - a leaked sig only ever works for this one
    video, and only for a limited window."""
    permission_classes = [AllowAny]
    throttle_classes = [SlideshowMediaThrottle]

    def get(self, request, id, *args, **kwargs):
        if not request.user.is_authenticated:
            if not _slideshow_sig_valid('video', str(id), request.query_params.get('sig')):
                return render_404(request, 'Invalid or expired sig.')

        try:
            video = VideoFile.objects.get(pk=id)
        except VideoFile.DoesNotExist:
            return render_404(request, 'No video with that id.')

        if request.user.is_authenticated:
            visible_ids = visible_collection_ids_for_user(request.user)
            if visible_ids is not None and not video.collections.filter(id__in=visible_ids).exists():
                return render_404(request, 'No video with that id.')

        if video.transcoded_path:
            file_path = os.path.join(settings.VIDEO_TRANSCODE_ROOT, video.transcoded_path)
            content_type = 'video/mp4'
        elif video.codec in settings.WEB_NATIVE_CODECS:
            # Mirrors VideoFile.get_playback_url()'s own transcoded-vs-
            # original-vs-not-ready logic exactly - see that method's
            # docstring for why it's the single source of truth, not
            # re-derived independently here.
            file_path = video.filename
            content_type = mimetypes.guess_type(file_path)[0] or 'application/octet-stream'
        else:
            return render_404(request, 'Video not ready for playback yet.')

        if not os.path.exists(file_path):
            return render_404(request, 'Video file missing on disk.')

        return _ranged_file_response(file_path, content_type, request.META.get('HTTP_RANGE'))


# class HelloView(APIView):
#     permission_classes = (IsAuthenticated,)             # <-- And here

#     def get(self, request):
#         content = {'message': 'Hello, World!'}
#         return Response(content)

class CleanLogoutView(APIView):
    # AllowAny since a user hitting logout may already have a half-dead
    # session; we still want to make a best effort at killing both the
    # Authelia and Django sessions rather than 403 them first.
    permission_classes = (AllowAny,)

    def post(self, request, *args, **kwargs):
        try:
            # The API equivalent of clicking "Logout" in the Authelia
            # portal - invalidates the Authelia session server-side.
            # Forwarding the request's cookies (rather than redirecting
            # the browser there) avoids both the CORS gap on Authelia's
            # own endpoints and the double-hop-through-Authelia redirect
            # chain the frontend used to need.
            requests.post(
                'https://auth.exploretheworld.tech/api/logout',
                cookies=request.COOKIES,
                timeout=5,
            )
        except requests.RequestException as e:
            # Don't let Authelia being unreachable block killing the
            # Django session below.
            pass

        django_logout(request)

        return HttpResponse(json.dumps({'success': True}), content_type='application/json')


class AutheliaStateView(APIView):
    # AllowAny is deliberate here: this needs to answer even when the
    # Django session is itself already invalid/absent, since the whole
    # point is cross-checking Authelia's session independently of
    # Django's. Called server-side (not from the browser) specifically
    # to avoid CORS, since Authelia's own /api/state endpoint isn't
    # CORS-enabled for cross-origin callers and /api/verify is meant to
    # be called by a trusted backend/proxy, not browser JS.
    permission_classes = (AllowAny,)

    def get(self, request, *args, **kwargs):
        try:
            identity = fetch_authelia_identity(request.COOKIES)
        except AutheliaUnreachable as e:
            return HttpResponse(
                json.dumps({'authenticated': None, 'error': str(e)}),
                content_type='application/json',
                status=502,
            )

        return HttpResponse(json.dumps(identity), content_type='application/json')


###############################################
### NOTE###  Don't Use ViewSet for MODELS!!!
class ParameterViewSet(viewsets.ViewSet):
### NOTE###  Don't Use ViewSet for MODELS!!!
###############################################
    serializer_class = api_ser.ParameterSerializer

    # permission_classes = (IsAuthenticated,)
    permission_classes = (HasSlideshowKeyOrAuthenticated,)

    def list(self, request):
        instance = api_ser.ParameterSerializer.Parameters()
        if not request.user.is_authenticated:
            # The slideshow key alone (unlike a real session) earns
            # nothing secret here - that key is unavoidably public (baked
            # into net_slideshow's frontend bundle, readable by anyone who
            # loads the page), so anything gated only by it has to be
            # treated as public too. That includes random_access_key: it
            # unlocks every face crop and full source photo by id through
            # KeyedImageView, so handing it out here made the whole library
            # readable by anyone with the slideshow page (2026-12-19 fix).
            # net_slideshow itself never calls this endpoint - it uses
            # per-item `sig` tokens from image_list instead.
            instance.img_server_user = None
            instance.img_server_pw = None
            instance.random_access_key = None
        serializer = api_ser.ParameterSerializer(instance=instance, many=False)
        return Response(serializer.data)


class FrontendSettingView(APIView):
    """GET/PUT /api/frontend_settings/<key>/ -- generic small-value store
    for frontend UI state that should follow the user across devices
    (api.models.FrontendSetting). No per-user scoping -- this app has no
    account concept beyond Authelia's SSO gate, so one shared row per key
    is the right model. GET 404s if the key was never set (frontend should
    treat that the same as "nothing saved yet", not an error)."""
    permission_classes = (IsAuthenticated,)

    def get(self, request, key, *args, **kwargs):
        try:
            setting = FrontendSetting.objects.get(key=key)
        except FrontendSetting.DoesNotExist:
            return render_404(request, f'No frontend setting saved for key "{key}".')
        return Response({'key': setting.key, 'value': setting.value})

    def put(self, request, key, *args, **kwargs):
        if 'value' not in request.data:
            return render_404(request, 'Body must include "value".')
        setting, _ = FrontendSetting.objects.update_or_create(
            key=key, defaults={'value': request.data['value']}
        )
        return Response({'key': setting.key, 'value': setting.value})


class CsrfCookieView(APIView):
    """GET /api/csrf/ -- exists purely to make Django issue a `csrftoken`
    cookie (CSRF_COOKIE_DOMAIN is '.exploretheworld.tech', so it's
    readable from every subdomain, including net_slideshow's settings
    page). Nothing else in this project ever renders a template with
    {% csrf_token %} or otherwise calls get_token(), so without this,
    a session-authenticated POST/PUT (SlideshowConfigViewSet,
    ScheduleRuleViewSet) has no cookie to read a matching X-CSRFToken
    header from and always 403s with "CSRF token missing" -- the list/
    retrieve GETs those same forms rely on aren't CSRF-protected at
    all, so this failure is invisible until the first actual save.
    Deliberately open to anyone (not just authenticated users): the
    cookie itself is harmless without a session to pair it with, and
    the frontend should be able to fetch this before Authelia login
    has even happened."""
    authentication_classes = []
    permission_classes = [AllowAny]

    @method_decorator(ensure_csrf_cookie)
    def get(self, request, *args, **kwargs):
        return Response({'detail': 'ok'})


class SlideshowConfigViewSet(viewsets.ModelViewSet):
    """CRUD for named slideshow configs (net_slideshow's settings page) -
    session/Authelia-authenticated only, unlike the slideshow-facing
    endpoints below. Building/editing these isn't something the Pi
    itself ever needs to do."""
    permission_classes = (IsAuthenticated,)
    queryset = SlideshowConfig.objects.all().order_by('name')
    serializer_class = api_ser.SlideshowConfigSerializer


class ScheduleRuleViewSet(viewsets.ModelViewSet):
    """CRUD for day/time schedule rules, each pointing at a
    SlideshowConfig. Same auth as SlideshowConfigViewSet - see its
    docstring."""
    permission_classes = (IsAuthenticated,)
    queryset = ScheduleRule.objects.all().order_by('-priority', 'start_time')
    serializer_class = api_ser.ScheduleRuleSerializer


class ActiveSlideshowConfigView(APIView):
    """GET /api/slideshow/active_config/ - what the slideshow should be
    playing right now, resolved from ScheduleRule day/time windows (see
    api/models.py's resolve_active_slideshow_config). Slideshow-key
    reachable like filteredImagesView/ParameterViewSet - the Pi polls
    this periodically with no session of its own.

    Flat response shape deliberately mirrors the URL params
    net_slideshow's App.jsx already understands, so the frontend can
    forward these straight through unchanged. config_id is included so
    the frontend can cheaply detect "did the active config change since
    I last checked" without comparing every field."""
    authentication_classes = []
    permission_classes = [HasSlideshowKeyOrAuthenticated]

    def get(self, request, *args, **kwargs):
        config, rule = resolve_active_slideshow_config()
        if config is None:
            return Response({
                'config_id': None, 'config_name': None, 'rule_id': None,
                'people': '', 'year_start': None, 'year_end': None,
                'cronological': False, 'slide_len': 6, 'show_meta': True,
                'include_videos': True, 'include_images': True, 'debug_limit': None,
            })
        return Response({
            'config_id': config.id,
            'config_name': config.name,
            'rule_id': rule.id if rule else None,
            'people': config.people,
            'year_start': config.year_start,
            'year_end': config.year_end,
            'cronological': config.cronological,
            'slide_len': config.slide_len,
            'show_meta': config.show_meta,
            'include_videos': config.include_videos,
            'include_images': config.include_images,
            'debug_limit': config.debug_limit,
        })


class StatsViewSet(viewsets.ViewSet):
### NOTE###  Don't Use ViewSet for MODELS!!!
###############################################
    serializer_class = api_ser.ServerStatsSerializer

    permission_classes = (IsAuthenticated,)

    def list(self, request):
        stat_serializer = api_ser.ServerStatsSerializer(instance=api_ser.ServerStatsSerializer.Stats(), many=False)
        return Response(stat_serializer.data)


class ApplicationErrorViewSet(viewsets.ReadOnlyModelViewSet):
    """Backend-written, frontend-dismissible error log (common.models.
    ApplicationError / common.error_log.log_error()) -- a curated,
    smaller layer on top of real server logging, for things worth
    surfacing to a human without them having to think to go check log
    files. Read-only + dismiss from the API -- entries are only ever
    created server-side, via log_error()."""
    permission_classes = (IsAuthenticated,)
    serializer_class = api_ser.ApplicationErrorSerializer

    def get_queryset(self):
        from common.models import ApplicationError
        qs = ApplicationError.objects.all()
        if self.request.query_params.get('include_dismissed', '').lower() != 'true':
            qs = qs.filter(dismissed=False)
        return qs

    @action(detail=True, methods=['post'])
    def dismiss(self, request, pk=None):
        from django.utils import timezone
        error = self.get_object()
        error.dismissed = True
        error.dismissed_at = timezone.now()
        error.save()
        # Explicit, opt-in-only (2026-10-30, per the user's own call) --
        # NEVER implied by a plain dismiss. Dismissing just means "I
        # acknowledged this alert," not "the task actually finished";
        # conflating the two would mean a habit of dismissing without
        # checking silently teaches the watchdog to stop watching, which
        # defeats the point of it. This requires the caller to
        # separately assert they've verified it (e.g. a settings-page
        # toggle, not the default dismiss action) AND only has any
        # effect when this specific error really is a heartbeat alert
        # (related_heartbeat_task_name set by check_task_heartbeats) --
        # silently a no-op on any other kind of ApplicationError.
        if request.data.get('clear_heartbeat') and error.related_heartbeat_task_name:
            from common.heartbeat import record_heartbeat_done
            record_heartbeat_done(error.related_heartbeat_task_name)
        return Response(api_ser.ApplicationErrorSerializer(error).data)

    # --- Confirming a held deletion (frontend audit F1, 2026-12-28) ------
    # A removal-guard alert (filepopulator/removal_guard.py) says files
    # went missing in bulk and nothing is being deleted until someone
    # confirms. These let the bell show what would go and confirm it; the
    # logic is filepopulator/removal_confirm.py, shared with the
    # confirm_removed_files command. Admin only: it deletes rows,
    # including tagged faces, for good. The folder is always the alert's
    # root or a folder inside it, never a path of the caller's choosing.

    def _held_alert(self, request, pk):
        """(alert, root, None) for an open held-deletion alert, otherwise
        (None, None, an error response)."""
        from common.models import ApplicationError
        from filepopulator import removal_confirm
        if not request.user.is_staff:
            return None, None, Response({'error': 'Only an admin can review or confirm deletions.'},
                                        status=403)
        try:
            alert = ApplicationError.objects.filter(pk=int(pk), dismissed=False).first()
        except (TypeError, ValueError):
            alert = None
        root = removal_confirm.alert_root(alert.source, alert.message) if alert else None
        if root is None:
            return None, None, Response({'error': "That isn't an open alert about held deletions."},
                                        status=404)
        return alert, root, None

    @staticmethod
    def _held_folder(raw, root):
        from filepopulator import removal_confirm
        folder = removal_confirm.normalize_folder(raw) if raw else root
        if folder is None or not removal_confirm.is_within(folder, root):
            return None
        return folder

    @staticmethod
    def _held_report(alert, folder, root):
        from filepopulator import removal_confirm
        scan, report = removal_confirm.build_report(folder, root)
        report['alert_id'] = alert.id
        report['confirm'] = removal_confirm.confirm_rules(report)
        report['job'] = removal_confirm.get_job(alert.id)
        return scan, report

    @action(detail=True, methods=['get'])
    def removal_report(self, request, pk=None):
        alert, root, error = self._held_alert(request, pk)
        if error:
            return error
        folder = self._held_folder(request.query_params.get('folder'), root)
        if folder is None:
            return Response({'error': f"The folder has to be {root} or a folder inside it."},
                            status=400)
        _, report = self._held_report(alert, folder, root)
        return Response(report)

    @action(detail=True, methods=['post'])
    def confirm_removal(self, request, pk=None):
        from filepopulator import removal_confirm
        alert, root, error = self._held_alert(request, pk)
        if error:
            return error
        folder = self._held_folder(request.data.get('folder'), root)
        fingerprint = request.data.get('fingerprint')
        if folder is None or not isinstance(fingerprint, str):
            return Response({'error': f"Send the folder (under {root}) and the report's fingerprint."},
                            status=400)
        busy = {'error': 'A deletion for this alert is already under way.'}
        if removal_confirm.job_is_active(removal_confirm.get_job(alert.id)):
            return Response(busy, status=409)
        scan, report = self._held_report(alert, folder, root)
        if scan.fingerprint != fingerprint:
            return Response({
                'error': "The files changed since that report, so nothing was deleted. Here's the new one.",
                'report': report,
            }, status=409)
        problem = removal_confirm.confirmation_problem(
            report['confirm'], request.data.get('confirm_root'), request.data.get('confirm_count'))
        if problem:
            return Response({'error': problem}, status=400)
        job = removal_confirm.start_removal(alert.id, folder, scan, request.user.get_username())
        if job is None:
            return Response(busy, status=409)
        return Response({'job': job}, status=202)

    @action(detail=True, methods=['get'])
    def removal_status(self, request, pk=None):
        # Polled while a deletion runs; still answers once the deletion has
        # dismissed the alert.
        from common.models import ApplicationError
        from filepopulator import removal_confirm
        if not request.user.is_staff:
            return Response({'error': 'Only an admin can review or confirm deletions.'},
                            status=403)
        try:
            alert = ApplicationError.objects.filter(pk=int(pk)).first()
        except (TypeError, ValueError):
            alert = None
        if alert is None:
            return Response({'error': 'No such alert.'}, status=404)
        return Response({'job': removal_confirm.get_job(alert.id), 'alert_dismissed': alert.dismissed})


class VideoFaceExtractionViewSet(viewsets.ViewSet):
    """On-demand, frontend-triggerable retry of videos that FAILED face
    extraction (VideoFile.face_extraction_failed=True) -- per the
    user's explicit request (not a management command): a list of
    currently-failed videos the frontend can show (with a count and a
    "reprocess all" / "reprocess this one" button), backed by this
    list + create pair.

    Deliberately scoped to already-failed videos only, never the
    general backlog -- the user explicitly does NOT want a way to
    re-trigger a video that already succeeded. `create()` rejects any
    video_id that isn't currently face_extraction_failed=True, and
    with no video_ids given at all, targets every currently-failed
    video rather than the full isProcessed=False backlog.

    Always dispatches via Celery (.delay()) rather than running
    synchronously in the request -- a video can take minutes -- so
    this always returns immediately with 202 and the real work
    happens in the background (added to the normal celery queue). The
    task's own advisory lock makes a duplicate trigger (e.g. the
    frontend firing a second request while one is already running) a
    safe no-op, not a real error, so no extra locking is done here."""

    permission_classes = (IsAuthenticated,)

    def list(self, request):
        from filepopulator.models import VideoFile

        failed = VideoFile.objects.filter(face_extraction_failed=True).order_by('-id')
        rows = [
            {
                'id': v.id,
                'filename': v.filename,
                'duration_seconds': v.duration_seconds,
                'face_extraction_error': v.face_extraction_error,
                'face_extraction_timeout_count': v.face_extraction_timeout_count,
            }
            for v in failed
        ]
        return Response({'count': len(rows), 'results': rows})

    def create(self, request):
        from filepopulator.models import VideoFile

        video_ids = request.data.get('video_ids')
        if video_ids is not None:
            if not isinstance(video_ids, list) or not video_ids or not all(
                isinstance(i, int) for i in video_ids
            ):
                return Response(
                    {'error': 'video_ids must be a non-empty list of integers'},
                    status=400,
                )
            failed_ids = set(
                VideoFile.objects.filter(
                    id__in=video_ids, face_extraction_failed=True
                ).values_list('id', flat=True)
            )
            not_failed = [i for i in video_ids if i not in failed_ids]
            if not_failed:
                return Response(
                    {
                        'error': (
                            'Can only reprocess videos that are currently marked '
                            f'failed. Not currently failed (or unknown): {not_failed}'
                        )
                    },
                    status=400,
                )
        else:
            video_ids = list(
                VideoFile.objects.filter(face_extraction_failed=True).values_list('id', flat=True)
            )
            if not video_ids:
                return Response({'status': 'nothing to do', 'video_ids': []}, status=200)

        max_runtime_seconds = request.data.get('max_runtime_seconds')
        if max_runtime_seconds is not None and not isinstance(max_runtime_seconds, (int, float)):
            return Response({'error': 'max_runtime_seconds must be a number'}, status=400)

        process_video_faces.delay(max_runtime_seconds=max_runtime_seconds, video_ids=video_ids)
        return Response(
            {'status': 'queued', 'video_ids': video_ids, 'max_runtime_seconds': max_runtime_seconds},
            status=202,
        )


class CameraGpsBackfillConfigViewSet(viewsets.ViewSet):
    """Backend for a frontend toggle page (same shape as the existing
    nearest-metro-override tool, built outside this repo) -- lets the
    real device owner curate which cameras' missing-GPS photos may be
    estimated from OwnTracks location history (see filepopulator/
    owntracks_gps.py's own docstring for the privacy reasoning: this
    only ever reflects one person's location, so a camera that was ever
    someone else's device must never be enabled)."""

    permission_classes = (IsAuthenticated,)
    serializer_class = api_ser.CameraGpsBackfillStatusSerializer

    def list(self, request):
        from django.db.models import Count, Q

        from filepopulator.models import CameraGpsBackfillConfig, ImageFile

        rows = (
            ImageFile.objects
            .exclude(camera_model__isnull=True).exclude(camera_model__exact='')
            .values('camera_model')
            .annotate(total=Count('id'), missing_gps=Count('id', filter=Q(gps_lat_decimal=-999)))
            .order_by('-total')
        )

        # One query for every distinct (model, make) pair, grouped in
        # Python into model -> sorted list of makes seen for it -- see
        # CameraGpsBackfillStatusSerializer's own docstring for why this
        # is kept separate from the grouping above.
        makes_by_model = {}
        for pair in ImageFile.objects.exclude(camera_model__isnull=True).exclude(
            camera_model__exact=''
        ).values('camera_model', 'camera_make').distinct():
            makes_by_model.setdefault(pair['camera_model'], set()).add(pair['camera_make'] or '')

        enabled_by_model = dict(
            CameraGpsBackfillConfig.objects.values_list('camera_model', 'enabled')
        )

        data = [
            {
                'camera_model': row['camera_model'],
                'camera_make_examples': sorted(makes_by_model.get(row['camera_model'], [])),
                'total': row['total'],
                'missing_gps': row['missing_gps'],
                'enabled': enabled_by_model.get(row['camera_model'], False),
            }
            for row in rows
        ]
        serializer = api_ser.CameraGpsBackfillStatusSerializer(data, many=True)
        return Response(serializer.data)

    @action(detail=False, methods=['post'])
    def set_enabled(self, request):
        # Accessible as <root>/api/camera_gps_backfill_config/set_enabled/
        # Accept: POST, body: {"camera_model": "...", "enabled": true}
        # Upserts by camera_model string, not a numeric pk -- a candidate
        # camera has no CameraGpsBackfillConfig row at all until the
        # first time it's toggled, so a detail-view PUT (which needs an
        # existing pk to target) wouldn't work for a first-time enable.
        from filepopulator.models import CameraGpsBackfillConfig

        payload = request.data
        if 'camera_model' not in payload or 'enabled' not in payload:
            return render_404(request, 'Body must include "camera_model" and "enabled".')
        if not isinstance(payload['enabled'], bool):
            return render_404(request, 'The "enabled" value must be a boolean.')

        config, _ = CameraGpsBackfillConfig.objects.update_or_create(
            camera_model=payload['camera_model'], defaults={'enabled': payload['enabled']},
        )
        return Response({'camera_model': config.camera_model, 'enabled': config.enabled})


class WindowedClassificationConfigViewSet(viewsets.ViewSet):
    """Backend for a frontend toggle page letting a human enable Person.
    use_windowed_classification for a specific gallery -- the per-person
    override built 2026-10-25 after a real false-positive investigation
    (Leslie Williams) found that restricting sim_99th to gallery members
    near the QUERY's own date substantially improves false-positive rate
    for people whose gallery spans a wide date range with genuine
    cross-era appearance drift, but does NOT generalize automatically
    (validated to make things flat-to-worse for most large galleries) --
    see Person.use_windowed_classification's own docstring. This is
    deliberately a manually-curated, per-person toggle: turn it on only
    for a gallery you've directly confirmed benefits (the same empirical
    check described there), not as a blanket setting."""

    permission_classes = (IsAuthenticated,)
    serializer_class = api_ser.WindowedClassificationStatusSerializer

    # Galleries below this many validated faces aren't listed by default
    # (too little data for the toggle to plausibly matter) -- but an
    # already-enabled person is always listed regardless of size, so
    # toggling one off is never blocked by them later dropping below it.
    MIN_GALLERY_SIZE = 50

    def list(self, request):
        from django.db.models import Count, Q

        from face_manager.models import Person

        people = (
            Person.objects.annotate(
                confirmed_count=Count('face_declared', filter=Q(face_declared__validated=True))
            )
            .filter(Q(confirmed_count__gte=self.MIN_GALLERY_SIZE) | Q(use_windowed_classification=True))
            .filter(remove_after__isnull=True)
            .exclude(person_name__in=[settings.BLANK_FACE_NAME] + list(settings.IGNORED_NAMES))
            .order_by('-confirmed_count')
        )
        data = [
            {
                'person_id': p.id,
                'person_name': p.person_name,
                'confirmed_count': p.confirmed_count,
                'use_windowed_classification': p.use_windowed_classification,
                'classification_window_days': p.classification_window_days,
            }
            for p in people
        ]
        serializer = api_ser.WindowedClassificationStatusSerializer(data, many=True)
        return Response(serializer.data)

    @action(detail=False, methods=['post'])
    def set_windowed(self, request):
        # Accessible as <root>/api/windowed_classification_config/set_windowed/
        # Accept: POST, body: {"person_id": N, "enabled": true, "window_days": 182}
        # ("window_days" optional -- only updated if given, so toggling
        # off and back on doesn't require re-specifying it.)
        from face_manager.models import Person

        payload = request.data
        if 'person_id' not in payload or 'enabled' not in payload:
            return render_404(request, 'Body must include "person_id" and "enabled".')
        if not isinstance(payload['enabled'], bool):
            return render_404(request, 'The "enabled" value must be a boolean.')

        try:
            person = Person.objects.get(id=payload['person_id'])
        except Person.DoesNotExist:
            return render_404(request, f'No Person with id {payload["person_id"]}.')

        person.use_windowed_classification = payload['enabled']
        if 'window_days' in payload:
            if not isinstance(payload['window_days'], int) or payload['window_days'] <= 0:
                return render_404(request, 'The "window_days" value must be a positive integer.')
            person.classification_window_days = payload['window_days']
        person.save()

        return Response({
            'person_id': person.id,
            'use_windowed_classification': person.use_windowed_classification,
            'classification_window_days': person.classification_window_days,
        })


class PhotoCollectionConfigViewSet(viewsets.ViewSet):
    """Backend for a frontend settings page letting a human tune a
    PhotoCollection's detection floors -- see filepopulator.models.
    PhotoCollection's own docstring for what min_face_det_score/
    min_face_relative_size gate. Deliberately narrow (list + a couple
    write actions), same reasoning as PersonViewSet above: name/
    root_directory/is_default are read-only here (and in the Django
    admin page for this model) since changing them doesn't re-scope
    already-ingested images. Setting either floor triggers
    PhotoCollection.save()'s own apply_collection_floor_change()
    dispatch automatically -- no special handling needed here.

    Admin-only (IsAdminUser, i.e. User.is_staff -- itself synced from
    Authelia's own admin group at login time, see picasa/adapters.py):
    this is where an admin sees every collection regardless of their
    own access and assigns non-admin users to one or more of them
    (PhotoCollection.users), the actual access-control data every
    other view's per-user filtering (api.collection_access) reads."""

    permission_classes = (IsAdminUser,)
    serializer_class = api_ser.PhotoCollectionFloorStatusSerializer

    def list(self, request):
        collections = PhotoCollection.objects.all().order_by('name').prefetch_related('users')
        data = [
            {
                'collection_id': c.id,
                'name': c.name,
                'root_directory': c.root_directory,
                'is_default': c.is_default,
                'min_face_det_score': c.min_face_det_score,
                'min_face_relative_size': c.min_face_relative_size,
                'user_ids': [u.id for u in c.users.all()],
            }
            for c in collections
        ]
        serializer = api_ser.PhotoCollectionFloorStatusSerializer(data, many=True)
        return Response(serializer.data)

    @action(detail=False, methods=['get'])
    def users(self, request):
        # Accessible as <root>/api/photo_collection_config/users/ --
        # every local Django account, for the admin UI's own picker
        # (not scoped to is_staff: a NON-admin is exactly who a
        # collection gets assigned to; an admin already sees everything
        # regardless, so including admins here too is harmless, just
        # not the normal use case).
        people = User.objects.all().order_by('username').values(
            'id', 'username', 'email', 'is_staff',
        )
        return Response(list(people))

    @action(detail=False, methods=['post'])
    def set_users(self, request):
        # Accessible as <root>/api/photo_collection_config/set_users/
        # Accept: POST, body: {"collection_id": N, "user_ids": [1, 2]}.
        # A full replace of this collection's user assignment (not an
        # add/remove delta) -- matches set_floors' own "pass the whole
        # new value" shape, and keeps the frontend's own state (a
        # checkbox list) the obvious source of truth to just POST back
        # wholesale rather than diffing against the server first.
        payload = request.data
        if 'collection_id' not in payload:
            return render_404(request, 'Body must include "collection_id".')
        if 'user_ids' not in payload:
            return render_404(request, 'Body must include "user_ids".')
        if not isinstance(payload['user_ids'], list):
            return render_404(request, '"user_ids" must be a list.')

        try:
            collection = PhotoCollection.objects.get(id=payload['collection_id'])
        except PhotoCollection.DoesNotExist:
            return render_404(request, f'No PhotoCollection with id {payload["collection_id"]}.')

        users_qs = User.objects.filter(id__in=payload['user_ids'])
        found_ids = set(users_qs.values_list('id', flat=True))
        unknown_ids = set(payload['user_ids']) - found_ids
        if unknown_ids:
            return render_404(request, f'Unknown user id(s): {sorted(unknown_ids)}.')

        collection.users.set(users_qs)

        return Response({
            'collection_id': collection.id,
            'user_ids': sorted(collection.users.values_list('id', flat=True)),
        })

    @action(detail=False, methods=['post'])
    def set_floors(self, request):
        # Accessible as <root>/api/photo_collection_config/set_floors/
        # Accept: POST, body: {"collection_id": N, "min_face_det_score": 0.6,
        # "min_face_relative_size": null} -- either floor key is optional
        # (only updated if present); passing null clears that floor.
        payload = request.data
        if 'collection_id' not in payload:
            return render_404(request, 'Body must include "collection_id".')

        try:
            collection = PhotoCollection.objects.get(id=payload['collection_id'])
        except PhotoCollection.DoesNotExist:
            return render_404(request, f'No PhotoCollection with id {payload["collection_id"]}.')

        for field in ('min_face_det_score', 'min_face_relative_size'):
            if field not in payload:
                continue
            value = payload[field]
            if value is not None:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    return render_404(request, f'"{field}" must be a number or null.')
                if not (0.0 <= value <= 1.0):
                    return render_404(request, f'"{field}" must be between 0 and 1.')
            setattr(collection, field, value)
        collection.save()

        return Response({
            'collection_id': collection.id,
            'min_face_det_score': collection.min_face_det_score,
            'min_face_relative_size': collection.min_face_relative_size,
        })


# Mobile-app-facing views (ConfidentUnlabeledView, UnlabeledMobileInfo,
# ResetFace, MobileNameList) live in api/mobile_views.py, not here.
