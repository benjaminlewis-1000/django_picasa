from django.db import models
from django.db.models import Q, F
from django.conf import settings
from django.forms import ModelForm
from django.core.validators import MinValueValidator, MaxValueValidator, RegexValidator
from django.core.exceptions import ValidationError
from django.contrib.postgres.fields import ArrayField
# from django.core.validators import *
import re
from datetime import datetime
from django.utils import timezone
from rest_framework.reverse import reverse

from io import BytesIO
from django.core.files.base import ContentFile
import os
import time
from django.core.files.uploadedfile import SimpleUploadedFile
import hashlib
import PIL
from PIL.ExifTags import TAGS, GPSTAGS
from PIL import Image
from datetime import datetime
from django.core.files import File
import pytz
import logging
import cv2
import numpy as np
from fractions import Fraction
from dateutil import parser
import imagehash
import common
from PIL import ExifTags

# Accepted image file extensions -- shared by the filename validator here,
# process_new_no_md5()'s own check, and scripts.py's create_image_file()/
# add_from_root_dir() gates, so there's one place to extend when a new
# format is supported.
IMAGE_EXTENSION_REGEX = r"\.(?:[jJ][pP][eE]?[gG]|[hH][eE][iI][cC]|[hH][eE][iI][fF])$"

HEIC_EXTENSIONS = ('.heic', '.heif')

# Accepted video file extensions -- shared by VideoFile's filename
# validator and video_scripts.py's create_video_file()/
# add_videos_from_root_dir() gates. Sized against a real survey of the
# actual video library (not guessed upfront): mp4/mov/3gp are phone-shot,
# m2ts/mts are AVCHD camcorder, mpg/avi/wmv/m4v are older/converted
# formats, mkv showed up once. Deliberately excludes non-video files that
# share the same folders -- .bif (Roku trick-play thumbnails), .modd/
# .moff (JVC camcorder sidecar metadata), .thm (thumbnail sidecars).
VIDEO_EXTENSION_REGEX = (
    r"\.(?:[mM][pP]4|[mM][oO][vV]|[mM][pP][gG]|[aA][vV][iI]|[mM]2[tT][sS]|"
    r"[mM][tT][sS]|[wW][mM][vV]|3[gG][pP][pP]?|[mM]4[vV]|[mM][kK][vV])$"
)

# Patterns for guess_date_from_filename(), each capturing (year, month,
# day, hour, minute, second). Order doesn't matter for correctness --
# guess_date_from_filename() tries all of them and picks the earliest
# plausible match, not just the first pattern to hit -- see its own
# docstring for why that matters.
_FILENAME_DATETIME_PATTERNS = [
    re.compile(r'(\d{4})-(\d{2})-(\d{2})[ _](\d{2})\.(\d{2})\.(\d{2})'),  # 2019-04-08 21.08.22
    re.compile(r'(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})'),           # IMG_20240719_211850
    re.compile(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})'),       # 2016-02-06_16-18-35
]
# 13-digit millisecond Unix epoch (common in messaging-app media exports).
# Bounded to a "1[0-8]" leading pattern -- Sept 2001 through ~2027 -- purely
# to avoid matching an arbitrary 13-digit number that happens to sit in a
# filename (e.g. a database id) as if it were a timestamp; the real
# plausibility check is the MIN/MAX bound applied to every candidate below
# regardless of which pattern found it. Was originally "1[5-8]" (2017-2035)
# -- found 2026-10-28 to silently miss a real, confirmed batch of photos
# with genuine millisecond-epoch filenames from 2014-2017 (leading digit
# "14"), which fell through to None instead of recovering a real date --
# widened to start from "1[0-8]" (2001 onward) to close that gap. 2001 is
# the real floor for a 13-digit ms-epoch value at all (10^12 ms); nothing
# in this library's own naming convention (phone/messaging-app exports)
# plausibly predates that anyway.
_FILENAME_EPOCH_MS_PATTERN = re.compile(r'(?<!\d)(1[0-8]\d{11})(?!\d)')

# Date-only (no time component) M-D-YY convention -- real, common in this
# library's older "Pre_camcorder" digitized home-movie collection (e.g.
# "4-27-08 575.mpg", "9-16-08 029.avi"): confirmed against real data
# 2026-09-09, matching 272 of 977 (28%) videos that otherwise fell all
# the way through to isValidDate=False. Captures (month, day, 2-digit
# year); time is unknown so guess_date_from_filename() defaults it to
# noon UTC rather than midnight, to avoid a date-only guess landing on
# the wrong calendar day after any later local-timezone conversion.
_FILENAME_DATE_ONLY_PATTERN = re.compile(r'(?<!\d)(\d{1,2})-(\d{1,2})-(\d{2})(?!\d)')

_FILENAME_DATE_MIN = pytz.utc.localize(datetime(1990, 1, 1))


def guess_date_from_filename(filename):
    """Best-effort date extraction from a filename, used ONLY as a
    fallback when EXIF metadata has no valid DateTime* field (see
    ImageFile._get_date_taken()) -- never overrides a real EXIF date.

    Tries several real-world naming conventions found in this library's
    own files (Android IMG_YYYYMMDD_HHMMSS, "YYYY-MM-DD HH.MM.SS",
    millisecond Unix epoch, etc.) and returns the EARLIEST plausible
    match found, not just the first pattern to match. That matters for
    filenames like a "Resized_" export that embed BOTH an original
    capture timestamp and a later re-export timestamp, sometimes in two
    different formats -- picking the first pattern-priority hit can
    silently return the later (wrong) date instead of the real one.

    Returns a tz-aware UTC datetime, or None if nothing plausible is
    found (roughly 37% of files with invalid EXIF in this library, per a
    2026-09 survey -- these are left exactly as before: no worse, not
    fixed either).
    """
    base = os.path.basename(filename)
    now = timezone.now()
    candidates = []

    for pattern in _FILENAME_DATETIME_PATTERNS:
        for m in pattern.finditer(base):
            y, mo, d, h, mi, s = (int(g) for g in m.groups())
            try:
                dt = pytz.utc.localize(datetime(y, mo, d, h, mi, s))
            except ValueError:
                continue  # e.g. month 13, day 32 -- not a real date, just digits
            if _FILENAME_DATE_MIN <= dt <= now:
                candidates.append(dt)

    for m in _FILENAME_EPOCH_MS_PATTERN.finditer(base):
        ms = int(m.group(1))
        try:
            dt = datetime.fromtimestamp(ms / 1000.0, tz=pytz.utc)
        except (ValueError, OSError, OverflowError):
            continue
        if _FILENAME_DATE_MIN <= dt <= now:
            candidates.append(dt)

    for m in _FILENAME_DATE_ONLY_PATTERN.finditer(base):
        mo, d, yy = (int(g) for g in m.groups())
        # Same 2-digit-year windowing as Python's own %y strptime
        # directive: 00-68 -> 2000-2068, 69-99 -> 1969-1999.
        y = 2000 + yy if yy <= 68 else 1900 + yy
        try:
            dt = pytz.utc.localize(datetime(y, mo, d, 12, 0, 0))
        except ValueError:
            continue  # e.g. month 13, day 32 -- not a real date, just digits
        if _FILENAME_DATE_MIN <= dt <= now:
            candidates.append(dt)

    if not candidates:
        return None
    return min(candidates)


def date_from_mtime(filename):
    """Best-effort date extraction from a file's own filesystem mtime,
    used ONLY as a fallback when there's no EXIF date AND no usable
    guess_date_from_filename() result (see ImageFile._get_date_taken())
    -- never overrides either of those.

    mtime is frequently preserved across a copy/rsync onto this server,
    long before any ingestion scan ever finds the file -- confirmed
    2026-12-16 against a real batch of no-EXIF/gibberish-filename
    photos where mtime held a real, old (2018/2019), plausible date.
    It's not reliable in general though (a re-save/re-export/bulk-touch
    can reset it to something unrelated to the real capture date), so
    callers must never treat a mtime-derived date as EXIF-grade
    (dateTakenValid must stay False for it).

    Returns a tz-aware UTC datetime, or None if the file can't be
    stat'd or its mtime isn't a plausible capture date (same bounds as
    guess_date_from_filename(): not before 1990, not in the future).
    """
    try:
        mtime = os.path.getmtime(filename)
    except OSError:
        return None
    try:
        dt = datetime.fromtimestamp(mtime, tz=pytz.utc)
    except (ValueError, OSError, OverflowError):
        return None
    if _FILENAME_DATE_MIN <= dt <= timezone.now():
        return dt
    return None


class DateTakenSource(models.TextChoices):
    """Which fallback tier actually produced dateTaken/dateTakenUTC --
    shared by ImageFile and VideoFile, since both run the identical
    EXIF -> filename guess -> mtime -> now() fallback chain (see
    ImageFile._get_date_taken()/video_scripts._get_video_date_taken()).

    Purely informational -- dateTakenValid is still the one gate every
    date-trusting feature (e.g. api/media_timeline_views.py's
    MediaTimelinePeopleView) already checks, and stays True ONLY for
    EXIF. This just records which of the three False-tier fallbacks (or
    none at all) actually produced the stored value, for anyone who
    later wants to treat e.g. MTIME as "usable but approximate" without
    touching that existing valid/invalid gate.
    """
    EXIF = 'exif', 'EXIF metadata'
    FILENAME_GUESS = 'filename_guess', 'Guessed from filename'
    MTIME = 'mtime', 'File modification time'
    UNKNOWN = 'unknown', 'Unknown (now() placeholder)'


def _heic_style_exif(image):
    """Build an EXIF dict shaped like the legacy `Image._getexif()` API
    (decoded top-level tag names, GPSInfo as a raw numeric-keyed sub-dict)
    from the modern `Image.getexif()`/`get_ifd()` API.

    HEIC's pillow_heif-registered plugin doesn't implement `_getexif()` at
    all (confirmed: raises AttributeError) -- but everything downstream of
    building this dict (Make/Model/GPS/Orientation extraction, a few lines
    below in _init_image()) is otherwise format-agnostic, so this adapter
    lets HEIC reuse that same logic unchanged rather than duplicating it.
    """
    exif = image.getexif()
    if not exif:
        return None
    info = {}
    for tag_id, value in exif.items():
        name = TAGS.get(tag_id, tag_id)
        info[name] = value
    gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    if gps_ifd:
        info['GPSInfo'] = dict(gps_ifd)
    return info

# Image thumbnail processing

# Create your models here.

# What do I want to happen when the images have the same hash? 
# What if the image changes? 
# What if the image moves? 
# -- Update the record.

# print(settings.LOG_LEVEL)
# logging.basicConfig(filename=settings.LOG_FILE, level=settings.LOG_LEVEL)


# logging.basicConfig(filename='example.log',level=logging.DEBUG)

# Latitude and longitude validators that accomodate out-of-GPS coordinates for
# default "not there" values.
def validate_lat(value):
    if value != -999:
        if not -90 < value < 90:
            raise ValidationError(f'{value} is not a valid latitude')

def validate_lon(value):
    if value != -999:
        if not -180 < value < 180:
            raise ValidationError(f'{value} is not a valid latitude')

def phash_to_bigint(image_hash):
    """Converts an imagehash.ImageHash (a 64-bit unsigned value) to the
    signed bigint Postgres/BigIntegerField actually stores -- same bit
    pattern numpy's int64 uses under the hood, so comparison code
    (filepopulator/similarity.py) can load this column straight into a
    numpy int64 array with no conversion."""
    unsigned = int(str(image_hash), 16)
    return int(np.uint64(unsigned).astype(np.int64))

class PhotoCollection(models.Model):
    """A separately-scanned photo tree (your own curated library, a
    newly-acquired relative's archive, etc.) -- deliberately general,
    not hardcoded to any one source, so a third collection later is
    just a new row, no code change. Person/Face are NEVER partitioned
    by collection (that's the whole point -- see Directory.collection
    and ImageFile.collections below for exactly what IS scoped).

    Each registered root is walked by the scheduled ingestion task
    (filepopulator.populate_files_from_root) the same way the single
    hardcoded PHOTO_ROOT always was -- adding a collection here is
    enough to bring its whole tree into the regular scan cadence, no
    separate one-off backfill needed.

    min_face_det_score/min_face_relative_size gate whether a detected
    face even becomes a Face row at all for images under this
    collection (see face_manager/face_extract_encode.py) -- None means
    no floor (the default collection's existing, unchanged behavior).
    min_face_relative_size is min(box_width, box_height) /
    min(image_width, image_height) -- relative, not an absolute pixel
    count, so one floor works sensibly across wildly different source
    resolutions (an old scan vs. a modern phone photo) rather than
    needing a different absolute number per source quality.

    Videos: root_directory is ALWAYS also scanned for videos (mirrors
    PHOTO_ROOT's own long-standing "interspersed videos" behavior --
    every real collection so far wants this, so there's no separate
    opt-in flag). extra_video_roots covers the other real shape: a
    dedicated video-only archive that isn't under any collection's own
    photo root at all (e.g. Our_Home_Videos, a sibling folder of
    PHOTO_ROOT under the shared VIDEO_ROOT mount) -- added 2026-10-21,
    replacing the previously-hardcoded VIDEO_ROOTS Django setting (see
    CLAUDE.md) with a DB-driven equivalent, same motivation as
    PhotoCollection itself: a new root shouldn't need a code deploy."""
    name = models.CharField(max_length=128, unique=True)
    root_directory = models.CharField(max_length=1024, unique=True)
    is_default = models.BooleanField(default=False)
    min_face_det_score = models.FloatField(null=True, blank=True)
    min_face_relative_size = models.FloatField(null=True, blank=True)
    extra_video_roots = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    # Per-user access control (2026-12): which non-admin users can see
    # this collection's images/videos/folders at all. An admin
    # (User.is_staff, itself synced from Authelia's admin group -- see
    # picasa/adapters.py) always sees every collection regardless of
    # this field; it's only ever consulted for a non-admin user. Unlike
    # Directory.collection/ImageFile.collections above, this has nothing
    # to do with where content physically lives -- it's purely who's
    # allowed to look at it.
    users = models.ManyToManyField(
        settings.AUTH_USER_MODEL, blank=True, related_name='accessible_collections',
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Snapshot at load/construction time, so save() can tell whether
        # a floor actually changed -- see save() below.
        self._floor_snapshot = (self.min_face_det_score, self.min_face_relative_size)

    def __str__(self):
        return self.name

    def save(self, *args, **kwargs):
        floor_changed = (not self._state.adding) and (
            (self.min_face_det_score, self.min_face_relative_size) != self._floor_snapshot
        )
        super().save(*args, **kwargs)
        self._floor_snapshot = (self.min_face_det_score, self.min_face_relative_size)

        if floor_changed:
            # A tightened floor leaves existing, not-yet-adjudicated faces
            # with a now-stale embedding (add_new_face()/
            # reencode_missing_faces() only ever gate a face that DOESN'T
            # already have one); a loosened floor leaves faces that were
            # previously skipped still missing one. Both directions need
            # real work (a DB sweep, and possibly real model inference),
            # so this is handled async rather than inline in save().
            # Deferred import: face_manager imports from filepopulator at
            # module load time, so importing face_manager.tasks at the
            # top of this file would be circular.
            from face_manager.tasks import apply_collection_floor_change
            apply_collection_floor_change.delay(self.pk)

    @classmethod
    def resolve_for_path(cls, path):
        """Longest-prefix match among every registered root_directory,
        falling back to the default collection. Called at the one
        moment a path's collection is actually decided -- new Directory
        creation (Directory._get_dir()) and duplicate-file discovery
        (filepopulator/scripts.py's create_image_file()) -- rather than
        threaded as a parameter through every ingestion call site, so
        ANY path (manual add, the upload endpoint, tests) resolves
        correctly with no caller needing to know collections exist."""
        normalized = os.path.normpath(path)
        best = None
        for candidate in cls.objects.all():
            root = os.path.normpath(candidate.root_directory)
            if normalized == root or normalized.startswith(root + os.sep):
                if best is None or len(root) > len(os.path.normpath(best.root_directory)):
                    best = candidate
        if best is None:
            best = cls.objects.filter(is_default=True).first()
        return best


def visible_collection_ids_for_user(user):
    """The single source of truth for "which PhotoCollections can this
    user see" -- every per-user access-control filter in the api app
    (api.collection_access) is built from this, so the admin/anonymous
    "no restriction" rule only has to be expressed once.

    Returns None for "no restriction" -- true for any admin (User.
    is_staff, itself kept in sync with Authelia's own admin group at
    login time, see picasa/adapters.py -- never a hardcoded username)
    and for an anonymous/unauthenticated caller (e.g. the slideshow-key
    path, which has no per-user concept at all and stays fully
    unrestricted, same as before this feature existed).

    Otherwise returns a real, possibly EMPTY list of this specific
    user's own PhotoCollection ids -- deliberately not the same as "no
    restriction": a logged-in non-admin user who hasn't been assigned
    any collection yet should see nothing, not everything."""
    if user is None or not getattr(user, 'is_authenticated', False):
        return None
    if user.is_staff:
        return None
    return list(user.accessible_collections.values_list('id', flat=True))


def below_collection_floor(collection, det_score, relative_size):
    """True if a detection with this det_score/relative_size would NOT
    get a real embedding stored under collection's CURRENT thresholds --
    the single source of truth both face_manager.face_extract_encode's
    add_new_face() (deciding whether to store a fresh detection's
    embedding) and reencode_missing_faces() (deciding whether a face
    missing an embedding should get one) check, so the two can never
    drift out of sync with each other. Deliberately NOT a stored flag
    on Face -- comparing live against the collection's own fields means
    retuning a floor later automatically applies to faces detected
    before the change too, with no backfill needed.

    collection=None (or a collection with neither floor set) always
    returns False -- no floor means every detection qualifies, the
    default collection's own unchanged behavior.

    relative_size=None does NOT fail the floor on its own (fixed
    2026-11-12) -- confirmed live that ~96% of Unassigned's "no
    proposal" faces missing relative_size are video-sourced, with
    otherwise ordinary det_score values (0.5-0.87 in a random sample).
    Video-frame face extraction apparently never computes/stores
    relative_size at all, so treating a missing value as "too small"
    was silently excluding thousands of perfectly reasonable detections
    from ever getting a real embedding/proposal, not just from the
    audit view this function also backs. det_score=None still fails
    (unchanged) -- no equivalent evidence it's a pipeline gap rather
    than a genuine missing-confidence case."""
    if collection is None:
        return False
    if collection.min_face_det_score is not None:
        if det_score is None or det_score < collection.min_face_det_score:
            return True
    if collection.min_face_relative_size is not None:
        if relative_size is not None and relative_size < collection.min_face_relative_size:
            return True
    return False


def below_collection_floor_q():
    """QuerySet-level equivalent of below_collection_floor() above, as a
    Q object for face_manager.Face.objects.filter()/.exclude() -- same
    floor semantics, evaluated in the DB across however many rows
    instead of called per-row in Python. Used by the Unassigned/.ignore
    "no proposal" review sub-populations (api/views.py) to separate
    genuinely-glitched faces (should have gotten a classifier proposal,
    didn't) from faces that never get one on purpose because they're
    below their own collection's configured quality floor.

    A face's collection comes from whichever of source_image_file/
    source_video_file is set (exactly one always is) -- neither ImageFile
    nor VideoFile has a direct `collection` FK of its own (only a plural
    `collections` M2M, "visible from"); the singular "home" collection
    lives on Directory and is reached via .directory.collection from
    either side. A null collection, or a collection with neither floor
    set, never counts as "below floor" here either, matching
    below_collection_floor(None, ...).

    null_fails (det_score=True, relative_size=False) mirrors
    below_collection_floor()'s own 2026-11-12 fix -- see that
    function's docstring for why relative_size=NULL shouldn't count as
    "below floor" (a video-pipeline data gap, not a real small-face
    signal) while det_score=NULL still does.
    """
    def _metric_below(prefix, metric, floor_field, null_fails):
        # metric (det_score/relative_size) is a plain field on Face
        # itself -- only the floor being compared against lives behind
        # the source_image_file/source_video_file -> directory ->
        # collection join.
        floor_path = f'{prefix}__directory__collection__{floor_field}'
        floor_is_set = Q(**{f'{floor_path}__isnull': False})
        if null_fails:
            return floor_is_set & (
                Q(**{f'{metric}__isnull': True}) |
                Q(**{f'{metric}__lt': F(floor_path)})
            )
        return floor_is_set & Q(**{f'{metric}__isnull': False}) & Q(**{f'{metric}__lt': F(floor_path)})

    def _for_prefix(prefix):
        return Q(**{f'{prefix}__isnull': False}) & (
            _metric_below(prefix, 'det_score', 'min_face_det_score', null_fails=True) |
            _metric_below(prefix, 'relative_size', 'min_face_relative_size', null_fails=False)
        )

    return _for_prefix('source_image_file') | _for_prefix('source_video_file')


class Directory(models.Model):
    dir_path = models.CharField(max_length=512, unique=True)
    # Which PhotoCollection this directory's tree belongs to -- its
    # "home," resolved once at creation time (see _get_dir() below) and
    # never changed afterward. Distinct from ImageFile.collections
    # (plural, "visible from") -- a photo whose home directory is here
    # can still become visible from ANOTHER collection too, if a later
    # scan of that other collection discovers it as a duplicate (see
    # create_image_file()'s DuplicateFile branches).
    # Deliberately kept nullable at the DB level permanently (not
    # tightened to NOT NULL once backfilled) -- this project has a
    # documented real incident where a NOT NULL column with no db_default
    # broke on a stale, already-forked Celery worker process mid-deploy
    # (its Python registry hadn't picked up the new column yet). A
    # sensible db_default isn't possible here anyway (it would need to
    # reference a specific PhotoCollection row's id, which doesn't exist
    # until the seed migration runs). _get_dir() is the sole Directory
    # creation path and always sets this -- application-level discipline
    # instead of a hard DB constraint.
    collection = models.ForeignKey(
        PhotoCollection, on_delete=models.PROTECT, null=True, related_name='directories',
    )
    mean_datetime = models.DateTimeField(default = timezone.now)
    mean_datesec = models.FloatField(default = -1)
    first_datetime = models.DateTimeField(default = timezone.now)
    first_datesec = models.FloatField(default = -1)
    num_images = models.IntegerField(default=0)

    def __str__(self):
        return "{} --- ({})".format(self.dir_path.split('/')[-1], self.dir_path)

    def top_level_name(self):
        return "{}".format(self.dir_path.split('/')[-1])

#    def imgs_in_dir(self):
#        imgs = ImageFile.objects.filter(directory__dir_path=self.dir_path)
#        imgs = [i.id for i in imgs]
#        return imgs

    def __get_filtered_img_dates__(self, require_valid=True):
        imgs = ImageFile.objects.filter(directory__dir_path=self.dir_path)

        if require_valid:
            img_date = [time.mktime(i.dateTaken.timetuple()) for i in imgs if i.dateTakenValid]
        else:
            img_date = [time.mktime(i.dateTaken.timetuple()) for i in imgs if i.dateTaken is not None]
        img_date = np.array(img_date)

        def reject_outliers(data, m = 2.):
            d = np.abs(data - np.median(data))
            mdev = np.median(d)
            s = d/mdev if mdev else 0.
            return data[s<m]

        img_date =reject_outliers(img_date)
        if len(img_date) == 0:
            return None
        else:
            return img_date.reshape(-1)

    def __get_best_available_img_dates__(self):
        # Prefer EXIF-confirmed dates; if none of this directory's images
        # have a valid one (e.g. no EXIF DateTimeOriginal, so dateTaken
        # fell back to file-processing time), fall back to using whatever
        # dateTaken values exist anyway rather than defaulting to "now" --
        # a stale/unreliable date is still far more useful than the date
        # this happened to be recomputed on. Only when a directory has no
        # images with any dateTaken at all does this return None.
        img_dates = self.__get_filtered_img_dates__(require_valid=True)
        if img_dates is not None:
            return img_dates
        return self.__get_filtered_img_dates__(require_valid=False)

    def average_date_taken(self):
        img_dates = self.__get_best_available_img_dates__()
        if img_dates is None:
            self.mean_datesec = time.mktime(datetime.now().timetuple())
            self.mean_datetime = datetime.fromtimestamp(self.mean_datesec, pytz.utc)
        else:
            self.mean_datesec = float(np.mean(img_dates))
            self.mean_datetime = datetime.fromtimestamp(self.mean_datesec, pytz.utc)

    def beginning_date_taken(self):
        img_dates = self.__get_best_available_img_dates__()
        if img_dates is None:
            self.first_datesec = time.mktime(datetime.now().timetuple())
            self.first_datetime = datetime.fromtimestamp(self.first_datesec, pytz.utc)
        else:
            img_dates.sort()
            first_date = img_dates[0]
            self.first_datesec = int(first_date)
            self.first_datetime = datetime.fromtimestamp(self.first_datesec, pytz.utc)
    
# thumbnail_big_path/thumbnail_med_path removed 2026-10-08 along with the
# fields they served (thumbnail_big/thumbnail_medium -- zero real
# consumers, see CLAUDE.md). Migrations 0001 and 0007 each got their own
# frozen local copy of these two functions (so their historical
# `upload_to=` references no longer need to resolve against this module)
# rather than leaving the functions here unused forever.
def thumbnail_small_path(instance, filename):
    first_dir = filename[:2]
    second_dir = filename[2]
    return f"thumbnails_small/{first_dir}/{second_dir}/{filename}"

class DuplicateFile(models.Model):
    filename = models.CharField(max_length=1024)

    # The ImageFile this path's content is a duplicate of. Nullable
    # because existing rows predate this field (backfilled separately --
    # see the backfill_duplicatefile_original command; some can't be
    # resolved at all, e.g. the primary was already deleted before this
    # field existed, and are left null or removed by that same backfill).
    # on_delete=CASCADE is the actual point of this field: if the
    # primary ImageFile is later deleted (e.g. the file vanished from
    # disk and delete_removed_photos() ran), this DuplicateFile record
    # should go with it -- otherwise it permanently blocks the
    # now-sole-surviving duplicate file from ever being re-ingested as a
    # real photo, with nothing left for it to be "a duplicate of."
    original = models.ForeignKey(
        'ImageFile', on_delete=models.CASCADE, null=True, blank=True,
        related_name='duplicates',
    )

    # Which collection's scan discovered THIS path as a duplicate --
    # distinct from original.directory.collection (the primary's own
    # home). Resolved via PhotoCollection.resolve_for_path() at the
    # moment this row is created (see create_image_file()). An audit
    # trail only -- the actually-queryable "is this image visible from
    # collection X" answer lives on ImageFile.collections (below),
    # which gets this same collection added to the PRIMARY's set at the
    # same time this row is written.
    collection = models.ForeignKey(
        'PhotoCollection', on_delete=models.SET_NULL, null=True, blank=True,
    )


class CameraGpsBackfillConfig(models.Model):
    # Replaces the old hardcoded SUPPORTED_CAMERA_MODELS Python list in
    # filepopulator/owntracks_gps.py -- the real allowlist of which
    # cameras' missing-GPS photos may be estimated from OwnTracks
    # location history. DB-backed (not code) so a frontend toggle page
    # can let the real device owner curate this directly, rather than
    # a developer guessing which camera_model strings correspond to a
    # device THEY personally carried (the real privacy boundary here --
    # OwnTracks only reflects one person's location; enabling a camera
    # that was ever someone else's, even briefly, misattributes their
    # photos to the wrong person's location).
    #
    # Enabling a camera here doesn't guarantee any photo actually gets
    # a match -- that still depends entirely on whether that specific
    # camera/file has a recognizable offset source (standard EXIF
    # OffsetTimeOriginal, or Nikon-style MakerNotes TimeZone/
    # DaylightSavings -- see owntracks_gps.py's own docstring) at the
    # time it's actually attempted. This table only controls the scope
    # boundary, not whether the underlying detection logic exists.
    camera_model = models.CharField(max_length=128, unique=True)
    enabled = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"CameraGpsBackfillConfig({self.camera_model}, enabled={self.enabled})"


class FailedImageFile(models.Model):
    # Tracks a file that has never successfully been ingested into
    # ImageFile -- e.g. corrupted/truncated from the moment it appeared in
    # the photo tree. A real ImageFile row can't be created for these:
    # ImageFile.save() requires a successful decode to populate
    # width/height/thumbnails. A previously-good ImageFile that later
    # becomes corrupted is tracked differently -- via its own
    # image_load_failed/image_load_error fields, since a full row already
    # exists for it. A future frontend view is planned to list files from
    # both sources for cleanup (see CLAUDE.md's Planned work).
    filename = models.CharField(max_length=1024, unique=True)
    error_message = models.TextField()
    # os.path.getctime() at the time of the failed attempt -- lets
    # add_from_root_dir() tell "still the same broken file, don't retry
    # every run" apart from "file was replaced/fixed, retry it".
    file_mod_time = models.FloatField()
    first_failed_at = models.DateTimeField(auto_now_add=True)
    last_attempted_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"FailedImageFile({self.filename})"


class GpsEstimationAttempt(models.Model):
    # Tracks a filepopulator.owntracks_gps backfill attempt that did NOT
    # result in a GPS match -- so a recurring run (meant to end up as a
    # cron/Celery task, see CLAUDE.md) doesn't keep re-paying a real
    # exiftool+HTTP round trip for a photo that's already known to be
    # unmatchable right now. Real motivating case: a camera with years
    # of history predating OwnTracks tracking entirely would otherwise
    # retry every one of those old photos, forever, on every run.
    #
    # 'no_offset_tag' is permanent -- the file's own EXIF won't spontaneously
    # grow a timezone tag -- so it's never auto-retried. 'no_nearby_point'
    # can become matchable later if the OwnTracks service's own location
    # history grows (a real, observed case this session: a service-side
    # fix recovered 29 previously-unmatchable S23+ photos) -- re-attempted
    # only via an explicit --retry-failed run, never automatically.
    image = models.OneToOneField(
        'ImageFile', on_delete=models.CASCADE, related_name='gps_estimation_attempt',
    )
    REASON_NO_OFFSET_TAG = 'no_offset_tag'
    REASON_NO_NEARBY_POINT = 'no_nearby_point'
    reason = models.CharField(max_length=32, choices=[
        (REASON_NO_OFFSET_TAG, REASON_NO_OFFSET_TAG),
        (REASON_NO_NEARBY_POINT, REASON_NO_NEARBY_POINT),
    ])
    attempted_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"GpsEstimationAttempt({self.image.filename}, {self.reason})"


class GeocodeCache(models.Model):
    # Keyed by coordinate (rounded to ~11m -- see ROUND_DECIMALS below),
    # not by ImageFile: a photo library has massive location reuse (home,
    # relatives' houses, the same vacation spot across many shots), so
    # caching per-coordinate rather than per-image is what keeps a
    # Nominatim reverse-geocoding backfill within its rate limit.
    ROUND_DECIMALS = 4

    lat = models.FloatField()
    lon = models.FloatField()

    # Precise reverse-geocode result (e.g. from Nominatim) -- the actual
    # place this coordinate is in, however small/unrecognizable.
    locality = models.CharField(max_length=256, null=True, blank=True)
    county = models.CharField(max_length=256, null=True, blank=True)
    state = models.CharField(max_length=256, null=True, blank=True)
    country = models.CharField(max_length=256, null=True, blank=True)
    display_name = models.CharField(max_length=512, null=True, blank=True)
    # True when `locality` came from the offline nearest-named-place
    # fallback (filepopulator/geocode.py's find_nearest_named_place)
    # rather than a genuine Nominatim reverse-geocode result - i.e. every
    # real address tag (city/town/village/hamlet/suburb, and the weaker
    # municipality/county/state_district/borough tier) came back empty,
    # so this is "the nearest real place we could find", not "the place
    # this coordinate is actually in." Lets the geocode-review tool (and
    # anything else) tell the two apart without guessing from the value
    # alone.
    locality_is_approximate = models.BooleanField(default=False)
    raw_response = models.JSONField(null=True, blank=True)
    geocoded_at = models.DateTimeField(null=True, blank=True)
    lookup_failed = models.BooleanField(default=False)
    lookup_error = models.TextField(null=True, blank=True)

    # Nearest sufficiently-large place, independent of the precise lookup
    # above -- computed offline from a static dataset, no rate limit.
    # Lets downstream callers show either the precise locality or this
    # more-recognizable fallback (e.g. "Bothell" vs. "Seattle").
    nearest_metro_name = models.CharField(max_length=256, null=True, blank=True)
    nearest_metro_distance_km = models.FloatField(null=True, blank=True)

    # Human review of the metro pick above (api/geocode_views.py's
    # GeocodeReviewActionView) -- "largest place within the nearest radius
    # band" sometimes disagrees with what a person would intuitively pick
    # (e.g. Pisa resolving to Livorno instead of Florence). Both fields are
    # set together by either action; metro_validated alone doesn't say
    # whether the value actually changed:
    #   - "validate as-is": metro_validated=True, metro_override stays False.
    #   - "correct to a different place": both True, and
    #     nearest_metro_name/nearest_metro_distance_km are overwritten with
    #     the corrected place's name and a freshly-computed haversine
    #     distance -- same shape as an algorithm-produced value, so nothing
    #     downstream can tell the two apart without explicitly checking
    #     metro_override.
    # Never touched by run_geocoding_backfill, which only ever creates rows
    # for previously-uncached coordinates -- a manual correction here is
    # permanent, not at risk of being silently overwritten by the next
    # scheduled backfill run.
    metro_validated = models.BooleanField(default=False)
    metro_override = models.BooleanField(default=False)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['lat', 'lon'], name='unique_geocode_cache_coordinate')
        ]

    def __str__(self):
        return f"GeocodeCache({self.lat}, {self.lon}) -> {self.display_name}"


class MetroAdjudication(models.Model):
    """Persisted human decision for a (locality, country) pair - the actual
    fix for the "Beavercreek" bug (2026-12-15): previously, a human review
    decision only ever lived on the individual GeocodeCache rows that
    existed at the moment of review (see GeocodeCache.metro_validated's own
    comment). New coordinates in an already-reviewed locality (new photos
    from the same place) got their own brand-new rows, defaulting to
    unvalidated - with nothing to inherit the earlier decision from, a
    locality with 22k validated rows and 2.2k new ones looked like a fresh,
    unreviewed place again the moment those new rows existed. GeocodeCache's
    own `metro_validated`/`metro_override` fields are left in place (still
    the source of truth for what's currently stamped on each row - the
    slideshow and the review list both still just read those directly) -
    this table exists purely so a *new* row can be stamped immediately at
    creation time (see geocode.py's run_geocoding_backfill/
    _apply_metro_adjudication) instead of defaulting to unreviewed.

    Deliberately keyed on locality/country, NOT on nearest_metro_name -
    locality is the one part of a GeocodeCache row a correction never
    rewrites (nearest_metro_name gets overwritten in place when correcting
    to a different metro), so it's the only stable, long-term-safe key for
    "this is the same place being reviewed again".
    """
    locality = models.CharField(max_length=256, null=True, blank=True)
    country = models.CharField(max_length=256, null=True, blank=True)
    # Null = validated as whatever find_nearest_metro() already produces for
    # this locality (no override). Non-null = always use this name instead,
    # regardless of what the offline algorithm guesses for a given
    # coordinate within the locality - e.g. Pisa -> Florence regardless of
    # Florence not being the nearest-by-radius-band pick.
    override_metro_name = models.CharField(max_length=256, null=True, blank=True)
    # The override place's own coordinates, captured once at correction
    # time (GeocodeReviewActionView already resolves these via
    # _resolve_correction) so a later new coordinate in this locality can
    # get a real haversine distance to the override place without
    # re-resolving the name (gazetteer lookup or a fresh Nominatim call)
    # every single time. Unused when override_metro_name is null.
    override_metro_lat = models.FloatField(null=True, blank=True)
    override_metro_lon = models.FloatField(null=True, blank=True)
    # A third, distinct decision from override_metro_name above (added
    # 2026-12-15, per the user's own request): "just use the precise
    # reverse-geocoded locality itself as the metro name" (e.g. locality
    # "Bothell" with the algorithm proposing metro "Seattle" - this lets a
    # reviewer say "no, just Bothell" instead of either accepting Seattle
    # or typing in a specific replacement). Deliberately its own flag
    # rather than setting override_metro_name=locality: the distance for
    # this mode is always 0 (the metro IS the coordinate's own precise
    # place, not some other point to measure a haversine distance to) -
    # see _apply_metro_adjudication in geocode.py.
    use_locality_as_metro = models.BooleanField(default=False)
    adjudicated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['locality', 'country'], name='unique_metro_adjudication_locality_country')
        ]

    def __str__(self):
        return f"MetroAdjudication({self.locality}, {self.country}) -> {self.override_metro_name or 'validated as-is'}"


# Lots ripped from https://github.com/hooram/ownphotos/blob/dev/api/models.py
class ImageFile(models.Model):

    filename = models.CharField(max_length=1024, validators=[RegexValidator(regex=IMAGE_EXTENSION_REGEX, message="Filename must be a JPG, JPEG, HEIC, or HEIF")], db_index = True)
    # CASCADE is expected; if delete directory, delete images.
    directory = models.ForeignKey(Directory, on_delete=models.PROTECT, related_name='image_set')
    # The SET of collections this image's content is visible from --
    # plural, unlike directory.collection (singular, "home"). Always
    # includes directory.collection (added in instance_clean_and_save()
    # right after every successful save); gains an ADDITIONAL entry
    # whenever a later scan of a different collection discovers this
    # same content as a duplicate (create_image_file()'s DuplicateFile
    # branches) -- e.g. a photo that lives in your own default
    # collection but was ALSO found in a newly-ingested relative's
    # archive. Query "what's visible from collection X" against this
    # field, never against directory__collection alone, or a
    # cross-linked photo whose home is elsewhere will be silently
    # missed.
    collections = models.ManyToManyField('PhotoCollection', related_name='images', blank=True)
    pixel_hash = models.CharField(max_length = 64, null = False, default = -1)
    file_hash = models.CharField(max_length = 64, null = False, default = -1)

    full_res_path = models.CharField(max_length=1024, null=True, default=None)

    # thumbnail_big/thumbnail_medium removed 2026-10-08 (migration
    # filepopulator.0019) -- zero real consumers across every frontend/
    # mobile client (checked directly: dev_facewire, facewires_frontend,
    # net_slideshow, PhotoVerify). Every "show me the full photo" path
    # goes through the slideshow KeyedImageView type (live-resizes the
    # original) instead. See CLAUDE.md for the full writeup, including the
    # 28.4GB on-disk reclaim.
    thumbnail_small = models.ImageField(upload_to=thumbnail_small_path, editable=False, default=None)

    # square_thumbnail = models.ImageField(upload_to='square_thumbnails')
    # square_thumbnail_tiny = models.ImageField(
    #     upload_to='square_thumbnails_tiny')
    # square_thumbnail_small = models.ImageField(
    #     upload_to='square_thumbnails_small')
    # square_thumbnail_big = models.ImageField(upload_to='square_thumbnails_big')

    # Fields for metadata
    camera_make = models.CharField(max_length = 64, null=True, blank=True)
    camera_model = models.CharField(max_length = 64, null=True, blank=True)
    flash_info = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    exposure_num = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    exposure_denom = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    focal_num = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    focal_denom = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    fnumber_num = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    fnumber_denom = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    iso_value = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    light_source = models.IntegerField(validators=[MinValueValidator(-1)], default= -1)
    gps_lat_decimal = models.FloatField(default=-999,validators=[validate_lat])
    gps_lon_decimal = models.FloatField(default=-999,validators=[validate_lon])

    # Where gps_lat_decimal/gps_lon_decimal actually came from. 'exif' for
    # everything ingested so far; room for a future personal
    # location-history service to backfill a position (with its own name
    # here) for images with no EXIF GPS, while keeping that provenance
    # visible since a location-history match is inherently less precise
    # than an EXIF GPS tag.
    gps_source = models.CharField(max_length=64, null=True, blank=True, default='exif')

    geocode = models.ForeignKey(
        GeocodeCache, on_delete=models.SET_NULL, null=True, blank=True, related_name='images'
    )

    # Default for date added is now.
    dateAdded = models.DateTimeField( default=timezone.now )
    dateModified = models.DateTimeField(default = timezone.now )
    width = models.IntegerField(validators=[MinValueValidator(1)])
    height = models.IntegerField(validators=[MinValueValidator(1)])

    # Default for date take in January 1, 1899.
    dateTaken = models.DateTimeField( default=datetime(2018, 1, 1) )
    dateTakenUTC = models.FloatField(default=0)
    dateTakenValid = models.BooleanField(default=False)
    # db_default, not just default -- see CLAUDE.md's 2026-09-18 incident
    # write-up (a stale long-running celery worker's INSERT silently
    # omitted a NOT-NULL Python-default-only column, violating the
    # constraint) for why any NOT-NULL field written to by the ingestion
    # pipeline needs the default pushed to Postgres itself, not left as
    # a Python-side-only convenience.
    date_taken_source = models.CharField(
        max_length=16, choices=DateTakenSource.choices,
        default=DateTakenSource.UNKNOWN, db_default=DateTakenSource.UNKNOWN,
    )

    # isProcessed -- whether the photo has had faces detected.
    isProcessed = models.BooleanField(default=False)
    orientation = models.IntegerField(default=-8008)

    # Set when the underlying file failed to open/decode -- e.g. a
    # corrupted or truncated JPEG. Generic (not tied to face extraction
    # specifically) since both face_manager's extraction pipeline and
    # filepopulator's own ingestion can hit this on the same file; a
    # future frontend view is planned to list these for cleanup.
    image_load_failed = models.BooleanField(default=False)
    image_load_error = models.TextField(null=True, blank=True)

    # Set the first time a scan finds this row's file missing from disk;
    # cleared the moment it's seen present again. delete_removed_photos()
    # only actually deletes a row once this has been continuously set for
    # longer than settings.MISSING_FILE_GRACE_PERIOD, rather than on the
    # first missing scan -- a bulk move (source deleted, destination not
    # yet visible to that same scan cycle) used to race this, permanently
    # losing the row (and any tagged Face rows) before the destination
    # copy was ever discovered. See the 2026-10-05 incident write-up in
    # CLAUDE.md for the real data loss this caused.
    missing_since = models.DateTimeField(null=True, blank=True)

    # 64-bit perceptual hash (imagehash.phash), stored as a signed bigint
    # -- the same bit pattern numpy's int64 uses, so comparison code can
    # load this column straight into a numpy array with no conversion.
    # Null until computed (e.g. a corrupted image that failed to decode).
    phash = models.BigIntegerField(null=True, blank=True, db_index=True)

    # Whether this image has been compared against the rest of the
    # library for near-duplicates (see filepopulator/similarity.py).
    # Comparison only ever needs to happen once per image: it's compared
    # against every other image that already has a phash at the time, and
    # every future image will in turn compare itself against this one
    # when its own turn comes -- same incremental-catch-up shape as
    # GeocodeCache's coordinate backfill.
    similarity_checked = models.BooleanField(default=False, db_index=True)

    # For storing tags
    tags = ArrayField(
        models.CharField(max_length = 128, null=True, blank = True),
        blank=True, null=True
    )

    description = models.CharField(max_length = 1024, null=True, blank = True)

    # Rotation-review fields -- see CLAUDE.md's 2026-11-03/11-05 orientation-
    # detection write-up. Populated by face_manager's audit_image_rotation
    # command (landmark-geometry signal) and/or run_rotation_ml_audit (ML
    # classifier signal, built 2026-11-21 but not yet scheduled -- see
    # rotation_ml_audit.py), both writing the same fields, and consumed/
    # confirmed via a rotation-review API. Once FLAGGED by either signal,
    # a row is never re-scanned or overwritten by either one again -- only
    # a human confirm/dismiss moves it from there (2026-11-21, per the
    # user's own call -- an earlier source-priority table that let one
    # automated signal overwrite another's existing flag was removed).
    class RotationScanState(models.TextChoices):
        NOT_SCANNED = 'not_scanned', 'Not scanned'
        FLAGGED = 'flagged', 'Flagged -- awaiting human review'
        CONFIRMED = 'confirmed', 'Confirmed by a human'
        DISMISSED_NOT_ROTATED = 'dismissed_not_rotated', 'Dismissed -- not actually rotated'

    class RotationSignalSource(models.TextChoices):
        LANDMARK_SINGLE_FACE = 'landmark_single_face', 'Face-landmark geometry (single face)'
        LANDMARK_MULTI_FACE = 'landmark_multi_face', 'Face-landmark geometry (multi-face agreement)'
        ML_CLASSIFIER = 'ml_classifier', 'ML orientation classifier'
        HUMAN = 'human', 'Human-entered'

    # db_default (not just default=) per CLAUDE.md's 2026-09-18 incident
    # write-up -- ImageFile is written by long-running Celery workers, so
    # a stale forked worker process that loaded the app registry before
    # this migration landed must still be able to INSERT successfully.
    rotation_scan_state = models.CharField(
        max_length=32, choices=RotationScanState.choices,
        default=RotationScanState.NOT_SCANNED, db_default=RotationScanState.NOT_SCANNED,
    )
    # The proposed (or human-confirmed) correction angle in degrees, using
    # the same signed atan2 convention as face_manager.rotation_geometry --
    # e.g. 90/-90/180. Not restricted to those three values: a future ML
    # classifier could in principle propose any angle. NULL whenever
    # rotation_scan_state is NOT_SCANNED or DISMISSED_NOT_ROTATED.
    proposed_rotation_degrees = models.FloatField(null=True, blank=True)
    rotation_signal_source = models.CharField(
        max_length=32, choices=RotationSignalSource.choices, null=True, blank=True,
    )
    # sha256(source of face_manager.rotation_audit + face_manager.
    # rotation_geometry)[:16] -- see rotation_audit._rotation_scan_logic_
    # hash(). A mismatch against the CURRENT hash (or NOT_SCANNED) is
    # eligible for re-scan; CONFIRMED/DISMISSED_NOT_ROTATED are
    # human-decided and never re-scanned regardless. No human has to
    # remember to bump a version number when the scan logic changes --
    # any edit to either module's source changes the hash automatically
    # (mirrors face_manager.test_face_cache's own sha256(source)-keyed
    # cache-invalidation pattern). '' (never scanned) always mismatches.
    rotation_scan_logic_hash = models.CharField(max_length=16, default='', db_default='', blank=True)
    # The ML-classifier signal's OWN, separately-tracked staleness hash --
    # sha256 of the trained model's checkpoint weights + the inference
    # code (face_manager.rotation_ml_audit + the relevant parts of
    # rotation_classifier_model) that's run against it. Deliberately NOT
    # shared with rotation_scan_logic_hash above: that one gates the
    # landmark path, which is cheap pure geometry on already-stored kps,
    # so re-running the whole backlog on every unrelated code edit costs
    # nothing -- but re-running real model inference on the whole backlog
    # on every edit to an unrelated line in this file would be genuinely
    # expensive. A row only re-qualifies for ML scanning when the model is
    # actually retrained/re-exported or this specific inference code
    # changes, not on an unrelated edit elsewhere. '' (never ML-scanned)
    # always mismatches, same convention as rotation_scan_logic_hash.
    rotation_ml_scan_hash = models.CharField(max_length=16, default='', db_default='', blank=True)
    # Set True once face_manager.rotation_correction.apply_rotation_
    # correction() has transformed every attached Face's box/kps into the
    # CONFIRMED rotation's coordinate space and regenerated their
    # thumbnails -- distinct from rotation_scan_state=CONFIRMED itself,
    # which only records the human decision and, as of this field's
    # existing-row migration, already takes effect at DECODE TIME
    # everywhere (see confirmed_rotation_override_degrees below) with no
    # waiting on this flag. This field tracks only the one-time Face-row
    # geometry migration a newly-confirmed image still needs so the
    # standard find_and_encode_faces() reconciliation can correctly match
    # (not duplicate) its existing faces once it starts seeing the
    # now-rotation-aware decoded pixels. No pixel data is ever rewritten
    # to disk -- the rotation is always applied live, on every decode.
    # Since 2026-12-31 (rotation undo) this is kept equal to
    # `rotation_applied_degrees is not None`, which is what the code reads.
    rotation_correction_applied = models.BooleanField(default=False, db_default=False)
    # The rotation (90/-90/180, None = as EXIF shows it) this image's Face
    # boxes/kps/thumbnails and thumbnail_small are currently in. It differs
    # from face_rotation_target_degrees between a confirm, or the undo of
    # one, and the background job (face_manager.rotation_correction) that
    # moves the faces across -- which is how that job knows both where the
    # faces are and where they go, in either direction (dev_facewire
    # AUDIT.md rotation undo, 2026-12-31).
    rotation_applied_degrees = models.FloatField(null=True, blank=True)

    @property
    def face_rotation_target_degrees(self):
        """The rotation this image's faces should be in: the confirmed
        correction, snapped to 90/-90/180, or None."""
        degrees = self.confirmed_rotation_override_degrees
        return None if degrees is None else common.snap_to_canonical_rotation(degrees)

    @property
    def face_rotation_pending(self):
        """Whether the faces are in a different rotation from the one the
        image is now shown in (see rotation_applied_degrees)."""
        return self.rotation_applied_degrees != self.face_rotation_target_degrees

    @property
    def confirmed_rotation_override_degrees(self):
        """The human-confirmed rotation correction to apply ON TOP OF EXIF
        orientation whenever this image is decoded anywhere (see
        common.open_img_oriented's extra_rotation_degrees param) -- None
        if nothing has been confirmed. A single property so every caller
        derives this the same way, rather than each one re-deriving "is
        this CONFIRMED and does it have a real angle" independently.
        """
        if self.rotation_scan_state == self.RotationScanState.CONFIRMED and self.proposed_rotation_degrees is not None:
            return self.proposed_rotation_degrees
        return None

    def reset_rotation_scan_state_for_reprocessing(self):
        """Call this alongside setting isProcessed=False whenever existing
        Face rows are being thrown out/redone for a reason OUTSIDE the
        rotation-review pipeline's own control (an EXIF-orientation change
        reprocessing the image, cleanup_chronically_unmatched_faces, etc.)
        -- any prior NOT_SCANNED/FLAGGED verdict was computed from kps data
        that's about to be deleted/replaced, so it's stale the moment this
        runs, and (without this) rotation_scan_logic_hash would keep it
        permanently excluded from re-audit even once fresh kps land.

        Deliberately a no-op for CONFIRMED/DISMISSED_NOT_ROTATED -- those
        are human decisions, never invalidated by a later face-data change
        (face_manager.rotation_correction.apply_rotation_correction() sets
        isProcessed=False itself as an internal step of applying a
        CONFIRMED correction; that must never be undone by this).
        """
        if self.rotation_scan_state in (self.RotationScanState.NOT_SCANNED, self.RotationScanState.FLAGGED):
            self.rotation_scan_state = self.RotationScanState.NOT_SCANNED
            self.proposed_rotation_degrees = None
            self.rotation_signal_source = None
            self.rotation_scan_logic_hash = ''
            self.rotation_ml_scan_hash = ''

    def reset_rotation_scan_state_for_orientation_change(self):
        """Call this specifically when the file's own EXIF orientation tag
        has changed on disk (filepopulator/scripts.py's "same pixel hash,
        different orientation" re-ingestion branch) -- unlike
        reset_rotation_scan_state_for_reprocessing() above, this
        unconditionally resets CONFIRMED/DISMISSED_NOT_ROTATED too,
        including clearing rotation_correction_applied.

        Why this needs different handling than the general reprocessing
        reset: pixel_hash is computed on the image AFTER both EXIF
        orientation and confirmed_rotation_override_degrees have been
        applied (see _init_image()). So "orientation tag changed, but
        pixel_hash unchanged" specifically means decoding the file fresh
        (new EXIF tag, no override) produces the exact same final image
        the old file produced WITH its confirmed override applied -- e.g.
        someone edited the EXIF tag directly (or a tool baked the
        confirmed correction into it) without physically rotating any
        pixels. If we kept the old CONFIRMED override in that case, the
        very next decode would apply it ON TOP of the file's
        already-corrected orientation -- a real double-rotation. A human
        decision made about the file's OLD orientation is not valid
        evidence about its new one, so always reset to NOT_SCANNED here
        and let the image be re-evaluated from scratch (by
        audit_image_rotation, or a human) against whatever the file
        actually is now.
        """
        self.rotation_scan_state = self.RotationScanState.NOT_SCANNED
        self.proposed_rotation_degrees = None
        self.rotation_signal_source = None
        self.rotation_scan_logic_hash = ''
        self.rotation_ml_scan_hash = ''
        # The faces are redetected against the new decode, so they're in
        # no extra rotation.
        self.rotation_correction_applied = False
        self.rotation_applied_degrees = None

    # thumbnail = models.ImageField(upload_to = settings.FILEPOPULATOR_THUMBNAIL_DIR, default = str(timezone.now) + '_thumbnail.jpg' )

    # def _get_full_path(self):
    #     expand_dir = self.directory.dir_path
    #     fullname = os.path.join(expand_dir, self.filename)
    #     return fullname


    def __str__(self):
        return "{}".format(self.filename)

    def process_new_no_md5(self):

        if not re.match(r".*" + IMAGE_EXTENSION_REGEX, self.filename):
            settings.LOGGER.debug("File {} does not have a supported image-type ending.".format(self.filename))
            return False # Success value

        self._init_image()
        self._get_dir()
        s = time.time()
        self._get_date_taken()

        return True # Success value

        # name_match = ImageFile.objects.filter(filename=self.filename)
        # if name_match: # i.e. we've looked at this file before.
        #     is_new = False
        #     assert len(name_match) == 1, 'More than one record for same image filepath.'
        #     old_pixel_hash = name_match[0].pixel_hash
        #     if old_pixel_hash == self.pixel_hash:
        #         # Still the same picture. We're good.
        #         return
        #     else:
        #         settings.LOGGER.debug("TODO: File repeat with changes. Need logic to see if the file has changed at all...")
                # raise NotImplementedError('What do we do here?')
            # return


        # self._generate_thumbnail()

        # hash_match = ImageFile.objects.filter(pixel_hash__contains=self.pixel_hash)
        # if hash_match and name_match:
        #     raise NotImplementedError('Hashes match! Need better info...')
        #     return
            # Do some other checks. Do the filenames match?
            # return
        # match = ImageFile.objects.filter(filename__contains=self.filename)# .get(image_hash = self.image_hash))
        # print(match.values('image_hash'))


    def _get_dir(self):
        directory_of_file = os.path.dirname( os.path.normpath( self.filename ) )

        try:
            self.directory = Directory.objects.get (dir_path = directory_of_file)
        except :
            instance = Directory(dir_path = directory_of_file)
            instance.collection = PhotoCollection.resolve_for_path(directory_of_file)
            try:
                instance.full_clean()
            except ValidationError as ve:
                print(ve)
            else:
                instance.save()

            self.directory = Directory.objects.get(dir_path = directory_of_file)


    def _get_mod_time(self):
        self.dateModified = datetime.fromtimestamp(os.path.getctime(self.filename))

    def _init_image(self):
        # # Get the date taken:
        # # Source for these EXIF tag attributes: 
        # # https://www.awaresystems.be/imaging/tiff/tifftags/privateifd/exif.html
        # # exifDict = {}
        # # exifDict['DateTimeOriginal'] key = 36867
        # # exifDict['DateTimeDigitized'] key = 36868
        
        # # Source for this code snippet: 
        # # https://www.blog.pythonlibrary.org/2010/03/28/getting-photo-metadata-exif-using-python/
        # # Uses PIL to get a named dictionary of EXIF metadata.

        self.full_res_path = 'https://' + os.environ['MEDIA_DOMAIN'] + '/full_res' + self.filename.replace(settings.PHOTO_ROOT, '').replace(' ', '%20')

        s = time.time()
        try:
            self.image = PIL.Image.open(self.filename)
        except PIL.Image.DecompressionBombError:
            self.image = PIL.Image.fromarray(cv2.imread(self.filename))
        self._get_mod_time()
        # self.dateModified = datetime.fromtimestamp(os.path.getctime(self.filename))
        if self.dateModified.tzinfo == None:
            self.dateModified = self.dateModified.astimezone(pytz.utc)


        self.exifDict = {}
        is_heic = self.filename.lower().endswith(HEIC_EXTENSIONS)
        # print(self.filename)
        try:
            if is_heic:
                info = _heic_style_exif(self.image)
            else:
                info = self.image._getexif()
        except AttributeError as ae:
            info = None
        if info is not None:
            for tag, value in info.items():
                decoded = TAGS.get(tag, tag)
                self.exifDict[decoded] = value
        else:
            self.orientation = 1
            self.exifDict = None

        if 'keys' in dir(self.exifDict):
            tags = ['Make', 'Model', 'Flash', 'ExposureTime', 'FocalLength', 'ISOSpeedRatings', 'FNumber', 'LightSource']

            if 'GPSInfo' in self.exifDict.keys():

                gps_keys = list(self.exifDict['GPSInfo'].keys())
                for key in gps_keys:
                    name = GPSTAGS.get(key,key)
                    self.exifDict['GPSInfo'][name] = self.exifDict['GPSInfo'].pop(key)
                # For *whatever* reason, some of the keys don't convert on the first pass.
                gps_keys = list(self.exifDict['GPSInfo'].keys())
                for key in gps_keys:
                    name = GPSTAGS.get(key,key)
                    self.exifDict['GPSInfo'][name] = self.exifDict['GPSInfo'].pop(key)

                def get_decimal_coordinates(info):
                    
                    for key in ['Latitude', 'Longitude']:
                        if 'GPS'+key in info and 'GPS'+key+'Ref' in info:
                            e = info['GPS'+key]
                            ref = info['GPS'+key+'Ref']
                            info[key] = ( e[0] +
                                          e[1] / 60 +
                                          e[2] / 3600
                                        ) * (-1 if ref in ['S','W'] else 1)

                    if 'Latitude' in info and 'Longitude' in info:
                        # print(info)
                        return [info['Latitude'], info['Longitude']]
                    else:
                        return [-999, -999]

                gps_lat, gps_lon = get_decimal_coordinates(self.exifDict['GPSInfo'])
                self.exifDict['GPSInfo']['GPSLatDec'] = gps_lat
                self.exifDict['GPSInfo']['GPSLonDec'] = gps_lon


            # We can - and should - decode the flash and light source 
            # values elsewhere, rather than putting that logic here. Plus 
            # I'm not feeling it right now. 
            def to_num_den(float_val, limit=5000):
                try:
                    frac = Fraction(float_val).limit_denominator(limit)
                except:
                    logging.debug(f"Exception! {float_val}, {limit}, {Fraction(float_val)}")
                    frac = Fraction(float_val)
                
                return frac.numerator, frac.denominator

            if 'Make' in self.exifDict.keys():
                make = self.exifDict['Make']
#                self.camera_make = make
                self.camera_make = make.replace('\x00', '').rstrip().lstrip()
            if 'Model' in self.exifDict.keys():
                model = self.exifDict['Model']
#                self.camera_model = model
                self.camera_model = model.replace('\x00', '').rstrip().lstrip()
            if 'Flash' in self.exifDict.keys():
                flash = self.exifDict['Flash']
                self.flash_info = flash
            if 'ExposureTime' in self.exifDict.keys():
                exposureTime = self.exifDict['ExposureTime']
                self.exposure_num, self.exposure_denom = to_num_den(exposureTime)
            if 'FocalLength' in self.exifDict.keys():
                focalLength = self.exifDict['FocalLength']
                self.focal_num, self.focal_denom = to_num_den(focalLength, 1000)
            if 'ISOSpeedRatings' in self.exifDict.keys():
                iso = self.exifDict['ISOSpeedRatings']
                self.iso_value = iso
            if 'FNumber' in self.exifDict.keys():
                fnumber = self.exifDict['FNumber']
                self.fnumber_num, self.fnumber_denom = to_num_den(fnumber, 100)
            if 'LightSource' in self.exifDict.keys():
                light_source = self.exifDict['LightSource']
                self.light_source = light_source
            if 'GPSInfo' in self.exifDict.keys():

                self.gps_lat_decimal = self.exifDict['GPSInfo']['GPSLatDec']
                if type(self.gps_lat_decimal) == Fraction:
                    self.gps_lat_decimal = float(self.gps_lat_decimal)
                if np.isnan(self.gps_lat_decimal):
                    # Bug fix: this used to fall back to 0 instead of the
                    # -999 "no GPS" sentinel used everywhere else (see
                    # get_decimal_coordinates() above, which does this
                    # correctly) -- (0, 0) is a real, valid-looking
                    # coordinate (off the coast of Africa), so a malformed
                    # GPS fraction that produced NaN was silently recorded
                    # as if the photo was actually taken there.
                    self.gps_lat_decimal = -999

                self.gps_lon_decimal = self.exifDict['GPSInfo']['GPSLonDec']
                if type(self.gps_lon_decimal) == Fraction:
                    self.gps_lon_decimal = float(self.gps_lon_decimal)
                if np.isnan(self.gps_lon_decimal):
                    self.gps_lon_decimal = -999
                    
            if 'Orientation' in self.exifDict.keys():
                self.orientation = self.exifDict['Orientation']
            else:
                self.orientation = 1

        if is_heic:
            # Empirically, pillow_heif/libheif usually auto-applies any
            # container-level rotation transform (irot/imir boxes) during
            # decode and resets the EXIF Orientation tag to 1 to match --
            # true for all 8 real-world iPhone HEIC samples (models 12
            # through 17 Pro) this was originally verified against. A real
            # production file (IMG_9370.HEIC) later showed that doesn't
            # always hold: it was rotated by an external tool that only
            # flipped the orientation tag (to 8) without re-encoding the
            # pixels, so libheif had nothing to auto-apply. Confirmed
            # visually that applying the tag via the same
            # apply_exif_orientation() JPEG already uses (below, shared
            # rather than duplicated) produces the correct upright image
            # in that case -- so a non-1 orientation is now just handled
            # like any other image instead of being rejected.
            n_frames = getattr(self.image, 'n_frames', 1)
            if n_frames > 1:
                msg = (
                    f"HEIC file {self.filename} has {n_frames} frames "
                    f"(Live Photo or burst?) -- only single-frame HEIC is "
                    f"currently supported."
                )
                print(msg)
                settings.LOGGER.error(msg)
                raise OSError(msg)

        self.dateAdded = timezone.now()


        # Rotate depending on orientation. Shared with common/
        # open_img_oriented.py's apply_exif_orientation() -- this used to
        # be its own separate (and correct) implementation of the same
        # 8-value transform; now both call the one shared function.
        try:
            self.image = common.apply_exif_orientation(self.image, self.orientation)
        except:
            # Orientation 1
            pass

        # A human-confirmed rotation correction (see
        # confirmed_rotation_override_degrees's own docstring) applies ON
        # TOP of EXIF orientation, same as every other decode path --
        # self.rotation_scan_state/proposed_rotation_degrees are already
        # real field values on this instance by the time _init_image()
        # runs for a reprocessing pass (the only case where they could
        # ever be CONFIRMED -- a brand-new row is always NOT_SCANNED).
        self.image = common.apply_additional_rotation(self.image, self.confirmed_rotation_override_degrees)

        self.width, self.height = self.image.size

    # Orientation ? 
    def _generate_md5_hash(self):
        # Reads the pixels in the image, reshapes them,
        # and then hash the pixels one by one using md5. 
        pixel_hash_md5 = hashlib.md5()

        try:
            self.pixels = cv2.cvtColor(np.array(self.image), cv2.COLOR_BGR2RGB)
        except TypeError as te:
            self.pixels = cv2.imread(self.filename)
        except PIL.Image.DecompressionBombError as bomberror:
            self.pixels = cv2.imread(self.filename)
        except OSError as oe:
            # A corrupted/truncated JPEG -- np.array(self.image) is where
            # PIL's lazy decode actually happens and raises. Fall back to
            # cv2.imread() the same way the other except branches above do;
            # it sometimes succeeds where PIL doesn't. If it can't either,
            # raise a clear, callers-can-catch-this OSError instead of the
            # cryptic AttributeError that self.pixels.reshape(-1) below
            # would otherwise raise on a None result.
            self.pixels = cv2.imread(self.filename)
            if self.pixels is None:
                raise OSError(f"Could not decode image pixels for {self.filename}: {oe}") from oe

        arr = self.pixels.reshape(-1)
        # arr = arr[::500]
        # arr = np.ascontiguousarray(arr)
        # print(arr)

        # Sample 1000 pixels in the array equally across the array.
        # This is deterministic. 
        # for idx in range(0,len(arr),max(len(arr)//1000, 1) ):
        #     it = arr[idx]
        #     pixel_hash_md5.update(bytes([it]))
        pixel_hash_md5.update(arr)
        
        self.pixel_hash = pixel_hash_md5.hexdigest()
        settings.LOGGER.debug(f'{self.pixel_hash}, {self.filename}')

        # Perceptual hash for near-duplicate detection (see
        # filepopulator/similarity.py). Computed here, not in a separate
        # pass, so it reuses self.image while it's still the full
        # decoded/oriented image -- _generate_thumbnail() (called right
        # after this in save()) resizes self.image in place. Best-effort:
        # a decode that got this far via the cv2.imread() fallback above
        # may still fail here (self.image can be an unusable lazy-opened
        # PIL handle on a truncated file); leave phash null rather than
        # let it take down the whole save().
        try:
            self.phash = phash_to_bigint(imagehash.phash(self.image))
        except Exception as e:
            settings.LOGGER.debug(f"Could not compute phash for {self.filename}: {e}")
            self.phash = None

        hash_file = hashlib.md5()
        # with open(self.filename, "rb") as f:
        #     for chunk in iter(lambda: f.read(4096), b""):
        #         hash_file.update(chunk)
        hash_file.update(self.filename.encode('utf-8'))
        self.file_hash = hash_file.hexdigest() 

        # Look for other files with same hashes
        other_hashed = ImageFile.objects.filter(pixel_hash = self.pixel_hash)
        if len(other_hashed):
            for obj in other_hashed:
                if os.path.exists(obj.filename):
                    pass
                    settings.LOGGER.debug("Assumption made about same pixel hash and existing file, but not same filename: do nothing.")
                   #  raise NotImplementedError('Same object hash -- what to do?')
                else:
                    pass
                    # Do nothing
                    settings.LOGGER.debug('Same hash as a deleted item. Watch this.')
                    # obj.thumbnail.delete()
                    # obj.delete()

    def _get_date_taken(self):
        # Default comparison date - we want the earliest date.
        self.dateTaken = timezone.now()
        # Flag for if we found a date taken in the EXIF data.
        self.dateTakenValid = False
        self.date_taken_source = DateTakenSource.UNKNOWN

        if self.exifDict is not None:
            dateTakenKeys = ['DateTime', 'DateTimeOriginal', 'DateTimeDigitized']
            for exifKey in dateTakenKeys:
                datetaken_tmp = self.exifDict[exifKey] if exifKey in self.exifDict.keys() else None
                # Remediations for occasional problems - I've seen \x00\x00... in the string 
                # and date lines that are just spaces.
                if datetaken_tmp is None or re.match(r'^\s+$', datetaken_tmp) or re.match(r'0000:00:00 00:00:00', datetaken_tmp) or re.match(r'[\s:-]+', datetaken_tmp):
                    continue  # No value at this EXIF key
                else:
                    datetaken_tmp = datetaken_tmp.replace('\x00', '')
                    try:
                        date = datetime.strptime(datetaken_tmp, '%Y:%m:%d %H:%M:%S')
                    except ValueError as ve:
                        # settings.LOGGER.warning(f"Date taken format is _tmp}")
                        date = parser.parse(datetaken_tmp)
#                         date = datetime.strptime(datetaken_tmp, '%Y-%m-%d %H:%M:%S')
                    
                    if date.tzinfo == None:
                        date = pytz.utc.localize(date)
                    if date.year < 1990:
                        # A real EXIF DateTime* field, but implausible as
                        # an actual digital capture date -- confirmed
                        # 2026-10-28 against 2,376 real images (mostly one
                        # phone's photos) all sharing the exact same
                        # "1900-01-01 01:01:01" value, a well-known
                        # device-clock-reset default (the camera/phone's
                        # clock was never set, or its battery died, so it
                        # wrote its own factory-default date into every
                        # photo rather than a real one). Digital EXIF
                        # didn't exist before the mid-1990s, so any date
                        # earlier than that is never a real capture date
                        # regardless of which specific sentinel a device
                        # happened to default to -- treated the same as
                        # the other garbage-string cases above (skip this
                        # EXIF key, fall through to the next one, and
                        # ultimately to guess_date_from_filename() if none
                        # of them have a real date).
                        continue
                    if date < self.dateTaken:
                        self.dateTaken = date
                        self.dateTakenValid = True
                        self.dateTakenUTC = date.timestamp()
                        self.date_taken_source = DateTakenSource.EXIF
        else:
        #    self.dateTaken = timezone.now()
        #    self.dateTakenValid = False
            settings.LOGGER.warning(f"Date taken is not valid for file {self.filename}")

        if not self.dateTakenValid:
            # No real EXIF date -- try to salvage something better than
            # the now() placeholder above from the filename itself.
            # dateTakenValid stays False either way: this is a guess, not
            # EXIF-grade confidence, and nothing downstream that checks
            # dateTakenValid should start trusting it as if it were.
            filename_guess = guess_date_from_filename(self.filename)
            if filename_guess is not None:
                self.dateTaken = filename_guess
                # Real, separate bug found 2026-10-28: only self.dateTaken
                # (a DateTimeField) was ever set here -- self.dateTakenUTC
                # (the plain float field Face.dateTakenUTC and other
                # downstream numeric-date logic actually reads) was left
                # untouched, silently discarding a successfully-recovered
                # filename-based date everywhere except this one field.
                self.dateTakenUTC = filename_guess.timestamp()
                self.date_taken_source = DateTakenSource.FILENAME_GUESS
            else:
                # Still nothing -- fall back to the file's own mtime
                # rather than leaving dateTaken at the now() placeholder
                # above (today, every time, for every such file). No
                # worse than now() even when mtime isn't a real signal
                # (e.g. a just-uploaded file, where mtime == upload
                # time == now() anyway). dateTakenValid stays False,
                # same as the filename-guess case above -- see
                # date_from_mtime()'s own docstring for why a mtime
                # guess must never be trusted the way a real EXIF date
                # is (e.g. api/media_timeline_views.py's
                # MediaTimelinePeopleView filters on dateTakenValid
                # specifically to keep junk dates out of its per-person
                # "earliest real photo" estimate).
                mtime_date = date_from_mtime(self.filename)
                if mtime_date is not None:
                    self.dateTaken = mtime_date
                    self.dateTakenUTC = mtime_date.timestamp()
                    self.date_taken_source = DateTakenSource.MTIME

        # settings.LOGGER.error('Hi, debug here:')

        # Make the taken date timezone aware to get rid of warnings.
        # self.dateTaken = (self.dateTaken)

    def _generate_thumbnail(self):
        """
        Create and save the thumbnail for the photo (simple resize with PIL).
        """
        # fh = storage.open(self.photo_name, 'r')
        # try:
        #     image = Image.open(self.filename)
        # except:
        #     print("Couldn't open")  
        #     return False

        # Only thumbnail_small is still generated -- thumbnail_big/
        # thumbnail_medium removed 2026-10-08 (zero real consumers, see
        # the field comment above). Kept as single-element lists (rather
        # than collapsing the loop below) so this reads as a direct,
        # minimal diff from the prior three-size version.
        thumb_fields = [self.thumbnail_small]
        thumb_sizes = [settings.FILEPOPULATOR_THUMBNAIL_SIZE_SMALL]

        # JPEG (FTYPE below) can't encode an alpha channel or a palette --
        # found via a real production HEIC file that decoded to RGBA mode
        # (some HEIC images carry an alpha plane even for plain photos,
        # unlike the all-RGB samples this was originally tested against),
        # which raised "cannot write mode RGBA as JPEG" here. Converting
        # drops any alpha channel; for a real photo, that channel is
        # essentially always fully opaque anyway.
        if self.image.mode not in ('RGB', 'L'):
            self.image = self.image.convert('RGB')

        for field, size in zip(thumb_fields, thumb_sizes):

            # .copy() -- found 2026-09-18 alongside the save()
            # decode-reuse fix: `image = self.image` was the SAME object,
            # not a copy, and Image.thumbnail() mutates in place. So the
            # "big" thumbnail was generated correctly from the full-
            # resolution image, but "medium" then got generated from the
            # already-shrunk "big" output, and "small" from the already-
            # shrunk "medium" -- compounding lossy LANCZOS resizes
            # instead of three independent, clean downsamples from the
            # original. Not a crash (aspect ratio was preserved
            # throughout, so nothing looked obviously wrong), just a
            # real, measurable quality regression for medium/small
            # specifically. Copying also means self.image itself is no
            # longer left mutated/shrunk after this method runs.
            image = self.image.copy()

            image.thumbnail(size, Image.LANCZOS)

#            thumb_dir = self.pixel_hash[:2]
            thumb_filename = f'{self.pixel_hash}_{self.file_hash}.jpg'

            FTYPE = 'JPEG' # 'GIF' or 'PNG' are possible extensions

            # Save thumbnail to in-memory file as StringIO
            temp_thumb = BytesIO()
            image.save(temp_thumb, FTYPE)
            temp_thumb.seek(0)

            # Load a ContentFile into the thumbnail field so it gets saved
            field.save(thumb_filename, ContentFile(temp_thumb.read()), save=False)

            temp_thumb.close()

        return True

    def save(self, *args, **kwargs):
        """
        Make and save the thumbnail for the photo here.
        """
        # Only re-decode if self.image isn't already populated on this
        # instance -- found 2026-09-18 while investigating why
        # HeicIngestionTests was so slow (real cProfile + a pillow_heif
        # BaseImage.load() trace against real fixtures): _init_image()
        # was ALWAYS being called here unconditionally (per the old
        # comment: "I also have to redo the _init_image function for
        # some reason ... it somehow loses it"), even when the caller
        # (create_image_file() via process_new_no_md5(), the common new-
        # file path) had already called it once on this exact instance.
        # self.image is only ever assigned inside _init_image() itself
        # (grepped -- no other call site touches it), so this guard can
        # never skip a decode that's actually needed; it only avoids a
        # second, genuinely redundant one on the same instance. For
        # cheap formats (JPEG) the redundant call cost ~0.5ms and was
        # never worth chasing; for HEIC it's a real libheif decode,
        # measured ~0.89s each -- so this was silently doubling real
        # ingestion cost for every HEIC photo. Verified against all 8
        # real HEIC fixtures + 5 real JPEGs: byte-identical results
        # (width/height/orientation/pixel_hash/phash/all 3 thumbnail
        # sizes) with the guard vs. without it, while halving the real
        # decode count (confirmed via the same BaseImage.load() trace).
        if getattr(self, 'image', None) is None:
            self._init_image()

        # _generate_md5_hash() is the genuinely expensive part of this
        # method for cheap-to-decode formats (measured: ~15ms steady-
        # state per call, decoding pixels + MD5 + a perceptual hash + one
        # DB query). Every real caller in this codebase
        # (create_image_file()'s several branches -- new file,
        # unchanged-pixel-hash update, orientation change, moved file --
        # all pre-compute and verify pixel_hash before calling save())
        # already has a correct, current pixel_hash by the time save()
        # runs. Recomputing it here unconditionally was pure repeated
        # work in exactly that common case (e.g. a file whose mtime
        # changed but whose content didn't). Only recompute when we don't
        # already have a real one. file_hash is refreshed unconditionally
        # regardless -- it's just a hash of self.filename, essentially
        # free, but needs to stay in sync with it even when pixel_hash
        # didn't change (e.g. after a "file moved to a new path" update).
        if self.pixel_hash in (None, '', '-1', -1):
            self._generate_md5_hash()
        else:
            self._refresh_file_hash()

        # Only regenerate thumbnails when this instance doesn't already
        # have all three -- found 2026-10-05 while root-causing a real
        # production OOM: every caller that just needs to flip a status
        # field on an already-ingested image (face_extract_encode.py's
        # find_and_encode_faces(), in particular) was unconditionally
        # paying for a full re-decode + 3x resize + 3x JPEG-encode + 3x
        # disk write on every single save(), even though the file's pixel
        # content never changed and the existing thumbnails were still
        # perfectly valid. Measured directly (a bounded, externally RSS-
        # monitored reproduction against the real pipeline): ~50-65MB of
        # real, never-reclaimed RSS per image -- glibc's malloc arena
        # fragmenting from repeated large, variably-sized native libjpeg/
        # PIL buffers that never get returned to the OS (invisible to
        # tracemalloc, since it's not a Python-level leak). That number
        # lines up almost exactly with a real incident (~27GB over ~500
        # images in one long-lived celery worker run, ~54MB/image).
        #
        # Safe for every real caller, not just this one, because the two
        # cases are distinguishable by construction, not by a DB lookup:
        # a genuinely NEW or orientation-changed ImageFile (both
        # constructed fresh via ImageFile(filename=...), never fetched
        # from the DB -- see create_image_file() in filepopulator/
        # scripts.py) has empty thumbnail fields on the instance
        # regardless of what any old DB row with the same pk might still
        # have on disk, so this still correctly regenerates for those.
        # An instance that was actually fetched from the DB (the common
        # case for a status-only update like find_and_encode_faces()'s)
        # already has all three fields populated from that fetch, so this
        # correctly skips the redundant work for exactly that case.
        has_all_thumbnails = bool(self.thumbnail_small)
        if not has_all_thumbnails and not self._generate_thumbnail():
            raise Exception('Could not create thumbnail - is the file type valid?')
        super(ImageFile, self).save(*args, **kwargs)

    def _refresh_file_hash(self):
        """Cheap counterpart to the file_hash computation inside
        _generate_md5_hash() -- just hashes self.filename, no image
        decode involved. Used by save() when pixel_hash is already
        trustworthy and the full _generate_md5_hash() is being skipped,
        so file_hash still stays correct if the filename changed (e.g. a
        "file moved" update) since it was last computed."""
        hash_file = hashlib.md5()
        hash_file.update(self.filename.encode('utf-8'))
        self.file_hash = hash_file.hexdigest()

    def delete(self):
        # Face.source_image_file references this ImageFile with
        # on_delete=CASCADE. Django's cascade-delete collector removes
        # those Face rows with a bulk SQL DELETE, which does NOT call each
        # Face's overridden delete() (the one that removes its
        # face_thumbnail file from disk) -- so those thumbnail files were
        # being silently orphaned on disk every time an ImageFile was
        # deleted this way (e.g. delete_removed_photos(), run on every
        # scheduled ingestion pass for photos that vanished from disk).
        # Import here, not at module level, to avoid a circular import --
        # face_manager/models.py already imports filepopulator.
        from face_manager.models import Face
        for face in Face.objects.filter(source_image_file=self):
            face.delete()

        # file = ImageFile.objects.filter(id=self.id)
        # os.remove(file[0].thumbnail_small.path)
        try:
            os.remove(self.thumbnail_small.path)
        except Exception as e:
            pass
        super(ImageFile, self).delete()


    # def admin_thumbnail(self):
    #         func = getattr(self, 'get_admin_thumbnail_url', None)
    #         if func is None:
    #             return _('An "admin_thumbnail" photo size has not been defined.')
    #         else:
    #             if hasattr(self, 'get_absolute_url'):
    #                 return mark_safe(u'<a href="{}"><img src="{}"></a>'.format(self.get_absolute_url(), func()))
    #             else:
    #                 return mark_safe(u'<a href="{}"><img src="{}"></a>'.format(self.image.url, func()))

    # admin_thumbnail.short_description = ('Thumbnail')
    # admin_thumbnail.allow_tags = True
    def image_img(self):
        if self.image:
            return marksafe('<img src="%s" />' % self.thumbnail_small.url)
        else:
            return '(Sin imagen)'
        image_img.short_description = 'Thumb'


    def exposure(self):
        return f"{self.exposure_num}/{self.exposure_denom}"

    exposure.short_description = 'Exposure'


# The rotation-review columns a confirm/dismiss writes, and an undo of one
# puts back (api/rotation_review_views.py).
ROTATION_REVIEW_FIELDS = ('rotation_scan_state', 'proposed_rotation_degrees', 'rotation_signal_source')


def image_rotation_lock_name(image_id):
    """The advisory lock held while an image's faces are moved to a new
    rotation (face_manager.rotation_correction) or detected against the
    image's current rotation (face_extract_encode.find_and_encode_faces),
    so neither runs on an image while the other is changing it."""
    return f'face_manager.correct_image_rotation.{image_id}'


def face_rotation_pending_q():
    """Images whose faces may not be in the rotation the image is shown in
    (ImageFile.face_rotation_pending, which is exact: this also matches a
    CONFIRMED image whose stored angle isn't one of 90/-90/180). Used to
    find the work for the correction job."""
    confirmed = Q(rotation_scan_state=ImageFile.RotationScanState.CONFIRMED,
                  proposed_rotation_degrees__isnull=False)
    confirmed_not_there = confirmed & (
        Q(rotation_applied_degrees__isnull=True) | ~Q(rotation_applied_degrees=F('proposed_rotation_degrees'))
    )
    return confirmed_not_there | (~confirmed & Q(rotation_applied_degrees__isnull=False))


class FailedVideoFile(models.Model):
    # Tracks a video file that has never successfully been ingested,
    # mirroring FailedImageFile exactly (same reasoning: a real VideoFile
    # row can't be created without successfully reading duration/
    # width/height, and without tracking this separately, a broken file
    # would be re-attempted -- and re-fail -- on every single ingestion
    # run forever).
    filename = models.CharField(max_length=1024, unique=True)
    error_message = models.TextField()
    file_mod_time = models.FloatField()
    first_failed_at = models.DateTimeField(auto_now_add=True)
    last_attempted_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"FailedVideoFile({self.filename})"


class VideoFile(models.Model):
    # Deliberately a separate model from ImageFile, not a shared base
    # class -- ImageFile carries a dozen photo-specific EXIF fields
    # (exposure/aperture/ISO/flash/light-source) that have no standard
    # video equivalent at all (verified against real library samples,
    # not assumed -- see CLAUDE.md), and unifying the two would force a
    # risky refactor of every existing ImageFile call site for no real
    # benefit. Field NAMES deliberately mirror ImageFile's where the
    # underlying concept is the same (filename, dateTaken, thumbnail_*,
    # gps_*) so calling code can eventually duck-type across both via a
    # Face.source_media-style property, without the two models actually
    # sharing a base class.
    filename = models.CharField(
        max_length=1024,
        validators=[RegexValidator(regex=VIDEO_EXTENSION_REGEX, message="Filename must be a supported video format")],
        db_index=True,
    )
    directory = models.ForeignKey(Directory, on_delete=models.PROTECT, related_name='video_set')

    # Filename-only hash (matches ImageFile._refresh_file_hash(), not
    # _generate_md5_hash() -- decoding every frame of every video just to
    # detect a move/rename isn't worth the cost the way it might be for a
    # single still image).
    file_hash = models.CharField(max_length=64, null=False, default=-1)

    # Real content hash (MD5 of the raw file bytes, not a decoded-frame
    # hash -- see create_video_file()) -- distinct from file_hash above,
    # which only ever hashes the file PATH. Added 2026-09-22 after real
    # duplicate video files (identical bytes at different paths) were
    # found to be independently face-extracted, producing duplicate Face
    # rows for the same real moment. Benchmarked before building this:
    # ~130-138 MB/s real MD5 throughput, ~70 minutes to hash the entire
    # 542GB production library -- confirmed cheap, unlike a pixel/frame-
    # level comparison would be. Nullable since every pre-existing row
    # predates this field (see backfill_video_content_hash); populated
    # for every new video going forward by create_video_file().
    content_hash = models.CharField(max_length=64, null=True, blank=True, db_index=True)

    # thumbnail_big/thumbnail_medium removed 2026-10-08 (migration
    # filepopulator.0019) -- never populated in the first place (Phase 2
    # video thumbnailing was never built), same removal as ImageFile's
    # equivalent fields. See CLAUDE.md.
    thumbnail_small = models.ImageField(upload_to=thumbnail_small_path, editable=False, default=None)

    duration_seconds = models.FloatField(default=0)
    width = models.IntegerField(validators=[MinValueValidator(1)])
    height = models.IntegerField(validators=[MinValueValidator(1)])
    codec = models.CharField(max_length=32, null=True, blank=True)

    # ffprobe's interlacing flag ('progressive', 'tt', 'bb', 'unknown', ...)
    # -- cached at ingestion time from data _run_ffprobe() already fetches
    # (no extra subprocess call needed) so on-demand frame extraction
    # (api/views.py's _extract_video_face_frame) doesn't have to re-run
    # ffprobe on every single request just to decide whether to
    # deinterlace. Nullable for rows ingested before this field existed;
    # those fall back to a live ffprobe call (see
    # backfill_video_field_order management command for a one-time catch-up).
    field_order = models.CharField(max_length=16, null=True, blank=True)

    # ffprobe's color_transfer tag ('smpte2084'/'arib-std-b67' for real
    # HDR content, 'bt709'/'unknown'/etc. otherwise) -- cached at
    # ingestion time for the same reason as field_order above: the
    # latency-sensitive fast on-demand frame viewer
    # (api/views.py's _extract_video_face_frame_fast) needs to know
    # whether to apply HDR tone-mapping without an extra ffprobe call
    # per request. See video_face_pipeline.py's HDR_COLOR_TRANSFERS for
    # why this matters -- naive HDR pixel-format conversion (no
    # tone-mapping) comes out badly washed-out (confirmed 2026-09-22,
    # see CLAUDE.md). Nullable for rows ingested before this field
    # existed; those fall back to a live ffprobe call (see
    # backfill_video_color_transfer management command).
    color_transfer = models.CharField(max_length=16, null=True, blank=True)

    # ffprobe_info()'s own already-computed target width for non-square-
    # pixel ("anamorphic") source video -- cached for the same reason as
    # field_order/color_transfer above (the fast on-demand viewer needs
    # this without an extra ffprobe call per request). Confirmed real,
    # 2026-09-23: old digitized NTSC/VHS-era .mpg content is commonly
    # coded at e.g. 352x480 with sample_aspect_ratio=20:11 -- the TRUE
    # display shape is 4:3, not the raw 352:480 grid; decoding without
    # correcting for this comes out visibly squished horizontally. 0
    # means "checked, square pixels, no correction needed" (distinct
    # from NULL, "not yet checked" -- a real target width is never 0);
    # see video_face_pipeline.py's ffprobe_info()/build_vf_filter() for
    # why this is a separate opt-in value rather than folded into the
    # plain width field the way rotation-correction is (unlike rotation,
    # which ffmpeg's raw pipe applies automatically regardless of any
    # explicit filter, this only takes effect if a caller also applies
    # the matching scale filter). Nullable for rows ingested before this
    # field existed; those fall back to a live ffprobe call (see
    # backfill_video_sar management command).
    sar_scale_width = models.IntegerField(null=True, blank=True)

    # Raw file size on disk (os.path.getsize()), unlike ImageFile which has
    # no equivalent field -- added specifically to help size the Phase 5
    # transcode pipeline's disk footprint (see CLAUDE.md).
    file_size_bytes = models.BigIntegerField(null=True, blank=True)

    # Recovered via exiftool where available (confirmed present for some
    # real camcorder-sourced files even when ffprobe finds nothing at
    # all) -- absent for many older/converted sources, same as ImageFile's
    # camera_make/camera_model being merely "usually" present for JPEGs.
    camera_make = models.CharField(max_length=64, null=True, blank=True)
    camera_model = models.CharField(max_length=64, null=True, blank=True)

    # Degrees, from exiftool's Rotation tag -- NOT the same value space as
    # ImageFile.orientation (EXIF's 1-8 enum). exiftool and ffprobe's own
    # side_data rotation disagree on sign convention for the same file
    # (confirmed empirically), so exiftool is used as the single
    # authoritative source for this rather than mixing the two.
    rotation = models.IntegerField(default=0)

    gps_lat_decimal = models.FloatField(default=-999, validators=[validate_lat])
    gps_lon_decimal = models.FloatField(default=-999, validators=[validate_lon])
    gps_source = models.CharField(max_length=64, null=True, blank=True, default='exif')
    geocode = models.ForeignKey(
        GeocodeCache, on_delete=models.SET_NULL, null=True, blank=True, related_name='videos'
    )

    dateAdded = models.DateTimeField(default=timezone.now)
    dateModified = models.DateTimeField(default=timezone.now)

    # Default mirrors ImageFile's own placeholder default.
    dateTaken = models.DateTimeField(default=datetime(2018, 1, 1))
    dateTakenUTC = models.FloatField(default=0)
    # False whenever no real creation date could be recovered at all
    # (confirmed a real, permanent case for some old digitized home
    # movies with literally no embedded metadata) -- dateTaken then
    # falls back to a filename guess, then file mtime, then now() --
    # see _get_video_date_taken(), same fallback chain/convention as
    # ImageFile's own.
    dateTakenValid = models.BooleanField(default=False)
    date_taken_source = models.CharField(
        max_length=16, choices=DateTakenSource.choices,
        default=DateTakenSource.UNKNOWN, db_default=DateTakenSource.UNKNOWN,
    )

    # isProcessed -- whether faces have been extracted (Phase 3, not
    # built yet as of this field's introduction).
    isProcessed = models.BooleanField(default=False)

    video_load_failed = models.BooleanField(default=False)
    video_load_error = models.TextField(null=True, blank=True)

    # Same grace-period tracking as ImageFile.missing_since -- see that
    # field's own comment for the real incident that motivated this.
    missing_since = models.DateTimeField(null=True, blank=True)

    # Set by face_manager.tasks.process_video_faces() when
    # VideoFaceExtractor.process_video() raises for this video -- a
    # separate, later pipeline stage than video_load_failed/_error above
    # (which is about ingestion never having decoded this file at all).
    # isProcessed is still set True either way (a video that fails once
    # isn't retried forever), so this is the only way to distinguish "no
    # faces found" from "face extraction actually failed" after the fact.
    face_extraction_failed = models.BooleanField(default=False)
    face_extraction_error = models.TextField(null=True, blank=True)

    # A _VideoProcessingTimeout is deliberately NOT counted as a failure
    # above (isProcessed stays False so it's retried automatically -- see
    # process_video_faces()'s own comment) since it's plausibly just
    # resource contention, not a real problem with the file. This counts
    # how many consecutive timeouts a video has hit; once it reaches
    # MAX_VIDEO_TIMEOUT_RETRIES, it's marked a real failure instead of
    # retried again, so a genuinely-too-long (not just contention-caused)
    # video doesn't burn a full PER_VIDEO_TIMEOUT_SECONDS on every single
    # scheduled run forever. Reset to 0 on an eventual real success.
    # db_default (not just default) -- a real production incident
    # (2026-09-18) found that Python-level `default` alone doesn't
    # protect against a stale, already-forked Celery worker process
    # (loaded before this field's migration landed) issuing an INSERT
    # that omits the column entirely, since Celery's prefork workers
    # inherit the parent's already-loaded Django app registry rather
    # than re-running django.setup() per child. A DB-level default
    # means even that stale INSERT succeeds safely instead of hitting
    # a NOT NULL violation. See CLAUDE.md for the full incident.
    face_extraction_timeout_count = models.IntegerField(default=0, db_default=0)

    # Phase 5 (transcode pipeline), added 2026-10-15. Whether a video
    # NEEDS transcoding at all isn't a stored flag -- it's derived from
    # `codec` above against WEB_NATIVE_CODECS (settings.py) at query/
    # serve time, same reasoning as not storing a redundant "is this a
    # duplicate" boolean elsewhere in this codebase. transcoded_path is
    # relative to settings.VIDEO_TRANSCODE_ROOT (its own dedicated
    # read-write mount, deliberately separate from the read-only
    # VIDEO_ROOT video library mount -- see that setting's own comment),
    # NULL meaning "not transcoded yet" regardless of whether it's
    # needed at all.
    transcoded_path = models.CharField(max_length=1024, null=True, blank=True)
    transcode_failed = models.BooleanField(default=False)

    # Phase 4 (slideshow serving), added 2026-10-15. Mirrors
    # ImageFile.full_res_path exactly -- the ORIGINAL file's direct,
    # authenticated Apache URL (not the transcoded output; see
    # serializers for the playback_url logic that picks between the
    # two). Computed in create_video_file() at ingest/update time, not
    # a property, so it survives being read via a plain .values_list()
    # the same way full_res_path does. Files under PHOTO_ROOT
    # (interspersed videos) resolve to the existing /full_res mount;
    # everything else resolves to the new /video_original mount (see
    # apache_config/vhost.conf and docker-compose.yaml) since VIDEO_ROOT
    # itself was never reachable through Apache before this.
    playback_path = models.CharField(max_length=1024, null=True, blank=True)
    transcode_error = models.TextField(null=True, blank=True)

    # Saved face-pipeline data for this video (added 2026-12-23 for the
    # video face re-pin, see face_manager/video_face_data.py; the file is
    # named after content_hash, so no path is stored): the version of
    # what's saved, set once the file is written; and the version applied
    # to this video's Face rows. NULL = not saved / not applied yet.
    face_data_version = models.CharField(max_length=32, null=True, blank=True)
    face_pipeline_version = models.CharField(max_length=32, null=True, blank=True)

    # Mirrors ImageFile.collections exactly -- "visible from" (plural),
    # distinct from directory.collection's "home" (singular). Gains an
    # additional entry when a LATER scan of a different collection
    # discovers the same video content as a duplicate (see
    # create_video_file()) -- the queryable answer to "is this video
    # visible from collection X," same as the image side. Added
    # 2026-10-21, closing a real gap: content_hash-based duplicate
    # detection already PREVENTED a second VideoFile row from being
    # created for the same content in a second collection, but nothing
    # recorded that the video is ALSO visible from that collection.
    collections = models.ManyToManyField('PhotoCollection', related_name='videos', blank=True)

    def __str__(self):
        return self.filename

    def get_playback_url(self):
        """Phase 4 (slideshow serving). The single source of truth for
        which URL a video should actually be played from -- the
        serializer and filteredImagesView both call this rather than
        each re-deriving the same transcoded-vs-original-vs-not-ready
        logic. Never stored, unlike playback_path (the ORIGINAL file's
        URL, fixed once at ingestion): which of these two URLs is
        correct changes the moment transcode_video() fills in
        transcoded_path, with no VideoFile.save() call of its own after
        that to recompute a stored field from."""
        if self.transcoded_path:
            return (
                'https://' + os.environ['MEDIA_DOMAIN'] + '/video_transcoded/'
                + self.transcoded_path
            )
        if self.codec in settings.WEB_NATIVE_CODECS:
            return self.playback_path
        # Needs transcoding and isn't done yet -- nothing playable to
        # offer right now.
        return None

    def delete(self):
        # Same fix as ImageFile.delete() above, mirrored for video:
        # Face.source_video_file is on_delete=CASCADE, and Django's
        # cascade-delete collector removes those Face rows with a bulk
        # SQL DELETE that does NOT call each Face's overridden delete()
        # (the one that removes its face_thumbnail file from disk) --
        # so those thumbnails would be silently orphaned on disk every
        # time a VideoFile is deleted this way (e.g.
        # delete_removed_videos(), run on every scheduled video ingestion
        # pass for videos that vanished from disk).
        from face_manager.models import Face
        for face in Face.objects.filter(source_video_file=self):
            face.delete()

        try:
            os.remove(self.thumbnail_small.path)
        except Exception:
            pass

        if self.transcoded_path:
            try:
                os.remove(os.path.join(settings.VIDEO_TRANSCODE_ROOT, self.transcoded_path))
            except Exception:
                pass

        if self.face_data_version:
            from face_manager.video_face_data import remove_video_face_data
            remove_video_face_data(self)

        super(VideoFile, self).delete()


class DuplicateVideoFile(models.Model):
    """Mirrors DuplicateFile (the image-side equivalent) exactly, for the
    same reason: create_video_file() records a path here instead of
    creating a second VideoFile row once its content_hash matches an
    already-ingested video that's still present on disk. on_delete=
    CASCADE is the actual point of `original`, same as DuplicateFile's
    own docstring explains -- if the primary VideoFile is later deleted
    (e.g. the file vanished from disk and delete_removed_videos() ran),
    this record should go with it, freeing the surviving duplicate path
    to be genuinely re-ingested rather than permanently blocked."""
    filename = models.CharField(max_length=1024)
    original = models.ForeignKey(
        'VideoFile', on_delete=models.CASCADE, null=True, blank=True,
        related_name='duplicates',
    )

    # Which collection's scan discovered THIS path as a duplicate --
    # distinct from original.directory.collection (the primary's own
    # home). Mirrors DuplicateFile.collection exactly (see its own
    # docstring) -- an audit trail only; the actually-queryable "is this
    # video visible from collection X" answer lives on
    # VideoFile.collections, which gets this same collection added to
    # the PRIMARY's set at the same time this row is written.
    collection = models.ForeignKey(
        'PhotoCollection', on_delete=models.SET_NULL, null=True, blank=True,
    )

    def __str__(self):
        return f"DuplicateVideoFile({self.filename})"


class SimilarImagePair(models.Model):
    """One edge in the near-duplicate graph: two ImageFiles whose phash
    Hamming distance was <= settings.PHASH_SIMILARITY_THRESHOLD the last
    time either was compared. image_a/image_b are always stored with
    image_a_id < image_b_id (see record()) so the same pair can't be
    inserted twice as (A, B) and (B, A) -- the incremental comparison
    task compares every image against the full population each run, so
    without this a pair would otherwise get rediscovered (and hit the
    unique constraint or duplicate) from both directions.

    CASCADE (not the sentinel-reassignment pattern Face uses) is correct
    here: this is just a graph edge with no side effects of its own, so
    deleting either endpoint should simply drop the edge.
    """
    image_a = models.ForeignKey(ImageFile, on_delete=models.CASCADE, related_name='similar_to_higher_id')
    image_b = models.ForeignKey(ImageFile, on_delete=models.CASCADE, related_name='similar_to_lower_id')
    hamming_distance = models.PositiveSmallIntegerField()
    discovered_at = models.DateTimeField(default=timezone.now)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['image_a', 'image_b'], name='unique_similar_image_pair')
        ]

    def __str__(self):
        return f"SimilarImagePair({self.image_a_id}, {self.image_b_id}, dist={self.hamming_distance})"

    @classmethod
    def record(cls, image_id_a, image_id_b, distance):
        lo, hi = sorted((image_id_a, image_id_b))
        cls.objects.update_or_create(
            image_a_id=lo, image_b_id=hi,
            defaults={'hamming_distance': distance},
        )


class CrossCollectionImageDuplicate(models.Model):
    """Tracks the merge/review decision for one cross-collection exact-
    phash SimilarImagePair (hamming_distance=0, image_a/image_b in
    different PhotoCollections) -- the "same real photo ingested
    separately into two collections" case (e.g. the user's own library
    and a newly-added relative's archive both containing the same
    family photo). Investigated 2026-10-21 against real production
    data -- see CLAUDE.md for the full validation (sample sizes, false-
    positive rate, why a second perceptual hash was tried and rejected).

    Deliberately a SEPARATE model from SimilarImagePair, not new fields
    on it -- SimilarImagePair is the general near-duplicate graph (every
    hamming distance, same- or cross-collection), and only a narrow
    slice of it (exact match, cross-collection) is ever a candidate for
    this specific face-merge workflow.

    Neither ImageFile row is ever deleted by this mechanism -- both are
    real, distinct files. Only Face rows get merged (see
    filepopulator/cross_collection_dedup.py); the non-primary image is
    marked isProcessed=True so find_and_encode_faces() never
    independently re-extracts it.

    AUTO_MERGED is set the moment the merge actually runs (reason
    EXACT_METADATA or STRIPPED_EXIF -- metadata agrees, or one side's
    EXIF was stripped during some export, both judged safe). NEEDS_REVIEW
    covers the two unsafe-to-auto-merge patterns found empirically: the
    same real camera/model with a genuinely different dateTaken (a real
    burst-shot signature, or occasionally a corrupted timestamp on an
    otherwise-identical photo -- either way, not provably safe to
    collapse automatically) and a real camera-make conflict (confirmed
    against one real example: two near-blank/white images that
    coincidentally hashed identically -- a genuine phash false positive,
    not explainable by EXIF differences at all). DISMISSED is set once a
    human reviews a NEEDS_REVIEW row via the (not-yet-built) frontend
    tool and confirms the two images are genuinely different photos."""
    STATUS_AUTO_MERGED = 'auto_merged'
    STATUS_NEEDS_REVIEW = 'needs_review'
    STATUS_DISMISSED = 'dismissed'
    STATUS_CHOICES = [
        (STATUS_AUTO_MERGED, 'Auto-merged'),
        (STATUS_NEEDS_REVIEW, 'Needs review'),
        (STATUS_DISMISSED, 'Dismissed (confirmed distinct)'),
    ]

    REASON_EXACT_METADATA = 'exact_metadata'
    REASON_STRIPPED_EXIF = 'stripped_exif'
    REASON_BURST_SIGNATURE = 'burst_signature'
    REASON_CAMERA_CONFLICT = 'camera_conflict'
    REASON_CHOICES = [
        (REASON_EXACT_METADATA, 'dateTaken + camera make/model all match exactly'),
        (REASON_STRIPPED_EXIF, 'One side is missing camera info (likely a re-export)'),
        (REASON_BURST_SIGNATURE, 'Same camera/model, but dateTaken differs'),
        (REASON_CAMERA_CONFLICT, 'Both sides have real, differing camera make'),
    ]

    # Always stored lo/hi (image_a_id < image_b_id), mirroring
    # SimilarImagePair.record()'s own canonicalization -- same reasoning:
    # the underlying SimilarImagePair can be rediscovered from either
    # direction, so this needs to be order-independent too.
    image_a = models.ForeignKey(ImageFile, on_delete=models.CASCADE, related_name='cross_collection_dup_as_a')
    image_b = models.ForeignKey(ImageFile, on_delete=models.CASCADE, related_name='cross_collection_dup_as_b')
    status = models.CharField(max_length=16, choices=STATUS_CHOICES)
    reason = models.CharField(max_length=16, choices=REASON_CHOICES)
    primary_image = models.ForeignKey(
        ImageFile, on_delete=models.SET_NULL, null=True, blank=True,
        related_name='cross_collection_dup_primary_of',
    )
    faces_matched = models.IntegerField(default=0)
    faces_transferred = models.IntegerField(default=0)
    faces_deleted = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=['image_a', 'image_b'], name='unique_cross_collection_image_duplicate')
        ]

    def __str__(self):
        return f"CrossCollectionImageDuplicate({self.image_a_id}, {self.image_b_id}, {self.status})"


