"""Does a video face's thumbnail show a clear face where its box is, and
if not, is there a clearer frame of the same subject nearby?

Audit item H6 (2026-12-22). The hourly re-encode used to fill LVFace for
video faces without looking at their geometry, and the fix command
(remediate_video_face_geometry) treated "has LVFace" as "already checked",
so it never saw any face the hourly job reached first. Video faces now
carry Face.video_geometry_status instead, and these helpers are the one
implementation of the check and the fix, used by:

  * video extraction (VideoFaceExtractor), to pick a clear thumbnail
    frame when a face is first saved rather than fixing it later;
  * the hourly sweep (FaceExtractor.reencode_missing_faces), for faces
    saved before this existed or re-boxed by another tool since;
  * remediate_video_face_geometry, the manual version of the sweep.

What a failing check turned out to mean (8,000-face sample, 2026-12-22):
about 10% of video faces fail, and they're not misplaced boxes but the
right subject in a weak frame -- back of the head, profile, looking down,
motion blur -- plus some junk detections. The search must not accept a
different person, so a candidate only counts if its box overlaps the old
one AND its thumbnail passes the same check. With that rule about a
quarter of failing faces have a clear frame within +/-1.5 s (FIXED); the
rest never face the camera there (UNRESOLVED). UNRESOLVED is a property
of the footage, not a failure, so it's recorded (and not retried) but not
alerted on; FAILED -- the video couldn't be read, the check timed out or
crashed -- is what raises an alert.
"""
import contextlib
import signal
import threading
from collections import Counter

import cv2
import numpy as np
from django.conf import settings
from django.db import transaction

from face_manager.models import Face
from face_manager.safe_save import face_snapshot, save_face_if_unchanged

# The clear-face check (same rule audit_video_face_geometry and the old
# remediate triage used): det_10g, at two input sizes (see
# load_check_detector), finds a face in the 200x200 thumbnail scoring at
# least CHECK_MIN_SCORE whose centre is in the middle CHECK_CENTER_FRACTION.
CHECK_MIN_SCORE = 0.5
CHECK_CENTER_FRACTION = 0.7
# A found frame's box must overlap the old box at least this much to count
# as the same subject (2026-12-22 trial: 98 of 100 fixes landed >= 0.3).
SAME_SUBJECT_MIN_IOU = 0.3
SEARCH_WINDOW_SECONDS = 1.5
SEARCH_MIN_SCORE = 0.5
# A face's thumbnail must lie within its own appearance span (first..last
# sampled appearance), give or take about one sampling interval (~0.33 s;
# between samples the person may still be there). Outside it, the same
# spot can hold a different group's face: on 2026-12-23 the sweep moved
# face 1333928 (seen 11.23-11.89 s) to 10.16 s, onto face 1333924's
# moment, making a new duplicate. 74 of 1,670 fixes had landed >= 0.7 s
# outside their span.
SPAN_SLACK_SECONDS = 0.5
# Every frame of the window is tried (closest first). Trying every 3rd was
# measured 2026-12-23: 18 of 100 found vs 26, for ~1 s less per face --
# decoding the window costs more than detecting in it.
PER_FACE_TIMEOUT_SECONDS = 60
# The hourly sweep only checks for now (user, 2026-12-23). Its moves were
# landing two groups from the same moment on one frame and box (two new
# duplicate sets that day), and the plan is to re-pin every older video
# face by re-running extraction instead of patching them one at a time.
# A face that fails the check is recorded UNRESOLVED without a search;
# remediate_video_face_geometry still searches when run by hand, and
# extraction still picks a clear frame for new faces.
SWEEP_SEARCHES = False

OK = Face.VideoGeometryStatus.OK
FIXED = Face.VideoGeometryStatus.FIXED
UNRESOLVED = Face.VideoGeometryStatus.UNRESOLVED
FAILED = Face.VideoGeometryStatus.FAILED
SKIPPED_CHANGED = 'skipped_changed'  # outcome only, never stored
# Checked faces the sweep still gives a missing LVFace-B embedding.
LVFACE_ELIGIBLE = [OK, FIXED, UNRESOLVED]

# What a fix rewrites, and what must not have changed underneath it
# (face_manager/safe_save.py, audit item H2).
GEOMETRY_SNAPSHOT_FIELDS = [
    'box_left', 'box_top', 'box_right', 'box_bottom', 'kps',
    'video_thumbnail_frame_seconds', 'face_thumbnail', 'video_geometry_status',
]

ALERT_SOURCE_NEW = 'face_manager.video_geometry'            # one per video, from extraction
ALERT_SOURCE_SWEEP = 'face_manager.video_geometry.sweep'    # one rolling summary, from the sweep
LIST_COMMAND = 'docker exec picasa_api python manage.py remediate_video_face_geometry --list failed'


class FaceCheckTimeout(Exception):
    pass


def _raise_timeout(signum, frame):
    raise FaceCheckTimeout()


@contextlib.contextmanager
def face_timeout(seconds):
    """Raises FaceCheckTimeout if the block runs longer than `seconds`
    (SIGALRM; a hang inside one C call isn't interrupted until it returns).
    None/0 means no limit. Off the main thread, where signals can't be
    used, it runs without a limit rather than failing every face."""
    if not seconds or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def thumbnail_has_clear_face(thumb_bgr, check_det):
    if thumb_bgr is None:
        return False
    h, w = thumb_bgr.shape[:2]
    bboxes, _ = check_det.detect(thumb_bgr, max_num=0, metric='default')
    lo, hi = (1 - CHECK_CENTER_FRACTION) / 2, (1 + CHECK_CENTER_FRACTION) / 2
    for l, t, r, b, score in np.asarray(bboxes)[:, :5]:
        if score >= CHECK_MIN_SCORE and lo * w <= (l + r) / 2 <= hi * w and lo * h <= (t + b) / 2 <= hi * h:
            return True
    return False


def as_saved(thumb_bgr):
    """The thumbnail after the JPEG round trip it gets when written, so a
    check at creation sees what a later check reads back from disk."""
    ok, buf = cv2.imencode('.jpg', thumb_bgr)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else None


def frame_thumbnail_is_clear(frame, box, check_det):
    """Would the thumbnail cut from `frame` around `box` pass the check?"""
    from video_face_pipeline import VideoFaceExtractor
    return thumbnail_has_clear_face(as_saved(VideoFaceExtractor._square_thumbnail(frame, box)), check_det)


def span_window(first, last):
    """(lo, hi) a face's thumbnail must lie in, or None if unknown."""
    if first is None or last is None:
        return None
    return first - SPAN_SLACK_SECONDS, last + SPAN_SLACK_SECONDS


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_subject_and_clear(old_box, check_det):
    """The `accept` test for locate_confident_face_near_timestamp()."""
    def accept(frame, box, kps, score):
        return box_iou(box, old_box) >= SAME_SUBJECT_MIN_IOU and frame_thumbnail_is_clear(frame, box, check_det)
    return accept


def find_clear_frame(video, target_seconds, old_box, models, probe, time_range=None):
    """Searches +/-SEARCH_WINDOW_SECONDS around target_seconds (closest
    first) for a frame where the same subject is clear. `models` needs
    det_model (search) and check_det_model (check); `probe` is
    ffprobe_info()'s tuple for the video; `time_range` limits the search
    to the face's own appearance span (span_window). Returns (frame, box,
    kps, det_score, frame_seconds) or None. Raises on a read/decode
    failure."""
    from video_face_pipeline import locate_confident_face_near_timestamp
    width, height, avg_fps, probed_field_order, rotation, color_transfer, sar_scale_width = probe
    field_order = video.field_order if video.field_order is not None else probed_field_order
    return locate_confident_face_near_timestamp(
        video.filename, target_seconds, field_order, rotation, tuple(old_box),
        models.det_model, SEARCH_MIN_SCORE, window_seconds=SEARCH_WINDOW_SECONDS,
        color_transfer=color_transfer, sar_scale_width=sar_scale_width,
        avg_fps=avg_fps, width=width, height=height,
        accept=same_subject_and_clear(old_box, models.check_det_model), time_range=time_range,
    )


def load_check_detector():
    """det_10g run at two input sizes (128 and 640: FaceAnalysis.prepare()'s
    default in this codebase), for the thumbnail check. The face fills most
    of a 200px thumbnail, and at 640 alone det_10g misses many of those:
    measured 2026-12-23, 22 of 42 faces the 640-only check called unresolved
    pass at both sizes. (VideoFaceExtractor.det10g_model stays 640-only: it
    redetects in crops of full frames, where faces are small.)"""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'], allowed_modules=['detection'])
    app.prepare(ctx_id=-1)
    return app.models['detection']


def load_geometry_models():
    """Just the detectors the check/fix need (the sweep doesn't load a whole
    VideoFaceExtractor, which also loads recognition and facenet). Built on
    the extractor class so _set_face_box_and_thumbnail() works."""
    import video_face_pipeline as vfp
    holder = object.__new__(vfp.VideoFaceExtractor)
    holder._written_thumbnail_names = None
    holder.det_model = vfp.VideoFaceExtractor._load_det500m_with_fallback()
    holder.det_model.prepare(ctx_id=-1, det_size=(640, 640))
    holder.check_det_model = load_check_detector()
    return holder


def _probe(video, ffprobe_cache):
    from video_face_pipeline import ffprobe_info
    if video.id not in ffprobe_cache:
        try:
            ffprobe_cache[video.id] = ffprobe_info(video.filename)
        except Exception as e:
            ffprobe_cache[video.id] = e
    probed = ffprobe_cache[video.id]
    if isinstance(probed, Exception):
        raise probed
    return probed


def _set_status_if_unchanged(face, status, snapshot):
    """Status-only write, skipped if the face's geometry or status changed
    (or it was deleted) since `snapshot` was taken."""
    match = {k: snapshot[k] for k in ('box_left', 'box_top', 'box_right', 'box_bottom',
                                      'video_thumbnail_frame_seconds', 'video_geometry_status')}
    match['face_thumbnail'] = snapshot['face_thumbnail'] or ''
    updated = Face.objects.filter(pk=face.pk, **match).update(video_geometry_status=status)
    if updated:
        face.video_geometry_status = status
    return bool(updated)


def check_and_fix_video_face(face, models, ffprobe_cache, lvface_sizes=('B',), dry_run=False,
                             search=True):
    """Checks one video face and, if its thumbnail isn't clear, moves it to
    a clear frame of the same subject. Returns (outcome, detail): outcome
    is OK, FIXED, UNRESOLVED, FAILED or SKIPPED_CHANGED. With search=False
    it only checks: a face that fails is UNRESOLVED, and nothing is moved.

    A thumbnail outside the face's own appearance span (span_window)
    doesn't count as OK even if it's clear: the same spot can hold another
    group's face then. The search stays inside the span.

    A fix rewrites box/kps/det_score/thumbnail/timestamp and recomputes
    the requested LVFace sizes from the new frame. face_encoding_512 is
    left alone: it's the average over the whole group's frames, a better
    identity signal than any one frame. An OK face's missing LVFace is the
    caller's job (the sweep's existing LVFace path)."""
    import lvface
    from video_face_pipeline import BOX_AND_THUMBNAIL_FIELDS, decode_face_thumbnail

    snapshot = face_snapshot(face, GEOMETRY_SNAPSHOT_FIELDS)
    window = span_window(face.video_first_timestamp_seconds, face.video_last_timestamp_seconds)
    ts = face.video_thumbnail_frame_seconds
    in_span = window is None or ts is None or window[0] <= ts <= window[1]
    thumb = decode_face_thumbnail(face) if face.face_thumbnail else None
    if in_span and thumb is not None and thumbnail_has_clear_face(thumb, models.check_det_model):
        if dry_run or _set_status_if_unchanged(face, OK, snapshot):
            return OK, None
        return SKIPPED_CHANGED, None

    def give_up(status, detail):
        if dry_run or _set_status_if_unchanged(face, status, snapshot):
            return status, detail
        return SKIPPED_CHANGED, None

    if face.video_thumbnail_frame_seconds is None:
        return give_up(FAILED, 'no thumbnail timestamp to search around')
    if not search:
        return give_up(UNRESOLVED, 'not searched')
    video = face.source_video_file
    old_box = (face.box_left, face.box_top, face.box_right, face.box_bottom)
    try:
        # Centred on the nearest point of the face's own span, so a
        # thumbnail that drifted outside it is searched for inside it.
        target = ts if window is None else min(max(ts, window[0]), window[1])
        found = find_clear_frame(video, target, old_box, models,
                                 _probe(video, ffprobe_cache), time_range=window)
    except FaceCheckTimeout:
        raise
    except Exception as e:
        return give_up(FAILED, f'{type(e).__name__}: {e}')
    if found is None:
        return give_up(UNRESOLVED, None)

    frame, box, kps, det_score, frame_seconds = found
    embeddings = {}
    for size in lvface_sizes:
        try:
            emb = lvface.embed_from_image_array(frame, kps, input_is_bgr=True, size=size)
        except Exception as e:
            settings.LOGGER.warning(f"video_geometry: LVFace-{size} failed for face {face.id}: {e}")
            continue
        if emb is not None:
            embeddings[f'face_encoding_lvface_{size.lower()}'] = emb
    if dry_run:
        return FIXED, None

    def write_box_and_thumbnail():
        replaced = models._set_face_box_and_thumbnail(
            face, frame, box, kps, timestamp_seconds=frame_seconds, det_score=det_score,
            delete_replaced_thumbnail=False,
        )
        face.video_geometry_status = FIXED
        if isinstance(replaced, str):
            transaction.on_commit(lambda path=replaced: _remove_quietly(path))

    for field, emb in embeddings.items():
        face.set_embedding(field, emb.tolist())
    if save_face_if_unchanged(face, snapshot, BOX_AND_THUMBNAIL_FIELDS + list(embeddings),
                              before_save=write_box_and_thumbnail):
        return FIXED, None
    return SKIPPED_CHANGED, None


def mark_failed(face, detail):
    """For a check that timed out: FAILED, unless the face changed meanwhile."""
    Face.objects.filter(pk=face.pk, video_geometry_status=face.video_geometry_status) \
        .update(video_geometry_status=FAILED)
    face.video_geometry_status = FAILED
    return FAILED, detail


def _remove_quietly(path):
    import os
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

def flagged_faces(status=FAILED):
    """Video faces with this status that no one has decided on yet --
    naming or ignoring a face takes it off the list, since someone has
    looked at it."""
    return Face.objects.filter(
        source_video_file__isnull=False,
        video_geometry_status=status,
        declared_name__person_name=settings.BLANK_FACE_NAME,
    )


def alert_new_video_faces(video, face_ids):
    """One alert per video, from extraction, for new faces whose video
    couldn't be searched for a clear thumbnail frame. Linked to the video
    like extraction failures are."""
    from common.error_log import log_error
    if not face_ids:
        return
    ids = ', '.join(str(i) for i in face_ids[:50])
    log_error(
        ALERT_SOURCE_NEW,
        f"{video.filename}: couldn't search the video for a clear thumbnail frame for "
        f"{len(face_ids)} new face(s), so they kept their first pick. The server log has the "
        f"error. Retry with: docker exec picasa_api python manage.py remediate_video_face_geometry "
        f"--recheck-status failed --video-ids {video.id}. Faces: {ids}.",
        related_video_id=video.id,
    )


def refresh_alerts(newly_flagged=0):
    """Run after each sweep. Dismisses per-video alerts whose faces have
    all been dealt with; keeps one rolling summary alert for FAILED faces
    not covered by a per-video alert -- updated in place, dismissed once
    none are left, and only (re)raised when this run flagged new faces, so
    dismissing it quiets it until something new turns up."""
    from common.error_log import log_error
    from common.models import ApplicationError
    from django.utils import timezone

    per_video = Counter(flagged_faces().values_list('source_video_file_id', flat=True))
    covered = set()
    for alert in ApplicationError.objects.filter(source=ALERT_SOURCE_NEW, dismissed=False):
        if per_video.get(alert.related_video_id, 0) == 0:
            ApplicationError.objects.filter(pk=alert.pk).update(dismissed=True, dismissed_at=timezone.now())
        else:
            covered.add(alert.related_video_id)

    rest = {vid: n for vid, n in per_video.items() if vid not in covered}
    n_faces, n_videos = sum(rest.values()), len(rest)
    message = (
        f"The hourly video face check failed for {n_faces} face(s) in {n_videos} video(s): the "
        f"video couldn't be read, or the check timed out or crashed (the server log has each "
        f"error). They keep their current thumbnail. List them with: {LIST_COMMAND} -- retry with "
        f"--recheck-status failed once the cause is fixed."
    )
    summary = ApplicationError.objects.filter(source=ALERT_SOURCE_SWEEP, dismissed=False).first()
    if summary is not None:
        if n_faces == 0:
            ApplicationError.objects.filter(pk=summary.pk).update(dismissed=True, dismissed_at=timezone.now())
        elif summary.message != message:
            ApplicationError.objects.filter(pk=summary.pk).update(message=message)
    elif newly_flagged and n_faces:
        log_error(ALERT_SOURCE_SWEEP, message)
