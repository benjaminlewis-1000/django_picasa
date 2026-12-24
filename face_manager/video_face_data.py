"""Saved face-pipeline data, one file per video (added 2026-12-23 for the
video face re-pin).

The expensive part of video face extraction (decode, detect, track,
redetect, embed, check, search) is saved per video so grouping and
applying the result to the Face rows can be re-run without decoding the
video again.

Layout, under settings.FACE_PIPELINE_DATA_ROOT (host side: the backups
folder, which the host sends offsite nightly; not served by Apache):

    b3/b3c1....npz        named after the video's content_hash (MD5 of its bytes)

One level of 256 folders: ~10k videos is ~40 files per folder, and the
offsite remote (OpenDrive) lists each folder separately every night, so
fewer folders keeps the nightly sync short. No pointer is stored: the
path follows from the content hash, and the compute output is a function
of the video's bytes, so rows that share a hash (copies of one video)
share one file.

Each file is a plain .npz (numeric and string arrays only, loaded with
allow_pickle=False) holding the caller's arrays plus:

    __meta__           JSON string: version, status, video id/filename, ...
    __crops_data__     JPEG bytes of every saved face crop, concatenated
    __crops_offsets__  where each crop starts/ends in __crops_data__

A save writes <name>.tmp<pid> and renames it over the old file (atomic),
then sets VideoFile.face_data_version on every row with that hash.
"""
import json
import os
import re

import numpy as np
from django.conf import settings
from django.utils import timezone

# Bump by hand when what gets saved changes -- that means recomputing every
# video (~2 weeks). test_video_face_data pins a fingerprint of the compute
# code, so a change to it can't land without either bumping this or
# re-pinning (when the change can't affect the saved output).
FACE_DATA_VERSION = '1'

_HASH_RE = re.compile(r'^[0-9a-f]{32}$')
_RESERVED = ('__meta__', '__crops_data__', '__crops_offsets__')

STATUS_OK = 'ok'
STATUS_FAILED = 'failed'


class FaceDataRootMissing(RuntimeError):
    pass


class ComputeEnvironmentError(RuntimeError):
    """Something every video would hit (e.g. the LVFace model missing):
    the video isn't saved or marked failed; the run stops with an alert."""


def _root():
    root = settings.FACE_PIPELINE_DATA_ROOT
    if not os.path.isdir(root):
        # Never create the root: inside the container a missing root means
        # the folder isn't mounted, and anything written would be lost
        # with the container.
        raise FaceDataRootMissing(
            f'FACE_PIPELINE_DATA_ROOT {root!r} does not exist -- is the folder mounted?')
    return os.path.realpath(root)


def data_rel_path(content_hash):
    """'b3/b3c1...npz' for a 32-hex content hash; refuses anything else."""
    if not isinstance(content_hash, str) or not _HASH_RE.match(content_hash):
        raise ValueError(f'not a content hash: {content_hash!r}')
    return f'{content_hash[:2]}/{content_hash}.npz'


def data_path(content_hash):
    return os.path.join(_root(), *data_rel_path(content_hash).split('/'))


def _chown(path):
    # The container's umask is 0, so set modes explicitly (not world-writable).
    try:
        os.chmod(path, 0o755 if os.path.isdir(path) else 0o644)
    except OSError:
        pass
    uid = getattr(settings, 'UPLOAD_FILE_OWNER_UID', None)
    gid = getattr(settings, 'UPLOAD_FILE_OWNER_GID', None)
    if uid is None or gid is None:
        return
    try:
        os.chown(path, uid, gid)
    except OSError:
        pass


def save_video_face_data(video_obj, meta, arrays, crops, status=STATUS_OK):
    """Write video_obj's file (replacing any previous one) and mark every
    row with its content hash as computed at FACE_DATA_VERSION.

    meta: JSON-serializable dict (version/status/video fields are added).
    arrays: dict name -> numpy array; numeric or string only.
    crops: list of bytes (JPEG-encoded face crops).
    status: STATUS_OK, or STATUS_FAILED for a video that couldn't be
    computed (meta should say why) -- recorded so it isn't retried every
    run. Returns the absolute path written."""
    from filepopulator.models import VideoFile

    out = {}
    for name, arr in arrays.items():
        if name in _RESERVED:
            raise ValueError(f'array name {name!r} is reserved')
        arr = np.asarray(arr)
        if arr.dtype == object:
            raise ValueError(f'array {name!r} has dtype object; only numeric/string arrays are saved')
        out[name] = arr
    full_meta = dict(meta)
    full_meta.update(
        version=FACE_DATA_VERSION, status=status, video_id=video_obj.id,
        content_hash=video_obj.content_hash, filename=video_obj.filename,
        saved_at=timezone.now().isoformat(), n_crops=len(crops),
    )
    lengths = np.array([len(c) for c in crops], dtype=np.int64)
    out['__meta__'] = np.array(json.dumps(full_meta))
    out['__crops_data__'] = np.frombuffer(b''.join(crops), dtype=np.uint8)
    out['__crops_offsets__'] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    final = data_path(video_obj.content_hash)
    folder = os.path.dirname(final)
    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
        _chown(folder)
    # A temp file left by a worker killed mid-write (only the extraction
    # task writes these, under its lock, so none is in use now).
    for name in os.listdir(folder):
        if name.startswith(os.path.basename(final) + '.tmp'):
            try:
                os.remove(os.path.join(folder, name))
            except FileNotFoundError:
                pass
    tmp = f'{final}.tmp{os.getpid()}'
    try:
        with open(tmp, 'wb') as fh:
            np.savez(fh, **out)
            fh.flush()
            os.fsync(fh.fileno())
        _chown(tmp)
        os.replace(tmp, final)
    except BaseException:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        raise

    VideoFile.objects.filter(content_hash=video_obj.content_hash).update(
        face_data_version=FACE_DATA_VERSION)
    video_obj.face_data_version = FACE_DATA_VERSION
    return final


def load_video_face_data(video_obj, with_crops=False):
    """The saved data for video_obj: dict(meta=..., arrays=..., crops=...)
    (crops None unless with_crops), or None if nothing is saved yet.
    Raises FileNotFoundError if the row says it's computed but the file is
    gone."""
    if not video_obj.face_data_version:
        return None
    with np.load(data_path(video_obj.content_hash), allow_pickle=False) as z:
        meta = json.loads(str(z['__meta__']))
        arrays = {k: z[k] for k in z.files if k not in _RESERVED}
        crops = None
        if with_crops:
            data, offsets = z['__crops_data__'], z['__crops_offsets__']
            crops = [data[offsets[i]:offsets[i + 1]].tobytes() for i in range(len(offsets) - 1)]
    return {'meta': meta, 'arrays': arrays, 'crops': crops}


MAX_MISSING_TO_RESET = 50


def reset_missing_face_data():
    """Rows marked computed whose file is gone (deleted by hand, or the
    video's bytes changed so its content hash -- the file name -- did) go
    back in the compute queue. More than MAX_MISSING_TO_RESET missing at
    once looks like a storage problem rather than stale data, so nothing is
    reset and an ApplicationError says so. Returns the number reset."""
    from common.error_log import log_error
    from filepopulator.models import VideoFile
    _root()
    missing = []
    for pk, h in VideoFile.objects.exclude(face_data_version=None).values_list('pk', 'content_hash'):
        try:
            if not os.path.exists(data_path(h)):
                missing.append(pk)
        except ValueError:
            missing.append(pk)
    if not missing:
        return 0
    if len(missing) > MAX_MISSING_TO_RESET:
        log_error(
            'face_manager.video_face_data.missing',
            f'{len(missing)} videos are marked as having saved face data but their files are '
            f'missing from {settings.FACE_PIPELINE_DATA_ROOT}; not resetting them automatically '
            f'(that would recompute them all). Check the folder/mount; to recompute them anyway, '
            f'set face_data_version=NULL on those rows.',
        )
        return 0
    VideoFile.objects.filter(pk__in=missing).update(face_data_version=None)
    settings.LOGGER.warning(f'video face data: {len(missing)} saved file(s) missing, queued for '
                            f'recompute: video ids {missing}')
    return len(missing)


def remove_video_face_data(video_obj):
    """Remove video_obj's file, unless another row still has the same
    content hash (a copy of the same video). Called from VideoFile.delete()
    before the row goes, so the row itself is excluded."""
    from filepopulator.models import VideoFile
    h = video_obj.content_hash
    if not h or VideoFile.objects.filter(content_hash=h).exclude(pk=video_obj.pk).exists():
        return
    try:
        path = data_path(h)
    except (ValueError, FaceDataRootMissing):
        return
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    try:
        os.rmdir(os.path.dirname(path))
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Version tracking. The compute stage is expensive, so nothing recomputes
# automatically: these fingerprints only make a change visible.
#
#   code: a hash of exactly the code the compute stage runs (functions +
#     settings). PINNED_COMPUTE_CODE_FINGERPRINT holds the value
#     FACE_DATA_VERSION was computed with; a fast test fails when they
#     differ, so a change forces a decision: bump FACE_DATA_VERSION
#     (recompute everything) or re-pin (the change can't affect output).
#   environment: model files and library/ffmpeg versions, which an image
#     rebuild can change without any code change. Recorded in every saved
#     file; the extraction task raises one ApplicationError when it differs
#     from the last run's (environment.json in the data root).
# ---------------------------------------------------------------------------

PINNED_COMPUTE_CODE_FINGERPRINT = '0f1a02c6992420da'


def _compute_code_parts():
    import inspect
    import lvface
    import video_face_pipeline as vfp
    from face_manager import video_geometry as vg
    ext = vfp.VideoFaceExtractor
    functions = [
        vfp.ffprobe_info, vfp.build_vf_filter, vfp.is_hdr_transfer, vfp.ffmpeg_frame_iterator,
        vfp.sample_stride, vfp.grow_box, vfp._iou_track, vfp._best_overlapping_candidate,
        vfp._filter_short_tracks, vfp.locate_confident_face_near_timestamp,
        vfp._locate_confident_face_near_timestamp_ffmpeg, vfp._nearest_confident_detection,
        vfp._frame_seconds,
        ext.__init__, ext._load_det500m_with_fallback, ext._detect_and_track,
        ext._pool_representative_frames, ext._redetect_in_crop, ext._redetect_full_frame_nearest,
        ext._encode_insightface, ext._encode_facenet, ext._square_thumbnail,
        ext.compute_video_face_data, ext.thumbnail_order,
        vg.frame_thumbnail_is_clear, vg.thumbnail_has_clear_face, vg.as_saved,
        vg.find_clear_frame, vg.same_subject_and_clear, vg.span_window, vg.box_iou,
        vg.load_check_detector,
        lvface.embed_from_image_array,
    ]
    constants = {
        'vfp': {n: getattr(vfp, n) for n in (
            'IOU_THRESH', 'BOX_GROW_PCT', 'MAX_GAP_SAMPLES', 'STRIDE_DIVISOR',
            'N_BEST_FRAMES_PER_TRACK', 'MIN_TRACK_LEN_SAMPLES', 'ABSURD_SINGLETON_TRACK_COUNT',
            'REDETECT_PAD_PCT', 'REDETECT_MIN_SCORE', 'REDETECT_MIN_TRACK_IOU',
            'FACENET_INPUT_SIZE', 'SEARCH_NOT_NEEDED', 'SEARCH_FOUND', 'SEARCH_NOT_FOUND',
            'SEARCH_FAILED')},
        'vg': {n: getattr(vg, n) for n in (
            'CHECK_MIN_SCORE', 'CHECK_CENTER_FRACTION', 'SAME_SUBJECT_MIN_IOU',
            'SEARCH_WINDOW_SECONDS', 'SEARCH_MIN_SCORE', 'SPAN_SLACK_SECONDS')},
        'lvface': dict(lvface.LVFACE_MODEL_PATHS),
    }
    sources = [f'{f.__module__}.{f.__qualname__}\n{inspect.getsource(f)}' for f in functions]
    return sources, constants


def compute_code_fingerprint():
    import hashlib
    sources, constants = _compute_code_parts()
    h = hashlib.sha256()
    for s in sources:
        h.update(s.encode())
    h.update(json.dumps(constants, sort_keys=True, default=repr).encode())
    return h.hexdigest()[:16]


_process_fingerprint = None


def process_code_fingerprint():
    """compute_code_fingerprint() of the code this process loaded, taken
    once (code doesn't change within a process) -- what each saved file
    records."""
    global _process_fingerprint
    if _process_fingerprint is None:
        _process_fingerprint = compute_code_fingerprint()
    return _process_fingerprint


_file_hash_cache = {}


def _file_sha256(path):
    import hashlib
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_size, st.st_mtime)
    if key not in _file_hash_cache:
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        _file_hash_cache[key] = h.hexdigest()[:16]
    return _file_hash_cache[key]


def environment_fingerprint(extractor):
    """Model files and library/ffmpeg versions the compute stage ran with."""
    import subprocess
    from importlib import metadata
    import lvface
    models = {}
    for name, model in (('det_500m', getattr(extractor, 'det_model', None)),
                        ('det_10g', getattr(extractor, 'det10g_model', None)),
                        ('recognition', getattr(extractor, 'rec_model', None)),
                        ('check_det', getattr(extractor, 'check_det_model', None))):
        path = getattr(model, 'model_file', None)
        models[name] = {'file': os.path.basename(path), 'sha256': _file_sha256(path)} if path else None
    try:
        # facenet_pytorch keeps its weights under <torch home>/checkpoints
        # (TORCH_HOME=/models/torch_home in the container), not the hub dir.
        import torch.hub
        fn_path = os.path.join(torch.hub._get_torch_home(), 'checkpoints', '20180402-114759-vggface2.pt')
    except Exception:
        fn_path = None
    models['facenet'] = {'file': os.path.basename(fn_path), 'sha256': _file_sha256(fn_path)} if fn_path else None
    lv = lvface.LVFACE_MODEL_PATHS['B']
    models['lvface_b'] = {'file': os.path.basename(lv), 'sha256': _file_sha256(lv)}
    libraries = {}
    for dist in ('onnxruntime', 'insightface', 'torch', 'torchvision', 'facenet-pytorch',
                 'opencv-python', 'opencv-python-headless', 'av', 'numpy', 'scipy', 'scikit-learn'):
        try:
            libraries[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    try:
        ffmpeg = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True,
                                timeout=30).stdout.splitlines()[0]
    except Exception:
        ffmpeg = None
    return {'models': models, 'libraries': libraries, 'ffmpeg': ffmpeg}


def environment_changes(old, new):
    """Human-readable differences between two environment fingerprints."""
    out = []
    for section in ('models', 'libraries'):
        a, b = (old or {}).get(section) or {}, (new or {}).get(section) or {}
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append(f'{section}.{k}: {a.get(k)} -> {b.get(k)}')
    if (old or {}).get('ffmpeg') != (new or {}).get('ffmpeg'):
        out.append(f"ffmpeg: {(old or {}).get('ffmpeg')} -> {(new or {}).get('ffmpeg')}")
    return out


def check_environment(extractor):
    """Compare this run's environment with the last run's (environment.json
    in the data root), raise one ApplicationError naming what changed, and
    record this run's. Returns this run's fingerprint."""
    from common.error_log import log_error
    env = environment_fingerprint(extractor)
    path = os.path.join(_root(), 'environment.json')
    try:
        with open(path) as fh:
            previous = json.load(fh)
    except (FileNotFoundError, ValueError):
        previous = None
    if previous is not None:
        changes = environment_changes(previous, env)
        if changes:
            log_error(
                'face_manager.video_face_data.environment',
                'The video face compute environment changed since the last run (saved data '
                f'is version {FACE_DATA_VERSION}; decide whether this needs a recompute): '
                + '; '.join(changes),
            )
    if previous != env:
        tmp = f'{path}.tmp{os.getpid()}'
        with open(tmp, 'w') as fh:
            json.dump(env, fh, indent=1, sort_keys=True)
        _chown(tmp)
        os.replace(tmp, path)
    return env
