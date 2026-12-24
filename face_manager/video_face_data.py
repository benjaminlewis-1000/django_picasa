"""Saved face-pipeline data, one folder per video (added 2026-12-23 for the
video face re-pin).

The expensive part of video face extraction (decode, detect, track,
redetect, embed) is saved per video so grouping and applying the result to
the existing Face rows can be re-run without decoding the video again.

Layout, under settings.FACE_PIPELINE_DATA_ROOT (host side: the backups
folder, which the host sends offsite nightly; not served by Apache):

    a/12/a12949.../        first hex char / next two / the folder's uuid
        meta.json          version, video id/content hash/filename, fps, ...
        tracks.npz         numeric arrays only (loaded with allow_pickle=False)
        crops.npz          JPEG bytes of each saved face crop, concatenated,
                           plus their offsets -- its own file so the crops can
                           be dropped later without touching the rest

VideoFile.face_data_dir holds the path relative to the root. Order of a
save: the folder is written as <uuid>.tmp and renamed when complete, then
the video is pointed at it, then the folder it pointed at before (if any)
is removed. A crash at any step leaves the video pointing at a complete
folder or at nothing -- never at a partial one.
"""
import json
import os
import re
import shutil
import uuid

import numpy as np
from django.conf import settings
from django.utils import timezone

# Bump by hand when what gets saved changes (not a source hash: computing
# this is expensive, and most code edits don't change the saved content).
FACE_DATA_VERSION = '1'

_REL_DIR_RE = re.compile(r'^([0-9a-f])/([0-9a-f]{2})/(\1\2[0-9a-f]{29})$')


class FaceDataRootMissing(RuntimeError):
    pass


def _root():
    root = settings.FACE_PIPELINE_DATA_ROOT
    if not os.path.isdir(root):
        # Never create the root: inside the container a missing root means
        # the folder isn't mounted, and anything written would be lost
        # with the container.
        raise FaceDataRootMissing(
            f'FACE_PIPELINE_DATA_ROOT {root!r} does not exist -- is the folder mounted?')
    return os.path.realpath(root)


def new_rel_dir():
    u = uuid.uuid4().hex
    return f'{u[0]}/{u[1:3]}/{u}'


def folder_path(rel_dir):
    """Absolute folder for a stored relative path. Refuses anything that
    isn't exactly <c>/<cc>/<32 hex uuid> with matching nesting."""
    if not isinstance(rel_dir, str) or not _REL_DIR_RE.match(rel_dir):
        raise ValueError(f'not a face data folder path: {rel_dir!r}')
    return os.path.join(_root(), *rel_dir.split('/'))


def _chown(path):
    uid = getattr(settings, 'UPLOAD_FILE_OWNER_UID', None)
    gid = getattr(settings, 'UPLOAD_FILE_OWNER_GID', None)
    if uid is None or gid is None:
        return
    try:
        os.chown(path, uid, gid)
    except OSError:
        pass


def _makedirs_owned(path):
    root = _root()
    cur = root
    for part in os.path.relpath(path, root).split(os.sep):
        cur = os.path.join(cur, part)
        if not os.path.isdir(cur):
            os.makedirs(cur, exist_ok=True)
            _chown(cur)


def _write_npz(path, arrays):
    with open(path, 'wb') as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())


def save_video_face_data(video_obj, meta, arrays, crops):
    """Write a complete folder for video_obj and point the video at it.

    meta: JSON-serializable dict (version/video fields are added here).
    arrays: dict name -> numpy array; numeric only (no object arrays).
    crops: list of bytes (JPEG-encoded face crops).
    Returns the new relative folder, or None if the video row was deleted
    meanwhile (the folder is removed again)."""
    from filepopulator.models import VideoFile

    for name, arr in arrays.items():
        if np.asarray(arr).dtype == object:
            raise ValueError(f'array {name!r} has dtype object; only numeric arrays are saved')

    rel = new_rel_dir()
    final = folder_path(rel)
    tmp = final + '.tmp'
    _makedirs_owned(os.path.dirname(final))
    os.mkdir(tmp)
    try:
        _write_npz(os.path.join(tmp, 'tracks.npz'), arrays)
        lengths = np.array([len(c) for c in crops], dtype=np.int64)
        _write_npz(os.path.join(tmp, 'crops.npz'), {
            'data': np.frombuffer(b''.join(crops), dtype=np.uint8),
            'offsets': np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        })
        full_meta = dict(meta)
        full_meta.update(
            version=FACE_DATA_VERSION, video_id=video_obj.id,
            content_hash=video_obj.content_hash, filename=video_obj.filename,
            saved_at=timezone.now().isoformat(), n_crops=len(crops),
        )
        with open(os.path.join(tmp, 'meta.json'), 'w') as fh:
            json.dump(full_meta, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        for name in os.listdir(tmp):
            _chown(os.path.join(tmp, name))
        _chown(tmp)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    try:
        old = (VideoFile.objects.filter(pk=video_obj.pk)
               .values_list('face_data_dir', flat=True).first())
        updated = VideoFile.objects.filter(pk=video_obj.pk).update(
            face_data_dir=rel, face_data_version=FACE_DATA_VERSION)
    except BaseException:
        remove_video_face_data_dir(rel)
        raise
    if not updated:
        remove_video_face_data_dir(rel)
        return None
    video_obj.face_data_dir = rel
    video_obj.face_data_version = FACE_DATA_VERSION
    if old and old != rel:
        remove_video_face_data_dir(old)
    return rel


def load_video_face_data(video_obj, with_crops=False):
    """The saved data for video_obj: dict(meta=..., arrays=..., crops=...)
    (crops None unless with_crops), or None if nothing is saved. Raises
    FileNotFoundError if the video points at a folder that's gone."""
    rel = video_obj.face_data_dir
    if not rel:
        return None
    path = folder_path(rel)
    with open(os.path.join(path, 'meta.json')) as fh:
        meta = json.load(fh)
    with np.load(os.path.join(path, 'tracks.npz'), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    crops = None
    if with_crops:
        with np.load(os.path.join(path, 'crops.npz'), allow_pickle=False) as z:
            data, offsets = z['data'], z['offsets']
        crops = [data[offsets[i]:offsets[i + 1]].tobytes() for i in range(len(offsets) - 1)]
    return {'meta': meta, 'arrays': arrays, 'crops': crops}


def remove_video_face_data_dir(rel_dir):
    """Remove one video's folder (and its now-empty parent folders).
    Silently ignores a path that isn't a valid folder path or is gone."""
    try:
        path = folder_path(rel_dir)
    except (ValueError, FaceDataRootMissing):
        return
    shutil.rmtree(path, ignore_errors=True)
    for parent in (os.path.dirname(path), os.path.dirname(os.path.dirname(path))):
        try:
            os.rmdir(parent)
        except OSError:
            break
