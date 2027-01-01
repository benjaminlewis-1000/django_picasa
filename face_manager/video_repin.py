"""Making a video's Face rows from its saved face data -- the video face
re-pin's apply stage (2027-01-01), and the last step of the video face
pipeline for every video (VideoFaceExtractor.extract_video).

The compute stage (video_face_data.py) saves each video's tracks, their
best frames' embeddings and thumbnail crops. This groups the tracks the
same way extraction always has, then reconciles the groups with the
faces the video already has (none, for a new video):

  - Each existing face is matched to at most one group: the group whose
    tracked box overlaps the face's box (IoU >= MATCH_MIN_IOU) near the
    face's thumbnail time (within NEAR_SECONDS, else FAR_SECONDS), or,
    failing that, the group overlapping the face in time whose embedding
    is most like the face's (>= MATCH_MIN_SIMILARITY).
  - A box match whose embeddings agree (either model >= MATCH_MIN_
    SIMILARITY), or a near box match with no embedding to compare, or an
    embedding match, is a STRONG match. A box match whose embeddings
    disagree, or a far one with nothing to compare, is WEAK.
  - A group's label comes from its matched faces' declared names;
    unassigned faces don't count. One label -> the group takes it (a name
    plus unassigned copies resolves to the name; verified if any copy with
    that name was). Two or more different labels (two names, a name and
    an ignore, two ignore kinds) -> a conflict: the group goes back to
    unassigned for review in the usual places. A label carried only by a
    weak match counts for an ignore label but not for a name (the box
    match alone isn't enough to put a name on a group) -- that's a
    conflict too.
  - The group keeps one of its matched faces (the one with its label,
    verified first, then the oldest) and the rest are deleted. The kept
    face gets the group's geometry, timestamps, embeddings and thumbnail.
    A group with no matched face becomes a new unassigned face.
  - Faces no group matched are left as they are.

Unassigned faces (new, kept, or reset by a conflict) have their
suggestions cleared, so the hourly classifier (face_manager.assign_faces,
which takes unassigned faces with no suggestion) proposes someone. The
people whose faces changed are marked for the classifier's gallery cache
(gallery_changes.py).

One transaction per video, with the video's faces locked while it's
planned and written, so an edit made in the frontend meanwhile is either
seen or waits. Thumbnails come from the saved crops; nothing is decoded.
Applying a video twice changes nothing the second time: its faces then
match their own groups exactly.
"""
import os
from collections import Counter

import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import connection, transaction

from common.error_log import log_error
from face_manager import gallery_changes, video_face_data, video_geometry
from face_manager.models import Face, Person
from face_manager.video_timeout import VideoProcessingTimeout
from filepopulator.models import VideoFile

NEAR_SECONDS = 0.5
FAR_SECONDS = 1.6
MATCH_MIN_IOU = 0.3
MATCH_MIN_SIMILARITY = 0.5
LOCK_TIMEOUT = '10s'

STRONG = 'strong'
WEAK = 'weak'

# Outcomes per group, as counted in apply_video_face_data()'s result.
NEW = 'new'
NAMED = 'named'
IGNORE = 'ignore'
UNASSIGNED = 'unassigned'
CONFLICT = 'conflict'

# Confirmed-ignore faces keep no insightface embedding (models.
# clear_confirmed_ignore_face_encodings()).
NO_EMBEDDING_NAMES = (settings.SOFT_IGNORE_NAME, '.realignore')

SUGGESTION_FIELDS = ([f'poss_ident{i}' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)]
                     + [f'weight_{i}' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)])


# The bare module name, as the tasks and video_face_data.py import it (the
# file is importable under two names; see CLAUDE.md). Its heavy imports
# are lazy, so this doesn't load the models.
from video_face_pipeline import (  # noqa: E402
    SEARCH_FAILED, VideoFaceExtractor, _cluster_track_faces, _track_distance_matrix,
    _trimmed_centroid, _union_merge_groups, clamp_to_duration, set_video_face_geometry)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def _face_vector(value):
    """A stored embedding as a unit vector, or None if missing/sentinel."""
    if value is None:
        return None
    if hasattr(value, 'to_numpy'):
        value = value.to_numpy()
    v = np.asarray(value, dtype=np.float32)
    if v.size != 512 or not np.isfinite(v).all() or np.all(v == -999):
        return None
    return _unit(v)


def _iou(a, b):
    l, t = max(a[0], b[0]), max(a[1], b[1])
    r, bt = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, r - l) * max(0.0, bt - t)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def regroup(arrays, meta):
    """The video's groups from its saved data, built as extraction always
    has (both models clustered, union-merged, never joining tracks on
    screen at the same time). Returns (groups, track_group): groups in
    order of first appearance, each a dict --

        tracks      member track indices
        reps        indices of every saved frame of those tracks
        first/last  first and last appearance, in seconds
        encoding    insightface trimmed centroid (as face_encoding_512)
        lvface      LVFace-B mean, unit length, or None
        c_if/c_lv   unit versions, for matching
        thumb       index of the frame to use as the thumbnail
        status      video_geometry OK / UNRESOLVED / FAILED

    and track_group: track index -> group index. The searched extra frames
    (rep_searched) are thumbnail candidates only, as in extraction."""
    spans = arrays['track_span']
    n_tracks = len(spans)
    rep_track = arrays['rep_track'].astype(int)
    searched = arrays['rep_searched'].astype(bool)
    own_idx = np.nonzero(~searched)[0]
    if n_tracks == 0 or len(own_idx) == 0:
        return [], {}
    tid = rep_track[own_idx]
    e_if = arrays['rep_emb_if'][own_idx].astype(np.float32)
    e_fn = arrays['rep_emb_fn'][own_idx].astype(np.float32)
    track_spans = {ti: tuple(int(x) for x in spans[ti]) for ti in range(n_tracks)}
    final = _union_merge_groups(
        track_spans,
        [_cluster_track_faces(e_if, tid, track_spans),
         _cluster_track_faces(e_fn, tid, track_spans)],
        distances=[_track_distance_matrix(e_if, tid, n_tracks),
                   _track_distance_matrix(e_fn, tid, n_tracks)])
    with_reps = set(tid.tolist())
    members_of = {}
    for ti, gid in final.items():
        if ti in with_reps:
            members_of.setdefault(gid, []).append(ti)

    fps = meta['fps']
    frame_h, frame_w = meta['frame_height'], meta['frame_width']
    lv_ok = arrays['rep_lvface_ok'].astype(bool)
    clear = arrays['rep_clear'].astype(bool)
    track_search = arrays['track_search']
    boxes = arrays['rep_box']
    groups = []
    for members in sorted(members_of.values(), key=lambda m: (min(spans[t][0] for t in m), min(m))):
        members = sorted(members)
        member_set = set(members)
        reps = [int(i) for i in range(len(rep_track)) if rep_track[i] in member_set]
        own = [i for i in reps if not searched[i]]
        encoding = _trimmed_centroid(arrays['rep_emb_if'][own].astype(np.float32))
        lv_reps = [i for i in own if lv_ok[i]] or [i for i in reps if lv_ok[i]]
        lvface = (_unit(_trimmed_centroid(arrays['rep_lvface_b'][lv_reps].astype(np.float32)))
                  if lv_reps else None)

        order = VideoFaceExtractor.thumbnail_order(
            [{'i': i, 'box': [float(x) for x in boxes[i]]} for i in reps], frame_h, frame_w)
        thumb = next((r['i'] for r in order if clear[r['i']]), None)
        if thumb is not None:
            status = video_geometry.OK
        else:
            thumb = order[0]['i']
            status = (video_geometry.FAILED if any(track_search[t] == SEARCH_FAILED for t in members)
                      else video_geometry.UNRESOLVED)
        groups.append({
            'tracks': members, 'reps': reps,
            'first': min(spans[t][0] for t in members) / fps,
            'last': max(spans[t][1] for t in members) / fps,
            'encoding': encoding, 'lvface': lvface,
            'c_if': _unit(encoding), 'c_lv': lvface,
            'thumb': thumb, 'status': status,
        })
    track_group = {t: gi for gi, g in enumerate(groups) for t in g['tracks']}
    return groups, track_group


# ---------------------------------------------------------------------------
# Matching existing faces to groups
# ---------------------------------------------------------------------------

def _similarities(face, group):
    out = []
    v_if = _face_vector(face.face_encoding_512)
    if v_if is not None and group['c_if'] is not None:
        out.append(float(v_if @ group['c_if']))
    v_lv = _face_vector(face.face_encoding_lvface_b)
    if v_lv is not None and group['c_lv'] is not None:
        out.append(float(v_lv @ group['c_lv']))
    return out


def _box_match(face, arrays, fps, track_group):
    """(track, window) for the sampled box best overlapping the face's box
    near its thumbnail time, or None."""
    t = face.video_thumbnail_frame_seconds
    if t is None:
        t = face.video_first_timestamp_seconds
    if t is None or not len(arrays['sample_frame']):
        return None
    box = (face.box_left, face.box_top, face.box_right, face.box_bottom)
    when = arrays['sample_frame'] / fps
    sample_track = arrays['sample_track'].astype(int)
    for window, seconds in (('near', NEAR_SECONDS), ('far', FAR_SECONDS)):
        best = None
        for i in np.nonzero(np.abs(when - t) <= seconds)[0]:
            if sample_track[i] not in track_group:
                continue
            overlap = _iou(box, arrays['sample_box'][i])
            if overlap < MATCH_MIN_IOU:
                continue
            key = (overlap, -abs(when[i] - t))
            if best is None or key > best[0]:
                best = (key, int(sample_track[i]))
        if best is not None:
            return best[1], window
    return None


def match_faces(faces, arrays, meta, groups, track_group):
    """{face id: (group index, STRONG or WEAK)} for the faces that match a
    group; the rest are absent."""
    fps = meta['fps']
    matches = {}
    for face in faces:
        found = _box_match(face, arrays, fps, track_group)
        if found is not None:
            track, window = found
            gi = track_group[track]
            sims = _similarities(face, groups[gi])
            if sims:
                vote = STRONG if max(sims) >= MATCH_MIN_SIMILARITY else WEAK
            else:
                vote = STRONG if window == 'near' else WEAK
            matches[face.id] = (gi, vote)
            continue
        first, last = face.video_first_timestamp_seconds, face.video_last_timestamp_seconds
        best = None
        for gi, g in enumerate(groups):
            if first is not None and last is not None and (
                    g['last'] < first - FAR_SECONDS or g['first'] > last + FAR_SECONDS):
                continue
            sims = _similarities(face, g)
            if sims and (best is None or max(sims) > best[0]):
                best = (max(sims), gi)
        if best is not None and best[0] >= MATCH_MIN_SIMILARITY:
            matches[face.id] = (best[1], STRONG)
    return matches


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def _is_ignore(name):
    return name in settings.IGNORED_NAMES and name != settings.BLANK_FACE_NAME


def plan_video(faces, arrays, meta):
    """What apply would do to these faces (Face objects with declared_name
    loaded). Returns (groups, group_plans, untouched face ids); each group
    plan is a dict: group (index), faces (matched Face objects), keep (the
    Face kept, or None for a new face), delete (Faces to delete), label
    (Person id to declare, or None for unassigned), validated, rejected,
    outcome (NEW/NAMED/IGNORE/UNASSIGNED/CONFLICT)."""
    groups, track_group = regroup(arrays, meta)
    matches = match_faces(faces, arrays, meta, groups, track_group)
    blank = settings.BLANK_FACE_NAME
    by_group = {}
    for face in faces:
        if face.id in matches:
            gi, vote = matches[face.id]
            by_group.setdefault(gi, []).append((face, vote))
    plans = []
    for gi in range(len(groups)):
        matched = sorted(by_group.get(gi, []), key=lambda fv: fv[0].id)
        if not matched:
            plans.append({'group': gi, 'faces': [], 'keep': None, 'delete': [], 'label': None,
                          'validated': False, 'rejected': [], 'outcome': NEW})
            continue
        strong = {f.declared_name_id for f, v in matched
                  if v == STRONG and f.declared_name.person_name != blank}
        weak = {f.declared_name_id for f, v in matched
                if v == WEAK and f.declared_name.person_name != blank}
        names = {f.declared_name_id: f.declared_name.person_name for f, _ in matched}
        labels = strong | weak
        if len(labels) >= 2:
            label, outcome = None, CONFLICT
        elif strong:
            label = next(iter(strong))
            outcome = IGNORE if _is_ignore(names[label]) else NAMED
        elif weak:
            label = next(iter(weak))
            if _is_ignore(names[label]):
                outcome = IGNORE
            else:
                label, outcome = None, CONFLICT
        else:
            label, outcome = None, UNASSIGNED
        faces_here = [f for f, _ in matched]
        if label is not None:
            keep = min(faces_here, key=lambda f: (f.declared_name_id != label, not f.validated, f.id))
            validated = any(f.validated for f in faces_here if f.declared_name_id == label)
        else:
            keep = faces_here[0]
            validated = False
        rejected = sorted({p for f in faces_here for p in (f.rejected_fields or []) if p != label})
        plans.append({'group': gi, 'faces': faces_here, 'keep': keep,
                      'delete': [f for f in faces_here if f is not keep], 'label': label,
                      'validated': validated, 'rejected': rejected, 'outcome': outcome})
    untouched = [f.id for f in faces if f.id not in matches]
    return groups, plans, untouched


# ---------------------------------------------------------------------------
# Applying
# ---------------------------------------------------------------------------

# Everything apply writes on a face it keeps.
UPDATE_FIELDS = [
    'box_left', 'box_top', 'box_right', 'box_bottom', 'kps', 'det_score', 'relative_size',
    'video_thumbnail_frame_seconds', 'face_thumbnail', 'video_geometry_status',
    'video_first_timestamp_seconds', 'video_last_timestamp_seconds',
    'face_encoding_512', 'face_encoding_lvface_b', 'face_encoding_lvface_s',
    'face_encoding_lvface_l', 'kps_unrecoverable',
    'declared_name', 'validated', 'rejected_fields', 'verification_cluster_group',
] + SUGGESTION_FIELDS


def apply_queue():
    """Videos whose saved face data is current but not yet applied."""
    return (VideoFile.objects.filter(face_data_version=video_face_data.FACE_DATA_VERSION)
            .exclude(face_pipeline_version=video_face_data.FACE_DATA_VERSION)
            .order_by('id'))


def _set_from_group(face, video, group, arrays, meta, crops, written):
    """Geometry, timestamps, embeddings and thumbnail from the group; not
    saved. Returns the path of the thumbnail file this replaces, if any."""
    i = group['thumb']
    set_video_face_geometry(
        face, [float(x) for x in arrays['rep_box'][i]], arrays['rep_kps'][i].reshape(-1),
        meta['frame_width'], meta['frame_height'],
        timestamp_seconds=float(arrays['rep_seconds'][i]),
        det_score=float(arrays['rep_det_score'][i]))
    face.video_geometry_status = group['status']
    face.video_first_timestamp_seconds = clamp_to_duration(
        video, group['first'], 'video_first_timestamp_seconds')
    face.video_last_timestamp_seconds = clamp_to_duration(
        video, group['last'], 'video_last_timestamp_seconds')
    face.kps_unrecoverable = False
    face.set_embedding('face_encoding_512', np.asarray(group['encoding'], dtype=np.float32).tolist())
    face.set_embedding('face_encoding_lvface_b',
                       group['lvface'].tolist() if group['lvface'] is not None else None)
    # Computed from the old frame; wrong for the new one.
    face.set_embedding('face_encoding_lvface_s', None)
    face.set_embedding('face_encoding_lvface_l', None)

    try:
        replaced = face.face_thumbnail.path if face.face_thumbnail else None
    except ValueError:
        replaced = None
    face.face_thumbnail.save(f'video{video.id}_group_{face.id or "new"}.jpg',
                             ContentFile(crops[i]), save=False)
    written.append(face.face_thumbnail.path)
    return replaced if replaced and replaced != face.face_thumbnail.path else None


def _clear_suggestions(face):
    for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1):
        setattr(face, f'poss_ident{i}', None)
        setattr(face, f'weight_{i}', 0.0)


def _remove_files(paths):
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def _skip(video, reason):
    return {'video': video.id, 'applied': False, 'reason': reason, 'counts': Counter(),
            'deleted': 0, 'untouched': 0, 'failed_face_ids': [], 'errors': 0}


def apply_video_face_data(video, dry_run=False):
    """Reconcile `video`'s Face rows with its saved face data (see the
    module docstring). Returns a dict: video, applied (False with a
    reason if there was nothing to apply), counts (Counter of the saved
    groups' outcomes), deleted, untouched, failed_face_ids (faces whose
    video couldn't be searched for a clear thumbnail), errors (groups that
    couldn't be saved; each raised an ApplicationError). dry_run: plan
    only, nothing written or locked."""
    if video.face_data_version != video_face_data.FACE_DATA_VERSION:
        return _skip(video, f'no saved face data at version {video_face_data.FACE_DATA_VERSION}')
    try:
        data = video_face_data.load_video_face_data(video, with_crops=not dry_run)
    except FileNotFoundError:
        return _skip(video, 'saved face data file is missing')
    meta, arrays, crops = data['meta'], data['arrays'], data['crops']
    if meta.get('status') != video_face_data.STATUS_OK:
        return _skip(video, f"compute {meta.get('status')}: {meta.get('error', '')[:200]}")

    if dry_run:
        faces = list(Face.objects.filter(source_video_file=video).select_related('declared_name'))
        _, plans, untouched = plan_video(faces, arrays, meta)
        return _result(video, plans, untouched, [], 0)

    written, to_remove, failed_ids = [], [], []
    errors = 0
    blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
    try:
        with transaction.atomic():
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
            # Serializes two applies of one video; then its faces.
            VideoFile.objects.select_for_update().filter(pk=video.pk).first()
            faces = list(Face.objects.select_for_update(of=('self',))
                         .filter(source_video_file=video).select_related('declared_name').order_by('pk'))
            groups, plans, untouched = plan_video(faces, arrays, meta)
            people = {p.id: p for p in Person.objects.filter(
                id__in={p['label'] for p in plans if p['label'] is not None})}
            changed_people = set()
            applied = []
            for plan in plans:
                group = groups[plan['group']]
                # Whose galleries this changes: the names the faces had.
                had_names = {f.declared_name_id for f in plan['faces']
                             if f.declared_name.person_name not in settings.IGNORED_NAMES}
                face = plan['keep']
                if face is None:
                    face = Face(source_video_file=video, declared_name=blank,
                                dateTakenUTC=video.dateTakenUTC, reencoded=True,
                                written_to_photo_metadata=False)
                face.source_video_file = video
                n_written = len(written)
                try:
                    with transaction.atomic():
                        replaced = _set_from_group(face, video, group, arrays, meta, crops, written)
                        if plan['outcome'] != NEW:
                            label = people.get(plan['label'], blank)
                            face.declared_name = label
                            face.validated = plan['validated']
                            face.rejected_fields = plan['rejected'] or None
                            face.verification_cluster_group = None
                            if label.person_name in NO_EMBEDDING_NAMES:
                                face.set_embedding('face_encoding_512', None)
                        if face.declared_name_id == blank.id:
                            _clear_suggestions(face)
                        if plan['outcome'] == NEW:
                            face.save()
                        else:
                            face.save(update_fields=UPDATE_FIELDS)
                        if plan['delete']:
                            Face.objects.filter(pk__in=[f.pk for f in plan['delete']]).delete()
                except VideoProcessingTimeout:
                    raise  # the task's per-video timeout; never one group's failure
                except Exception as e:
                    errors += 1
                    _remove_files(written[n_written:])
                    del written[n_written:]
                    log_error('face_manager.video_repin',
                              f'video {video.id} ({video.filename}): group {plan["group"]} '
                              f'(faces {[f.id for f in plan["faces"]]}) could not be saved, '
                              f'left as it was: {type(e).__name__}: {e}',
                              related_video_id=video.id)
                    continue
                applied.append(plan)
                if replaced:
                    to_remove.append(replaced)
                for f in plan['delete']:
                    if f.face_thumbnail:
                        to_remove.append(f.face_thumbnail.path)
                if face.video_geometry_status == video_geometry.FAILED:
                    failed_ids.append(face.id)
                changed_people |= had_names
            VideoFile.objects.filter(pk=video.pk).update(
                face_pipeline_version=video_face_data.FACE_DATA_VERSION)
            video.face_pipeline_version = video_face_data.FACE_DATA_VERSION
            transaction.on_commit(lambda: _remove_files(to_remove))
            if changed_people:
                transaction.on_commit(lambda: gallery_changes.mark(changed_people))
    except BaseException:
        # The rows rolled back; the thumbnail files written didn't.
        _remove_files(written)
        raise
    return _result(video, applied, untouched, failed_ids, errors)


def _result(video, plans, untouched, failed_ids, errors):
    return {'video': video.id, 'applied': True, 'reason': None,
            'counts': Counter(p['outcome'] for p in plans),
            'deleted': sum(len(p['delete']) for p in plans),
            'untouched': len(untouched), 'failed_face_ids': failed_ids, 'errors': errors}


def describe(result):
    """One line for a command's output."""
    if not result['applied']:
        return f"video {result['video']}: skipped ({result['reason']})"
    c = result['counts']
    parts = [f"{sum(c.values())} groups"]
    for key, word in ((NAMED, 'named'), (IGNORE, 'ignore'), (UNASSIGNED, 'unassigned'),
                      (CONFLICT, 'conflict -> unassigned'), (NEW, 'new')):
        if c.get(key):
            parts.append(f'{c[key]} {word}')
    if result['deleted']:
        parts.append(f"{result['deleted']} duplicate(s) deleted")
    if result['untouched']:
        parts.append(f"{result['untouched']} old face(s) unmatched, left as is")
    if result['errors']:
        parts.append(f"{result['errors']} group(s) failed to save")
    return f"video {result['video']}: " + ', '.join(parts)
