#! /usr/bin/env python
"""Phase 3 video face extraction: detect faces across a video's sampled
frames, track them frame-to-frame, cluster the tracks under TWO
independently-trained embedding models (insightface + facenet-pytorch),
and union-merge the two clusterings into final per-video identity groups
-- one Face row per group, not per track or per frame.

This design (and every constant/threshold below) comes directly out of a
real investigation against 13 real videos, documented in CLAUDE.md's
Phase 3 section -- see that write-up for the full reasoning, including
why union-merge (not intersection/"agreement-gating") was chosen, why
deinterlacing/2x sampling/det_10g re-detection matter, and the known
false-merge risk this design deliberately accepts (the user's own call:
"I'm not aiming for complete accuracy, just an idea of who's likely in
videos").

The pure data-shape functions (_iou_track, _cluster_track_faces,
_union_merge_groups, _trimmed_centroid) take plain lists/arrays, not
Django objects, and have no video-decode or ONNX dependency -- they're
unit-tested directly with synthetic embeddings. VideoFaceExtractor is the
Django/ONNX-touching orchestration layer around them, exercised only by
the real-fixture (slow-tagged) integration test.
"""
from common.error_log import log_error
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction
from face_manager.models import Person, Face
from face_manager import video_geometry
from face_manager.video_timeout import VideoProcessingTimeout
from filepopulator.models import VideoFile
from io import BytesIO
import av
import cv2
import itertools
import json
import numpy as np
import os
import subprocess
import time

# Heavy libraries load on first use, not at import: the web workers import
# this module for ffprobe_info/extract_frame_near_timestamp (video
# face_source), which need none of them (see common/lazy_import.py).
from common.lazy_import import LazyAttr, LazyModule
linear_sum_assignment = LazyAttr('scipy.optimize', 'linear_sum_assignment')
pdist = LazyAttr('scipy.spatial.distance', 'pdist')
squareform = LazyAttr('scipy.spatial.distance', 'squareform')
AgglomerativeClustering = LazyAttr('sklearn.cluster', 'AgglomerativeClustering')
insightface = LazyModule('insightface', 'insightface.app.common')
FaceAnalysis = LazyAttr('insightface.app', 'FaceAnalysis')
model_zoo = LazyAttr('insightface.model_zoo', 'model_zoo')
face_align = LazyAttr('insightface.utils', 'face_align')
torch = LazyModule('torch')
bops = LazyModule('torchvision.ops.boxes')

# ---------------------------------------------------------------------------
# Constants -- every value here was empirically validated this session
# against 13 real videos (see CLAUDE.md), not guessed.
# ---------------------------------------------------------------------------
IOU_THRESH = 0.30
BOX_GROW_PCT = 0.25
MAX_GAP_SAMPLES = 1
STRIDE_DIVISOR = 2  # "2x density" -- halves the originally-scoped stride
N_BEST_FRAMES_PER_TRACK = 2
CLUSTER_COS_THRESHOLD = 0.5
CLUSTER_LINKAGE = 'average'
CENTROID_OUTLIER_SIM_FLOOR = 0.35
DISALLOWED_DIST = 1e6
# Minimum number of matched sampled-frame detections a raw IOU track must
# have to survive _filter_short_tracks, but ONLY once a video is already
# judged pathological (see ABSURD_SINGLETON_TRACK_COUNT below) -- this is
# Stage 2 of the design documented in CLAUDE.md's Phase 3 write-up
# ("drops short/transient tracklets by a length floor before ever paying
# for recognition"). A single-appearance track is often genuinely
# valuable on a normal video (CLAUDE.md's own Phase 3 design notes a
# person who appears once, briefly, is still directly classifiable
# against the gallery from that one track alone) -- so this floor must
# not apply unconditionally to every video, only to the rare pathological
# case it was actually built for.
MIN_TRACK_LEN_SAMPLES = 3
# Gate for MIN_TRACK_LEN_SAMPLES: the length filter only kicks in once a
# video's raw single-frame (len==1) track count reaches this many --
# below it, every track (including genuine singletons) is kept as before.
# Confirmed necessary and sufficient against 3 real production videos
# that were timing out (>30min) with zero prior symptom of the already-
# fixed fps-duplication bug: two old MJPEG .AVIs (likely triggering
# spurious detections off compression-block noise) produced 1,872/2,242
# singleton tracks (2,400/2,809 tracks total), and `ward_christmas_
# program (3).mp4` produced 419 (of 801 total) -- for comparison, the
# hardest real video in this pipeline's own original design investigation
# topped out at ~50 tracks TOTAL, so its singleton count was necessarily
# far below even the lowest of these three. 150 sits comfortably below
# every pathological case seen and comfortably above anything a normal
# video has produced. Once tripped, the length filter (MIN_TRACK_LEN_
# SAMPLES) cut MOV03400.AVI's 2,400 tracks to ~242 (len(t['frames']) >= 3,
# not the (span[1]-span[0])//stride approximation used only for the
# diagnostic that found this -- span can overstate true length across a
# tolerated gap), keeping anything matched across at least 3 sampled
# frames while dropping the one/two-hit noise that was never going to
# produce a usable embedding anyway.
ABSURD_SINGLETON_TRACK_COUNT = 150
REDETECT_PAD_PCT = 0.6
# Minimum confidence a crop-restricted redetect's own best candidate must
# clear before being trusted -- matches the ~0.5 floor insightface's own
# detector already applies internally elsewhere in this codebase (e.g.
# backfill_det_score's finding that zero faces in the whole database have
# det_score < 0.5). Without this, _redetect_in_crop() had no way to
# distinguish "found the real face, just not very confidently" from
# "found nothing real in this crop, picking the least-bad noise" -- it
# always returned SOME candidate, even a spurious one on background
# content, whenever the padded crop (built from a possibly already-wrong
# upstream box) didn't actually contain the tracked person. Confirmed via
# a real investigation (2026-10-29, see CLAUDE.md): feeding
# _redetect_in_crop() the CORRECT box for a known-bad face reproduced a
# clean, confident result, proving the function itself isn't broken --
# the bug is that it had no way to say "I don't actually know" when given
# a bad starting point.
REDETECT_MIN_SCORE = 0.5
# A redetect must stay on its own track's face: the face it returns has to
# overlap the track's box at least this much (same rule as
# video_geometry.SAME_SUBJECT_MIN_IOU). Without it, a brief second track
# beside someone's face -- an ear, a hand, a weak double detection --
# redetected onto that neighbouring face, so two groups ended up with the
# same thumbnail, and the second group's embedding was the neighbour's too
# (audit item H7, 2026-12-23: 279 single-run duplicate clusters). The
# track's own detection is used instead when nothing overlaps.
REDETECT_MIN_TRACK_IOU = 0.3
FACENET_INPUT_SIZE = 160
# Cap on how many bytes of full decoded frames _detect_and_track will
# opportunistically retain per video (see its own docstring/comment) --
# 1.5GB comfortably covers a typical real video's sampled-with-a-detection
# frame count (measured: a busy 16.7s/24-track 1080p clip needed ~50
# sampled frames, ~310MB) while bounding the worst case for a multi-hour
# compiled tape with near-continuous faces, which just falls back to the
# pre-existing second-decode path instead of risking unbounded memory use.
MAX_CACHED_FRAME_BYTES = 1_500_000_000

# track_search codes in the saved face data (compute_video_face_data): whether a
# track none of whose frames was clear got a searched clear frame.
SEARCH_NOT_NEEDED, SEARCH_FOUND, SEARCH_NOT_FOUND, SEARCH_FAILED = 0, 1, 2, 3


def _best_overlapping_candidate(boxes, scores, track_box, min_score):
    """Index of the candidate scoring at least min_score that overlaps
    track_box most (at least REDETECT_MIN_TRACK_IOU), or None."""
    best, best_iou = None, REDETECT_MIN_TRACK_IOU
    for i in range(len(boxes)):
        if scores[i] < min_score:
            continue
        iou = video_geometry.box_iou(boxes[i], track_box)
        if iou >= best_iou:
            best, best_iou = i, iou
    return best


def concise_db_error(e):
    """A plain Django/psycopg2 IntegrityError's own str() includes
    Postgres's full DETAIL text -- the entire failing row, embeddings
    and all (confirmed real, 2026-11-09: a single face_kps_within_box_
    margin violation logged a ~2KB row dump including a 512-float
    embedding, truncated only by log_error()'s own blanket 4000-char
    cap, which still left it dominated by unreadable floats rather
    than the one fact that actually matters -- which constraint
    failed). This keeps just the constraint-violation summary line
    (everything before Postgres's own "DETAIL:" marker, if present),
    falling back to the plain exception type+message for anything
    else. Used at both IntegrityError-handling call sites in this
    module so a log_error()/stdout message stays genuinely readable
    instead of needing to scroll past a row dump to find the
    constraint name."""
    text = str(e)
    summary = text.split('\nDETAIL:')[0].strip()
    return f"{type(e).__name__}: {summary}"


def cos_to_euclidean(cos_thresh):
    return float(np.sqrt(max(0.0, 2 - 2 * cos_thresh)))


def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------------------
# Pure functions -- plain data in, plain data out, no Django/ONNX/video I/O.
# ---------------------------------------------------------------------------

def grow_box(bbox, pct):
    l, t, r, b = bbox
    w, h = r - l, b - t
    return [l - w * pct, t - h * pct, r + w * pct, b + h * pct]


def _iou_track(sampled_detections, iou_thresh=IOU_THRESH, box_grow_pct=BOX_GROW_PCT,
                max_gap=MAX_GAP_SAMPLES):
    """sampled_detections: list of (sample_idx, boxes, scores, kps_list)
    tuples, one per sampled frame, in increasing sample_idx order.
    Returns a list of track dicts: {'boxes', 'scores', 'frames', 'kps'},
    each a same-indexed list across only the samples that track matched.
    Frame-to-frame linking uses the Hungarian algorithm (optimal
    one-shot assignment per frame, not greedy nearest-match) on IOU of
    box-grown boxes, exactly matching the reconciliation logic already
    used for image re-detection (face_extract_encode.py)."""
    open_tracks, closed_tracks = [], []
    for sample_idx, boxes, scores, kps_list in sampled_detections:
        grown_boxes = [grow_box(b, box_grow_pct) for b in boxes]
        matched_det, matched_tracks = set(), set()
        if open_tracks and grown_boxes:
            existing_grown = torch.tensor([t['last_box_grown'] for t in open_tracks], dtype=torch.float32)
            detect_t = torch.tensor(grown_boxes, dtype=torch.float32)
            iou_mat = bops.distance_box_iou(existing_grown, detect_t).numpy()
            rows, cols = linear_sum_assignment(-iou_mat)
            for r, c in zip(rows, cols):
                if iou_mat[r, c] < iou_thresh:
                    continue
                open_tracks[r]['boxes'].append(boxes[c])
                open_tracks[r]['scores'].append(scores[c])
                open_tracks[r]['frames'].append(sample_idx)
                open_tracks[r]['kps'].append(kps_list[c])
                open_tracks[r]['last_box_grown'] = grown_boxes[c]
                open_tracks[r]['misses'] = 0
                matched_tracks.add(r)
                matched_det.add(c)
        for r in range(len(open_tracks) - 1, -1, -1):
            if r not in matched_tracks:
                open_tracks[r]['misses'] += 1
                if open_tracks[r]['misses'] > max_gap:
                    closed_tracks.append(open_tracks.pop(r))
        for c, box in enumerate(boxes):
            if c not in matched_det:
                open_tracks.append({
                    'boxes': [box], 'scores': [scores[c]], 'frames': [sample_idx],
                    'kps': [kps_list[c]], 'last_box_grown': grown_boxes[c], 'misses': 0,
                })
    closed_tracks.extend(open_tracks)
    for t in closed_tracks:
        t['span'] = (t['frames'][0], t['frames'][-1])
    closed_tracks.sort(key=lambda t: t['span'][0])
    return closed_tracks


def _cluster_track_faces(face_embeddings, face_track_id, track_spans,
                          cos_threshold=CLUSTER_COS_THRESHOLD, linkage=CLUSTER_LINKAGE):
    """face_embeddings: (n_faces, D) array, one row per representative
    frame (multiple per track). face_track_id: (n_faces,) int array
    mapping each row to its track index. track_spans: dict/list of
    track_idx -> (first_sample, last_sample). Returns dict track_idx ->
    group_label (int, not globally meaningful, just local to this
    clustering pass).

    Must-link (same-track pairs forced to distance 0) + cannot-link
    (temporally-overlapping different-track pairs forced to a disallowed
    distance) -- see CLAUDE.md for why both are necessary (complete/
    average linkage's own strict worst-pair-must-clear-threshold rule
    otherwise splits a single track's own natural pose variation apart
    without the must-link fix)."""
    face_embeddings = np.asarray(face_embeddings)
    face_track_id = np.asarray(face_track_id)
    n_faces = len(face_embeddings)
    if n_faces == 0:
        return {}
    normed = face_embeddings / np.linalg.norm(face_embeddings, axis=1, keepdims=True)
    dist = squareform(pdist(normed.astype(np.float32), metric='euclidean'))
    for i in range(n_faces):
        for j in range(n_faces):
            if i == j:
                continue
            ti, tj = face_track_id[i], face_track_id[j]
            if ti == tj:
                dist[i, j] = 0.0
                continue
            span_i, span_j = track_spans[ti], track_spans[tj]
            overlaps = not (span_i[1] < span_j[0] or span_j[1] < span_i[0])
            if overlaps:
                dist[i, j] = DISALLOWED_DIST

    if n_faces == 1:
        labels = np.array([0])
    else:
        distance_threshold = cos_to_euclidean(cos_threshold)
        labels = AgglomerativeClustering(
            n_clusters=None, distance_threshold=distance_threshold,
            linkage=linkage, metric='precomputed',
        ).fit_predict(dist)

    track_to_label = {}
    for i, label in enumerate(labels):
        ti = int(face_track_id[i])
        track_to_label.setdefault(ti, set()).add(int(label))
    # Same-track faces are must-linked (forced distance 0), so in
    # practice every face in one track always lands in the same label;
    # take the first defensively rather than assert, since a future
    # change to the must-link logic should degrade gracefully here.
    return {ti: next(iter(labels_set)) for ti, labels_set in track_to_label.items()}


def _track_distance_matrix(face_embeddings, face_track_id, n_tracks):
    """(n_tracks, n_tracks) mean distance between two tracks'
    representative frames (euclidean on unit vectors, as the clustering
    uses). A track with no representative frame gets inf."""
    dist = np.full((n_tracks, n_tracks), np.inf)
    face_embeddings = np.asarray(face_embeddings, dtype=np.float32)
    face_track_id = np.asarray(face_track_id, dtype=int)
    if len(face_embeddings) == 0:
        return dist
    normed = face_embeddings / np.linalg.norm(face_embeddings, axis=1, keepdims=True)
    face_dist = squareform(pdist(normed, metric='euclidean'))
    onehot = np.zeros((len(face_embeddings), n_tracks))
    onehot[np.arange(len(face_embeddings)), face_track_id] = 1.0
    counts = onehot.sum(axis=0)
    has = counts > 0
    sums = onehot.T @ face_dist @ onehot
    dist[np.ix_(has, has)] = sums[np.ix_(has, has)] / np.outer(counts[has], counts[has])
    return dist


def _union_merge_groups(track_spans, groupings, distances=None):
    """Combine several clusterings of one video's tracks (one per
    embedding model) into final groups. track_spans: dict track_idx ->
    (first_sample, last_sample), keys 0..n-1. groupings: list of dict
    track_idx -> label. distances: optional list (same order as
    groupings) of (n, n) track distance matrices; joins are tried
    closest first, else in grouping order. Returns dict track_idx ->
    final_group_id.

    Two tracks join if EITHER clustering put them together (union, not
    intersection -- the user's call: fewer final groups), EXCEPT a join
    is refused when any track on one side is on screen at the same time
    as any track on the other: one person can't be in two places at
    once. Each clustering already refuses same-time pairs, but a plain
    union didn't, so it chained different people together through short
    tracks, alternating models (found 2026-12-23: Liam and Nathaniel
    joined via four one-sample tracks in video 8165; one group held 65 of
    that video's 70 tracks)."""
    n_tracks = len(track_spans)
    spans = np.array([track_spans[ti] for ti in range(n_tracks)]).reshape(n_tracks, 2)
    same_time = ~((spans[:, 1][:, None] < spans[:, 0][None, :])
                  | (spans[:, 1][None, :] < spans[:, 0][:, None]))

    candidates = []
    for gi, grouping in enumerate(groupings):
        by_label = {}
        for ti, label in grouping.items():
            by_label.setdefault(label, []).append(ti)
        for members in by_label.values():
            for a, b in itertools.combinations(sorted(members), 2):
                d = float(distances[gi][a, b]) if distances is not None else 0.0
                candidates.append((d, gi, a, b))
    candidates.sort()

    group_of = list(range(n_tracks))
    members_of = {ti: [ti] for ti in range(n_tracks)}
    for _, _, a, b in candidates:
        ga, gb = group_of[a], group_of[b]
        if ga == gb:
            continue
        if same_time[np.ix_(members_of[ga], members_of[gb])].any():
            continue
        if len(members_of[ga]) < len(members_of[gb]):
            ga, gb = gb, ga
        for ti in members_of[gb]:
            group_of[ti] = ga
        members_of[ga].extend(members_of.pop(gb))

    return {ti: group_of[ti] for ti in range(n_tracks)}


def _trimmed_centroid(embeddings, sim_floor=CENTROID_OUTLIER_SIM_FLOOR):
    """embeddings: (n, D) array pooled from every representative frame of
    every track in one final union-merge group. Computes the plain mean,
    drops any row whose cosine similarity to that mean is below
    sim_floor, and recomputes the mean from survivors (one-pass trimmed
    mean, per the user's own call: "trim parts of the group that fall
    below the threshold"). Falls back to the untrimmed mean if trimming
    would remove everything (shouldn't happen in practice -- a group's
    own mean is never farther than sim_floor from every one of its own
    members unless the group is pathologically diverse)."""
    embeddings = np.asarray(embeddings)
    mean = embeddings.mean(axis=0)
    sims = np.array([cos_sim(e, mean) for e in embeddings])
    survivors = embeddings[sims >= sim_floor]
    if len(survivors) == 0:
        return mean
    return survivors.mean(axis=0)


def _filter_short_tracks(tracks, min_len=MIN_TRACK_LEN_SAMPLES,
                          absurd_singleton_count=ABSURD_SINGLETON_TRACK_COUNT):
    """Drops raw IOU tracks matched across fewer than min_len sampled
    frames -- but ONLY if the video's raw singleton (len==1) track count
    is already at/above absurd_singleton_count. Below that gate, every
    track is kept unchanged, including genuine singletons -- a normal
    video's occasional single-appearance track is real signal (still
    classifiable against the gallery from one track alone), not noise to
    discard by default. See ABSURD_SINGLETON_TRACK_COUNT's own comment
    for the real pathological videos that motivated this. Pure/testable
    in isolation: operates on the same track-dict shape _iou_track
    returns (each with a 'frames' list), no Django/ONNX/video I/O
    dependency."""
    singleton_count = sum(1 for t in tracks if len(t['frames']) == 1)
    if singleton_count < absurd_singleton_count:
        return tracks
    return [t for t in tracks if len(t['frames']) >= min_len]


# A reasonably conservative floor for "this is the same real person",
# consistent with the embedding-similarity floors used elsewhere in
# this codebase for a similar purpose (e.g. merge_duplicate_videofiles'
# EMBEDDING_COS_FLOOR). Chosen deliberately over a tighter value: a full
# redetect's centroid won't be bit-identical to the original detection's
# (different pool of representative frames, now from corrected-geometry
# decode), so this needs headroom a byte-identical-content comparison
# doesn't.
CANDIDATE_MATCH_SIMILARITY_FLOOR = 0.5


def match_redetect_candidates_to_existing_faces(existing_faces, candidates,
                                                 similarity_floor=CANDIDATE_MATCH_SIMILARITY_FLOOR):
    """Reconciles a fresh full-redetect pass (e.g. after fixing a video's
    decode geometry) against that SAME video's already-existing Face
    rows, so a human-confirmed identification never gets silently
    dropped just because the redetect's own track/cluster boundaries
    don't exactly reproduce the original pass's.

    existing_faces / candidates: list of dicts, each with an 'embedding'
    (1-D array-like). Matched via optimal bipartite assignment (cost =
    1 - cosine similarity, so linear_sum_assignment's minimization finds
    the single best overall pairing across the whole matrix at once --
    same "optimal assignment, then filter" pattern used throughout this
    project, e.g. face_extract_encode.py's IOU reconciliation and
    merge_duplicate_videofiles' cross-video face matching) -- any pair
    below similarity_floor is rejected afterward, never force-matched.

    Returns a list of (existing_index, candidate_index) pairs. Any
    index absent from every pair is unmatched: an unmatched existing
    face should be left alone (never silently mutated/deleted -- it may
    be a real identification the redetect didn't happen to reproduce);
    an unmatched candidate is a genuinely new detection the caller
    should create as a fresh, unclassified Face."""
    n, m = len(existing_faces), len(candidates)
    if n == 0 or m == 0:
        return []

    cost = np.empty((n, m))
    for i, ex in enumerate(existing_faces):
        for j, cand in enumerate(candidates):
            cost[i, j] = 1.0 - cos_sim(ex['embedding'], cand['embedding'])

    rows, cols = linear_sum_assignment(cost)
    matches = []
    for i, j in zip(rows, cols):
        if (1.0 - cost[i, j]) >= similarity_floor:
            matches.append((int(i), int(j)))
    return matches


# ---------------------------------------------------------------------------
# Video I/O helpers
# ---------------------------------------------------------------------------

def ffprobe_info(path):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries',
         'stream=width,height,r_frame_rate,avg_frame_rate,field_order,color_transfer,sample_aspect_ratio',
         '-show_entries', 'stream_side_data=rotation', '-of', 'json', path],
        capture_output=True, text=True,
    )
    data = json.loads(out.stdout)
    stream = data['streams'][0]
    width, height = stream['width'], stream['height']
    # Non-square pixels (common on old digitized NTSC/VHS-era .mpg
    # content -- confirmed real, 2026-09-23: a real Pre_camcorder file
    # is coded at 352x480 with sample_aspect_ratio=20:11, meaning the
    # TRUE display shape is 4:3, not the raw 352:480 grid). Deliberately
    # NOT folded into the returned width the way rotation is below:
    # ffmpeg's raw pipe applies ROTATION automatically regardless of
    # any explicit -vf filter, so silently returning rotation-corrected
    # dimensions is always safe. Non-square-pixel correction is the
    # opposite -- it only takes effect if the caller ALSO applies the
    # build_vf_filter(..., sar_scale_width=...) scale filter. Silently
    # "correcting" width here without that guarantee would hand callers
    # that don't apply the filter (e.g. backfill_video_real_fps.py,
    # which only counts frames) a width that doesn't match what
    # ffmpeg's raw pipe actually outputs -- corrupting the reshape, not
    # just looking wrong. So this is exposed as a separate, explicit
    # opt-in value instead: sar_scale_width is None for square-pixel
    # video, else the exact target width a caller must BOTH use for
    # reshaping AND pass to build_vf_filter's scale filter together.
    # "0:1" is ffprobe's own convention for "not specified", treated
    # the same as "1:1" (no correction).
    sar = stream.get('sample_aspect_ratio', '1:1')
    sar_num, _, sar_den = sar.partition(':')
    try:
        sar_ratio = float(sar_num) / float(sar_den) if sar_den and float(sar_den) != 0 else 1.0
    except ValueError:
        sar_ratio = 1.0
    sar_scale_width = None
    if sar_ratio != 1.0:
        corrected = round(width * sar_ratio)
        sar_scale_width = corrected + (corrected % 2)  # keep it even
    # avg_frame_rate (real nb_frames/duration) rather than r_frame_rate
    # (the container's declared NOMINAL rate) -- confirmed via a real
    # 2026-09-09 survey these can differ substantially and in ways that
    # silently corrupt every frame_idx-based timestamp downstream:
    # interlaced PAL content reports r_frame_rate as the FIELD rate (50)
    # while avg_frame_rate correctly reports the real FRAME rate (25) --
    # since this pipeline already deinterlaces (one output frame per
    # input frame), using r_frame_rate there computed every timestamp at
    # exactly half the true elapsed time. Some phone videos also declare
    # a high nominal rate (e.g. 120, a slow-mo capability) while actually
    # delivering ~30fps content. Falls back to r_frame_rate only if
    # avg_frame_rate is missing/zero (not observed in a 482-video survey,
    # but a real container could omit it).
    num, den = stream['r_frame_rate'].split('/')
    r_fps = float(num) / float(den) if float(den) else 0
    avg_num, avg_den = stream.get('avg_frame_rate', '0/1').split('/')
    avg_fps = float(avg_num) / float(avg_den) if float(avg_den) else 0
    fps = avg_fps if avg_fps > 0 else r_fps
    field_order = stream.get('field_order', 'unknown')
    color_transfer = stream.get('color_transfer', 'unknown')
    rotation = 0
    for sd in stream.get('side_data_list', []):
        if 'rotation' in sd:
            rotation = int(sd['rotation'])
    if rotation in (90, -90, 270, -270):
        width, height = height, width
    return width, height, fps, field_order, rotation, color_transfer, sar_scale_width


# HDR (PQ/HDR10 or HLG) source video, decoded via a naive pixel-format
# conversion with no tone-mapping, comes out badly washed-out/desaturated
# -- confirmed directly (2026-09-22, see CLAUDE.md): a real phone-shot
# clip tagged color_transfer=smpte2084/color_primaries=bt2020 produced a
# visibly flat, grey-toned frame via the plain bgr24 raw pipe, while the
# exact same frame run through zscale(linear)->tonemap->zscale(bt709)
# came out with correct skin tones/saturation/contrast. ~18% of this
# library's phone-sourced videos are HDR-tagged (75% of ones from
# mid-2025 onward), so this isn't a rare edge case.
HDR_COLOR_TRANSFERS = ('smpte2084', 'arib-std-b67')

# hable is a standard, well-behaved filmic tonemap operator; npl=100
# (nominal peak luminance) and desat=0 (no extra desaturation beyond
# what the tonemap curve itself does) were the values validated visually
# against the real motivating clip -- not swept/tuned further since the
# result already looked correct there.
HDR_TONEMAP_FILTER = (
    'zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,'
    'tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p'
)


def is_hdr_transfer(color_transfer):
    return color_transfer in HDR_COLOR_TRANSFERS


def build_vf_filter(field_order, color_transfer=None, sar_scale_width=None):
    """Combines the existing conditional deinterlace filter, an optional
    non-square-pixel correction, and the conditional HDR tone-map filter
    into the single -vf chain ffmpeg expects (comma-joined), or None if
    none apply. sar_scale_width is ffprobe_info()'s own already-computed
    exact target width (or None if the source has square pixels) --
    passed as a literal number, not a dynamic ffmpeg expression like
    scale=iw*sar, so the actual decoded frame width is GUARANTEED to
    match what ffprobe_info() told its caller to use for reshaping the
    raw pixel buffer (a mismatch there would corrupt every frame, not
    just look wrong). `ih` (ffmpeg's own "input height" reference) keeps
    height unchanged without needing it passed in separately; setsar=1
    marks the output as now-square-pixel so nothing downstream
    re-applies the correction. Order: deinterlace first (operates on
    the source's native pixel format), then the SAR scale (pure
    geometry, order relative to tone-map doesn't matter since they
    affect different aspects of the frame -- kept before tone-map for
    "fix geometry, then color" readability), then tone-map last."""
    filters = []
    if field_order not in ('progressive', 'unknown'):
        filters.append('yadif=0')
    if sar_scale_width is not None:
        filters.append(f'scale={sar_scale_width}:ih,setsar=1')
    if is_hdr_transfer(color_transfer):
        filters.append(HDR_TONEMAP_FILTER)
    return ','.join(filters) if filters else None


def ffmpeg_frame_iterator(path, width, height, vf_filter=None, seek_seconds=0):
    """seek_seconds, if given, places -ss BEFORE -i -- a fast, approximate
    seek (snaps to the nearest preceding keyframe, not frame-accurate),
    used by callers that already know roughly where they need to start
    reading and don't need the very first yielded frame to be an exact
    timestamp (e.g. backfill_video_thumbnail_timestamps.py, which
    pixel-matches across a window of candidates rather than trusting any
    single frame's assumed index).

    -fps_mode passthrough (an OUTPUT option -- must come after -i, not
    before): real, confirmed bug found 2026-09-14 investigating a
    cluster of face-extraction failures on videos that timed out at
    exactly PER_VIDEO_TIMEOUT_SECONDS despite being only a few seconds
    long. Root cause: some real files (phone slow-mo/burst-style clips)
    report a nonsensical r_frame_rate via ffprobe -- confirmed on one
    such file, `90000/1` (literally its raw 1/90000 time_base echoed
    back as if it were a frame rate, not the real ~90fps `avg_frame_rate`
    correctly reports) -- an ffprobe heuristic failure on irregular
    presentation-timestamp spacing, not a corrupt file. Without this
    flag, ffmpeg's raw-pipe muxer tries to reconcile real decoded-frame
    timestamps against that bogus target rate by DUPLICATING frames --
    confirmed directly: a 290-frame, ~3.2s video produced over 9GB of
    output (~2000+ duplicated frames) and was still growing when killed
    after 15s, instead of finishing in under a second. `-fps_mode
    passthrough` outputs exactly one frame per decoded frame with no
    duplication/dropping, matching what this pipeline actually wants
    (every real decoded frame, in order) regardless of any declared
    frame rate. Confirmed harmless on well-formed constant-frame-rate
    video too -- byte-identical raw output with and without the flag on
    a real, non-pathological fixture."""
    frame_size = width * height * 3
    cmd = ['ffmpeg', '-v', 'error']
    if seek_seconds > 0:
        cmd += ['-ss', str(seek_seconds)]
    cmd += ['-i', path]
    if vf_filter:
        cmd += ['-vf', vf_filter]
    cmd += ['-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_size * 2)
    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def _mean_abs_pixel_diff(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def decode_face_thumbnail(face):
    """Decodes a Face's stored face_thumbnail file into a raw BGR numpy
    array, or None if the file is missing, unreadable, or doesn't decode
    as a valid image -- all three are the same practical outcome (no
    usable reference thumbnail), not worth distinguishing at this layer.
    Always releases the file handle, even on failure.

    Consolidated 2026-10-30: this exact open/read/close/cv2.imdecode
    sequence had been independently copy-pasted across 7 management
    commands (audit_video_face_geometry, backfill_video_det_score,
    backfill_video_thumbnail_timestamps, scan_video_thumbnail_mismatches,
    scan_video_thumbnail_quality, reset_bad_video_thumbnails,
    remediate_video_face_geometry) -- 2 of them (backfill_video_
    thumbnail_timestamps, reset_bad_video_thumbnails) didn't even guard
    the open/read call, so a single face with a missing thumbnail file
    would have crashed the entire command, the same bug class already
    found and fixed in remediate_video_face_geometry.py's own extraction
    path. See CLAUDE.md's video-face-pipeline consolidation write-up."""
    try:
        face.face_thumbnail.open('rb')
        try:
            raw = face.face_thumbnail.read()
        finally:
            try:
                face.face_thumbnail.close()
            except Exception:
                pass
    except Exception:
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def _frame_seconds(pts, time_base, start_seconds):
    """A PyAV frame's real-world timestamp in seconds -- always via that
    SPECIFIC frame's own time_base, never a time_base borrowed from
    somewhere else (e.g. the source stream). Confirmed real, live bug
    2026-09-11: a frame that has passed through this file's yadif
    deinterlace filter graph carries a DIFFERENT time_base than the
    stream's own (1/180000 vs the stream's 1/90000 on a real interlaced
    .m2ts file) -- applying the stream's time_base to such a frame's pts
    silently doubles its computed time, which made
    extract_frame_near_timestamp systematically fail (return None,
    surfacing as a 404) for interlaced-source videos whenever a target
    timestamp wasn't extremely close to the very start of the file."""
    return float(pts * time_base) - start_seconds


def _extract_frame_near_timestamp_ffmpeg(path, target_seconds, avg_fps, field_order,
                                          box, reference_bgr, window_seconds, width, height,
                                          color_transfer, sar_scale_width=None):
    """HDR-source variant of extract_frame_near_timestamp()'s search --
    used instead of the PyAV path below because PyAV's own bundled
    libavfilter build (confirmed 2026-09-22: av.filter.Filter('zscale')
    raises "no filter zscale") doesn't have the zscale filter the HDR
    tone-map chain needs, even though the system ffmpeg CLI does (built
    with --enable-libzimg). Rather than reimplementing PQ/HLG EOTF math
    in numpy, this shells out to the same ffmpeg_frame_iterator() raw
    pipe the main extraction pipeline already uses, with the same
    build_vf_filter() chain, and does the identical "decode every frame
    in a window, keep whichever one's box-crop best matches the stored
    reference" search as the PyAV path -- same accuracy properties (not
    trusting any single seek/index computation), just a different frame
    source. Only reached for HDR-tagged videos; every other video keeps
    using the PyAV path below, completely unchanged."""
    vf_filter = build_vf_filter(field_order, color_transfer, sar_scale_width=sar_scale_width)

    def scan(seek_seconds):
        best_arr, best_diff = None, None
        n = 0
        for frame in ffmpeg_frame_iterator(path, width, height, vf_filter=vf_filter, seek_seconds=seek_seconds):
            t = seek_seconds + n / avg_fps
            n += 1
            if t > target_seconds + window_seconds:
                break
            if t < target_seconds - window_seconds:
                continue
            crop = VideoFaceExtractor._square_thumbnail(frame, box)
            d = _mean_abs_pixel_diff(crop, reference_bgr)
            if d is not None and (best_diff is None or d < best_diff):
                best_diff, best_arr = d, frame.copy()
        return best_arr

    seek_seconds = max(0.0, target_seconds - window_seconds)
    best_arr = scan(seek_seconds)
    if best_arr is None and seek_seconds > 0:
        # Same fallback as the PyAV path's own WMV/ASF seek-overshoot fix
        # (2026-09-11) -- ffmpeg's fast -ss-before--i seek can also land
        # well past the target window on some files; retry with a full
        # sequential decode from the start rather than trusting it twice.
        best_arr = scan(0)
    return best_arr


def extract_frame_near_timestamp(path, target_seconds, avg_fps, field_order, rotation,
                                  box, reference_bgr, window_seconds=0.5,
                                  width=None, height=None, color_transfer=None,
                                  sar_scale_width=None):
    """On-demand exact-frame retrieval for the video-face "full context"
    viewer (api/views.py's _extract_video_face_frame) -- NOT used by the
    main extraction pipeline itself, which already reads frames
    sequentially in original decode order and has no need for this.

    Real benchmarking (2026-09-09, see CLAUDE.md) found ffmpeg's own -ss
    seeking (either placed before or after -i) has a real ~30% mismatch
    rate against the frame a face's stored thumbnail/box actually came
    from -- even when fed the exact correct target timestamp, ffmpeg's
    internal frame-selection after a seek doesn't always agree with true
    sequential decode order for some files in this library.

    Fixed by using PyAV directly, and by not trusting any single index/
    pts computation to land on the exactly-right frame at all: seek to
    the nearest keyframe before a small window around the target, decode
    every frame in that window, and return whichever one's own box-crop
    is the closest pixel match to the face's ALREADY-STORED thumbnail.
    This absorbed every real failure mode found during benchmarking --
    off-by-a-few-frame rounding between how a timestamp was originally
    derived (sequential frame count / avg_fps at pipeline time) and how
    it's re-derived here, PTS start-time offsets on some older containers
    (confirmed on real Pre_camcorder-era MPGs, ~3 frames on one real
    file), and a stored target that slightly overshoots the real last
    frame (falls back to the closest frame that actually exists) --
    without needing to get the seek/index math exactly right, since the
    stored thumbnail is the real ground truth either way. Only decodes
    roughly 2*window_seconds*avg_fps frames, not the whole video.

    Returns a raw BGR numpy array (full frame, not cropped), or None if
    no frame in the window decodes at all.

    Real bug found and fixed 2026-09-11 (face 1099842, a Pre_camcorder-era
    .wmv/ASF file): `container.seek()` can be badly inaccurate on some
    real files in this library -- confirmed directly on this file, a
    backward seek aimed at ~23.3s landed at 27.8s instead, more than 4s
    past the END of the search window, so the scan's very first decoded
    frame already exceeded `target_seconds + window_seconds` and the
    function returned None immediately, even though the target frame
    decodes perfectly fine via plain sequential playback from the start.
    Old ASF/WMV files with sparse keyframe indexes seem to be the trigger
    (not reproduced on any of the mp4/mov/mts/m2ts/mpg samples this
    pipeline was originally validated against), but nothing about the
    fix below is format-specific: whenever the seek-based scan comes back
    empty, and the seek wasn't already starting from the true beginning,
    retry with one full sequential decode from frame zero instead of
    trusting the seek a second time. This is strictly a fallback (only
    paid for the rare case where the seek-based scan already found
    nothing), not a general slowdown.

    HDR-tagged sources (color_transfer=smpte2084/arib-std-b67) are
    dispatched to _extract_frame_near_timestamp_ffmpeg() instead, since
    tone-mapping them needs the zscale filter, which PyAV's own bundled
    libavfilter build doesn't have (see that function's docstring).
    width/height are only used on that path -- required there (raw
    ffmpeg_frame_iterator() pipe needs to know the frame size), unused
    on the PyAV path below, which gets dimensions from the container
    itself.
    """
    if is_hdr_transfer(color_transfer):
        return _extract_frame_near_timestamp_ffmpeg(
            path, target_seconds, avg_fps, field_order, box, reference_bgr,
            window_seconds, width, height, color_transfer, sar_scale_width,
        )

    container = av.open(path)
    try:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'

        # Frame time must be computed relative to the stream's OWN start
        # pts, not raw pts=0 -- some real files (old camcorder-era MPGs)
        # have a nonzero start offset that otherwise silently shifts
        # every frame's computed time by a few frames' worth. Expressed
        # in real seconds (not raw pts units) up front, since frames
        # coming back out of the yadif filter graph below carry a
        # DIFFERENT time_base than the stream's own -- confirmed
        # 2026-09-11 on a real interlaced .m2ts file: yadif's mode=0
        # output frames report time_base=1/180000 against the stream's
        # own 1/90000, exactly double, silently doubling every computed
        # frame_time for any deinterlaced frame if the stream's time_base
        # were (as this used to do) applied uniformly to both. Each
        # frame's pts must always be converted through its OWN
        # `.time_base` attribute, never the outer stream's, once it may
        # have passed through a filter graph.
        start_seconds = float(
            (stream.start_time if stream.start_time is not None else 0) * stream.time_base
        )

        def scan_from_current_position():
            graph = None
            needs_deinterlace = field_order not in ('progressive', 'unknown')
            needs_sar_fix = sar_scale_width is not None
            if needs_deinterlace or needs_sar_fix:
                # scale IS available in PyAV's own bundled libavfilter
                # build (confirmed 2026-09-22 -- unlike zscale, which
                # HDR tone-mapping needs and PyAV lacks), so non-square-
                # pixel correction can stay on this path rather than
                # needing the ffmpeg-subprocess dispatch HDR requires.
                graph = av.filter.Graph()
                buf = graph.add_buffer(template=stream)
                last = buf
                if needs_deinterlace:
                    yadif = graph.add('yadif', 'mode=0')
                    last.link_to(yadif)
                    last = yadif
                if needs_sar_fix:
                    scale = graph.add('scale', f'{sar_scale_width}:ih')
                    last.link_to(scale)
                    setsar = graph.add('setsar', '1')
                    scale.link_to(setsar)
                    last = setsar
                sink = graph.add('buffersink')
                last.link_to(sink)
                graph.configure()

            best_arr = None
            best_diff = None
            for packet in container.demux(stream):
                for frame in packet.decode():
                    candidates = [frame]
                    if graph is not None:
                        graph.push(frame)
                        candidates = []
                        while True:
                            try:
                                candidates.append(graph.pull())
                            except Exception:
                                break
                    for out_frame in candidates:
                        pts = out_frame.pts if out_frame.pts is not None else 0
                        tb = out_frame.time_base if out_frame.time_base is not None else stream.time_base
                        frame_time = _frame_seconds(pts, tb, start_seconds)
                        if frame_time > target_seconds + window_seconds:
                            return best_arr
                        if frame_time < target_seconds - window_seconds:
                            continue
                        arr = out_frame.to_ndarray(format='bgr24')
                        # ffmpeg's raw pipe (used elsewhere in this file)
                        # auto-applies the container's rotation side-data;
                        # PyAV does not, so it's applied explicitly here.
                        if rotation:
                            arr = np.rot90(arr, k=round(rotation / 90) % 4)
                        crop = VideoFaceExtractor._square_thumbnail(arr, box)
                        d = _mean_abs_pixel_diff(crop, reference_bgr)
                        if d is not None and (best_diff is None or d < best_diff):
                            best_diff = d
                            best_arr = arr
            return best_arr

        seek_target = max(0.0, target_seconds - window_seconds)
        container.seek(int(seek_target * av.time_base), backward=True, any_frame=False, stream=None)
        best_arr = scan_from_current_position()
        if best_arr is None and seek_target > 0:
            container.seek(0, backward=True, any_frame=False, stream=None)
            best_arr = scan_from_current_position()
        return best_arr
    finally:
        container.close()


def _nearest_confident_detection(arr, det_model, min_score, old_cx, old_cy):
    """Shared by both locate_confident_face_near_timestamp() variants --
    runs a full-frame detection on one already-decoded frame and returns
    whichever confident candidate's center lands nearest (old_cx, old_cy),
    or None if nothing in the frame clears min_score."""
    bboxes, kpss = det_model.detect(arr, max_num=0, metric='default')
    if bboxes.shape[0] == 0:
        return None
    confident = bboxes[:, 4] >= min_score
    if not confident.any():
        return None
    idxs = np.where(confident)[0]
    centers = np.stack([
        (bboxes[idxs, 0] + bboxes[idxs, 2]) / 2,
        (bboxes[idxs, 1] + bboxes[idxs, 3]) / 2,
    ], axis=1)
    dists = np.linalg.norm(centers - np.array([old_cx, old_cy]), axis=1)
    nearest = idxs[int(np.argmin(dists))]
    return bboxes[nearest, :4].tolist(), kpss[nearest].tolist(), float(bboxes[nearest, 4])


def _locate_confident_face_near_timestamp_ffmpeg(path, target_seconds, avg_fps, width, height,
                                                   field_order, old_box, det_model, min_score,
                                                   window_seconds, color_transfer,
                                                   sar_scale_width=None, accept=None, time_range=None):
    """HDR-source variant of locate_confident_face_near_timestamp()'s
    search -- same reasoning as _extract_frame_near_timestamp_ffmpeg
    (confirmed 2026-11-08, face 1146073: PyAV's own bundled libavfilter
    build lacks the zscale filter HDR tone-mapping needs, so the plain
    PyAV path below decodes HDR sources as washed-out/wrong-colored raw
    pixel data -- real enough to suppress or confuse full-frame detection,
    and regardless, any confident match found that way would still get
    saved as a washed-out thumbnail, exactly the user-visible regression
    this was built to fix). Decodes via the same ffmpeg_frame_iterator()/
    build_vf_filter() chain the main extraction pipeline already uses
    (which includes the HDR tone-map filter) instead of PyAV, collects
    every frame within the window, then runs the identical full-frame-
    detection + nearest-to-old-box search as the PyAV path below. ffmpeg's
    own raw pipe already auto-applies any container rotation, unlike
    PyAV -- no separate rotation step needed here. Only reached for
    HDR-tagged videos; every other video keeps using the PyAV path."""
    vf_filter = build_vf_filter(field_order, color_transfer, sar_scale_width=sar_scale_width)

    def collect(seek_seconds):
        frames = []
        n = 0
        for frame in ffmpeg_frame_iterator(path, width, height, vf_filter=vf_filter, seek_seconds=seek_seconds):
            t = seek_seconds + n / avg_fps
            n += 1
            if t > target_seconds + window_seconds:
                break
            if t >= target_seconds - window_seconds:
                frames.append((t, frame.copy()))
        return frames

    seek_seconds = max(0.0, target_seconds - window_seconds)
    candidates = collect(seek_seconds)
    if not candidates and seek_seconds > 0:
        # Same fallback as the PyAV path's own WMV/ASF seek-overshoot fix
        # (2026-09-11) -- a fast seek can land well past the target
        # window on some files; retry with a full sequential decode from
        # the start rather than trusting it twice.
        candidates = collect(0)
    if time_range is not None:
        candidates = [c for c in candidates if time_range[0] <= c[0] <= time_range[1]]
    if not candidates:
        return None
    candidates.sort(key=lambda c: abs(c[0] - target_seconds))

    l, t, r, b = old_box
    old_cx, old_cy = (l + r) / 2, (t + b) / 2
    for frame_time, arr in candidates:
        found = _nearest_confident_detection(arr, det_model, min_score, old_cx, old_cy)
        if found is not None and (accept is None or accept(arr, *found)):
            box, kps, score = found
            return arr, box, kps, score, frame_time
    return None


def locate_confident_face_near_timestamp(path, target_seconds, field_order, rotation,
                                          old_box, det_model, min_score,
                                          window_seconds=1.5, color_transfer=None,
                                          sar_scale_width=None, avg_fps=None,
                                          width=None, height=None, accept=None, time_range=None):
    """Remediation helper for a video face whose stored box/kps don't
    actually bound a real face at its own target_seconds (see
    audit_video_face_geometry.py / CLAUDE.md's 2026-10-29 write-up) --
    scans a window of real frames around the target, running a fresh
    FULL-FRAME detection (det_model, not a crop-restricted search) on
    each, and returns the first confident candidate whose center lands
    nearest old_box -- not simply the most confident face anywhere in
    the window, since another person may also be in frame.

    Unlike extract_frame_near_timestamp() (which finds the frame
    matching an ALREADY-TRUSTED reference crop), this has no reference
    to trust -- the whole point is the original box/thumbnail are
    suspect. Candidates are checked in order of increasing distance
    from target_seconds (closest first) so a real match at or near the
    original moment is preferred over a more distant one, with an early
    exit once a confident match is found (bounds real per-face cost
    rather than always decoding the full window).

    Returns (frame_bgr, box, kps, det_score, frame_seconds) for the
    best candidate found, or None if nothing confident turned up
    anywhere in the window.

    accept, if given, is called as accept(frame, box, kps, score) on each
    frame's nearest confident detection; a frame whose detection it
    rejects is skipped and the search moves on to the next-closest frame.
    video_geometry.find_clear_frame() uses it to require the same subject
    (box overlap) and a thumbnail that passes the clear-face check --
    without it, "nearest confident face" can be a different person.
    time_range=(lo, hi), if given, only considers frames in that span --
    the face's own appearance span: outside it the same spot can belong
    to a different group.

    HDR-tagged sources (color_transfer=smpte2084/arib-std-b67) are
    dispatched to _locate_confident_face_near_timestamp_ffmpeg() instead
    -- found 2026-11-08 (face 1146073, reported as a washed-out video
    thumbnail): this function previously always used the plain PyAV path
    below regardless of color_transfer, which decodes an HDR source as
    raw, un-tone-mapped (washed-out) pixel data -- the one write path in
    this file that had this gap, since every other caller that writes a
    thumbnail already sources frames via extract_frame_near_timestamp()
    or _compute_candidate_groups()'s frame_pixels, both already HDR-
    aware. avg_fps/width/height are only used on that path (the raw
    ffmpeg_frame_iterator() pipe needs them); unused on the PyAV path
    below, which gets dimensions from the container itself."""
    if is_hdr_transfer(color_transfer):
        return _locate_confident_face_near_timestamp_ffmpeg(
            path, target_seconds, avg_fps, width, height, field_order,
            old_box, det_model, min_score, window_seconds, color_transfer,
            sar_scale_width, accept=accept, time_range=time_range,
        )

    container = av.open(path)
    try:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        start_seconds = float(
            (stream.start_time if stream.start_time is not None else 0) * stream.time_base
        )

        needs_deinterlace = field_order not in ('progressive', 'unknown')
        needs_sar_fix = sar_scale_width is not None
        graph = None
        if needs_deinterlace or needs_sar_fix:
            graph = av.filter.Graph()
            buf = graph.add_buffer(template=stream)
            last = buf
            if needs_deinterlace:
                yadif = graph.add('yadif', 'mode=0')
                last.link_to(yadif)
                last = yadif
            if needs_sar_fix:
                scale = graph.add('scale', f'{sar_scale_width}:ih')
                last.link_to(scale)
                setsar = graph.add('setsar', '1')
                scale.link_to(setsar)
                last = setsar
            sink = graph.add('buffersink')
            last.link_to(sink)
            graph.configure()

        l, t, r, b = old_box
        old_cx, old_cy = (l + r) / 2, (t + b) / 2

        candidates = []  # (frame_time, arr)
        seek_target = max(0.0, target_seconds - window_seconds)
        container.seek(int(seek_target * av.time_base), backward=True, any_frame=False, stream=None)
        for packet in container.demux(stream):
            for frame in packet.decode():
                out_frames = [frame]
                if graph is not None:
                    graph.push(frame)
                    out_frames = []
                    while True:
                        try:
                            out_frames.append(graph.pull())
                        except Exception:
                            break
                for out_frame in out_frames:
                    pts = out_frame.pts if out_frame.pts is not None else 0
                    tb = out_frame.time_base if out_frame.time_base is not None else stream.time_base
                    frame_time = _frame_seconds(pts, tb, start_seconds)
                    if frame_time > target_seconds + window_seconds:
                        break
                    if frame_time < target_seconds - window_seconds:
                        continue
                    arr = out_frame.to_ndarray(format='bgr24')
                    if rotation:
                        arr = np.rot90(arr, k=round(rotation / 90) % 4)
                    candidates.append((frame_time, arr))
            else:
                continue
            break

        if time_range is not None:
            candidates = [c for c in candidates if time_range[0] <= c[0] <= time_range[1]]
        if not candidates:
            return None
        candidates.sort(key=lambda c: abs(c[0] - target_seconds))

        for frame_time, arr in candidates:
            found = _nearest_confident_detection(arr, det_model, min_score, old_cx, old_cy)
            if found is not None and (accept is None or accept(arr, *found)):
                box, kps, score = found
                return arr, box, kps, score, frame_time
        return None
    finally:
        container.close()


def sample_stride(fps):
    return max(1, round(fps * (20 / 30.0) / STRIDE_DIVISOR))


# ---------------------------------------------------------------------------
# Django/ONNX orchestration layer
# ---------------------------------------------------------------------------

class VideoAlreadyHasFaces(Exception):
    pass


def _remove_file_quietly(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# Every field VideoFaceExtractor._set_face_box_and_thumbnail() can change --
# for callers saving with update_fields (face_manager/safe_save.py).
BOX_AND_THUMBNAIL_FIELDS = [
    'box_left', 'box_top', 'box_right', 'box_bottom', 'kps', 'det_score', 'relative_size',
    'video_thumbnail_frame_seconds', 'face_thumbnail', 'video_geometry_status',
]

def set_video_face_geometry(face, box, kps, img_w, img_h, timestamp_seconds=None, det_score=None):
    """Sets a video face's box, kps, det_score, relative_size and thumbnail
    time from a detection in an img_w x img_h frame; doesn't save. Resets
    video_geometry_status to NULL (unchecked) -- a caller that has checked
    this frame sets it afterwards."""
    l, t, r, b = box
    # New geometry hasn't been checked: the hourly sweep re-checks any
    # face left at NULL (face_manager/video_geometry.py).
    face.video_geometry_status = None
    face.box_left = max(1, int(l))
    face.box_top = max(1, int(t))
    face.box_right = min(img_w, max(face.box_left + 1, int(r)))
    face.box_bottom = min(img_h, max(face.box_top + 1, int(b)))

    # kps can legitimately extend beyond the frame bounds -- the
    # detector's own box/kps regression both extrapolate past what's
    # actually visible when a face is extremely close to the camera
    # (confirmed 2026-11-08, real production IntegrityError against
    # face_kps_within_box_margin: the RAW box/kps are mutually
    # consistent, but the box above gets clamped to the frame while
    # kps was left untouched, breaking that consistency). Clamp kps
    # to the same frame bounds the box is clamped to, so the two stay
    # consistent with each other -- this never discards a real face,
    # it only brings an out-of-frame landmark back to the visible
    # edge, same idea as the box clamp just above.
    kps_arr = np.asarray(kps, dtype=float).reshape(-1, 2)
    kps_arr[:, 0] = np.clip(kps_arr[:, 0], 0, img_w)
    kps_arr[:, 1] = np.clip(kps_arr[:, 1], 0, img_h)
    face.kps = kps_arr.reshape(-1).tolist()
    if det_score is not None:
        face.det_score = float(det_score)

    # Same formula face_extract_encode.py uses for image faces --
    # min(box_w, box_h) / min(frame_w, frame_h). Never computed here
    # before (found 2026-11-12: 96% of all relative_size-missing
    # faces are video-sourced, silently failing any collection's
    # min_face_relative_size floor and the classification size-nudge
    # regardless of how good the detection actually is). Computed
    # from the already-clamped box, so it's always in (0, 1].
    box_w = face.box_right - face.box_left
    box_h = face.box_bottom - face.box_top
    frame_min_dim = min(img_w, img_h)
    face.relative_size = min(box_w, box_h) / frame_min_dim if frame_min_dim > 0 else 0
    if timestamp_seconds is not None:
        face.video_thumbnail_frame_seconds = clamp_to_duration(
            face.source_video_file, timestamp_seconds, 'video_thumbnail_frame_seconds'
        )


def clamp_to_duration(video_obj, seconds, label):
    """VideoFaceExtractor._clamp_to_duration() -- see its docstring."""
    duration = video_obj.duration_seconds
    if duration is None or seconds <= duration:
        return seconds
    settings.LOGGER.warning(
        "video_face_pipeline: %s timestamp %.2fs exceeds video %s's own "
        "duration %.2fs (file=%s) -- clamping to duration. This points "
        "at a real timestamp-computation bug, not expected behavior.",
        label, seconds, video_obj.id, duration, video_obj.filename,
    )
    return duration


# When choosing a new face's thumbnail, how many of its group's
# representative frames to try (largest box first) before searching the
# video around the best one instead -- bounds the cost for a group whose
# subject never faces the camera.
MAX_THUMBNAIL_REPS_TO_CHECK = 8


class VideoFaceExtractor(object):
    """One instance per batch run (reuses loaded models + the gallery
    cache across many videos, same convention as FaceExtractor/
    faceAssigner elsewhere in this codebase)."""

    def __init__(self):
        self.det_model = self._load_det500m_with_fallback()
        self.det_model.prepare(ctx_id=-1, det_size=(640, 640))
        rec_app = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'])
        rec_app.prepare(ctx_id=-1, det_size=(640, 640))
        self.rec_model = rec_app.models['recognition']
        self.det10g_model = rec_app.models['detection']

        from facenet_pytorch import InceptionResnetV1
        self.facenet_model = InceptionResnetV1(pretrained='vggface2').eval()

        self.blank_face_person = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self._face_assigner = None  # lazily built on first use, reused across videos
        # Thumbnail files written by the current process_video() call, so
        # discard_unreferenced_thumbnails() can clean up after a rollback.
        # None outside process_video() -- other callers don't track.
        self._written_thumbnail_names = None

    DET500M_PATH = '/root/.insightface/models/buffalo_s/det_500m.onnx'

    @classmethod
    def _load_det500m_with_fallback(cls):
        """buffalo_l (used for recognition/det_10g above) and antelopev2
        are already pre-populated in this project's model volume; buffalo_s
        (only used here, for the lightweight bulk-sampling detector) was
        not, and model_zoo.get_model() -- unlike FaceAnalysis(name=...) --
        only checks the file exists rather than downloading it, so this
        crashed the first time this pipeline ran for real (2026-09-08).
        Self-heals by triggering the same auto-download FaceAnalysis(name=
        'buffalo_s') already does internally, once, if the direct load
        fails -- so a fresh deploy/wiped model volume doesn't hit this
        same silent trap again. Requires outbound internet access for
        that one-time ~120MB download (confirmed available in this
        environment); if that's ever not the case, this still fails, just
        with a clearer error than the original bare AssertionError."""
        if not os.path.exists(cls.DET500M_PATH):
            settings.LOGGER.warning(
                "buffalo_s model pack missing at %s -- downloading it now "
                "(one-time, ~120MB).", cls.DET500M_PATH
            )
            FaceAnalysis(name='buffalo_s').prepare(ctx_id=-1)
        return model_zoo.get_model(cls.DET500M_PATH)

    @property
    def face_assigner(self):
        if self._face_assigner is None:
            from assign_faces import faceAssigner
            self._face_assigner = faceAssigner()
            self._face_assigner.load_encodings()
        return self._face_assigner

    def discard_unreferenced_thumbnails(self):
        """Deletes thumbnail files the last process_video() call wrote that
        no Face row refers to -- i.e. ones whose rows were rolled back
        after a timeout or failure (audit item S1). A rollback removes the
        rows but not the files. Safe to call more than once."""
        written = getattr(self, '_written_thumbnail_names', None) or []
        for name in written:
            if Face.objects.filter(face_thumbnail=name).exists():
                continue
            try:
                os.remove(Face._meta.get_field('face_thumbnail').storage.path(name))
            except FileNotFoundError:
                pass
        self._written_thumbnail_names = []

    def _encode_insightface(self, frame, kps):
        kps_arr = np.array(kps, dtype=np.float32).reshape(5, 2)
        face = insightface.app.common.Face(kps=kps_arr)
        return self.rec_model.get(frame, face)

    def _encode_facenet(self, frame, kps):
        kps_arr = np.array(kps, dtype=np.float32).reshape(5, 2)
        aligned = face_align.norm_crop(frame, kps_arr, image_size=112)
        aligned = cv2.resize(aligned, (FACENET_INPUT_SIZE, FACENET_INPUT_SIZE))
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        tensor = (tensor - 127.5) / 128.0
        with torch.no_grad():
            emb = self.facenet_model(tensor)
        return emb.squeeze(0).numpy()

    def _redetect_in_crop(self, frame, box, pad_pct=REDETECT_PAD_PCT, min_score=REDETECT_MIN_SCORE):
        l, t, r, b = box
        w, h = r - l, b - t
        l2 = max(0, int(l - w * pad_pct))
        t2 = max(0, int(t - h * pad_pct))
        r2 = min(frame.shape[1], int(r + w * pad_pct))
        b2 = min(frame.shape[0], int(b + h * pad_pct))
        crop = frame[t2:b2, l2:r2]
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            return None
        bboxes, kpss = self.det10g_model.detect(crop, max_num=0, metric='default')
        if bboxes.shape[0] == 0:
            return None
        full = bboxes[:, :4] + np.array([l2, t2, l2, t2])
        # The confident candidate that overlaps the track's own box most
        # -- not the most confident one, which can be a neighbouring face
        # inside the padded crop (REDETECT_MIN_TRACK_IOU). A crop with no
        # confident face on the track's box returns None: the box may
        # itself be wrong (REDETECT_MIN_SCORE), and the caller falls back.
        best = _best_overlapping_candidate(full, bboxes[:, 4], box, min_score)
        if best is None:
            return None
        kps_out = (kpss[best] + np.array([l2, t2])).tolist()
        return full[best].tolist(), kps_out, float(bboxes[best, 4])

    def _redetect_full_frame_nearest(self, frame, box, min_score=REDETECT_MIN_SCORE):
        """Fallback for when _redetect_in_crop() comes back empty-handed
        -- rather than trusting `box` as-is (the crop-redetect's own
        failure is itself evidence `box` might already be wrong, not
        just imprecise -- see REDETECT_MIN_SCORE), re-runs the lightweight
        detector across the WHOLE frame (fresh, full-image search, not
        restricted to any possibly-already-wrong region) and picks
        the CONFIDENT candidate that overlaps `box` most -- not simply the
        single highest-confidence face in the frame, since another person
        may also be in frame and more prominent. Returns None if no
        confident face overlaps the track's box (REDETECT_MIN_TRACK_IOU):
        a face elsewhere is someone else, not this track."""
        bboxes, kpss = self.det_model.detect(frame, max_num=0, metric='default')
        if bboxes.shape[0] == 0:
            return None
        nearest = _best_overlapping_candidate(bboxes[:, :4], bboxes[:, 4], box, min_score)
        if nearest is None:
            return None
        box_out = bboxes[nearest, :4].tolist()
        kps_out = kpss[nearest].tolist()
        score_out = float(bboxes[nearest, 4])
        return box_out, kps_out, score_out

    @staticmethod
    def _square_thumbnail(frame, box, extension_mult=2):
        """Adapted from FaceExtractor.get_square_face_img (same margin
        logic/thumbnail size), without the ImageFile-specific type check
        -- frame here is a raw decoded video frame, not tied to any
        Django model."""
        img_h, img_w, _ = frame.shape
        bb_l, bb_t, bb_r, bb_b = box
        bb_l = max(0, bb_l)
        bb_t = max(0, bb_t)
        bb_r = min(bb_r, img_w)
        bb_b = min(bb_b, img_h)

        face_h = bb_b - bb_t
        face_w = bb_r - bb_l
        face_center_vert = (bb_b - bb_t) // 2 + bb_t
        face_center_horiz = (bb_r - bb_l) // 2 + bb_l

        vert_margin = min(face_center_vert, img_h - face_center_vert)
        horiz_margin = min(face_center_horiz, img_w - face_center_horiz)
        detection_max_dim = max(face_h, face_w)
        max_allowable_margin = min(vert_margin, horiz_margin)
        ideal_thumbnail_margin = detection_max_dim * extension_mult // 2
        actual_margin = min(ideal_thumbnail_margin, max_allowable_margin)
        actual_margin = max(actual_margin, detection_max_dim // 2)

        chip_l = int(face_center_horiz - actual_margin)
        chip_r = int(face_center_horiz + actual_margin)
        chip_t = int(face_center_vert - actual_margin)
        chip_b = int(face_center_vert + actual_margin)

        left_pad = right_pad = top_pad = bot_pad = 0
        if chip_l < 0:
            left_pad, chip_l = -chip_l, 0
        if chip_r > img_w:
            right_pad, chip_r = chip_r - img_w, img_w
        if chip_t < 0:
            top_pad, chip_t = -chip_t, 0
        if chip_b > img_h:
            bot_pad, chip_b = chip_b - img_h, img_h

        thumb = frame[chip_t:chip_b, chip_l:chip_r]
        thumb = np.pad(thumb, ((top_pad, bot_pad), (left_pad, right_pad), (0, 0)), 'constant')
        # NOTE: no BGR->RGB conversion here, unlike FaceExtractor's own
        # get_square_face_img() (which this was adapted from) -- that
        # function's input is already RGB (PIL-decoded, via
        # common.open_img_oriented), so its own cvtColor(BGR2RGB) call is
        # actually undoing that RGB order back to BGR, which cv2.imencode
        # below then correctly re-interprets as BGR and writes a normal-
        # looking JPEG -- a double-swap that happens to cancel out. This
        # function's `frame` is genuinely BGR to begin with (raw ffmpeg
        # pipe, -pix_fmt bgr24), so it's already in the order cv2.imencode
        # expects -- adding the same cvtColor call here (as an earlier
        # version of this function did) applies only ONE swap, producing
        # a thumbnail with red/blue channels genuinely reversed.
        return cv2.resize(thumb, settings.FACE_THUMBNAIL_SIZE)

    def _detect_and_track(self, video_path, width, height, fps, vf_filter):
        stride = sample_stride(fps)
        sampled = []
        idx = 0
        # Opportunistically cache every sampled frame that had >=1
        # detection, up to MAX_CACHED_FRAME_BYTES total -- lets
        # _pool_representative_frames skip its own second full decode
        # entirely for the (typical) case where the handful of frames it
        # ends up needing were already retained here, at zero extra decode
        # cost (this loop already holds each frame in memory momentarily
        # regardless). Bounded rather than unconditional: a multi-hour
        # compiled home-movie tape with a face in nearly every sampled
        # frame could otherwise retain gigabytes of full frames for a
        # single video -- once the cap is hit, caching just stops (the
        # detection loop itself is untouched/uninterrupted) and
        # _pool_representative_frames transparently falls back to its own
        # original full-second-decode path, exactly as before this change,
        # so correctness never depends on the cap being sized right.
        frame_cache = {}
        cache_bytes = 0
        cache_capped = False
        for frame in ffmpeg_frame_iterator(video_path, width, height, vf_filter=vf_filter):
            if idx % stride == 0:
                bboxes, kpss = self.det_model.detect(frame, max_num=0, metric='default')
                boxes = bboxes[:, :4].tolist() if bboxes.shape[0] else []
                scores = bboxes[:, 4].tolist() if bboxes.shape[0] else []
                kps_list = kpss.tolist() if kpss is not None and bboxes.shape[0] else []
                sampled.append((idx, boxes, scores, kps_list))
                if boxes and not cache_capped:
                    if cache_bytes + frame.nbytes > MAX_CACHED_FRAME_BYTES:
                        cache_capped = True
                    else:
                        frame_cache[idx] = frame.copy()
                        cache_bytes += frame.nbytes
            idx += 1
        # idx is now the true total decoded frame count -- returned so the
        # caller can derive a REAL fps (total_frames / known duration)
        # instead of trusting ffprobe's r_frame_rate/avg_frame_rate, either
        # of which can be wrong for a given file in different ways (see
        # process_video's real_fps comment for the real case that proved
        # this necessary).
        return _iou_track(sampled), stride, idx, frame_cache, cache_capped

    def _pool_representative_frames(self, video_path, width, height, vf_filter, tracks,
                                     frame_cache=None, cache_capped=True):
        """Picks each track's best N_BEST_FRAMES_PER_TRACK frames (by
        det_score*area), re-detects each with det_10g, and encodes with
        both models. Mutates each track dict in place, adding
        'reps': [{'emb_if','emb_fn','frame_idx','box'}...].

        frame_cache (from _detect_and_track) already holds full pixel
        data for most/all sampled-with-a-detection frames -- reused
        directly instead of a second full decode whenever it covers every
        frame this call ends up needing. Falls back to the original
        decode-the-whole-video-again path (unchanged) whenever the cache
        was capped or is otherwise missing something needed, so
        correctness never depends on the cache being complete."""
        needed_frames = set()
        for t in tracks:
            quality = []
            for box, score in zip(t['boxes'], t['scores']):
                l, tt, r, b = box
                area = max(0, r - l) * max(0, b - tt)
                quality.append(score * area)
            best_idxs = np.argsort(quality)[::-1][:N_BEST_FRAMES_PER_TRACK]
            t['best_idxs'] = best_idxs
            for i in best_idxs:
                needed_frames.add(t['frames'][i])

        frame_cache = frame_cache or {}
        if cache_capped or not needed_frames.issubset(frame_cache.keys()):
            frame_pixels = {}
            idx = 0
            for frame in ffmpeg_frame_iterator(video_path, width, height, vf_filter=vf_filter):
                if idx in needed_frames:
                    frame_pixels[idx] = frame.copy()
                idx += 1
        else:
            frame_pixels = {idx: frame_cache[idx] for idx in needed_frames}

        for t in tracks:
            reps = []
            for i in t['best_idxs']:
                frame_idx = t['frames'][i]
                frame = frame_pixels[frame_idx]
                orig_box = t['boxes'][i]
                redet = self._redetect_in_crop(frame, orig_box)
                if redet is None:
                    # The crop-restricted redetect wasn't confident --
                    # per REDETECT_MIN_SCORE's own comment, that's real
                    # evidence `orig_box` itself may already be wrong
                    # (not just imprecise), so don't trust it blindly.
                    # Re-search the WHOLE frame fresh instead, picking
                    # whichever confident candidate is nearest to
                    # orig_box, before falling further back to orig_box
                    # itself as a last resort.
                    redet = self._redetect_full_frame_nearest(frame, orig_box)
                # Falls back to the original (lighter det_500m) sampling
                # pass's own score only if BOTH the crop redetect and the
                # full-frame re-search above failed to find anything
                # confident -- same fallback shape as the existing
                # box_use/kps_use fallback, just carrying the score
                # along with it.
                if redet is not None:
                    box_use, kps_use, score_use = redet
                else:
                    box_use, kps_use, score_use = orig_box, t['kps'][i], t['scores'][i]
                emb_if = self._encode_insightface(frame, kps_use)
                emb_fn = self._encode_facenet(frame, kps_use)
                reps.append({'emb_if': emb_if, 'emb_fn': emb_fn, 'frame_idx': frame_idx,
                             'box': box_use, 'kps': kps_use, 'det_score': score_use})
            t['reps'] = reps
        return frame_pixels

    def _classify_and_pick_thumbnail(self, face, pooled_reps, frame_pixels, fps, current_rep=None):
        """face is an already-saved Face row (source_video_file/box/kps/
        thumbnail all set from a provisional -- largest-box -- frame,
        face_encoding_512 set to the group centroid). Runs the real,
        untouched classify_unassigned() against it; if that produces a
        confident match (poss_ident1 not one of the ignore sentinels),
        re-picks the thumbnail as whichever pooled frame has the highest
        sim_99th against that SPECIFIC person's own gallery, and updates
        the Face row's box/kps/thumbnail to that frame. Returns nothing;
        mutates and re-saves `face` in place if the thumbnail changes."""
        self.face_assigner.classify_unassigned(face)
        face.refresh_from_db()

        if face.poss_ident1 is None or face.poss_ident1.person_name in settings.IGNORED_NAMES:
            return  # no confident match -- keep the provisional (largest-box) thumbnail

        fa = self.face_assigner
        person_id = face.poss_ident1_id
        if person_id not in fa.gallery_offsets:
            return
        lo, hi = fa.gallery_offsets[person_id]

        scored = []
        for rep in pooled_reps:
            emb = rep['emb_if']
            query_norm = np.linalg.norm(emb)
            similarity = (emb @ fa.all_embeddings[:, lo:hi]) / (fa.all_norms[lo:hi] * query_norm)
            scored.append((float(np.percentile(similarity, 99)), rep))
        # Most like the matched person first, but only a frame whose
        # thumbnail shows a clear face (audit item H6) -- otherwise the
        # re-pick could swap a clear thumbnail for a weak one.
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best_rep = next((rep for _, rep in scored if self._rep_is_clear(rep, frame_pixels)), None)
        if best_rep is None or best_rep is current_rep:
            return

        frame = frame_pixels[best_rep['frame_idx']]
        try:
            # The replaced (provisional) thumbnail is deleted only once the
            # save commits, and only the fields this changes are written
            # (audit item H2) -- the face was already saved once, so it's
            # visible to the frontend while classification ran.
            replaced = self._set_face_box_and_thumbnail(
                face, frame, best_rep['box'], best_rep['kps'], best_rep['frame_idx'] / fps,
                det_score=best_rep['det_score'], delete_replaced_thumbnail=False,
            )
            face.video_geometry_status = video_geometry.OK
            # A real CHECK-constraint-violating save() must not poison
            # the OUTER transaction this runs inside (process_video()'s
            # per-video transaction, audit item S1) -- the savepoint
            # contains a failed save to just this statement.
            with transaction.atomic():
                face.save(update_fields=BOX_AND_THUMBNAIL_FIELDS)
                if isinstance(replaced, str):
                    transaction.on_commit(lambda path=replaced: _remove_file_quietly(path))
        except VideoProcessingTimeout:
            raise  # never swallowed -- see process_video()
        except Exception as e:
            # Real gap found 2026-11-09, investigating whether the
            # already-fixed (2026-11-08) face_kps_within_box_margin bug
            # was fully closed: process_video()'s OWN _set_face_box_and_
            # thumbnail()+save() call (the provisional/first save) was
            # already wrapped to skip just one bad candidate -- but this
            # SECOND call site (the confident-match thumbnail re-pick)
            # had no such guard, so a failure here still propagated all
            # the way out of process_video() and aborted the WHOLE
            # video's remaining candidates, same severity as the
            # original bug just via a different code path. The failed
            # UPDATE itself leaves the DB row's box/kps/thumbnail field
            # at their already-valid provisional values (an UPDATE that
            # violates a CHECK constraint is rejected atomically, never
            # partially applied) -- the only real residual risk is the
            # provisional thumbnail FILE having already been deleted by
            # _set_face_box_and_thumbnail() before this exception fired
            # (a real, pre-existing property of that function, not
            # something fixed here), which would otherwise orphan the
            # DB's still-correct filename reference. Left alone rather
            # than solved here a second time: remediate_video_face_
            # geometry.py (this same session) already detects and
            # recovers exactly that "thumbnail file missing" case on a
            # later run, via its own real-fix path.
            log_error(
                'video_face_pipeline._classify_and_pick_thumbnail',
                f'face {face.id} (video {face.source_video_file_id}) thumbnail '
                f're-pick failed, keeping the provisional thumbnail instead: '
                f'{concise_db_error(e)}',
            )
            # The row kept its provisional thumbnail -- and its status.
            face.refresh_from_db(fields=['video_geometry_status'])

    @staticmethod
    def _clamp_to_duration(video_obj, seconds, label):
        """A computed video_*_timestamp_seconds value should never exceed
        the video's own real duration -- but a real bug (2026-09-09,
        confirmed on /videos/Our_Home_Videos/2020/20200618_221605.mp4,
        source_video_file id 368) produced timestamps up to ~4x the real
        199.5s duration, root cause not yet fully diagnosed (raw decoded
        frame count vs. avg_frame_rate*duration mismatch under
        investigation). This is a safety net, not a fix for whatever
        produces an out-of-range value in the first place -- clamps to
        the video's own duration and logs loudly, so a face still gets a
        usable (if approximate) timestamp instead of one that points past
        the end of the file, while leaving a clear trail to investigate
        rather than silently masking a real miscalculation."""
        return clamp_to_duration(video_obj, seconds, label)

    def _set_face_box_and_thumbnail(self, face, frame, box, kps, timestamp_seconds=None, det_score=None,
                                    delete_replaced_thumbnail=True):
        """Sets the box/kps/etc. on `face` and writes its new thumbnail
        file; doesn't save the row. With delete_replaced_thumbnail=False
        the previous thumbnail file is left in place and its path
        returned (None if there's nothing to delete), so a caller can
        delete it only once its save has actually committed -- deleting
        first left a face pointing at a deleted file whenever the save
        then failed (audit item H2)."""
        img_h, img_w, _ = frame.shape
        set_video_face_geometry(face, box, kps, img_w, img_h, timestamp_seconds, det_score)

        # This is called a second time, on the same already-saved `face`,
        # by _classify_and_pick_thumbnail() when a confident gallery match
        # re-picks a better representative frame -- Django's FieldFile
        # never deletes the file it's replacing on a plain reassignment,
        # and the new save gets its own random-suffixed name (the
        # provisional and re-picked frames don't share deterministic
        # filenames), so the first call's thumbnail file would otherwise
        # be silently orphaned. Found 2026-10-08 while root-causing a
        # real 188K-file orphaned-face-thumbnail backlog. No-op on the
        # first call (nothing saved yet).
        try:
            old_thumbnail_path = face.face_thumbnail.path
        except ValueError:
            old_thumbnail_path = None

        thumbnail = self._square_thumbnail(frame, box)
        is_success, buffer_img = cv2.imencode('.jpg', thumbnail)
        temp_thumb = BytesIO(buffer_img)
        temp_thumb.seek(0)
        thumb_filename = f'video{face.source_video_file_id}_group_{face.id or "new"}.jpg'
        face.face_thumbnail.save(thumb_filename, ContentFile(temp_thumb.read()), save=False)
        if getattr(self, '_written_thumbnail_names', None) is not None:
            self._written_thumbnail_names.append(face.face_thumbnail.name)
        temp_thumb.close()

        # Confirmed real, reproducible bug (2026-11-28, face 1128356;
        # recurred 2026-12-02 via remediate_video_face_geometry's own
        # missing-thumbnail recovery path, face 1100880): when this is
        # called to regenerate an EXISTING, already-saved face's
        # thumbnail (face.id already set, not "new"), thumb_filename
        # above is deterministic and identical to the face's prior
        # filename -- so old_thumbnail_path (captured before the save)
        # and the just-written new file's path are the SAME file. The
        # unconditional os.remove() below used to delete the thumbnail
        # it had just written moments earlier, leaving face.save()'s own
        # existence check to fail with "Face thumbnail image does not
        # exist on the OS". Only remove the old file when it's actually
        # a DIFFERENT path from the one just saved -- true cleanup when
        # a re-pick lands on a new random-suffixed filename, a safe
        # no-op when (as here) the filename never changed.
        if old_thumbnail_path and old_thumbnail_path != face.face_thumbnail.path:
            if not delete_replaced_thumbnail:
                return old_thumbnail_path
            try:
                os.remove(old_thumbnail_path)
            except FileNotFoundError:
                pass
        return None

    def _compute_candidate_groups(self, video_obj: VideoFile, progress_cb=None):
        """The full detect->track->cluster->union-merge pipeline for one
        VideoFile, stopping short of any DB write -- factored out of
        process_video() (2026-09-23, see CLAUDE.md's aspect-ratio
        write-up) so a reconciliation-based backfill (matching fresh
        candidates against a video's EXISTING Face rows, rather than
        blindly creating new ones) can reuse the identical computation
        without duplicating it. Pure refactor: process_video() below
        calls this and does exactly what it always did with the result.

        progress_cb, if given, is called with a short stage-name string
        (e.g. 'detect_and_track') right before each major phase starts --
        optional, so every existing caller (management commands, tests)
        is unaffected. Added 2026-11-18 alongside the dynamic per-video
        timeout in face_manager/tasks.py, so a video that's genuinely
        still making progress (just slowly, under contention) can be
        told apart from one that's silently wedged in one stage -- the
        timeout check itself still only looks at total elapsed-vs-budget
        (see that file's own comments for why), but the current stage
        is surfaced in its timeout message for diagnosis, rather than
        the operator only ever seeing a bare "exceeded Ns" with no idea
        which phase it died in.

        Returns (fps, frame_pixels, candidates) -- fps and frame_pixels
        are needed by callers to resolve a candidate's provisional
        frame/timestamps into real values; candidates is a list of
        dicts, each: centroid (np.ndarray), provisional (the pooled rep
        dict backing the provisional thumbnail), pooled_reps (all pooled
        reps for the group, needed by _classify_and_pick_thumbnail),
        first_sample/last_sample (raw sample indices, divide by fps for
        seconds). Empty list if the video has no usable tracks at all."""
        if progress_cb is None:
            progress_cb = lambda stage: None
        video_path = video_obj.filename
        progress_cb('ffprobe')
        width, height, fps, field_order, _rotation, color_transfer, sar_scale_width = ffprobe_info(video_path)
        vf_filter = build_vf_filter(field_order, color_transfer, sar_scale_width=sar_scale_width)
        if sar_scale_width is not None:
            width = sar_scale_width

        progress_cb('detect_and_track')
        tracks, stride, total_frames, frame_cache, cache_capped = self._detect_and_track(
            video_path, width, height, fps, vf_filter
        )

        # Drop short/transient tracks before ever paying for the
        # expensive per-track redetect+dual-encode pass below -- but only
        # if this video's raw singleton count looks pathological. See
        # ABSURD_SINGLETON_TRACK_COUNT's own comment for why this is
        # gated rather than applied to every video unconditionally.
        n_before = len(tracks)
        tracks = _filter_short_tracks(tracks)
        if len(tracks) != n_before:
            settings.LOGGER.warning(
                "video_face_pipeline: video %s (%s) dropped %d/%d raw tracks "
                "shorter than %d sampled frames before pooling.",
                video_obj.id, video_obj.filename, n_before - len(tracks),
                n_before, MIN_TRACK_LEN_SAMPLES,
            )

        if not tracks:
            return fps, [], []

        # real_fps (actual decoded frame count / the video's own known
        # duration) replaces ffprobe's fps for every frame-index-to-
        # seconds conversion below -- confirmed necessary 2026-09-09 on a
        # real file (source_video_file id 368) where ffprobe's own
        # avg_frame_rate metadata (nb_frames/duration) understated the
        # true decoded frame count by exactly 4x (5981 claimed vs. 23935
        # actually decoded, for a real 199.5s video) -- a genuine
        # container/metadata quirk (likely a slow-motion capture whose
        # declared duration doesn't match its real frame count), not a
        # "wrong ffprobe field selected" bug like the earlier interlaced-
        # PAL case this file's r_frame_rate/avg_frame_rate split was
        # originally built for. Neither ffprobe field is reliably correct
        # for every file, but the actual decode already happened above
        # (for detection) at zero extra cost, so deriving fps from ITS
        # real frame count is unconditionally more trustworthy than
        # either metadata field. Falls back to ffprobe's fps only if
        # duration_seconds isn't known (shouldn't happen for anything
        # that reached this point, but avoids a divide-by-zero/None).
        duration = video_obj.duration_seconds
        real_fps = (total_frames / duration) if duration else fps
        if duration and abs(real_fps - fps) / fps > 0.05:
            settings.LOGGER.warning(
                "video_face_pipeline: video %s (%s) real fps %.2f (from "
                "%d decoded frames / %.2fs duration) differs from "
                "ffprobe's %.2f by more than 5%% -- using the real value.",
                video_obj.id, video_obj.filename, real_fps, total_frames,
                duration, fps,
            )
        fps = real_fps

        progress_cb('pool_representative_frames')
        frame_pixels = self._pool_representative_frames(
            video_path, width, height, vf_filter, tracks,
            frame_cache=frame_cache, cache_capped=cache_capped,
        )

        # Flatten to one row per representative frame for clustering.
        embs_if, embs_fn, face_track_id = [], [], []
        for ti, t in enumerate(tracks):
            for rep in t['reps']:
                embs_if.append(rep['emb_if'])
                embs_fn.append(rep['emb_fn'])
                face_track_id.append(ti)
        track_spans = {ti: t['span'] for ti, t in enumerate(tracks)}

        progress_cb('clustering')
        groups_if = _cluster_track_faces(embs_if, face_track_id, track_spans)
        groups_fn = _cluster_track_faces(embs_fn, face_track_id, track_spans)
        final_group_of = _union_merge_groups(
            track_spans, [groups_if, groups_fn],
            distances=[_track_distance_matrix(embs_if, face_track_id, len(tracks)),
                       _track_distance_matrix(embs_fn, face_track_id, len(tracks))],
        )

        groups = {}
        for ti, gid in final_group_of.items():
            groups.setdefault(gid, []).append(ti)

        candidates = []
        for members in groups.values():
            pooled_reps = [rep for m in members for rep in tracks[m]['reps']]
            if not pooled_reps:
                continue
            pooled_embs_if = np.array([r['emb_if'] for r in pooled_reps])
            centroid = _trimmed_centroid(pooled_embs_if)

            # Provisional thumbnail: largest box among the pool, but
            # never one whose box is clipped against the frame edges --
            # a face that got very close to the camera naturally produces
            # the largest raw box (the detector's own extrapolated-beyond-
            # frame regression, see _set_face_box_and_thumbnail's kps
            # clamp comment), which made plain "largest box wins" reliably
            # pick the worst-framed, most zoomed-in moment as the
            # thumbnail. Prefer the largest UNCLIPPED box instead; only
            # fall back to a clipped one if every pooled rep is clipped
            # (e.g. the person fills the frame for the entire clip).
            def _box_area(rep):
                l, t, r, b = rep['box']
                return max(0, r - l) * max(0, b - t)

            def _is_clipped(rep, margin=2):
                img_h, img_w, _ = frame_pixels[rep['frame_idx']].shape
                l, t, r, b = rep['box']
                return (
                    l <= margin or t <= margin
                    or r >= img_w - margin or b >= img_h - margin
                )

            # Thumbnail candidates in preference order: unclipped by box
            # area, then clipped by box area. The first one whose thumbnail
            # shows a clear face is used (see _choose_thumbnail()).
            thumbnail_order = (
                sorted([r for r in pooled_reps if not _is_clipped(r)], key=_box_area, reverse=True)
                + sorted([r for r in pooled_reps if _is_clipped(r)], key=_box_area, reverse=True)
            )
            provisional = thumbnail_order[0]

            first_sample = min(tracks[m]['span'][0] for m in members)
            last_sample = max(tracks[m]['span'][1] for m in members)

            candidates.append({
                'centroid': centroid,
                'provisional': provisional,
                'thumbnail_order': thumbnail_order,
                'pooled_reps': pooled_reps,
                'first_sample': first_sample,
                'last_sample': last_sample,
            })

        return fps, frame_pixels, candidates

    # --- Saved face data: the compute stage (video face re-pin, 2026-12-24) ---

    @staticmethod
    def thumbnail_order(reps, frame_h, frame_w, margin=2):
        """Reps in thumbnail preference order: boxes not clipped against
        the frame edge first, largest first; then clipped ones, largest
        first (same rule _compute_candidate_groups() uses)."""
        def area(rep):
            l, t, r, b = rep['box']
            return max(0, r - l) * max(0, b - t)

        def clipped(rep):
            l, t, r, b = rep['box']
            return l <= margin or t <= margin or r >= frame_w - margin or b >= frame_h - margin

        return (sorted([r for r in reps if not clipped(r)], key=area, reverse=True)
                + sorted([r for r in reps if clipped(r)], key=area, reverse=True))

    def compute_video_face_data(self, video_obj: VideoFile, progress_cb=None):
        """Everything expensive about one video's faces, in one pass, for
        saving (face_manager/video_face_data.py): decode, detect, track,
        drop short tracks; each track's best frames redetected and given
        insightface, facenet and LVFace-B embeddings, the clear-thumbnail
        check and the 200px thumbnail crop; and for a track none of whose
        frames is clear, a search nearby (its own span) for a clear frame
        of the same subject, saved as an extra frame. No grouping and no
        DB writes: grouping and Face rows are made from the saved data, so
        they can be re-done without decoding the video again.

        Returns (meta, arrays, crops). arrays holds per-sample track data
        (sample_*), per-track data (track_*) and per-saved-frame data
        (rep_*); crops[i] is rep i's thumbnail as JPEG bytes."""
        import lvface
        from face_manager import video_face_data
        code_fingerprint = video_face_data.process_code_fingerprint()
        if progress_cb is None:
            progress_cb = lambda stage: None
        stage_starts = []

        def enter(name):
            stage_starts.append((name, time.time()))
            progress_cb(name)

        video_path = video_obj.filename
        enter('ffprobe')
        probe = ffprobe_info(video_path)
        width, height, ffprobe_fps, field_order, rotation, color_transfer, sar_scale_width = probe
        vf_filter = build_vf_filter(field_order, color_transfer, sar_scale_width=sar_scale_width)
        if sar_scale_width is not None:
            width = sar_scale_width

        enter('detect_and_track')
        tracks, stride, total_frames, frame_cache, cache_capped = self._detect_and_track(
            video_path, width, height, ffprobe_fps, vf_filter)
        n_raw_tracks = len(tracks)
        tracks = _filter_short_tracks(tracks)
        # Real fps from the decoded frame count, as _compute_candidate_groups().
        duration = video_obj.duration_seconds
        fps = (total_frames / duration) if (duration and total_frames) else ffprobe_fps

        frame_pixels = {}
        if tracks:
            enter('pool_representative_frames')
            frame_pixels = self._pool_representative_frames(
                video_path, width, height, vf_filter, tracks,
                frame_cache=frame_cache, cache_capped=cache_capped)
        frame_cache = None
        frame_h, frame_w = (next(iter(frame_pixels.values())).shape[:2]
                            if frame_pixels else (height, width))

        check_det = self.check_det_model
        reps, crops = [], []
        counts = {'lvface_failed': 0, 'search_found': 0, 'search_not_found': 0, 'search_failed': 0}

        def add_rep(ti, frame, frame_idx, seconds, box, kps, det_score, emb_if, emb_fn, searched):
            kps = np.asarray(kps, dtype=np.float32).reshape(5, 2)
            ok, buf = cv2.imencode('.jpg', self._square_thumbnail(frame, box))
            if not ok:
                raise RuntimeError(f'video {video_obj.id}: JPEG encode of a face thumbnail failed')
            # The check sees the thumbnail after its JPEG round trip, exactly
            # as video_geometry.frame_thumbnail_is_clear() does.
            clear = bool(video_geometry.thumbnail_has_clear_face(
                cv2.imdecode(buf, cv2.IMREAD_COLOR), check_det))
            try:
                lv = lvface.embed_from_image_array(frame, kps, input_is_bgr=True, size='B')
            except VideoProcessingTimeout:
                raise
            except Exception as e:
                settings.LOGGER.warning(f'video {video_obj.id}: LVFace-B failed for a frame: {e}')
                lv = None
            if lv is None:
                counts['lvface_failed'] += 1
            reps.append({
                'track': ti, 'frame_idx': int(frame_idx), 'seconds': float(seconds),
                'box': [float(v) for v in box], 'kps': kps, 'det_score': float(det_score),
                'emb_if': np.asarray(emb_if, dtype=np.float32), 'emb_fn': np.asarray(emb_fn, dtype=np.float32),
                'lvface_b': lv, 'clear': clear, 'searched': searched,
            })
            crops.append(buf.tobytes())

        if tracks:
            enter('check_and_embed')
        for ti, t in enumerate(tracks):
            for rep in t['reps']:
                add_rep(ti, frame_pixels[rep['frame_idx']], rep['frame_idx'], rep['frame_idx'] / fps,
                        rep['box'], rep['kps'], rep['det_score'], rep['emb_if'], rep['emb_fn'],
                        searched=False)
        frame_pixels = None

        # A track none of whose frames shows a clear face: look nearby for a
        # frame that does (same subject = box overlap), as _choose_thumbnail()
        # does for a whole group -- per track here, since grouping happens
        # later, from the saved data.
        track_search = np.zeros(len(tracks), dtype=np.int8)
        needs_search = [ti for ti in range(len(tracks))
                        if not any(r['clear'] for r in reps if r['track'] == ti)
                        and any(r['track'] == ti for r in reps)]
        if needs_search:
            enter('search_clear_frames')
        for ti in needs_search:
            mine = [r for r in reps if r['track'] == ti and not r['searched']]
            best = self.thumbnail_order(mine, frame_h, frame_w)[0]
            span = tracks[ti]['span']
            try:
                found = video_geometry.find_clear_frame(
                    video_obj, best['seconds'], best['box'], self, probe,
                    time_range=video_geometry.span_window(span[0] / fps, span[1] / fps))
            except VideoProcessingTimeout:
                raise
            except Exception as e:
                settings.LOGGER.warning(
                    f'video {video_obj.id}: clear-frame search failed for track {ti}: {e}')
                track_search[ti] = SEARCH_FAILED
                counts['search_failed'] += 1
                continue
            if found is None:
                track_search[ti] = SEARCH_NOT_FOUND
                counts['search_not_found'] += 1
                continue
            frame, box, kps, det_score, secs = found
            add_rep(ti, frame, round(secs * fps), secs, box, kps, det_score,
                    self._encode_insightface(frame, kps), self._encode_facenet(frame, kps),
                    searched=True)
            track_search[ti] = SEARCH_FOUND
            counts['search_found'] += 1

        enter('pack')
        n = len(reps)

        def stack(key, shape, dtype):
            return (np.array([r[key] for r in reps], dtype=dtype).reshape((n,) + shape) if n
                    else np.zeros((0,) + shape, dtype=dtype))

        lv = np.full((n, 512), np.nan, dtype=np.float16)
        for i, r in enumerate(reps):
            if r['lvface_b'] is not None:
                lv[i] = r['lvface_b']
        sample_counts = [len(t['frames']) for t in tracks]
        arrays = {
            'track_span': (np.array([t['span'] for t in tracks], dtype=np.int64).reshape(-1, 2)),
            'track_search': track_search,
            'sample_track': np.repeat(np.arange(len(tracks), dtype=np.int32), sample_counts),
            'sample_frame': np.array([f for t in tracks for f in t['frames']], dtype=np.int64),
            'sample_box': np.array([b for t in tracks for b in t['boxes']], dtype=np.float32).reshape(-1, 4),
            'sample_score': np.array([s for t in tracks for s in t['scores']], dtype=np.float32),
            'sample_kps': np.array([np.asarray(k, dtype=np.float32).reshape(10) for t in tracks for k in t['kps']],
                                   dtype=np.float32).reshape(-1, 10),
            'rep_track': stack('track', (), np.int32),
            'rep_frame': stack('frame_idx', (), np.int64),
            'rep_seconds': stack('seconds', (), np.float64),
            'rep_box': stack('box', (4,), np.float32),
            'rep_kps': stack('kps', (5, 2), np.float32),
            'rep_det_score': stack('det_score', (), np.float32),
            'rep_emb_if': stack('emb_if', (512,), np.float16),
            'rep_emb_fn': stack('emb_fn', (512,), np.float16),
            'rep_lvface_b': lv,
            'rep_lvface_ok': np.array([r['lvface_b'] is not None for r in reps], dtype=bool),
            'rep_clear': stack('clear', (), bool),
            'rep_searched': stack('searched', (), bool),
        }
        end = time.time()
        stage_seconds = {}
        for i, (name, start) in enumerate(stage_starts):
            stop = stage_starts[i + 1][1] if i + 1 < len(stage_starts) else end
            stage_seconds[name] = round(stop - start, 2)
        if getattr(self, '_environment', None) is None:
            self._environment = video_face_data.environment_fingerprint(self)
        meta = {
            'fps': fps, 'ffprobe_fps': ffprobe_fps, 'stride': stride, 'total_frames': total_frames,
            'duration_seconds': duration, 'frame_height': int(frame_h), 'frame_width': int(frame_w),
            'field_order': field_order, 'color_transfer': color_transfer, 'rotation': rotation,
            'sar_scale_width': sar_scale_width, 'n_raw_tracks': n_raw_tracks, 'n_tracks': len(tracks),
            'n_reps': n, **counts, 'stage_seconds': stage_seconds,
            'compute_seconds': round(end - stage_starts[0][1], 2),
            'code_fingerprint': code_fingerprint,
            'environment': self._environment,
        }
        return meta, arrays, crops

    def compute_and_save_face_data(self, video_obj: VideoFile, progress_cb=None):
        """compute_video_face_data() + save. Returns the saved meta."""
        from face_manager import video_face_data
        meta, arrays, crops = self.compute_video_face_data(video_obj, progress_cb=progress_cb)
        if meta['n_reps'] and meta['lvface_failed'] == meta['n_reps']:
            raise video_face_data.ComputeEnvironmentError(
                f"LVFace-B failed for all {meta['n_reps']} frames of video {video_obj.id} -- "
                f"is the model missing or broken? Not saved.")
        if progress_cb is not None:
            progress_cb('save_face_data')
        video_face_data.save_video_face_data(video_obj, meta, arrays, crops)
        return meta

    def extract_video(self, video_obj: VideoFile, progress_cb=None):
        """The video face pipeline for one video: compute and save its face
        data, then make its Face rows from that data
        (face_manager/video_repin.py) -- new faces for a new video; for a
        video that already has faces, they're reconciled, keeping names.
        Classification is left to the hourly classifier (the new faces
        have no suggestions yet). Returns video_repin's result dict and
        sets flagged_face_ids (faces whose video couldn't be searched for
        a clear thumbnail) for the caller's alert."""
        from face_manager import video_repin
        self.compute_and_save_face_data(video_obj, progress_cb=progress_cb)
        if progress_cb is not None:
            progress_cb('apply_face_data')
        result = video_repin.apply_video_face_data(video_obj)
        self.flagged_face_ids = result['failed_face_ids']
        return result

    def process_video(self, video_obj: VideoFile, progress_cb=None):
        """The previous extraction path, replaced by extract_video() for
        new videos on 2027-01-01 and kept until the re-pin backlog is
        applied (redetect_sar_affected_videos and
        improve_video_face_thumbnails still use its pieces). Runs the full
        pipeline for one VideoFile and creates one Face
        row per final union-merge group. Returns the list of created
        Face objects. progress_cb -- see _compute_candidate_groups()'s
        own docstring."""
        if progress_cb is None:
            progress_cb = lambda stage: None
        # Faces this call couldn't search for a clear thumbnail (FAILED);
        # the caller raises one alert for them once the video's faces have committed
        # (video_geometry.alert_new_video_faces). Reset first, so a video
        # with no faces doesn't report the previous video's.
        self.flagged_face_ids = []
        self._probe_cache = {}
        # A second extraction of a video that still has faces adds a second
        # set of them (audit item H7: 222 duplicate clusters span two runs,
        # from older tools that re-ran extraction without clearing the old
        # faces). Every current re-run path deletes them first; anything
        # that doesn't is refused here, and the task records it as a
        # failure with an alert.
        existing = Face.objects.filter(source_video_file=video_obj).count()
        if existing:
            raise VideoAlreadyHasFaces(
                f"video {video_obj.id} already has {existing} face(s); delete them before re-running "
                f"extraction (process_video_faces(video_ids=[...]) does) so it doesn't add a second set")
        fps, frame_pixels, candidates = self._compute_candidate_groups(video_obj, progress_cb=progress_cb)
        if not candidates:
            return []
        progress_cb('classify_and_save')

        # All of this video's faces are saved in one transaction (audit
        # item S1): a timeout or crash partway through used to leave the
        # faces saved so far in place, and the retry then created them a
        # second time. On any failure the rows roll back and the thumbnail
        # files this call wrote are deleted.
        self._written_thumbnail_names = []
        try:
            with transaction.atomic():
                return self._save_candidate_groups(video_obj, candidates, frame_pixels, fps)
        except BaseException:
            self.discard_unreferenced_thumbnails()
            raise

    @property
    def check_det_model(self):
        """The detector for video_geometry's thumbnail check (two input
        sizes, unlike det10g_model), loaded on first use."""
        if getattr(self, '_check_det_model', None) is None:
            self._check_det_model = video_geometry.load_check_detector()
        return self._check_det_model

    @check_det_model.setter
    def check_det_model(self, value):
        self._check_det_model = value

    def _rep_is_clear(self, rep, frame_pixels):
        """Whether this representative frame's thumbnail would show a clear
        face (video_geometry's check), cached on the rep."""
        if rep.get('clear') is None:
            rep['clear'] = video_geometry.frame_thumbnail_is_clear(
                frame_pixels[rep['frame_idx']], rep['box'], self.check_det_model)
        return rep['clear']

    def _choose_thumbnail(self, video_obj, cand, frame_pixels, fps):
        """Picks the frame a new face is saved with, so it shows a clear
        face from the start instead of being fixed later (audit item H6):
        the first of the group's representative frames (largest box first)
        whose thumbnail passes the check; otherwise a clear frame of the
        same subject within +/-1.5 s of the best one, found in the video
        itself; otherwise the best one as before, flagged UNRESOLVED (or
        FAILED if the video couldn't be searched).

        Returns a dict: frame, box, kps, det_score, seconds, status, and
        rep (the representative used, or None for a searched frame)."""
        order = cand.get('thumbnail_order') or [cand['provisional']]

        def from_rep(rep, status):
            return {'frame': frame_pixels[rep['frame_idx']], 'box': rep['box'], 'kps': rep['kps'],
                    'det_score': rep['det_score'], 'seconds': rep['frame_idx'] / fps,
                    'status': status, 'rep': rep}

        for rep in order[:MAX_THUMBNAIL_REPS_TO_CHECK]:
            if self._rep_is_clear(rep, frame_pixels):
                return from_rep(rep, video_geometry.OK)

        best = order[0]
        try:
            probe_cache = getattr(self, '_probe_cache', None)
            if probe_cache is None:
                probe_cache = self._probe_cache = {}
            if video_obj.id not in probe_cache:
                probe_cache[video_obj.id] = ffprobe_info(video_obj.filename)
            found = video_geometry.find_clear_frame(
                video_obj, best['frame_idx'] / fps, best['box'], self, probe_cache[video_obj.id],
                time_range=video_geometry.span_window(cand['first_sample'] / fps, cand['last_sample'] / fps)
                if 'first_sample' in cand else None)
        except VideoProcessingTimeout:
            raise
        except Exception as e:
            settings.LOGGER.warning(
                f"video {video_obj.id}: couldn't search for a clearer thumbnail frame: {e}")
            return from_rep(best, video_geometry.FAILED)
        if found is None:
            return from_rep(best, video_geometry.UNRESOLVED)
        frame, box, kps, det_score, seconds = found
        return {'frame': frame, 'box': box, 'kps': kps, 'det_score': det_score,
                'seconds': seconds, 'status': video_geometry.OK, 'rep': None}

    def _save_candidate_groups(self, video_obj, candidates, frame_pixels, fps):
        created = []
        for cand in candidates:
            choice = self._choose_thumbnail(video_obj, cand, frame_pixels, fps)

            face = Face()
            face.source_video_file = video_obj
            face.declared_name = self.blank_face_person
            face.dateTakenUTC = video_obj.dateTakenUTC
            face.reencoded = True
            face.written_to_photo_metadata = False
            face.set_embedding('face_encoding_512', cand['centroid'].tolist())
            face.video_first_timestamp_seconds = self._clamp_to_duration(
                video_obj, cand['first_sample'] / fps, 'video_first_timestamp_seconds'
            )
            face.video_last_timestamp_seconds = self._clamp_to_duration(
                video_obj, cand['last_sample'] / fps, 'video_last_timestamp_seconds'
            )
            try:
                self._set_face_box_and_thumbnail(
                    face, choice['frame'], choice['box'], choice['kps'],
                    choice['seconds'], det_score=choice['det_score'],
                )
                face.video_geometry_status = choice['status']
                # Savepoint (see the sibling call in _classify_and_pick_
                # thumbnail() for why) -- contains a failed save to just
                # this one statement rather than depending on always
                # being the outermost transaction.
                with transaction.atomic():
                    face.save()
            except VideoProcessingTimeout:
                raise  # never swallowed as a "bad candidate" -- see process_video()
            except Exception as e:
                # One bad candidate (e.g. a box/kps combination the
                # kps-clamp above didn't anticipate) must not discard
                # every OTHER valid candidate group for this video --
                # confirmed real 2026-11-08 (face_kps_within_box_margin
                # IntegrityErrors aborting the whole video's extraction).
                log_error(
                    'video_face_pipeline.process_video',
                    f'video {video_obj.id} ({video_obj.filename}) candidate '
                    f'(first={cand["first_sample"]}, last={cand["last_sample"]}) '
                    f'failed to save, skipping just this candidate: {concise_db_error(e)}',
                )
                continue

            self._classify_and_pick_thumbnail(face, cand['pooled_reps'], frame_pixels, fps,
                                              current_rep=choice['rep'])
            if face.video_geometry_status == video_geometry.FAILED:
                self.flagged_face_ids.append(face.id)
            created.append(face)

        return created
