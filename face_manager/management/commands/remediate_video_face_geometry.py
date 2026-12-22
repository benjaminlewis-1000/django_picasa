#! /usr/bin/env python

# Fixes the real, confirmed bug found 2026-10-29 (see CLAUDE.md and
# audit_video_face_geometry.py's own docstring): a small but real
# fraction of video faces have a box/kps that doesn't actually bound the
# real face at all -- root-caused to _redetect_in_crop() silently
# accepting a low-confidence spurious detection when its padded search
# crop (built around a possibly-already-wrong upstream box) didn't
# contain the tracked person. That bug is now fixed going forward
# (REDETECT_MIN_SCORE fallback chain in video_face_pipeline.py); this
# command repairs the already-extracted faces it affected.
#
# Combines triage (the same thumbnail-based confidence+centeredness
# check audit_video_face_geometry.py uses) and remediation into one
# pass, rather than requiring the separate read-only audit to finish
# first -- a face that passes triage is skipped (cheap, no video
# decode); one that fails gets a real fix attempt via
# locate_confident_face_near_timestamp() (video_face_pipeline.py),
# which searches a window of real frames around the face's own stored
# timestamp -- closest first -- for a confident, correctly-positioned
# detection, not just the original (suspect) moment.
#
# Per the user's explicit call: if a fix is found, box/kps/det_score/
# thumbnail/timestamp are all updated, AND face_encoding_512 is
# recomputed from that one now-confirmed-good frame directly (replacing
# whatever multi-frame trimmed-centroid value was there before) --
# simpler and more trustworthy than trying to reconstruct the original
# multi-frame average, which isn't stored anywhere besides the final
# centroid.
#
# LVFace-B (--lvface-sizes default) is ALSO (re)computed for a fixed
# face, same as face_encoding_512 -- the frame is already decoded and
# new_kps already known at that point, so this is just 1 more small ONNX
# call, not a second expensive decode. B-only by default to match the
# image-side gallery backfill (backfill_verified_kps --lvface-sizes=B)
# this is complementing -- S/L are available via --lvface-sizes but
# aren't the size actually used for real comparisons. This is
# opportunistic, not a general video LVFace backfill: an "already ok"
# (triage-passed) face gets no new decode here at all, so its existing
# LVFace value (if any) is left alone untouched, stale or not -- there
# is currently no dedicated video-side LVFace backfill command (the
# existing backfill_verified_kps/backfill_lvface_targeted/
# backfill_lvface_parallel commands are all image-only,
# source_image_file__isnull=False). Any stale LVFace value on a FIXED
# face is always overwritten here (never skipped), since its kps just
# changed and the old value is now definitely wrong.
#
# A face where NO confident detection turns up anywhere in the search
# window is left completely untouched and reported separately (flagged
# for later, per the user's explicit call) -- never deleted or guessed
# at.
#
# An "already ok" (triage-passed) face ALSO gets a real video decode
# now (2026-10-29, per the user's explicit call) -- not the full
# confident-detection window search the "fixed" path uses (that face's
# box/kps are already trusted, no redetection needed), but the much
# cheaper extract_frame_near_timestamp() the on-demand viewer already
# uses: pixel-matches a small window of real frames against the face's
# own stored thumbnail (its real ground truth) to recover the exact
# frame, at a fraction of the fix path's cost. Once recovered, the real
# frame is run through _redetect_in_crop() around the stored box as a
# SECOND, independent validation beyond thumbnail-only triage (the
# thumbnail is itself just a crop of some frame, generated once at
# extraction time -- re-checking against a freshly-decoded real frame
# can catch a case thumbnail-only triage wouldn't) -- any disagreement
# is flagged (ok_frame_check_failed) for follow-up, not auto-"fixed"
# here, same "flag rather than guess" discipline as unresolved. A face
# that passes both checks gets LVFace-B computed from the real frame +
# the (possibly freshly-redetected, more precise) kps, since there's
# currently no dedicated video-side LVFace backfill at all -- skipped
# (not overwritten) if the field is already set, since the box/kps
# here haven't changed and an existing value isn't stale the way a
# FIXED face's always is.

import os
import signal
import time

import numpy as np
from django.core.management.base import BaseCommand
from django.db import transaction
from django.db.models import Q

import lvface
from common.advisory_lock import advisory_lock
from common.error_log import log_error
from face_manager.models import Face
from face_manager.safe_save import face_snapshot, save_face_if_unchanged
from video_face_pipeline import (
    BOX_AND_THUMBNAIL_FIELDS, VideoFaceExtractor, decode_face_thumbnail, extract_frame_near_timestamp, ffprobe_info,
    locate_confident_face_near_timestamp,
)

MIN_SCORE = 0.5
CENTER_FRACTION = 0.7
SEARCH_WINDOW_SECONDS = 1.5
# Generous relative to the ~3s of video this normally decodes+searches,
# even under heavy CPU contention -- this project has repeated, real
# history of video/image decode calls hanging outright (not just being
# slow) under contention, hence the same SIGALRM safety net used
# elsewhere (backfill_det_score.py's PER_IMAGE_TIMEOUT_SECONDS,
# face_manager/tasks.py's PER_VIDEO_TIMEOUT_SECONDS).
PER_FACE_TIMEOUT_SECONDS = 60

# What this command's work depends on (face_manager/safe_save.py): a
# geometry fix or an LVFace embedding computed from the stored box/kps is
# stale if any of these changed mid-run. Deliberately not the name -- a
# geometry fix is right whoever the face turns out to be.
GEOMETRY_SNAPSHOT_FIELDS = [
    'box_left', 'box_top', 'box_right', 'box_bottom', 'kps',
    'video_thumbnail_frame_seconds', 'face_thumbnail',
]


def _remove_quietly(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


class _FaceTimeout(Exception):
    pass


def _raise_face_timeout(signum, frame):
    raise _FaceTimeout(f"Face processing exceeded {PER_FACE_TIMEOUT_SECONDS}s")


class Command(BaseCommand):
    help = (
        "Fixes video faces whose box/kps don't actually bound a real face "
        "(see audit_video_face_geometry.py and CLAUDE.md's 2026-10-29 "
        "write-up) -- triages every video face via its thumbnail, and for "
        "any that fail, searches real nearby frames for a confident "
        "detection to replace box/kps/det_score/thumbnail/embedding with. "
        "Anything with no confident match anywhere nearby is left "
        "untouched and reported, not guessed at."
    )

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true')
        parser.add_argument('--limit', type=int, default=None,
                             help='Only check the first N faces (for a quick spot-check).')
        parser.add_argument('--person-ids', type=str, default=None,
                             help='Comma-separated Person ids -- restrict to faces declared '
                                  'or proposed to these people.')
        parser.add_argument('--video-ids', type=str, default=None,
                             help='Comma-separated VideoFile ids -- restrict to faces on these '
                                  'specific videos (e.g. a known-HDR subset needing a targeted '
                                  'recheck under --recheck-all, without re-walking the whole '
                                  'library).')
        parser.add_argument('--lvface-sizes', type=str, default='B',
                             help='Comma-separated LVFace sizes to (re)compute for a fixed '
                                  'face, using the frame/kps already decoded for the fix. '
                                  'Default is B only, matching the image-side gallery '
                                  'backfill (backfill_verified_kps) this is complementing -- '
                                  "no reason to pay for S/L on the video side when they "
                                  "aren't the size actually in use for comparisons. Empty "
                                  'string disables LVFace embedding entirely.')
        parser.add_argument('--recheck-all', action='store_true',
                             help='Also re-walk faces that already have the first --lvface-'
                                  'sizes embedding set -- normally skipped (see the default '
                                  'queryset filter below). Only pass this for a genuine full '
                                  're-audit (e.g. after a real model/threshold change); '
                                  'routine restarts should NOT use it, since it defeats the '
                                  'whole point of the skip.')

    def handle(self, *args, **options):
        # Real, confirmed bug (2026-11-09, see CLAUDE.md): a library-wide
        # run of this command and a second, --video-ids-targeted run were
        # launched concurrently (different processes, overlapping face
        # sets) -- each one freely rewrites a face's thumbnail file
        # (writing a new random-suffixed name, then deleting what it
        # read as the "old" path) with no coordination at all. When both
        # processes touched the same face, one's cleanup deleted the
        # file the other had just made current, leaving the Face row's
        # face_thumbnail field pointing at a file that no longer exists
        # -- permanently, since nothing else ever regenerates it. ~54
        # video faces library-wide were found with exactly this symptom.
        # A single named advisory lock (same mechanism/convention as
        # find_and_encode_faces()/add_from_root_dir()) makes a second
        # concurrent invocation of this whole command skip immediately
        # instead of racing.
        with advisory_lock('face_manager.remediate_video_face_geometry') as acquired:
            if not acquired:
                self.stdout.write(
                    "Another remediate_video_face_geometry run already holds the lock -- "
                    "skipping this invocation entirely rather than racing on thumbnail writes."
                )
                return
            self._handle_locked(*args, **options)

    def _handle_locked(self, *args, **options):
        dry_run = options['dry_run']
        limit = options['limit']
        recheck_all = options['recheck_all']
        person_ids = None
        if options['person_ids']:
            person_ids = [int(s.strip()) for s in options['person_ids'].split(',') if s.strip()]
        video_ids = None
        if options['video_ids']:
            video_ids = [int(s.strip()) for s in options['video_ids'].split(',') if s.strip()]
        lvface_sizes = [s.strip().upper() for s in options['lvface_sizes'].split(',') if s.strip()]

        qs = Face.objects.filter(source_video_file__isnull=False).exclude(face_thumbnail='') \
            .select_related('source_video_file')
        if video_ids is not None:
            qs = qs.filter(source_video_file_id__in=video_ids)
        if lvface_sizes and not recheck_all:
            # A "fixed" face always gets this field written (always overwritten, since its
            # kps just changed -- see this command's own docstring); an "already ok" face
            # gets it too unless the field was already set. Either way, once this is set,
            # the face has reached a stable, settled outcome -- skip it on any future run
            # instead of re-walking (and, for a FIXED face, re-overwriting box/kps/
            # thumbnail/embedding) something already done. This command has been killed
            # and relaunched many times across real deploys (e.g. the 2026-10-30 HDR-
            # dispatch bug fix), so this matters for real, not just in theory.
            primary_lvface_field = f'face_encoding_lvface_{lvface_sizes[0].lower()}'
            qs = qs.filter(**{f'{primary_lvface_field}__isnull': True})
        if person_ids is not None:
            qs = qs.filter(Q(declared_name_id__in=person_ids) | Q(poss_ident1_id__in=person_ids))
        qs = qs.order_by('id')
        if limit is not None:
            qs = qs[:limit]

        extractor = VideoFaceExtractor()
        det10g = extractor.det10g_model
        # Triage (one thumbnail, cheap either way) uses the heavier,
        # more accurate det10g -- but the window SEARCH can scan many
        # frames per face, especially ones that end up unresolved (no
        # early exit on failure), so it uses the lightweight det_model
        # instead, same "cheap model for broad search" split this
        # project already uses elsewhere (periodic sampling vs. the
        # few-frame det_10g refinement pass). A window match only needs
        # to clear MIN_SCORE, which det_model already supports reliably.
        det_lightweight = extractor.det_model

        total = 0
        skipped_ok = 0
        ok_lvface_embedded = 0
        ok_frame_check_failed = []
        ok_ffprobe_failed = []
        ok_extract_failed = []
        fixed = 0
        lvface_embedded = 0
        unresolved = []
        decode_failed = []
        timed_out = []
        crashed = []
        missing_thumbnail_count = 0
        t0 = time.time()
        ffprobe_cache = {}

        def get_ffprobe(filename):
            # Many faces share one VideoFile -- avoid re-shelling out to
            # ffprobe for every single one of them.
            if filename not in ffprobe_cache:
                ffprobe_cache[filename] = ffprobe_info(filename)
            return ffprobe_cache[filename]

        lvface_fields = [f'face_encoding_lvface_{size.lower()}' for size in lvface_sizes]
        skipped_changed = []

        for face in qs.iterator(chunk_size=500):
            total += 1
            # A run takes hours to days and its face list is read when it
            # starts. Both saves below lock the row and skip the face if
            # its geometry changed (or it was deleted) since then, and write
            # only the fields this command changes -- a plain save() used
            # to revert any name/validation/suggestion set in the meantime
            # (audit item H2, face_manager/safe_save.py).
            snapshot = face_snapshot(face, GEOMETRY_SNAPSHOT_FIELDS + lvface_fields)
            geometry_snapshot = {k: snapshot[k] for k in GEOMETRY_SNAPSHOT_FIELDS}
            try:
                signal.signal(signal.SIGALRM, _raise_face_timeout)
                signal.alarm(PER_FACE_TIMEOUT_SECONDS)
                try:
                    # decode_face_thumbnail() returns None for both a missing
                    # file and a garbage/undecodable one. A garbage file is a
                    # real decode problem no amount of retrying fixes -- but a
                    # MISSING file (confirmed 2026-11-09: ~54 real cases,
                    # root-caused to two concurrent runs of this same command
                    # racing on thumbnail replacement, now prevented by the
                    # advisory lock above) has nothing wrong with the face
                    # itself, just no cached crop to triage against. Rather
                    # than dead-end those faces forever (nothing else ever
                    # regenerates the file), treat a missing thumbnail the
                    # same as a failed triage -- fall through to the real
                    # fix path below, which only needs the face's stored box
                    # (known from the DB regardless of the thumbnail file)
                    # to search real video frames and produce a brand new
                    # thumbnail.
                    thumb = decode_face_thumbnail(face)
                    missing_thumbnail = thumb is None
                    if missing_thumbnail:
                        missing_thumbnail_count += 1
                        ok = False
                    else:
                        h, w = thumb.shape[:2]
                        bboxes, _ = det10g.detect(thumb, max_num=0, metric='default')
                        confident = bboxes[:, 4] >= MIN_SCORE if bboxes.shape[0] else np.array([], dtype=bool)
                        ok = False
                        if confident.any():
                            cx_lo, cx_hi = w * (1 - CENTER_FRACTION) / 2, w * (1 + CENTER_FRACTION) / 2
                            cy_lo, cy_hi = h * (1 - CENTER_FRACTION) / 2, h * (1 + CENTER_FRACTION) / 2
                            for i in np.where(confident)[0]:
                                bcx = (bboxes[i, 0] + bboxes[i, 2]) / 2
                                bcy = (bboxes[i, 1] + bboxes[i, 3]) / 2
                                if cx_lo <= bcx <= cx_hi and cy_lo <= bcy <= cy_hi:
                                    ok = True
                                    break
                    video = face.source_video_file
                    old_box = (face.box_left, face.box_top, face.box_right, face.box_bottom)

                    if ok:
                        skipped_ok += 1
                        if face.video_thumbnail_frame_seconds is None:
                            # Empirically doesn't happen (0/52,806 video faces checked
                            # 2026-10-30) -- every video face has a stored timestamp in
                            # practice. Kept as a defensive guard, not a real population
                            # to track/retry, so just logged and moved past.
                            log_error('remediate_video_face_geometry',
                                      f'Face {face.id}: already-ok video face has no '
                                      f'video_thumbnail_frame_seconds')
                            continue
                        try:
                            (width, height, avg_fps, probed_field_order, rotation,
                             color_transfer, sar_scale_width) = get_ffprobe(video.filename)
                        except Exception as e:
                            # no second check/LVFace possible without ffprobe -- not a hard
                            # failure, but tracked (not just silently dropped) so a real,
                            # systemic cause isn't invisible the way the extract_frame_
                            # near_timestamp bug above was before this fix.
                            ok_ffprobe_failed.append((face.id, repr(e)))
                            continue
                        field_order = video.field_order if video.field_order is not None else probed_field_order
                        try:
                            real_frame = extract_frame_near_timestamp(
                                video.filename, face.video_thumbnail_frame_seconds, avg_fps,
                                field_order, rotation, old_box, thumb,
                                width=width, height=height,
                                color_transfer=color_transfer, sar_scale_width=sar_scale_width,
                            )
                        except Exception as e:
                            ok_extract_failed.append((face.id, repr(e)))
                            continue
                        if real_frame is None:
                            ok_extract_failed.append((face.id, 'extract returned None'))
                            continue

                        redet = extractor._redetect_in_crop(real_frame, old_box)
                        if redet is None:
                            ok_frame_check_failed.append(face.id)
                            continue
                        confirmed_box, confirmed_kps, confirmed_score = redet

                        if lvface_sizes:
                            filled = []
                            for size in lvface_sizes:
                                field = f'face_encoding_lvface_{size.lower()}'
                                if getattr(face, field) is not None:
                                    continue
                                try:
                                    emb = lvface.embed_from_image_array(
                                        real_frame, confirmed_kps, input_is_bgr=True, size=size,
                                    )
                                except Exception as e:
                                    self.stdout.write(f"  LVFace-{size} failed for face {face.id}: {e}")
                                    continue
                                if emb is None:
                                    continue
                                if not dry_run:
                                    face.set_embedding(field, emb.tolist())
                                filled.append(field)
                            if filled:
                                if dry_run:
                                    ok_lvface_embedded += 1
                                elif save_face_if_unchanged(face, snapshot, filled):
                                    ok_lvface_embedded += 1
                                else:
                                    skipped_changed.append(face.id)
                        continue

                    # Triage failed -- attempt a real fix.
                    if face.video_thumbnail_frame_seconds is None:
                        # Same empirically-doesn't-happen guard as the already-ok branch
                        # above -- logged and moved past, not tracked as a population.
                        log_error('remediate_video_face_geometry',
                                  f'Face {face.id}: triage-failed video face has no '
                                  f'video_thumbnail_frame_seconds to search around')
                        continue
                    try:
                        (width, height, avg_fps, probed_field_order, rotation,
                         color_transfer, sar_scale_width) = get_ffprobe(video.filename)
                    except Exception as e:
                        decode_failed.append((face.id, f'ffprobe failed: {e}'))
                        continue
                    field_order = video.field_order if video.field_order is not None else probed_field_order

                    try:
                        result = locate_confident_face_near_timestamp(
                            video.filename, face.video_thumbnail_frame_seconds, field_order, rotation,
                            old_box, det_lightweight, MIN_SCORE, window_seconds=SEARCH_WINDOW_SECONDS,
                            color_transfer=color_transfer, sar_scale_width=sar_scale_width,
                            avg_fps=avg_fps, width=width, height=height,
                        )
                    except Exception as e:
                        decode_failed.append((face.id, f'window search failed: {e}'))
                        continue

                    if result is None:
                        unresolved.append((face.id, 'no confident detection anywhere in the search window'))
                        continue

                    frame, new_box, new_kps, new_det_score, new_ts = result
                    if dry_run:
                        fixed += 1
                    else:
                        new_embedding = extractor._encode_insightface(frame, new_kps)
                        face.set_embedding('face_encoding_512', new_embedding.tolist())
                        # frame/new_kps are already decoded for the fix above --
                        # computing LVFace here too is ~free (1 more small ONNX
                        # call per size) vs. a second expensive decode later via
                        # a dedicated backfill (which doesn't exist for video
                        # faces anyway). Always overwrite: kps just changed, so
                        # any existing LVFace value is now stale.
                        filled = []
                        for size in lvface_sizes:
                            field = f'face_encoding_lvface_{size.lower()}'
                            try:
                                emb = lvface.embed_from_image_array(
                                    frame, new_kps, input_is_bgr=True, size=size,
                                )
                            except Exception as e:
                                self.stdout.write(f"  LVFace-{size} failed for face {face.id}: {e}")
                                continue
                            if emb is None:
                                continue
                            face.set_embedding(field, emb.tolist())
                            filled.append(field)

                        # The new thumbnail file is only written once the
                        # check passes, and the one it replaces is only
                        # deleted once the save has committed -- so a
                        # skipped or failed save never leaves the face
                        # pointing at a deleted file.
                        def write_box_and_thumbnail(face=face, frame=frame, new_box=new_box, new_kps=new_kps,
                                                    new_ts=new_ts, new_det_score=new_det_score):
                            replaced = extractor._set_face_box_and_thumbnail(
                                face, frame, new_box, new_kps, timestamp_seconds=new_ts,
                                det_score=new_det_score, delete_replaced_thumbnail=False,
                            )
                            if isinstance(replaced, str):
                                transaction.on_commit(lambda path=replaced: _remove_quietly(path))

                        if save_face_if_unchanged(
                            face, geometry_snapshot,
                            BOX_AND_THUMBNAIL_FIELDS + ['face_encoding_512'] + filled,
                            before_save=write_box_and_thumbnail,
                        ):
                            fixed += 1
                            if filled:
                                lvface_embedded += 1
                        else:
                            skipped_changed.append(face.id)
                finally:
                    signal.alarm(0)
            except _FaceTimeout:
                timed_out.append(face.id)
                self.stdout.write(f"  TIMEOUT on face {face.id} -- skipping")
                continue
            except Exception as e:
                # Real, confirmed gap (2026-10-30): a missing thumbnail
                # file on disk for one face (FileNotFoundError) crashed
                # this ENTIRE multi-day run, since only _FaceTimeout was
                # caught at this level -- same "one bad item shouldn't
                # kill the whole batch" discipline this project already
                # enforces everywhere else (face_extraction, assign_
                # faces.py's per-face error handling, etc.), just missing
                # here until a real crash exposed it.
                crashed.append((face.id, f'{type(e).__name__}: {e}'))
                self.stdout.write(f"  CRASH on face {face.id}: {type(e).__name__}: {e} -- skipping")
                continue

            if total % 100 == 0:
                elapsed = time.time() - t0
                self.stdout.write(
                    f"  ...{total} checked ({total/elapsed:.2f}/s), {skipped_ok} already ok "
                    f"({ok_lvface_embedded} w/ LVFace, {len(ok_frame_check_failed)} frame-check-failed, "
                    f"{len(ok_ffprobe_failed)} ffprobe-failed, {len(ok_extract_failed)} extract-failed), "
                    f"{fixed} fixed ({lvface_embedded} w/ LVFace), {len(unresolved)} unresolved, "
                    f"{len(decode_failed)} decode-failed, {len(timed_out)} timed out, "
                    f"{len(crashed)} crashed, {len(skipped_changed)} skipped (changed mid-run)"
                )

        elapsed = time.time() - t0
        self.stdout.write(
            f"\nChecked {total} video face(s) in {elapsed:.0f}s{' (dry run)' if dry_run else ''}.\n"
            f"  {skipped_ok} already fine ({ok_lvface_embedded} also got LVFace embeddings; "
            f"{len(ok_frame_check_failed)} disagreed on a second, real-frame check -- flagged below; "
            f"{len(ok_ffprobe_failed)} couldn't be ffprobe'd; "
            f"{len(ok_extract_failed)} failed recovering the real frame -- see below).\n"
            f"  {fixed} fixed via a confident nearby detection ({lvface_embedded} also got LVFace embeddings).\n"
            f"  {len(unresolved)} unresolved -- no confident detection anywhere nearby, left untouched.\n"
            f"  {len(decode_failed)} decode/ffprobe failures.\n"
            f"  {len(timed_out)} timed out (>{PER_FACE_TIMEOUT_SECONDS}s) -- left untouched, safe to retry later.\n"
            f"  {len(crashed)} crashed on an unexpected error -- left untouched, logged below, safe to retry later.\n"
            f"  {len(skipped_changed)} skipped because the face changed (or was deleted) while this run was working on it -- left as is; a later run retries it if it still needs it.\n"
            f"  ({missing_thumbnail_count} of the above had no thumbnail file on disk at all -- "
            f"routed straight into the real-fix path above instead of being left stuck.)"
        )
        if crashed:
            self.stdout.write("\nCrashed face ids (first 50), flagged for later:")
            for fid, reason in crashed[:50]:
                self.stdout.write(f"  {fid}: {reason}")
        if ok_frame_check_failed:
            self.stdout.write(
                f"\nFaces that passed thumbnail triage but failed the real-frame second check "
                f"(first 50), flagged for later -- never auto-touched:"
            )
            for fid in ok_frame_check_failed[:50]:
                self.stdout.write(f"  {fid}")
        if ok_ffprobe_failed:
            self.stdout.write(f"\nAlready-ok faces whose video couldn't be ffprobe'd (first 20):")
            for fid, reason in ok_ffprobe_failed[:20]:
                self.stdout.write(f"  {fid}: {reason}")
        if ok_extract_failed:
            self.stdout.write(
                f"\nAlready-ok faces where real-frame recovery failed/crashed (first 20) -- "
                f"these never got a chance at LVFace:"
            )
            for fid, reason in ok_extract_failed[:20]:
                self.stdout.write(f"  {fid}: {reason}")
        if unresolved:
            self.stdout.write("\nUnresolved face ids (first 50), flagged for later:")
            for fid, reason in unresolved[:50]:
                self.stdout.write(f"  {fid}: {reason}")
