#! /usr/bin/env python

# One-time (but safely re-runnable) redetect+reconcile backfill for
# already-processed videos whose decode geometry was wrong (non-square
# pixels -- see CLAUDE.md's 2026-09-23 aspect-ratio write-up: old
# digitized NTSC/VHS-era .mpg content is commonly coded at e.g. 352x480
# with sample_aspect_ratio=20:11, the TRUE display shape being 4:3, not
# the raw squished grid). Unlike the HDR tone-map backfill (a pure
# cosmetic fix, safe to just overwrite the stored thumbnail in place), a
# squished decode could have hidden faces from the detector entirely, or
# produced meaningfully worse embeddings/boxes for faces it DID find --
# per the user's own call, "I'm not confident we got all the faces if
# they were squished by 2x". So this runs a REAL full redetect on the
# now-correctly-scaled decode (VideoFaceExtractor._compute_candidate_
# groups(), the same detect->track->cluster->union-merge pipeline
# process_video() uses, factored out specifically so this command can
# reuse it without duplicating it) and reconciles the result against
# each video's existing Face rows via match_redetect_candidates_to_
# existing_faces() (optimal bipartite assignment on embedding cosine
# similarity, same "optimal assignment, then filter" pattern used
# throughout this project), rather than trusting a simple box/kps
# rescale to recover already-tagged faces.
#
# For each already-processed, SAR-affected video:
#   - matched (existing Face <-> fresh candidate): the existing row's
#     identity (declared_name/validated/poss_identN/rejected_fields) is
#     left completely untouched; its box/kps/thumbnail/det_score/
#     embedding/timestamps are overwritten with the fresh, correctly-
#     scaled values -- same fields process_video() itself sets for a
#     brand-new face, just applied in place to the existing row.
#   - unmatched candidate: a face the squished geometry hid from the
#     original pass -- created as a normal fresh, unclassified Face
#     (declared_name left blank, run through classify_unassigned() the
#     same way any new video detection is -- see VideoFaceExtractor.
#     _classify_and_pick_thumbnail()).
#   - unmatched existing Face: left alone, untouched -- never silently
#     mutated/deleted, in case it's a real identification the redetect
#     didn't happen to reproduce. Reported by name if it has a real
#     declared_name, so these are easy to find for manual review.
# Real, reproduced 2026-09-23: video pk 88 (a tiny 5.6s clip -- 2 tracks,
# ~3s of actual per-frame work when isolated and re-measured) took over
# 10 CPU-hours during a real dry-run here, while backfill_det_score's
# own detector was running concurrently. Same class of issue this
# project already hit and documented for the scheduled video_face_
# extraction task itself (2026-09-17: "several short, completely normal
# videos timed out purely because a concurrent CPU-heavy backfill was
# running") -- confirmed real memory pressure at the time (2.4GB
# resident in swap), plausibly severe thrashing under three concurrent
# ONNX-heavy processes, not a logic bug in this file (re-running the
# exact same video in isolation, with the SAME concurrent jobs still
# running, completed in ~3s). Reuses the scheduled task's own timeout
# machinery rather than duplicating it, but -- since this is a one-time
# backfill run by hand, not a recurring scheduled task -- just skips a
# timed-out video and reports it, rather than tracking a persistent
# retry count/permanent-failure field the way the real-time pipeline
# does; re-run the command later to retry anything skipped this way.
import os
import signal
import time

from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import transaction

from face_manager.models import Face
from face_manager.safe_save import face_snapshot, save_face_if_unchanged
from face_manager.tasks import (
    _VideoProcessingTimeout, _check_video_timeout, _video_timeout_state,
    PER_VIDEO_TIMEOUT_CHECK_INTERVAL_SECONDS,
)
from filepopulator.models import VideoFile
from video_face_pipeline import BOX_AND_THUMBNAIL_FIELDS, VideoFaceExtractor, match_redetect_candidates_to_existing_faces

# What re-pointing a matched face depends on (face_manager/safe_save.py).
GEOMETRY_SNAPSHOT_FIELDS = [
    'box_left', 'box_top', 'box_right', 'box_bottom', 'kps',
    'video_thumbnail_frame_seconds', 'face_thumbnail',
]
MATCHED_FACE_UPDATE_FIELDS = BOX_AND_THUMBNAIL_FIELDS + [
    'face_encoding_512', 'video_first_timestamp_seconds', 'video_last_timestamp_seconds',
]


def _remove_quietly(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


class Command(BaseCommand):
    help = (
        "Redetect and reconcile already-processed videos whose decode geometry "
        "was wrong (non-square pixels) -- see CLAUDE.md's 2026-09-23 write-up."
    )

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true')
        parser.add_argument('--yes', action='store_true')

    def _existing_dicts(self, video):
        faces = list(Face.objects.filter(source_video_file=video).select_related('declared_name'))
        usable = []
        skipped = 0
        for f in faces:
            effective_embedding = f.get_effective_embedding('face_encoding_512')
            if effective_embedding is None or effective_embedding == settings.NON_DETECTED_FACE_ENCODING:
                skipped += 1
                continue
            usable.append({
                'face': f, 'embedding': effective_embedding,
                'snapshot': face_snapshot(f, GEOMETRY_SNAPSHOT_FIELDS),
            })
        return usable, skipped

    def handle(self, *args, **options):
        dry_run = options['dry_run']

        videos = list(VideoFile.objects.filter(isProcessed=True, sar_scale_width__gt=0))
        self.stdout.write(f"{len(videos)} already-processed, non-square-pixel video(s) to redetect.")
        if not videos:
            self.stdout.write(self.style.SUCCESS("Nothing to do."))
            return

        if not dry_run and not options['yes']:
            go_ahead = input(f"Redetect+reconcile {len(videos)} video(s)? y/N: ")
            if go_ahead.lower() != 'y':
                self.stdout.write("Aborted.")
                return

        extractor = VideoFaceExtractor()

        total_matched = total_new = total_unmatched_old = total_failed = total_timed_out = 0
        for vi, video in enumerate(videos, start=1):
            video_start = time.time()
            existing, skipped = self._existing_dicts(video)

            try:
                signal.signal(signal.SIGALRM, _check_video_timeout)
                _video_timeout_state.clear()
                _video_timeout_state['start'] = time.time()
                _video_timeout_state['duration_seconds'] = video.duration_seconds or 0
                signal.setitimer(
                    signal.ITIMER_REAL,
                    PER_VIDEO_TIMEOUT_CHECK_INTERVAL_SECONDS,
                    PER_VIDEO_TIMEOUT_CHECK_INTERVAL_SECONDS,
                )
                try:
                    fps, frame_pixels, candidates = extractor._compute_candidate_groups(video)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0, 0)
                    _video_timeout_state.clear()
            except _VideoProcessingTimeout as e:
                total_timed_out += 1
                self.stdout.write(
                    f"  [{vi}/{len(videos)}] {video.filename}: timed out ({e}) -- "
                    f"skipped, re-run this command later to retry"
                )
                continue
            except Exception as e:
                total_failed += 1
                self.stdout.write(f"  [{vi}/{len(videos)}] {video.filename}: redetect failed: {e}")
                continue

            cand_dicts = [{'embedding': c['centroid']} for c in candidates]
            matches = match_redetect_candidates_to_existing_faces(existing, cand_dicts)
            matched_existing_idx = {i for i, _ in matches}
            matched_cand_idx = {j for _, j in matches}

            n_matched = len(matches)
            n_new = len(candidates) - len(matched_cand_idx)
            unmatched_old = [existing[i] for i in range(len(existing)) if i not in matched_existing_idx]
            total_matched += n_matched
            total_new += n_new
            total_unmatched_old += len(unmatched_old)

            for entry in unmatched_old:
                face = entry['face']
                if face.declared_name_id and face.declared_name.person_name not in settings.IGNORED_NAMES:
                    self.stdout.write(
                        f"    unmatched-old face {face.id} declared_name="
                        f"'{face.declared_name.person_name}' -- left untouched, review manually"
                    )

            self.stdout.write(
                f"  [{vi}/{len(videos)}] {video.filename}: {len(existing)} existing "
                f"({skipped} no-embedding, skipped), {len(candidates)} candidate(s) "
                f"-> {n_matched} matched, {n_new} new, {len(unmatched_old)} unmatched-old, "
                f"{time.time() - video_start:.1f}s"
            )

            if dry_run:
                continue

            with transaction.atomic():
                for i, j in matches:
                    face = existing[i]['face']
                    cand = candidates[j]
                    provisional = cand['provisional']
                    provisional_frame = frame_pixels[provisional['frame_idx']]
                    face.set_embedding('face_encoding_512', cand['centroid'].tolist())
                    face.video_first_timestamp_seconds = extractor._clamp_to_duration(
                        video, cand['first_sample'] / fps, 'video_first_timestamp_seconds'
                    )
                    face.video_last_timestamp_seconds = extractor._clamp_to_duration(
                        video, cand['last_sample'] / fps, 'video_last_timestamp_seconds'
                    )
                    # Only these fields, and only if the face's geometry is
                    # unchanged since this video's faces were loaded -- the
                    # re-detection takes minutes per video (audit item H2,
                    # face_manager/safe_save.py). The replaced thumbnail is
                    # deleted only once the save commits.
                    def write_box_and_thumbnail(face=face, frame=provisional_frame, rep=provisional):
                        replaced = extractor._set_face_box_and_thumbnail(
                            face, frame, rep['box'], rep['kps'], rep['frame_idx'] / fps,
                            det_score=rep['det_score'], delete_replaced_thumbnail=False,
                        )
                        if isinstance(replaced, str):
                            transaction.on_commit(lambda path=replaced: _remove_quietly(path))

                    if not save_face_if_unchanged(
                        face, existing[i]['snapshot'], MATCHED_FACE_UPDATE_FIELDS,
                        before_save=write_box_and_thumbnail,
                    ):
                        self.stdout.write(f"    face {face.id}: changed or deleted mid-run -- left as is")

                for j, cand in enumerate(candidates):
                    if j in matched_cand_idx:
                        continue
                    provisional = cand['provisional']
                    provisional_frame = frame_pixels[provisional['frame_idx']]

                    face = Face()
                    face.source_video_file = video
                    face.declared_name = extractor.blank_face_person
                    face.dateTakenUTC = video.dateTakenUTC
                    face.reencoded = True
                    face.written_to_photo_metadata = False
                    face.set_embedding('face_encoding_512', cand['centroid'].tolist())
                    face.video_first_timestamp_seconds = extractor._clamp_to_duration(
                        video, cand['first_sample'] / fps, 'video_first_timestamp_seconds'
                    )
                    face.video_last_timestamp_seconds = extractor._clamp_to_duration(
                        video, cand['last_sample'] / fps, 'video_last_timestamp_seconds'
                    )
                    extractor._set_face_box_and_thumbnail(
                        face, provisional_frame, provisional['box'], provisional['kps'],
                        provisional['frame_idx'] / fps, det_score=provisional['det_score'],
                    )
                    face.save()
                    extractor._classify_and_pick_thumbnail(face, cand['pooled_reps'], frame_pixels, fps)

        verb = "Would match" if dry_run else "Matched"
        self.stdout.write(
            f"{verb} {total_matched}, new {total_new}, unmatched-old {total_unmatched_old}, "
            f"failed {total_failed}, timed out {total_timed_out} (out of {len(videos)} video(s))."
        )
