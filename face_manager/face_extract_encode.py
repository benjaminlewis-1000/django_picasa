#! /usr/bin/env python

from django.conf import settings
from django.db.models import F, Q
from django.db.models.expressions import RawSQL
from face_manager.models import Person, Face, box_overlaps_photo
from face_manager.safe_save import face_snapshot, save_face_if_unchanged
from face_manager import reencode_backoff, video_geometry
from filepopulator.models import ImageFile, below_collection_floor, image_rotation_lock_name
from insightface.app import FaceAnalysis
import contextlib
import ctypes
from collections import Counter
import django
from django.core.files.base import ContentFile
from insightface.data import get_image as ins_get_image
from io import BytesIO
from pyramidal_detector import PyramidalDetector
import common
import cv2
import hashlib
import insightface
import lvface
import numpy as np
import os
import time
import torch
import torchvision.ops.boxes as bops
from scipy.optimize import linear_sum_assignment

# Real incident, 2026-10-05: even after fixing the dominant cause of a
# ~25.8GB OOM (ImageFile.save()'s redundant thumbnail regeneration -- see
# REINIT_DETECTOR_EVERY_N_IMAGES's own comment on FaceExtractor), a
# smaller residual per-image growth remained (~20-25MB/image, confirmed
# via a bounded, externally RSS-monitored reproduction against the real
# pipeline) -- likely cv2.imencode()/PIL/onnxruntime native buffers that
# glibc's malloc arena never returns to the OS on its own, the same class
# of fragmentation as the thumbnail-regen bug, just from genuinely-needed
# work (new Face thumbnails) rather than redundant work. Calling
# malloc_trim(0) once per image eliminated it completely in the same
# reproduction (60 real images: ~90MB total growth, often *zero* net
# growth across many consecutive images including several with 5-7+
# faces) -- glibc's own documented mechanism for returning freed-but-
# retained heap memory to the OS, general-purpose (not specific to any
# one native library), and cheap enough to call after every image rather
# than only periodically. try/except guards against this not being glibc
# (e.g. a different libc on some future base image) -- purely a memory-
# usage optimization, never something correctness should depend on.
try:
    _libc = ctypes.CDLL('libc.so.6')
except OSError:
    _libc = None


# What reencode_missing_faces() relies on per face: still not confirmed
# to an ignore name, same box and kps, and the embeddings it fills in
# still missing. See face_manager/safe_save.py.
REENCODE_SNAPSHOT_FIELDS = [
    'declared_name_id', 'box_left', 'box_top', 'box_right', 'box_bottom', 'kps',
    'face_encoding_512', 'face_encoding_lvface_b',
]


def _trim_malloc_arena():
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


def _shard_annotation(total_shards):
    """A Face.id % total_shards partition would seem like the obvious
    choice, but it's structurally biased for any EVEN total_shards:
    since shard_index = id % N inherits id's own parity whenever N is
    even, shard_index's parity always equals id's parity. Confirmed
    real and large in production (2026-10-26, total_shards=50): the
    REMAINING image backlog specifically has a genuine 1.74:1 even/odd
    id imbalance (video is nearly balanced) -- almost certainly
    residue from years of this project's own backfill history chipping
    away unevenly across many different shard counts over time, not a
    bug in any one of them. That imbalance, which would otherwise
    scatter harmlessly across many residues, instead concentrated into
    a clean alternating low/high pattern purely because 50 shares a
    factor of 2 with id's own parity.

    HASHTEXT() (a real, long-stable Postgres builtin, used internally
    for hash joins/partitioning -- not SQL-standard, but safe to rely
    on here since this project is Postgres-only throughout) scrambles
    the id first, so the result no longer preserves parity or any
    other simple arithmetic property of the input -- any total_shards
    value, even a round number like 50, gets a genuinely even split.
    Verified against the real production backlog: raw id%50 ranged
    52-4202 per shard; HASHTEXT-based sharding at the same N=50 ranged
    3062-3325 (~±5%), matching a true-random baseline. id must be
    qualified with the Face table's own name (not just 'id') --
    whichever queryset this gets annotated onto always joins at least
    one other table (source_image_file's collection chain, or
    source_video_file) that also has its own id column, and an
    unqualified 'id' is ambiguous the moment that join exists."""
    return RawSQL('MOD(ABS(HASHTEXT(face_manager_face.id::text)), %s)', (total_shards,))


def _kps_matches_box(kps_flat, box_left, box_top, box_right, box_bottom):
    """Sanity check before trusting a stored Face.kps for exact-replay
    re-encoding: does its centroid actually fall near the face's own
    stored box? Found necessary 2026-10-26 via a real investigation
    (see CLAUDE.md) -- update_list_of_no_matching_detects() rewrites a
    face's box (clamping it to the image's current dimensions) and sets
    reencoded=True whenever a reprocessing pass finds no matching fresh
    detection, but never touches kps, leaving a now-stale kps paired
    with a different box. A real production sweep found this affects
    ~35% of reencoded faces, with kps sometimes thousands of pixels
    from the box it's nominally for -- confirmed visually via several
    garbage crops (background/hair/shoulder instead of a face) once
    norm_crop() was fed one of these mismatched kps. The exact-replay
    path's whole point is reproducing a face's TRUE alignment cheaply;
    replaying a kps that belongs to a different detection just encodes
    the wrong crop with high confidence instead of a face in the first
    place.

    Threshold is deliberately generous (centroid within one box-width/
    -height of the box's own center) -- this only needs to catch a kps
    that's unrelated to the box (the real, confirmed failure mode), not
    penalize ordinary pose variation where a real face's own kps can
    legitimately sit somewhat off-center within a loosely-fit box."""
    kps_arr = np.asarray(kps_flat, dtype=float).reshape(5, 2)
    cx, cy = kps_arr[:, 0].mean(), kps_arr[:, 1].mean()
    box_w, box_h = box_right - box_left, box_bottom - box_top
    box_cx, box_cy = (box_left + box_right) / 2, (box_top + box_bottom) / 2
    return abs(cx - box_cx) <= box_w and abs(cy - box_cy) <= box_h


class FaceExtractor(object):
    """docstring for FaceExtractor"""

    # Real incident, 2026-10-05: a single find_and_encode_faces() run
    # (one long-lived celery task, self.app loaded once and reused for
    # every image in the whole unprocessed backlog -- no per-task bound
    # like video_face_extraction's max_runtime_seconds) grew to 55GB+
    # RSS and OOM-killed the host, twice. Root-caused to onnxruntime's
    # CPU memory arena, which grows to the largest allocation ever seen
    # by a session and never shrinks back down for that session's
    # lifetime -- confirmed empirically against 150 real images of
    # varying resolution (step-function RSS growth tracking new largest-
    # seen images, never retreating). insightface's own model_zoo
    # hardcodes sess_options=None when constructing each ONNX
    # InferenceSession, so there's no supported way to configure the
    # arena away through FaceAnalysis's own API. Globally disabling the
    # arena (monkey-patching onnxruntime.InferenceSession) was tried and
    # measurably stops the growth, but at a severe, real throughput cost
    # (every allocation becomes a real malloc/free instead of reusing a
    # pool) -- not worth it as a blanket fix. Periodically rebuilding the
    # detector instead bounds the SAME arena growth (a fresh session
    # starts with a fresh, empty arena) while paying the reload cost
    # only once every REINIT_DETECTOR_EVERY_N_IMAGES images, not on
    # every single call -- the standard mitigation for this class of
    # long-lived-ML-session memory growth. Set conservatively low (not
    # just past the point the 150-image test showed real growth) since
    # reload cost is small relative to per-image detection time and the
    # downside of reinitializing too often is minor, while the downside
    # of too rarely is a repeat of this incident.
    REINIT_DETECTOR_EVERY_N_IMAGES = 25

    # reencode_missing_faces()'s own reinit threshold, deliberately
    # separate from REINIT_DETECTOR_EVERY_N_IMAGES above rather than
    # sharing it -- that constant was tuned for find_and_encode_faces()'s
    # own, more memory-hungry workload (full multi-scale pyramidal
    # detection against a whole image, often several faces at once).
    # reencode_missing_faces()'s per-face work is lighter (a kps-replay
    # or small-crop redetect, plus one LVFace-B embed), and -- more
    # importantly -- when run as a shard of the one-time parallel
    # backfill (backfill_lvface_parallel), each worker is pinned to only
    # ~5 CPU cores, which empirically keeps ONNXRuntime's own arena
    # growth much smaller per worker to begin with (observed 2026-10-25:
    # worker RSS plateaus around 3-3.7GB under that setup, vs. the
    # ~12-14GB an unconstrained single process reached before this fix
    # existed at all -- see REINIT_DETECTOR_EVERY_N_IMAGES's own
    # comment for that incident). Real spare memory headroom (48GB
    # container limit, see docker-compose.yaml) comfortably supports
    # reinitializing less often here, trading a little more worst-case
    # per-worker memory for less reinit overhead (each reinit pays a
    # real cost: rebuilding the detector AND forcing LVFace-B's own
    # session to reload from disk on its next use) -- net real
    # throughput win, per the user's own request after seeing the
    # parallel backfill's real numbers. Raised 150 -> 500 on 2026-10-25
    # after real production monitoring held steady at 13.74GiB/48GiB
    # container-wide (2.9-3.1GB/worker) across multiple checks at 150 --
    # still a wide margin under the 14GB/worker budget, so a further
    # 3.3x reduction in reinit frequency was judged safe without a new
    # intermediate data point. Not pushed straight to 1000 since this
    # is a one-way ratchet mid-run (lowering it back costs nothing, but
    # there's no real data yet on arena growth rate per image at this
    # multiplier) -- revisit once 500 has run long enough to show its
    # own plateau.
    REENCODE_REINIT_EVERY_N_IMAGES = 500

    def __init__(self):
        super(FaceExtractor, self).__init__()

        self.IOU_thresh = 0.3
        self.iou_function = bops.distance_box_iou
        self.blank_face_person = Person.objects.get(person_name = settings.BLANK_FACE_NAME)

        self.app = self._build_detector()

        # Based on code at:
        # https://github.com/deepinsight/insightface/blob/2a78baec428354883e0cda39c54b555a5ed8358a/cpp-package/inspireface/cpp/inspireface/include/inspireface/data_type.h#L285
        self.gender_map = {1: 'M', 0: 'F'}

        # The amount we go out beyond the InsightFace detection to clip the thumbnail.
        self.thumbnail_extension_mult = 2

        # Margin (as a fraction of the face's own box width/height, on each
        # side) used by reencode_missing_faces() when cropping around a
        # known box for a fresh single-pass detection. Matches the value
        # validated experimentally against real production faces.
        self.reencode_crop_margin_mult = 0.6

        # Default per-call time budget for reencode_missing_faces()'s
        # combined image+video loop (insightface + LVFace-B for images,
        # LVFace-B for video, all folded into one randomly-ordered
        # queryset -- see that method's own docstring), when invoked
        # from the scheduled hourly face_manager.reencode
        # task (face_manager/tasks.py) -- left under the hour between
        # scheduled runs so the task actually returns and the lock
        # releases, rather than holding it for the full ~2-3 days the
        # real backlog needs in one go. The existing-faces backlog is
        # large (see Face.face_encoding_lvface_b's own comment), so this
        # naturally spreads the one-time backfill across many scheduled
        # runs rather than needing a separate management command --
        # each run just picks up wherever face_encoding_lvface_b__isnull
        # still finds work, no checkpoint state needed. None (unbounded)
        # is used for the collection-scoped call from
        # apply_collection_floor_change, where the eligible set is small.
        self.LVFACE_REENCODE_MAX_RUNTIME_SECONDS = 3000

    @staticmethod
    def _build_detector():
        """Builds a fresh PyramidalDetector(FaceAnalysis). Pulled out of
        __init__ so find_and_encode_faces()'s long-running loop can call
        it again periodically (see REINIT_DETECTOR_EVERY_N_IMAGES's own
        comment) to bound onnxruntime's CPU memory arena growth -- a
        fresh InferenceSession starts with a fresh, empty arena, and the
        old detector (and its arena) gets garbage collected once nothing
        references it anymore."""
        face_analysis = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])  # Use 'CUDAExecutionProvider' for GPU
        face_analysis.prepare(ctx_id=-1)  # ctx_id=-1 for CPU, 0 for GPU
        return PyramidalDetector(detector=face_analysis, iou_thresh=0.3)

    @staticmethod
    def _flatten_kps(kps):
        """Flatten InsightFace's (5, 2) kps array to a plain 10-float list
        for storage in Face.kps, or None if no landmarks are available."""
        if kps is None:
            return None
        return np.asarray(kps, dtype=float).reshape(-1).tolist()

    def reset_all_images(self):
        """
        Only run if necessary. This will set all ImageFiles to unprocessed.
        """
        print()
        for i in range(3):
            print("#" * 120)
        print("This function is resetting all encoding progress. If you don't want this, " + \
            "please CTRL-C in the next five seconds.")
        for i in range(3):
            print("#" * 120)
        print()
        time.sleep(5)

        ImageFile.objects.all().update(isProcessed=False)
        Face.objects.all().update(reencoded=False)

    def starting_reset(self):
        """
        Run when there are only a few images to reset. 
        """

        processed_imgs = ImageFile.objects.filter(isProcessed=True)
        if len(processed_imgs) > 1000:
            self.reset_all_images()
        else:
            for pp in processed_imgs:
                pp.isProcessed = False
                pp.save()

            processed_faces = Face.objects.filter(reencoded = True)
            for pf in processed_faces:
                pf.reencoded = False
                pf.save()

    def find_and_encode_faces(self, max_runtime_seconds=None):
        """
        Workhorse function that finds faces for all unprocessed
        ImageFile objects. If the ImageFile already has Face objects
        attached to it, then the function will endeavor to match those faces
        with detected faces.

        Wrapped in a Postgres advisory lock (common.advisory_lock) so at
        most one invocation of this function -- from ANY entry point
        (the scheduled Celery task, a direct manage.py shell call, a
        management command), not just other Celery tasks of the same
        name -- ever runs at once. Without this, two concurrent
        invocations processing the same never-before-processed image
        each see n_existing=0, both run detection independently, and
        both insert new Face rows for the same face -- confirmed against
        real production data as the cause of a large fraction of
        same-image duplicate-Face-row pairs (see CLAUDE.md).

        max_runtime_seconds, if given, stops the loop (and releases the
        lock) once elapsed wall time exceeds it -- checked only BETWEEN
        images, never mid-image (same convention as
        process_video_faces()'s own max_runtime_seconds), so a given
        image's own detection/matching is never interrupted partway.
        """
        with common.advisory_lock('face_manager.find_and_encode_faces') as acquired:
            if not acquired:
                settings.LOGGER.warning(
                    "find_and_encode_faces() already running elsewhere -- skipping this run."
                )
                return
            try:
                self._find_and_encode_faces_locked(max_runtime_seconds=max_runtime_seconds)
            finally:
                self._release_image_rotation_lock()

    def _release_image_rotation_lock(self):
        lock = getattr(self, '_image_rotation_lock', None)
        if lock is not None:
            lock.close()

    def _hold_image_rotation_lock(self, img_obj):
        """Take the image's rotation lock (filepopulator.models.
        image_rotation_lock_name, also held by face_manager.
        rotation_correction while it moves the image's faces to a new
        rotation) for as long as this image is processed, releasing the
        previous image's. Re-reads the image's rotation: the list of images
        was loaded when the run started, and a confirm or an undo since
        changes which rotation the image decodes at. Returns False -- skip
        the image this run; isProcessed stays False, so a later run picks
        it up -- if the lock is held elsewhere, or the image's faces aren't
        yet in the rotation it's shown at (a confirm or undo whose
        correction hasn't run): detecting then would match the new
        detections against faces in the other rotation (dev_facewire
        rotation undo, 2026-12-31)."""
        self._release_image_rotation_lock()
        lock = self._image_rotation_lock = contextlib.ExitStack()
        if not lock.enter_context(common.advisory_lock(image_rotation_lock_name(img_obj.id))):
            lock.close()
            return False
        img_obj.refresh_from_db(fields=[
            'rotation_scan_state', 'proposed_rotation_degrees',
            'rotation_applied_degrees', 'rotation_correction_applied',
        ])
        if img_obj.face_rotation_pending:
            lock.close()
            return False
        return True

    def _find_and_encode_faces_locked(self, max_runtime_seconds=None):
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Completed/Pictures_finished/Nicholas\' Pictures/Christmas time and Goblin Valley/PC094087.JPG') # SOLVED 
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/2023/Nathaniel Preschool/Bloomz_e4d23164-bcab-4615-ad57-a20dc169de1b.jpeg') # SOLVED 
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Completed/Pictures_finished/Family Pictures/2016/February 2016/Meagan Leaves/_DSC0247.JPG') # SOLVED 
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/2024/Life/20240313_192916.jpg') # SOLVED 
        ### unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/Emily_amazon_uploads/2017-01-05_07-37-57_903.jpeg') # SOLVED except for getting encoding
        ### unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/2024/Family Texts/Resized_20221219_143329_20221220_015042.jpg')
        ### unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Completed/Pictures_finished/Lewis Family Scans/Scan batch 2/1997_better/1997_00176A.jpg')
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/2024/Florida/20240415_125811.jpg') # Eigenvalues match is wrong ### Solved by reducing IOU threshold, it seems. 
        # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Completed/Pictures_finished/2016/Yellowstone/DSC_9447.JPG') # SOLVED 
        # # # unprocessed_imgs = ImageFile.objects.filter(filename='/photos/Pictures_In_Progress/2021/Life/DSC_9825.JPG') # SOLVED - by setting the IOU threshold the same here and in pyramidal detector (0.3)
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Pictures_In_Progress/preprocess/jessica_dropbox/2021-03-19 19.40.19.jpg') # No detected faces, some existing faces # SOLVED
        # Get unprocessed files.
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Pictures_In_Progress/Family History/Funk and Cutler Scans by Ariel Benson/1965-03-19 Clarence Funk and Joan Henderson Wedding/1965-03-19 (16) Clarence Funk and Joan Henderson Wedding.jpg')
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Pictures_In_Progress/2019/Ben Work Trips/London and Brighton/2019-05-17 19.45.53-1.jpg') # SOLVED: del moved inside for loop
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Completed/Pictures_finished/Family Pictures/2011/2011 (12) December/Christmas 2011 (93).JPG') # SOLVED: del moved inside for loop
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Pictures_In_Progress/2019/Ben Work Trips/London and Brighton/2019-05-13 18.58.02.jpg') # SOLVED: del moved inside for loop
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Completed/Pictures_finished/Family Pictures/2012/7-2012/July Trip/Washington DC (93).JPG') # SOLVED: del moved inside for loop
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/aggregated/IMG_20260630_173524.jpg') # 
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Phone Camera Uploads/20190324_201733.jpg') # 
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Completed/Pictures_finished/Family Pictures/2013/Feb 2013/DSC_0405.JPG')
        unprocessed_imgs = ImageFile.objects.filter(isProcessed=False).order_by('?') 
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Completed/Pictures_finished/Family Pictures/2008/2008 July/100_4251.JPG')
        # unprocessed_imgs = ImageFile.objects.filter(filename = '/photos/Completed/Pictures_finished/Misc Picture/Old Phone/20150123_201221.jpg')

        start_time = time.time()
        for processed_count, img_obj in enumerate(unprocessed_imgs):

            if max_runtime_seconds is not None and (time.time() - start_time) >= max_runtime_seconds:
                settings.LOGGER.debug(
                    f"find_and_encode_faces(): time budget ({max_runtime_seconds}s) "
                    "reached, stopping between images."
                )
                break

            if processed_count > 0 and processed_count % self.REINIT_DETECTOR_EVERY_N_IMAGES == 0:
                # Bounds onnxruntime's CPU memory arena growth (see
                # REINIT_DETECTOR_EVERY_N_IMAGES's own comment) -- drop
                # the old detector before building the new one so it's
                # not briefly held twice during the rebuild.
                self.app = None
                self.app = self._build_detector()
                settings.LOGGER.debug(
                    f"find_and_encode_faces(): reinitialized detector after "
                    f"{processed_count} images this run."
                )

            # Runs once per iteration (so it always covers the PREVIOUS
            # image's native allocations, regardless of which exit path
            # that image took -- continue, fall-through, or an exception
            # caught further down) -- see _trim_malloc_arena()'s own
            # comment for why this is needed at all.
            _trim_malloc_arena()

            if not self._hold_image_rotation_lock(img_obj):
                continue

            source_file = img_obj.filename
            print(source_file)
            try:
                img_numpy = common.open_img_oriented(
                    source_file, as_numpy=True,
                    extra_rotation_degrees=img_obj.confirmed_rotation_override_degrees,
                )
                assert len(img_numpy.shape) == 3
                # print(img_numpy.shape)

                # Get existing faces, if any, attached to the image.
                # Put the bounding boxes of these faces into a 2D tensor
                # which will be used to calculate IOU.
                existing_faces = Face.objects.filter(source_image_file=img_obj)
                n_existing = len(existing_faces)
                existing_boxes = torch.zeros(n_existing, 4)
                
                for face_idx, face_obj in enumerate(existing_faces): 
                    
                    ex_box = torch.tensor([[face_obj.box_left, face_obj.box_top, face_obj.box_right, face_obj.box_bottom]], dtype=torch.float)
                    existing_boxes[face_idx, :] = ex_box
                
                # Use the self.app InsightFace module to detect and classify 
                # faces in the image. Populate those bounding boxes into a 
                # tensor to eventually compute IOU. 
                # print(img_numpy.shape, type(img_numpy))
                detected_faces = self.app.get(img_numpy)
            except Exception as e:
                print("Error in processing!")
                settings.LOGGER.debug(f"Error processing image {source_file}: {str(e)}")
                print(f"Error processing image {source_file}: {str(e)}")
                # Mark isProcessed so this file isn't retried on every future
                # run (it never will decode differently), and record the
                # failure so it can be found/cleaned up later instead of
                # silently vanishing from the pipeline. Uses .update()
                # rather than img_obj.save() deliberately: ImageFile.save()
                # unconditionally re-decodes the image to recompute its
                # pixel hash (see filepopulator/models.py
                # _generate_md5_hash()), which would itself raise an
                # uncaught OSError on the same corrupted file (bug #6,
                # still open) right here in the handler for this failure.
                ImageFile.objects.filter(pk=img_obj.pk).update(
                    isProcessed=True,
                    image_load_failed=True,
                    image_load_error=str(e),
                )
                continue

            try:
                print(f"Found {len(detected_faces)} faces in image {source_file}")
                # print("Finished getting faces")
                n_detect = len(detected_faces)
                detect_boxes = torch.zeros(n_detect, 4)

                for det_face_idx, det_face_obj in enumerate(detected_faces):

                    # Round the detection boxes to int precision
                    detected_faces[det_face_idx]['bbox'] = [int(det_face_obj['bbox'][0]), 
                                                       int(det_face_obj['bbox'][1]), 
                                                       int(det_face_obj['bbox'][2]), 
                                                       int(det_face_obj['bbox'][3])]

                    dt_box = torch.tensor(det_face_obj['bbox']).unsqueeze(0)
                    detect_boxes[det_face_idx, :] = dt_box

                # print(existing_boxes, "\n", detect_boxes)

                if n_existing == 0 and n_detect == 0:
                    # There is nothing to do here.

                    # img_obj.save() unconditionally re-decodes the image
                    # and regenerates all 3 thumbnails (ImageFile.save(),
                    # filepopulator/models.py) -- the image's own pixel
                    # content never changes here, only isProcessed, so a
                    # bulk .update() (bypassing the overridden save())
                    # does the same thing at a fraction of the cost.
                    # Real incident, 2026-10-05: this redundant decode+
                    # thumbnail-regen, paid once per image regardless of
                    # face count, was confirmed (via a bounded, externally
                    # RSS-monitored reproduction against the real
                    # pipeline) to cost ~50-65MB of real, never-reclaimed
                    # RSS per image -- glibc's malloc arena fragmenting
                    # from repeated large, variably-sized native libjpeg/
                    # PIL buffers that never get returned to the OS, not a
                    # Python-level leak (invisible to tracemalloc). This
                    # number lines up almost exactly with the real
                    # production OOM (~27GB over ~500 images processed in
                    # one long-lived celery worker run, ~54MB/image).
                    ImageFile.objects.filter(pk=img_obj.pk).update(isProcessed=True)
                    img_obj.isProcessed = True
                    continue

                if n_existing == 0 and n_detect > 0:
                    for det_face_obj in detected_faces:
                        self.add_new_face(det_face_obj, img_obj, img_numpy)

                    # See the comment on the n_existing==0/n_detect==0
                    # branch above -- same reasoning.
                    ImageFile.objects.filter(pk=img_obj.pk).update(isProcessed=True)
                    img_obj.isProcessed = True
                    continue

                if n_detect == 0:
                    # Existing faces, but nothing detected this run at all.
                    self.update_list_of_no_matching_detects(existing_faces)
                    # No img_obj field actually changes in this branch --
                    # the real isProcessed=True save happens once, below,
                    # after this if/else. This save() call used to exist
                    # here too, paying the full redundant decode+thumbnail
                    # cost (see above) for literally no state change.

                else:
                    # Both existing Face rows and fresh detections are
                    # present -- reconcile them via optimal bipartite
                    # matching (the Hungarian algorithm) instead of the
                    # hand-rolled case analysis this replaced, which left
                    # several combinations as hard failures
                    # (NotImplementedError/ValueError/bare asserts) and, in
                    # its "multiple detections overlap one existing face"
                    # tie-break, could silently drop a real detected face
                    # entirely (the losing candidate's column-max was
                    # already nonzero from overlapping the contested row,
                    # so it never qualified as "new" either -- confirmed
                    # against a real production failure, FastFoto-style,
                    # where the final face count came out lower than the
                    # number of faces actually detected).
                    #
                    # linear_sum_assignment finds the single pairing that
                    # maximizes total overlap across the WHOLE matrix at
                    # once (not each row's locally-best column in
                    # isolation), so a face contested by two detections
                    # gets resolved consistently with every other pairing
                    # rather than by an ad hoc nearest-center-distance
                    # tiebreak. Raw (unsuppressed) IOU values are used for
                    # the cost matrix -- self.iou_function is a distance-IOU
                    # variant that can go negative for non-overlapping
                    # boxes, which still gives the solver a meaningful
                    # ranking; the IOU_thresh cutoff is applied afterward,
                    # per assigned pair, to decide whether an assignment
                    # counts as a real match at all.
                    iou = self.iou_function(existing_boxes, detect_boxes).numpy()
                    existing_rows, detected_cols = linear_sum_assignment(-iou)

                    matched_existing_idcs = set()
                    matched_detect_idcs = set()
                    for ex_idx, det_idx in zip(existing_rows, detected_cols):
                        if iou[ex_idx, det_idx] < self.IOU_thresh:
                            continue
                        existing_data = existing_faces[int(ex_idx)]
                        new_data = detected_faces[int(det_idx)]
                        self.update_existing_face_to_insightface(existing_data, new_data, img_numpy)
                        matched_existing_idcs.add(int(ex_idx))
                        matched_detect_idcs.add(int(det_idx))

                    # Every detected face not claimed by a real match
                    # becomes a new Face row -- this is what guarantees no
                    # detection can ever be silently dropped, unlike the
                    # logic this replaced.
                    for det_idx in range(n_detect):
                        if det_idx not in matched_detect_idcs:
                            self.add_new_face(detected_faces[det_idx], img_obj, img_numpy)

                    # Existing faces not claimed by a real match weren't
                    # found again this run.
                    unmatched_existing = [
                        existing_faces[ex_idx] for ex_idx in range(n_existing)
                        if ex_idx not in matched_existing_idcs
                    ]
                    if unmatched_existing:
                        self.update_list_of_no_matching_detects(unmatched_existing)

                    # No img_obj field actually changes in this branch
                    # either -- same reasoning as the n_detect==0 branch
                    # above; the real isProcessed=True save happens once,
                    # below.

                # Get the number of faces associated with this object
                img_faces = Face.objects.filter(source_image_file = img_obj)
                # print(len(img_faces), len(detected_faces))
                assert len(img_faces) >= len(detected_faces), f"{len(img_faces)} is not >= {len(detected_faces)}"

                # See the comment on the n_existing==0/n_detect==0 branch
                # above -- .update() avoids save()'s redundant decode+
                # thumbnail-regen; img_obj.isProcessed is still set on the
                # in-memory instance so the assert below (and anything
                # else inspecting this instance afterward) sees it.
                ImageFile.objects.filter(pk=img_obj.pk).update(isProcessed=True)
                img_obj.isProcessed = True
                # Assert that the image isProcessed flag is set
                assert img_obj.isProcessed == True, 'Image isProcessed flag was not set'

                for face in img_faces:
                    assert face.reencoded == True
                    # A face below its collection's own detection floor
                    # (too small/low-confidence) deliberately never gets
                    # a real embedding -- see below_collection_floor()'s
                    # own docstring, and add_new_face()'s use of it just
                    # above. This loop predates that gating feature and
                    # didn't know about the exception; found 2026-11-09
                    # (see CLAUDE.md) once a separate fix let more images
                    # actually reach this code instead of failing
                    # earlier on an unrelated bug -- every one of these
                    # faces was processing correctly the whole time, this
                    # was a false-alarm log line, not a real failure.
                    if below_collection_floor(img_obj.directory.collection, face.det_score, face.relative_size):
                        continue
                    effective_embedding = face.get_effective_embedding('face_encoding_512')
                    assert effective_embedding is not None
                    assert len(effective_embedding) == 512
            except Exception as e:
                # A failure anywhere in the IOU-matching/reconciliation
                # logic above (originally several hand-rolled cases left
                # as NotImplementedError/ValueError/bare asserts by unhandled
                # combinations -- replaced with linear_sum_assignment, see
                # above) must not abort the entire scheduled run -- every
                # other already-queued image would otherwise silently
                # never get attempted either, via face_manager.tasks.
                # process_faces()'s outer bare except. Leave isProcessed
                # unset (not marked failed) so this image is retried on
                # the next run rather than silently dropped.
                settings.LOGGER.error(f"Error matching faces for image {source_file}: {str(e)}")
                print(f"Error matching faces for image {source_file}: {str(e)}")
                continue

        # print("DONE")



    def update_list_of_no_matching_detects(self, unmatched_existing_faces: list):
        if type(unmatched_existing_faces) not in [django.db.models.query.QuerySet, list]:
            raise TypeError("Input must be a list or QuerySet")
        if len(unmatched_existing_faces) <= 0:
            raise ValueError("Input must be a non-zero list")
    
        img_h = unmatched_existing_faces[0].source_image_file.height
        img_w = unmatched_existing_faces[0].source_image_file.width
    
        for face_obj in unmatched_existing_faces:
            if type(face_obj) is not Face:
                raise TypeError("List must be objects of type Face, from face_manager.model")

            orig_left, orig_top = face_obj.box_left, face_obj.box_top
            orig_right, orig_bottom = face_obj.box_right, face_obj.box_bottom
            orientation = face_obj.source_image_file.orientation

            # 90/270-degree rotations (orientation 6/8) swap width and
            # height. A pre-existing decode-path disagreement (fixed by
            # this session's EXIF-orientation consolidation --
            # face_extract_encode's old common.open_img_oriented() call
            # could disagree with filepopulator's _init_image() about a
            # rotated image's true width/height) could compute a face's box
            # against the *unrotated* (swapped) dimensions instead of the
            # image's actual current ones. Bounds-checking alone can't
            # catch every case of this -- a swapped-frame box can still
            # happen to fit the current dimensions by coincidence -- so two
            # signals are used together:
            #  1. The box doesn't fit the current dims at all but does fit
            #     the swapped dims -- an unambiguous sign it was computed
            #     in the wrong coordinate frame.
            #  2. On an orientation 6/8 image, this face has never been
            #     successfully re-matched to a real detection since it was
            #     created (reencoded=False) -- its box has never actually
            #     been verified under the corrected decode path, even if it
            #     happens to still fit the current dimensions.
            # Signal 2 only applies to orientation 6/8, since no
            # width/height swap is possible for orientation 1/3 -- a stale
            # box there is instead caught by the doesn't-reach-the-photo
            # check below.
            #
            # Signal 1 goes by where the face's middle is (2027-01-01,
            # AUDIT.md M13). It used to ask whether the whole box fit
            # inside, so a real face cut off by the right or bottom edge --
            # whose box runs past it, as the detector found it -- counted as
            # "doesn't fit", and on a portrait photo it often fit the
            # swapped frame, so it was deleted, name and all (270 faces on
            # prod qualified, 20 named; a median of 3% of the box past the
            # edge). Now a box counts as measured in the swapped frame only
            # when its centre -- and its landmarks' centre, if it has
            # landmarks -- lie outside the photo but inside the swapped
            # frame: 4 faces on prod, none named. (The box centre alone
            # would still delete prod face 1492647, 61% of its width past
            # the right edge with its landmarks inside the photo; the
            # landmarks alone, 3 faces cut off at the bottom whose box
            # centre is inside it.)
            def middle_looks_swapped(x, y):
                return not (0 <= x <= img_w and 0 <= y <= img_h) and (0 <= x <= img_h and 0 <= y <= img_w)

            looks_swapped = middle_looks_swapped((orig_left + orig_right) / 2, (orig_top + orig_bottom) / 2)
            if looks_swapped and face_obj.kps:
                looks_swapped = middle_looks_swapped(
                    sum(face_obj.kps[0::2]) / 5, sum(face_obj.kps[1::2]) / 5)
            untrusted_orientation = orientation in (6, 8) and not face_obj.reencoded

            if looks_swapped or untrusted_orientation:
                settings.LOGGER.error(
                    f"Deleting Face {face_obj.id} on {face_obj.source_image_file.filename}: "
                    f"its stored box ({orig_left}, {orig_top}, {orig_right}, {orig_bottom}) is "
                    f"untrustworthy against this orientation-{orientation} image's current "
                    f"dimensions ({img_w}x{img_h}) -- likely computed in a different coordinate "
                    f"space by a decode path that has since been fixed."
                )
                print(f"Deleting geometrically-untrustworthy stale Face {face_obj.id}")
                face_obj.delete()
                continue

            # A box that doesn't reach the photo at all is stale for some
            # other reason (e.g. orientation 1/3, where no width/height swap
            # is possible). This used to be found by clamping the box into
            # the photo and seeing if anything was left -- the same test,
            # minus the clamp -- and deleting it keeps Face.save()'s
            # ValidationError from ever again crashing and aborting the
            # entire scheduled run the way it used to via
            # face_manager.tasks.process_faces()'s bare `except:`.
            if not box_overlaps_photo(orig_left, orig_top, orig_right, orig_bottom, img_w, img_h):
                settings.LOGGER.error(
                    f"Deleting Face {face_obj.id} on {face_obj.source_image_file.filename}: "
                    f"its stored box ({orig_left}, {orig_top}, {orig_right}, {orig_bottom}) "
                    f"doesn't reach the image's current dimensions ({img_w}x{img_h})."
                )
                print(f"Deleting geometrically-invalid stale Face {face_obj.id}")
                face_obj.delete()
                continue

            # The box is left as it is (2027-01-01, AUDIT.md F3): it used to
            # be clamped into the photo, cutting a face that ran past the
            # edge and leaving its kps, untouched, paired with a different
            # box (see _kps_matches_box's docstring).
            face_obj.set_embedding('face_encoding_512', settings.NON_DETECTED_FACE_ENCODING)
            face_obj.reencoded = True
            # Only what this changes (audit item H2) -- see
            # update_existing_face_to_insightface().
            face_obj.save(update_fields=['face_encoding_512', 'reencoded'])

    def update_existing_face_to_insightface(self, existing_face, new_data, img_numpy=None):

        if not type(existing_face) == Face:
            raise TypeError(f"Existing face must be of type face_manager.models.Face, is {type(existing_face)}")
        if not type(new_data) == insightface.app.common.Face:
            raise TypeError(f"New data must be of type insightface.app.common.Face, is {type(new_data)}")

        # Compute the IOU, ensure that it's greater 
        dt_box = torch.tensor([new_data['bbox']])
        ex_box = torch.tensor([[existing_face.box_left, existing_face.box_top, \
            existing_face.box_right, existing_face.box_bottom]], dtype=torch.float)
        check_iou = float(self.iou_function(dt_box, ex_box)[0][0])

        if check_iou < self.IOU_thresh:
            raise ValueError(f"IOU between the existing and new faces was less than the IOU " + \
                f"threshold of {self.IOU_thresh}. Please check whether this was in error.")
        # print("check iou: ", check_iou)

        detected_gender = self.gender_map[new_data['gender']]

        detected_age = new_data['age']
        new_embedding = new_data['embedding']
        assert len(new_embedding) == 512

        # The box the detector found, not cut at the photo's edge
        # (2027-01-01, AUDIT.md F3 -- this used to clamp all four sides into
        # the photo, so a confirmed rotation's rescan re-cut every face it
        # re-found at an edge). Same as add_new_face().
        new_left, new_top, new_right, new_bottom = (int(v) for v in new_data['bbox'])
        assert new_left < new_right
        assert new_top < new_bottom

        existing_face.set_embedding('face_encoding_512', new_embedding.tolist())
        existing_face.kps = self._flatten_kps(new_data['kps'])
        existing_face.det_score = new_data['det_score']
        existing_face.box_left = new_left
        existing_face.box_top = new_top
        existing_face.box_right = new_right
        existing_face.box_bottom = new_bottom
        existing_face.detected_age = detected_age
        existing_face.detected_gender = detected_gender
        existing_face.reencoded = True

        # LVFace-B embedding, computed alongside insightface's own at
        # extraction time -- see Face.face_encoding_lvface_b's own
        # comment. img_numpy is the same already-decoded RGB (PIL-
        # sourced) array find_and_encode_faces() already has on hand,
        # so this is pure extra inference cost, no extra decode.
        # Failure here is non-fatal (left NULL, caught by the
        # reencode_missing_faces()/_backfill_lvface_video_encodings()
        # catch-up sweep later) -- a
        # second embedding model failing shouldn't block the primary
        # insightface save this function exists for.
        if settings.LVFACE_ENCODING_ENABLED and img_numpy is not None:
            try:
                lv_embedding = lvface.embed_from_image_array(img_numpy, existing_face.kps, input_is_bgr=False)
                if lv_embedding is not None:
                    existing_face.set_embedding('face_encoding_lvface_b', lv_embedding.tolist())
            except Exception as e:
                settings.LOGGER.error(f"LVFace encoding failed for Face (updating existing): {e}")

        # Only what this changes -- the face was loaded when this image's
        # processing started, so a plain save() could revert a name set
        # on it in the meantime, or re-insert it if it was deleted
        # (audit item H2).
        existing_face.save(update_fields=[
            'face_encoding_512', 'face_encoding_lvface_b', 'kps', 'det_score',
            'box_left', 'box_top', 'box_right', 'box_bottom',
            'detected_age', 'detected_gender', 'reencoded',
        ])

    def add_new_face(self, insight_detected_face, img_obj, img_numpy):

        if type(insight_detected_face) != insightface.app.common.Face:
            raise TypeError("Only face dictionaries detected by InsightFace are valid in this function.")

        if type(img_obj) != ImageFile:
            raise TypeError("We need a valid ImageFile object to associate with these faces")

        if type(img_numpy) != np.ndarray:
            raise TypeError("We need a numpy array for img_numpy")

        bb_l, bb_t, bb_r, bb_b = insight_detected_face['bbox']
        detected_gender = self.gender_map[insight_detected_face['gender']]
        detected_age = insight_detected_face['age']
        # print(detected_gender, detected_age)
        
        new_face = Face()

        new_face.kps = self._flatten_kps(insight_detected_face['kps'])
        new_face.det_score = insight_detected_face['det_score']
        new_face.declared_name = self.blank_face_person
        new_face.written_to_photo_metadata = False
        new_face.reencoded = True

        img_h, img_w, _ = img_numpy.shape

        # Real, confirmed production bug (2026-11-09, see CLAUDE.md): a
        # face detected partially off-frame (a person cut off by the
        # photo's own edge) gets a raw bbox extending past the image
        # bounds -- clamping box_right/box_bottom down to img_w/img_h
        # here used to shrink the box WITHOUT touching kps (set above,
        # from the same raw detection), so a kps point that was
        # perfectly valid relative to the true detected box could fall
        # outside face_kps_within_box_margin's 25% window once computed
        # against the now-smaller stored box -- the INSERT then fails
        # every single time (deterministic), and the image is retried
        # forever every scheduled run with zero chance of success.
        #
        # Deliberately NOT fixed by adjusting kps instead -- kps feeds
        # LVFace's own alignment (lvface.embed_from_image_array(...,
        # new_face.kps, ...) a few lines below) and any future kps-
        # replay re-encode (reencode_missing_faces()'s exact-replay
        # path); moving it to satisfy a constraint would produce a
        # face whose stored landmark points no longer match where the
        # face actually was, degrading or corrupting those downstream
        # uses for a box-storage convenience.
        #
        # box_right/box_bottom: simply stop clamping -- confirmed safe,
        # not just convenient: get_square_face_img() (actual thumbnail
        # cropping, below) independently re-clamps straight from the
        # raw detection bbox, never reading these stored columns, and
        # no live code elsewhere slices an array using them directly.
        # Storing the true (occasionally over-width/over-height) value
        # keeps box and kps mutually consistent, exactly as the
        # detector produced them together, with zero constraint changes
        # needed on this side.
        #
        # box_left/box_top: since 2027-01-01 (AUDIT.md F3) not clamped
        # either. They used to be clamped to >=0 because Face.save()
        # refused a negative value there, which cut every face running
        # off the photo's left or top edge (on prod, at least 2,821 boxes
        # at 0 have a landmark past that edge). Face.save() now only asks
        # that a photo face's box reach the photo (box_overlaps_photo).
        # relative_size below is therefore the face's real size, not the
        # size of the part left inside the photo.
        bb_l = int(bb_l)
        bb_t = int(bb_t)
        bb_r = int(bb_r)
        bb_b = int(bb_b)

        new_face.box_top = bb_t
        new_face.box_bottom = bb_b
        new_face.box_left = bb_l
        new_face.box_right = bb_r

        # Always stored, every collection -- generally useful (not just
        # for the floor check below), and cheap to compute. See
        # Face.relative_size's own comment.
        box_w, box_h = bb_r - bb_l, bb_b - bb_t
        image_min_dim = min(img_w, img_h)
        new_face.relative_size = min(box_w, box_h) / image_min_dim if image_min_dim > 0 else 0

        # Per-collection detection floors (PhotoCollection.
        # min_face_det_score/min_face_relative_size) -- the Face row is
        # ALWAYS created (box/kps/det_score/relative_size always stored,
        # the detection itself is never lost/unreviewable), but a
        # detection below either floor never gets a real embedding
        # stored. No separate "withheld" flag -- det_score/relative_size
        # are already stored on the row, and the collection's own
        # current thresholds are the single source of truth for whether
        # a face qualifies (see below_collection_floor(), reused by
        # reencode_missing_faces() so the two can never drift out of
        # sync with each other). This also means retuning a collection's
        # floor later naturally applies to faces detected before the
        # change too, with no backfill needed.
        #
        # Untrustworthy-because-too-small-or-low-confidence is a
        # property of the pixels, not of review status -- a human can
        # still confirm the face to a real person (the row/label/
        # thumbnail stay fully intact and findable either way), it just
        # never gets a real embedding and never participates in
        # classify_unassigned()'s gallery comparisons (confirmed with
        # the user 2026-10-20). None (the default collection's own
        # unchanged behavior) means no floor -- every detection on your
        # existing library still gets encoded exactly as before this
        # existed.
        if not below_collection_floor(img_obj.directory.collection, new_face.det_score, new_face.relative_size):
            new_face.set_embedding('face_encoding_512', insight_detected_face['embedding'].tolist())

            # LVFace-B embedding, same floor gating as insightface's own
            # above -- a below-floor detection never participates in
            # classify_unassigned() comparisons at all (see the floor
            # explanation above), so there's no reason to pay LVFace-B's
            # real inference cost for it either. Non-fatal on failure --
            # see update_existing_face_to_insightface()'s matching
            # comment for why.
            try:
                if settings.LVFACE_ENCODING_ENABLED:
                    lv_embedding = lvface.embed_from_image_array(img_numpy, new_face.kps, input_is_bgr=False)
                    if lv_embedding is not None:
                        new_face.set_embedding('face_encoding_lvface_b', lv_embedding.tolist())
            except Exception as e:
                settings.LOGGER.error(f"LVFace encoding failed for new Face: {e}")

        new_face.source_image_file = img_obj
        new_face.dateTakenUTC = img_obj.dateTakenUTC
        new_face.detected_age = detected_age
        new_face.detected_gender = detected_gender

        face_thumbnail = self.get_square_face_img(insight_detected_face, img_obj, img_numpy)
        assert face_thumbnail is not None
        assert type(face_thumbnail) is np.ndarray
        assert face_thumbnail.shape[0] == settings.FACE_THUMBNAIL_SIZE[0], f"Thumbnail size is {face_thumbnail.shape[:2]}, not {settings.FACE_THUMBNAIL_SIZE}"
        assert face_thumbnail.shape[1] == settings.FACE_THUMBNAIL_SIZE[1], f"Thumbnail size is {face_thumbnail.shape[:2]}, not {settings.FACE_THUMBNAIL_SIZE}"
        
        is_success, buffer_img = cv2.imencode(".jpg", face_thumbnail)
        # Save thumbnail to in-memory file as BytesIO
        temp_thumb = BytesIO(buffer_img)
        temp_thumb.seek(0)

        thumb_hash = self.hash_numpy_array(face_thumbnail)
        thumb_filename = f'{img_obj.pixel_hash}_{img_obj.file_hash}_facehash_{thumb_hash[:10]}.jpg'
        # Load a ContentFile into the thumbnail field so it gets saved
        new_face.face_thumbnail.save(thumb_filename, ContentFile(temp_thumb.read())) 
        temp_thumb.close()

        new_face.save()
        settings.LOGGER.debug(f"New face {new_face.id} in {img_obj.filename}")

    def get_square_face_img(self, insight_detected_face, img_obj, img_numpy):

        if type(insight_detected_face) != insightface.app.common.Face:
            raise TypeError("Only face dictionaries detected by InsightFace are valid in this function.")

        if type(img_obj) != ImageFile:
            raise TypeError("We need a valid ImageFile object to associate with these faces")

        if type(img_numpy) != np.ndarray:
            raise TypeError("We need a numpy array for img_numpy")

        img_h, img_w, _ = img_numpy.shape

        # bbox is a numpy float32 array even when every value is whole --
        # confirmed empirically (PyramidalDetector's own in-place int(...)
        # assignment doesn't actually change the array's dtype). All of the
        # chip_*/bb_* math below is numpy-array-sliced (img_numpy[chip_t:
        # chip_b, chip_l:chip_r]) and this numpy version raises "slice
        # indices must be integers..." on a float slice bound even when the
        # value is whole -- cast to plain Python int up front, same as
        # add_new_face() does for its own (separate) use of these bounds,
        # so every caller gets integer-safe slicing regardless of whether
        # it passes a freshly-detected Face or one built by hand.
        bb_l, bb_t, bb_r, bb_b = (int(v) for v in insight_detected_face['bbox'])

        bb_l = np.max((0, bb_l))
        bb_t = np.max((0, bb_t))
        bb_r = np.min((bb_r, img_w))
        bb_b = np.min((bb_b, img_h))

        face_h = bb_b - bb_t
        face_w = bb_r - bb_l
        face_center_vert = (bb_b - bb_t) // 2 + bb_t
        face_center_horiz = (bb_r - bb_l) // 2 + bb_l
        assert face_h > 0
        assert face_w > 0
        assert face_center_vert > 0
        assert face_center_horiz > 0

        # Compute how much margin we have horizontally and vertically on the face.
        # This will be used to compute a thumbnail that doesn't extend beyond
        # the image. 
        vert_margin = np.min( (face_center_vert, img_h - face_center_vert))
        horiz_margin = np.min( (face_center_horiz, img_w - face_center_horiz))
        assert vert_margin > 0
        assert horiz_margin > 0

        detection_max_dim = np.max((face_h, face_w))
        max_allowable_margin = np.min((vert_margin, horiz_margin))
        ideal_thumbnail_margin = detection_max_dim * self.thumbnail_extension_mult // 2
        actual_margin = np.min((ideal_thumbnail_margin, max_allowable_margin))
        # But we want the margin to be *at least* the bounding box max dimension.
        actual_margin = np.max((actual_margin, detection_max_dim // 2))

        chip_l = face_center_horiz - actual_margin
        chip_r = face_center_horiz + actual_margin
        chip_t = face_center_vert - actual_margin
        chip_b = face_center_vert + actual_margin

        chip_h = chip_b - chip_t
        chip_w = chip_r - chip_l

        left_pad = 0
        right_pad = 0
        top_pad = 0
        bot_pad = 0
        
        if chip_l < 0:
            left_pad = np.abs(chip_l)
            chip_l = 0
        if chip_r > img_w:
            right_pad = np.abs(chip_r - img_w)
            chip_r = img_w
        if chip_t < 0: 
            top_pad = np.abs(chip_t)
            chip_t = 0
        if chip_b > img_h:
            bot_pad = np.abs(chip_b - img_h)
            chip_b = img_h

        assert chip_l <= (bb_l + 1), f"chip_l {chip_l} !<= {bb_l + 1} | Chip TBLR: {chip_t}, {chip_b}, {chip_l}, {chip_r} || BB TBLR: {bb_t}, {bb_b}, {bb_l}, {bb_r} || IMH {img_h} IMW {img_w}"
        assert chip_t <= (bb_t + 1), f"chip_t {chip_t} !<= {bb_t + 1} | Chip TBLR: {chip_t}, {chip_b}, {chip_l}, {chip_r} || BB TBLR: {bb_t}, {bb_b}, {bb_l}, {bb_r} || IMH {img_h} IMW {img_w}"
        assert chip_r >= (bb_r - 1), f"chip_r {chip_r} !>= {bb_r - 1} | Chip TBLR: {chip_t}, {chip_b}, {chip_l}, {chip_r} || BB TBLR: {bb_t}, {bb_b}, {bb_l}, {bb_r} || IMH {img_h} IMW {img_w}"
        assert chip_b >= (bb_b - 1), f"chip_b {chip_b} !>= {bb_b - 1} | Chip TBLR: {chip_t}, {chip_b}, {chip_l}, {chip_r} || BB TBLR: {bb_t}, {bb_b}, {bb_l}, {bb_r} || IMH {img_h} IMW {img_w}"
        assert chip_l >= 0
        assert chip_t >= 0
        assert chip_r <= img_w
        assert chip_b <= img_h
        
        face_thumbnail = img_numpy[chip_t:chip_b, chip_l:chip_r]
        # Pad the image 
        face_thumbnail = np.pad(face_thumbnail, ((top_pad, bot_pad), (left_pad, right_pad), (0, 0)), 'constant')
        
        assert face_thumbnail.shape[0] == chip_h
        assert face_thumbnail.shape[1] == chip_w
        chip_h, chip_w, _ = face_thumbnail.shape
        assert chip_h == chip_w

        # Resize the image appropriately. 
        sq_thumb = cv2.cvtColor(face_thumbnail, cv2.COLOR_BGR2RGB)
        sq_thumb_resize = cv2.resize(sq_thumb, settings.FACE_THUMBNAIL_SIZE)
        assert sq_thumb_resize.shape[0] == settings.FACE_THUMBNAIL_SIZE[0]
        assert sq_thumb_resize.shape[1] == settings.FACE_THUMBNAIL_SIZE[1]

        return sq_thumb_resize

    def hash_numpy_array(self, arr):
        """
        Generates a hash for a NumPy array by combining its byte representation
        and shape.
        """
        # Convert the array's data to bytes
        arr_bytes = arr.reshape(-1).tobytes()
        # Get the array's shape as a tuple of integers
        arr_shape = arr.shape
        # Combine bytes and shape for hashing
        combined_data = arr_bytes + str(arr_shape).encode('utf-8')
        # Use a secure hash algorithm like SHA256
        return hashlib.sha256(combined_data).hexdigest()

    def reencode_missing_faces(self, collection=None, lvface_max_runtime_seconds='default',
                                shard_index=None, total_shards=None):
        """
        shard_index/total_shards (2026-10-25, for the one-time parallel
        backfill -- see management/commands/backfill_lvface_parallel.py
        and reencode_missing_faces_shard.py): when both are set, scopes
        this call to just the faces whose hashed shard assignment (see
        _shard_annotation()'s own comment for why it's a hash, not
        plain id % total_shards) == shard_index, using a correspondingly
        distinct advisory lock name
        (so independent shards never block each other, but two
        invocations of the SAME shard still can't race) -- a disjoint,
        deterministic partition of the id space, not a real-time
        work-queue, which is fine for this purpose since id is already
        effectively uncorrelated with how expensive a given face is to
        process. None/None (the default, used by the scheduled hourly
        task and apply_collection_floor_change) means the original
        single, library-wide lock and no id filtering -- unaffected by
        this parameter's existence.

        collection=None (default) sweeps every eligible face library-wide
        (the scheduled face_manager.reencode task's shape); passing a
        specific filepopulator.models.PhotoCollection scopes the sweep to
        just that collection's images -- used by
        face_manager.apply_collection_floor_change, triggered
        automatically when a collection's floor is loosened (a face
        previously skipped as below-floor may now qualify, but it has no
        embedding yet to re-check live, so it needs an actual re-encode
        rather than just a comparison).

        Catches up BOTH embeddings an image-sourced face can be missing --
        insightface's face_encoding_512 and LVFace-B's
        face_encoding_lvface_b -- in a single combined pass per face
        (2026-10-25, merged from two previously-separate sequential sweeps
        that each opened and decoded the same image independently for any
        face missing both; see Face.face_encoding_lvface_b's own docstring
        in models.py for why LVFace-B exists at all). A face needing
        NEITHER encoding (or below its collection's current detection
        floor -- see below) is skipped before ever touching the
        filesystem, using only fields already loaded with the row itself.

        Re-encode faces that have no *usable* face_encoding_512 but are no
        longer declared .ignore/.realignore -- e.g. a confirmed-ignore face
        whose embedding was cleared to save storage, then reassigned away
        from that sentinel because it turned out to be a real person after
        all. "No usable embedding" means either NULL, or the
        settings.NON_DETECTED_FACE_ENCODING sentinel ([-999]*512) that
        update_list_of_no_matching_detects() stamps onto a face whose
        existing box wasn't matched to any detection during a full-image
        reprocessing pass -- a real, declared-to-a-real-person face with
        this sentinel is not "ignored," just stuck with a placeholder that
        looks like real data to anything that doesn't check for it
        specifically (found 2026-09-03: 1,207 faces database-wide carried
        this sentinel, only 1 of which the existing
        cleanup_chronically_unmatched_faces command's orientation-6/8-only
        scope happened to also catch -- the other 1,206 were invisible to
        every existing cleanup path).

        Deliberately filters on face_encoding_512 lacking real data this
        way, not on the `reencoded` flag -- that flag tracks whether a
        face's *box* came from the modern insightface pipeline, which is
        orthogonal to whether it currently has a usable embedding.

        Two paths for insightface, in order of preference:
          1. If the face has stored `kps` (5 landmark points, in the source
             image's own pixel coordinate space -- see Face.kps), replay
             the exact original alignment directly through the recognition
             model. No detection needed, and the result is the same
             embedding the original detection produced (verified against
             real production faces: cosine similarity ~1.0 to a same-run
             reference), since the only source of error in the crop-based
             path below is landmark re-detection noise, which this path
             skips entirely.
          2. Otherwise (an older face, detected before Face.kps existed),
             crop tightly around the known bounding box and run a single
             detection+recognition pass on just that crop. This is the
             same approach validated experimentally against real
             production faces (median ~0.97 cosine similarity to the
             original embedding for the actual .ignore/.realignore
             population, but a real tail -- roughly 1 in 6 such faces find
             no detection at all, and a few percent land far off).
             Deliberately does NOT fall back to full-image detection +
             IOU-matching (the approach find_and_encode_faces() uses) --
             for a face already this hard to redetect in isolation, that's
             unlikely to do meaningfully better and costs far more (a
             full-image pass takes seconds; a small crop takes well under
             one). A successful crop+redetect recovers `kps` as a side
             effect -- when that happens, this same face becomes newly
             eligible for LVFace-B too, in this same already-open image,
             without waiting for a later run to notice.

        A face that still finds no detection in its crop gets
        settings.REENCODE_DEFAULT_ENCODING (a neutral, valid, unit-norm
        vector) rather than being left NULL -- NULL is exactly what this
        method selects on, so leaving it NULL would retry it forever on
        every future run.

        LVFace-B needs `kps` already present (never redetects on its own,
        unlike insightface's crop+redetect fallback above) and respects
        the same below_collection_floor() gate and
        settings.LVFACE_ENCODING_ENABLED master switch as the live
        extraction pipeline (add_new_face()/
        update_existing_face_to_insightface()) -- a face below its
        collection's floor, or with LVFace encoding disabled entirely,
        never gets a face_encoding_lvface_b, matching face_encoding_512's
        own gating exactly (LVFace-B is meant to eventually replace that
        field outright, same usage pattern -- see
        Person.use_lvface_verification's docstring).

        lvface_max_runtime_seconds bounds this method's TOTAL wall time
        (checked between faces in the single combined image+video loop,
        never mid-face; 'default' resolves to self.
        LVFACE_REENCODE_MAX_RUNTIME_SECONDS). Image and video faces
        eligible for this call are unioned into ONE randomly-ordered
        queryset (2026-10-26) rather than image running to completion
        before video ever gets a turn -- see the query construction
        below for why a plain per-type shuffle-then-concatenate
        wouldn't actually fix that (video would still trail behind on
        average). None means unbounded (used for
        the small, collection-scoped call from
        apply_collection_floor_change).

        Wrapped in a Postgres advisory lock (common.advisory_lock) so at
        most one invocation of this method -- from ANY entry point (the
        scheduled Celery task, a direct manage.py shell call, a
        management command), not just other Celery tasks of the same
        name -- ever runs at once. Same reasoning as find_and_encode_
        faces()'s own lock (see that method's docstring): found
        2026-10-25 when a manual manage.py shell call and the scheduled
        face_manager.reencode task ran fully concurrently with zero
        mutual awareness, each building its own separate FaceExtractor
        (and separate insightface/LVFace-B ONNX sessions), stacking
        memory on top of each other -- the task wrapper's own pre-
        existing overlap check only ever looked for other Celery tasks
        of the same name, invisible to a direct call bypassing Celery
        entirely. One shared lock name regardless of `collection` --
        same simplicity as find_and_encode_faces()'s lock -- means a
        collection-scoped call from apply_collection_floor_change will
        skip (logging a warning) if the library-wide sweep happens to
        be running at that moment, rather than racing it; the regular
        sweep will still reach that collection's newly-eligible faces
        on its own shortly after, just without the usual immediacy.
        """
        if shard_index is not None and total_shards is not None:
            lock_name = f'face_manager.reencode_missing_faces.shard_{shard_index}_of_{total_shards}'
        else:
            lock_name = 'face_manager.reencode_missing_faces'
        with common.advisory_lock(lock_name) as acquired:
            if not acquired:
                settings.LOGGER.warning(
                    f"reencode_missing_faces() ({lock_name}) already running elsewhere -- skipping this run."
                )
                return
            self._reencode_missing_faces_locked(
                collection=collection, lvface_max_runtime_seconds=lvface_max_runtime_seconds,
                shard_index=shard_index, total_shards=total_shards,
            )

    def _note_reencode_failure(self, face, reason):
        """Counts a failed re-encode attempt (see reencode_backoff); a face
        that reaches the cap is listed in this run's ApplicationError."""
        if reencode_backoff.note_failure(face.id):
            settings.LOGGER.warning(
                f"Re-encode: Face {face.id} failed {reencode_backoff.MAX_FAILURES} times "
                f"({reason}); backing off."
            )
            gave_up = getattr(self, '_reencode_gave_up_this_run', None)
            if gave_up is None:  # called outside a driver run: report it now
                reencode_backoff.report([(face.id, reason)])
            else:
                gave_up.append((face.id, reason))

    def _video_faces_queryset(self, shard_index=None, total_shards=None):
        """The video-sourced-faces-missing-LVFace-B queryset, shared by
        _backfill_lvface_video_encodings() (the standalone/test-facing
        entry point) and _reencode_missing_faces_locked()'s own
        interleaved driver -- kept in one place so the two can't drift
        out of sync with each other.

        order_by('?') rather than the video-locality-friendly
        source_video_file_id order used before 2026-10-26 -- video
        faces were added to this backlog much later than most image
        faces, so they skew toward the high end of the id range;
        without randomizing, a shard's own queryset would process its
        (lower-id) faces in a systematically age-biased order, which
        matters now that this project's many same-day deploy restarts
        mean a shard's real progress is often whatever got done before
        the next restart, not a guaranteed full run to completion.
        Costs a real sort, but only over this shard's own already-
        filtered subset (hundreds-to-low-thousands of rows at the
        current 50-shard split), nothing like the ~14s full-110k-row
        sort seen elsewhere in this project for an unfiltered table.
        The ffprobe_cache this trades away locality for is keyed by
        video id and lives for the whole call, so a scattered order
        just means more distinct cache entries alive at once, not
        repeated ffprobe calls for the same video -- not a real cost."""
        video_faces = Face.objects.filter(
            face_encoding_lvface_b__isnull=True, kps__isnull=False, source_video_file__isnull=False,
            video_thumbnail_frame_seconds__isnull=False,
        ).exclude(
            declared_name__person_name__in=[settings.SOFT_IGNORE_NAME, '.realignore']
        ).select_related('source_video_file').order_by('?')
        if shard_index is not None and total_shards is not None:
            video_faces = video_faces.annotate(
                _shard=_shard_annotation(total_shards)
            ).filter(_shard=shard_index)
        return video_faces

    def _reencode_one_video_face(self, face, ffprobe_cache):
        """Encodes a single video-sourced face's LVFace-B embedding and
        saves it -- the per-face body shared by _backfill_lvface_video_
        encodings() and _reencode_missing_faces_locked()'s interleaved
        driver. ffprobe_cache is the CALLER's dict (keyed by video id),
        so repeated calls for faces from the same video within one run
        still only probe that video once, same as before this was
        extracted. Any failure is logged and simply leaves this face's
        encoding unset for a later run to retry -- never raises.

        Returns False if the face changed or was deleted while this was
        working on it (see face_manager/safe_save.py) and the save was
        skipped, None otherwise."""
        from video_face_pipeline import ffprobe_info, extract_frame_near_timestamp

        snapshot = face_snapshot(face, REENCODE_SNAPSHOT_FIELDS + ['video_thumbnail_frame_seconds'])
        video = face.source_video_file
        if video is None or not video.filename or not os.path.exists(video.filename):
            return

        if video.id not in ffprobe_cache:
            try:
                ffprobe_cache[video.id] = ffprobe_info(video.filename)
            except Exception as e:
                settings.LOGGER.error(f"Cannot compute LVFace encoding for video Face {face.id}: ffprobe failed ({e}).")
                ffprobe_cache[video.id] = None
        probed = ffprobe_cache[video.id]
        if probed is None:
            self._note_reencode_failure(face, 'ffprobe failed')
            return
        width, height, avg_fps, probed_field_order, rotation, color_transfer, sar_scale_width = probed
        field_order = video.field_order if video.field_order is not None else probed_field_order

        box = (face.box_left, face.box_top, face.box_right, face.box_bottom)
        try:
            face.face_thumbnail.open('rb')
            thumb_bytes = face.face_thumbnail.read()
        except Exception as e:
            settings.LOGGER.error(f"Cannot compute LVFace encoding for video Face {face.id}: no thumbnail ({e}).")
            self._note_reencode_failure(face, 'no thumbnail')
            return
        finally:
            try:
                face.face_thumbnail.close()
            except Exception:
                pass
        reference_bgr = cv2.imdecode(np.frombuffer(thumb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if reference_bgr is None:
            self._note_reencode_failure(face, 'thumbnail failed to decode')
            return

        try:
            frame = extract_frame_near_timestamp(
                video.filename, face.video_thumbnail_frame_seconds, avg_fps,
                field_order, rotation, box, reference_bgr,
                width=(sar_scale_width or width), height=height, color_transfer=color_transfer,
                sar_scale_width=sar_scale_width,
            )
        except Exception as e:
            settings.LOGGER.error(f"Cannot compute LVFace encoding for video Face {face.id}: frame extraction failed ({e}).")
            self._note_reencode_failure(face, 'frame extraction failed')
            return
        if frame is None:
            self._note_reencode_failure(face, 'no matching frame found')
            return

        try:
            embedding = lvface.embed_from_image_array(frame, face.kps, input_is_bgr=True)
        except Exception as e:
            settings.LOGGER.error(f"Cannot compute LVFace encoding for video Face {face.id}: {e}")
            self._note_reencode_failure(face, 'LVFace failed')
            return
        if embedding is None:
            self._note_reencode_failure(face, 'LVFace found no usable face')
            return

        face.set_embedding('face_encoding_lvface_b', embedding.tolist())
        if not save_face_if_unchanged(face, snapshot, ['face_encoding_lvface_b']):
            settings.LOGGER.info(
                f"LVFace re-encode: video Face {face.id} changed (or was deleted) mid-run -- skipped."
            )
            return False

    def _reencode_missing_faces_locked(self, collection=None, lvface_max_runtime_seconds='default',
                                        shard_index=None, total_shards=None):
        if lvface_max_runtime_seconds == 'default':
            lvface_max_runtime_seconds = self.LVFACE_REENCODE_MAX_RUNTIME_SECONDS
        start_time = time.time()
        lvface_enabled = settings.LVFACE_ENCODING_ENABLED

        # SQL-level mirror of below_collection_floor() (filepopulator/
        # models.py) -- a face permanently below its collection's floor
        # would always be skipped by the per-face check further down
        # anyway, but with a real collection configured (currently just
        # "Lewis Parents"), that's tens of thousands of rows fetched and
        # discarded on every single hourly run for no reason. Pushing
        # the same comparison into the query itself means those rows are
        # never fetched at all. Kept as an exact field-for-field
        # translation of below_collection_floor()'s own logic (NULL
        # floor/NULL collection/NULL metric all mean "not below floor",
        # same as there) -- the per-face Python check below is left in
        # place too, as a cheap redundant safety net in case this SQL
        # version and that function's own logic ever drift apart.
        not_below_det_floor = (
            Q(source_image_file__directory__collection__min_face_det_score__isnull=True)
            | Q(det_score__isnull=False, det_score__gte=F('source_image_file__directory__collection__min_face_det_score'))
        )
        not_below_size_floor = (
            Q(source_image_file__directory__collection__min_face_relative_size__isnull=True)
            | Q(relative_size__isnull=False, relative_size__gte=F('source_image_file__directory__collection__min_face_relative_size'))
        )

        image_q = (
            Q(source_image_file__isnull=False)
            & (
                Q(face_encoding_512__isnull=True) | Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)
                | Q(face_encoding_lvface_b__isnull=True)
            )
            & not_below_det_floor & not_below_size_floor
        )
        if collection is not None:
            image_q &= Q(source_image_file__directory__collection=collection)

        # Video faces folded into this SAME combined, randomly-ordered
        # queryset (2026-10-26) rather than processed as a separate
        # pass after image, or even as a separate same-ratio-every-time
        # interleaved stream -- both are just Face rows (mutually
        # exclusive by the model's own CheckConstraint), so one shuffle
        # over their union naturally gives video a share of attention
        # proportional to its REAL fraction of this shard's combined
        # backlog, rather than an artificial fixed count ratio skewed
        # by two separately-shuffled lists (e.g. "shuffle images, then
        # shuffle videos" would still put every video behind every
        # image on average -- union-then-shuffle doesn't have that
        # problem). collection is image-only (no PhotoCollection
        # concept for video, see CLAUDE.md), so a collection-scoped
        # call never includes video, same as before this change.
        #
        # A video face is picked up if its thumbnail hasn't been checked
        # for a clear face yet (video_geometry_status NULL: saved before
        # the check existed, or re-boxed since) -- checked (and, unless
        # video_geometry.SWEEP_SEARCHES is off, moved to a clearer frame if
        # needed) before anything else (audit item H6:
        # LVFace used to be filled without looking, and the fix command
        # skipped anything that had LVFace). A checked face that's still
        # missing LVFace-B gets it through the existing path -- including
        # UNRESOLVED ones (no clearer frame exists; their box is still the
        # best there is), but not FAILED ones (their video can't be read).
        video_q = None
        if collection is None:
            video_q = Q(source_video_file__isnull=False, video_geometry_status__isnull=True)
            if lvface_enabled:
                video_q |= Q(
                    source_video_file__isnull=False, face_encoding_lvface_b__isnull=True,
                    kps__isnull=False, video_thumbnail_frame_seconds__isnull=False,
                    video_geometry_status__in=video_geometry.LVFACE_ELIGIBLE,
                )

        faces_to_process = Face.objects.filter(
            image_q if video_q is None else (image_q | video_q)
        ).exclude(
            declared_name__person_name__in=[settings.SOFT_IGNORE_NAME, '.realignore']
        ).select_related('source_image_file__directory__collection', 'source_video_file')
        if shard_index is not None and total_shards is not None:
            faces_to_process = faces_to_process.annotate(
                _shard=_shard_annotation(total_shards)
            ).filter(_shard=shard_index)
        # Randomized for two reasons: (1) video faces were added to this
        # backlog much later than most image faces, so without this
        # they'd skew toward the high end of the id range and get
        # processed disproportionately late within any one run; (2)
        # this project's many same-day deploy restarts mean a shard's
        # real completed-so-far set is often whatever got done before
        # the next restart, not a guaranteed full run to completion --
        # randomizing makes that partial progress a representative
        # cross-section of the whole combined backlog rather than
        # systematically favoring low ids. Costs a real sort, but only
        # over this shard's own already-filtered subset (low thousands
        # of rows at the current 50-shard split), nothing like the
        # ~14s full-110k-row sort seen elsewhere in this project for an
        # unfiltered table.
        faces_to_process = faces_to_process.order_by('?')

        rec_model = self.app.app.models['recognition']
        processed_count = 0
        skipped_changed = 0
        skipped_backoff = 0
        self._reencode_gave_up_this_run = []
        ffprobe_cache = {}
        geometry_outcomes = Counter()

        for face in faces_to_process:
            if lvface_max_runtime_seconds is not None and (time.time() - start_time) >= lvface_max_runtime_seconds:
                settings.LOGGER.debug(
                    f"reencode_missing_faces: time budget ({lvface_max_runtime_seconds}s) reached, "
                    "stopping -- the next scheduled run will pick up where this left off."
                )
                break

            if reencode_backoff.gave_up(face.id):
                skipped_backoff += 1
                continue

            if face.source_video_file_id is not None:
                if face.video_geometry_status is None:
                    outcome = self._check_video_face_geometry(face, ffprobe_cache, lvface_enabled)
                    geometry_outcomes[outcome] += 1
                    if outcome == video_geometry.SKIPPED_CHANGED:
                        skipped_changed += 1
                needs_video_lvface = (
                    lvface_enabled and face.video_geometry_status in video_geometry.LVFACE_ELIGIBLE
                    and face.face_encoding_lvface_b is None and face.kps is not None
                    and face.video_thumbnail_frame_seconds is not None
                )
                if needs_video_lvface and self._reencode_one_video_face(face, ffprobe_cache) is False:
                    skipped_changed += 1
                _trim_malloc_arena()
                continue

            img_obj = face.source_image_file
            if img_obj is None or not img_obj.filename or not os.path.exists(img_obj.filename):
                settings.LOGGER.error(f"Cannot re-encode Face {face.id}: source image missing or unset.")
                continue

            # The whole candidate list was loaded when this run started
            # (up to LVFACE_REENCODE_MAX_RUNTIME_SECONDS ago) -- see
            # face_manager/safe_save.py. If the face has since been
            # renamed (e.g. confirmed to .ignore), re-boxed, deleted or
            # given an embedding by something else, the save below skips
            # it rather than writing stale work over newer data.
            snapshot = face_snapshot(face, REENCODE_SNAPSHOT_FIELDS)

            # Checked live against the collection's CURRENT thresholds,
            # not a stored flag -- see below_collection_floor()'s own
            # docstring for why. Gates BOTH encodings: a face below its
            # collection's floor deliberately never gets a real
            # embedding of either kind.
            below_floor = below_collection_floor(img_obj.directory.collection, face.det_score, face.relative_size)

            effective_512 = face.get_effective_embedding('face_encoding_512')
            needs_insight = not below_floor and (
                effective_512 is None or effective_512 == settings.NON_DETECTED_FACE_ENCODING
            )
            needs_lvface = (
                lvface_enabled and not below_floor
                and face.get_effective_embedding('face_encoding_lvface_b') is None and face.kps is not None
            )

            if not needs_insight and not needs_lvface:
                # Below floor, or already has everything it's currently
                # eligible for (e.g. a real insightface embedding but no
                # kps to ever support an LVFace-B one without a fresh
                # detection) -- never worth opening the image.
                continue

            if processed_count > 0 and processed_count % self.REENCODE_REINIT_EVERY_N_IMAGES == 0:
                # Bounds ONNXRuntime's CPU memory arena growth, same
                # reasoning as find_and_encode_faces()'s own periodic
                # rebuild (see REINIT_DETECTOR_EVERY_N_IMAGES's own
                # comment) -- an arena grows to the largest allocation
                # ever seen by a session and never shrinks back down for
                # that session's lifetime. This loop never used to run
                # long enough for that to matter on its own; the
                # 2026-10-25 image/video-LVFace merge changed that (a
                # single run can now process the library's entire
                # multi-hundred-thousand-face backlog) -- confirmed via
                # real production data: an unbounded manual run grew to
                # 13+ GB RSS within the hour. Uses its own, higher
                # REENCODE_REINIT_EVERY_N_IMAGES threshold (see that
                # constant's own comment for why) rather than sharing
                # find_and_encode_faces()'s tighter one. Rebuilds both
                # insightface's detector/recognition session AND
                # LVFace-B's own separate ONNX session
                # (lvface.reset_session()) --
                # LVFace-B processes far more faces per run than
                # insightface does now, so its session is at least as
                # likely to be the dominant contributor.
                self.app = None
                self.app = self._build_detector()
                rec_model = self.app.app.models['recognition']
                lvface.reset_session()
                settings.LOGGER.debug(
                    f"reencode_missing_faces(): reinitialized detector/LVFace session after "
                    f"{processed_count} images this run."
                )

            try:
                img = common.open_img_oriented(
                    img_obj.filename, as_numpy=True,
                    extra_rotation_degrees=img_obj.confirmed_rotation_override_degrees,
                )
            except Exception as e:
                settings.LOGGER.error(f"Cannot re-encode Face {face.id}: failed to open image ({e}).")
                self._note_reencode_failure(face, 'failed to open image')
                continue
            if img is None or len(img.shape) != 3:
                settings.LOGGER.error(f"Cannot re-encode Face {face.id}: image failed to decode.")
                self._note_reencode_failure(face, 'image failed to decode')
                continue
            processed_count += 1

            insight_touched = False

            if needs_insight:
                usable_kps = (
                    face.kps is not None
                    and _kps_matches_box(face.kps, face.box_left, face.box_top, face.box_right, face.box_bottom)
                )
                if face.kps is not None and not usable_kps:
                    settings.LOGGER.warning(
                        f"Face {face.id}: stored kps doesn't match its own box -- "
                        f"discarding it and falling back to crop-redetect instead of "
                        f"replaying a mismatched alignment."
                    )
                    # Clear it outright rather than just skipping the replay
                    # branch above -- otherwise, if the crop-redetect fallback
                    # below also fails to find anything (invalid box, tiny
                    # crop, zero detections), the same bad kps would still be
                    # sitting on this face and get picked up unexamined by
                    # the LVFace opportunistic-recovery check right after
                    # this block (`face.kps is not None`).
                    face.kps = None
                if usable_kps:
                    kps_arr = np.array(face.kps, dtype=np.float32).reshape(5, 2)
                    insight_face = insightface.app.common.Face(kps=kps_arr)
                    embedding = rec_model.get(img, insight_face)
                    face.set_embedding('face_encoding_512', embedding.tolist())
                    face.reencoded = True
                    insight_touched = True
                else:
                    h, w, _ = img.shape
                    bl, bt, br, bb = face.box_left, face.box_top, face.box_right, face.box_bottom
                    if bl is None or br is None or br <= bl or bb <= bt:
                        settings.LOGGER.error(f"Cannot re-encode Face {face.id}: invalid stored box.")
                        self._note_reencode_failure(face, 'invalid stored box')
                    else:
                        box_w, box_h = br - bl, bb - bt
                        mx = int(box_w * self.reencode_crop_margin_mult)
                        my = int(box_h * self.reencode_crop_margin_mult)
                        cl, ct = max(0, bl - mx), max(0, bt - my)
                        cr, cb = min(w, br + mx), min(h, bb + my)
                        crop = img[ct:cb, cl:cr]

                        if crop.shape[0] < 20 or crop.shape[1] < 20:
                            face.set_embedding('face_encoding_512', settings.REENCODE_DEFAULT_ENCODING)
                            insight_touched = True
                        else:
                            dets = self.app.app.get(crop)
                            if len(dets) == 0:
                                face.set_embedding('face_encoding_512', settings.REENCODE_DEFAULT_ENCODING)
                                insight_touched = True
                            else:
                                # Several faces may be found in the crop
                                # (e.g. a neighboring face partly included
                                # by the margin) -- the one closest to the
                                # crop's center is our known face, since
                                # we cropped symmetrically around its own
                                # box.
                                crop_cx, crop_cy = crop.shape[1] / 2, crop.shape[0] / 2
                                best, best_dist = None, None
                                for d in dets:
                                    dl, dt, dr, db = d['bbox']
                                    dcx, dcy = (dl + dr) / 2, (dt + db) / 2
                                    dist = (dcx - crop_cx) ** 2 + (dcy - crop_cy) ** 2
                                    if best_dist is None or dist < best_dist:
                                        best_dist, best = dist, d

                                face.set_embedding('face_encoding_512', best['embedding'].tolist())
                                # Translate the freshly-detected kps from
                                # crop-local back to the source image's
                                # absolute coordinates (matching how
                                # add_new_face()/
                                # update_existing_face_to_insightface()
                                # store them), so a FUTURE re-encode of
                                # this same face can use the exact-replay
                                # path above instead of cropping again.
                                if best['kps'] is not None:
                                    abs_kps = np.array(best['kps'], dtype=float) + np.array([cl, ct])
                                    face.kps = self._flatten_kps(abs_kps)
                                face.reencoded = True
                                insight_touched = True

            # Re-check now that the insight step above may have just
            # recovered kps for a face that had none before -- the image
            # is already open, so this is a free win rather than waiting
            # for a later run to notice.
            if (not needs_lvface and lvface_enabled and not below_floor
                    and face.get_effective_embedding('face_encoding_lvface_b') is None and face.kps is not None):
                needs_lvface = True

            lvface_touched = False
            if needs_lvface:
                try:
                    lv_embedding = lvface.embed_from_image_array(img, face.kps, input_is_bgr=False)
                except Exception as e:
                    settings.LOGGER.error(f"Cannot compute LVFace encoding for Face {face.id}: {e}")
                    lv_embedding = None
                if lv_embedding is not None:
                    face.set_embedding('face_encoding_lvface_b', lv_embedding.tolist())
                    lvface_touched = True
                else:
                    self._note_reencode_failure(face, 'LVFace failed')

            # Only the fields this job changes -- a plain save() used to
            # write every column back as of the run's start, reverting
            # any name/validation/suggestion set since (audit item H2).
            update_fields = []
            if insight_touched:
                update_fields += ['face_encoding_512', 'kps', 'reencoded']
            if lvface_touched:
                update_fields.append('face_encoding_lvface_b')
            if update_fields and not save_face_if_unchanged(face, snapshot, update_fields):
                skipped_changed += 1
                settings.LOGGER.info(
                    f"reencode_missing_faces: Face {face.id} changed (or was deleted) while this "
                    f"run was working on it -- skipped; a later run retries it if it still needs it."
                )

            # Covers this face's own native allocations (image decode,
            # ONNX inference buffers) before moving to the next --
            # mirrors find_and_encode_faces()'s own per-iteration call,
            # see _trim_malloc_arena()'s own comment for why this is
            # needed at all alongside the periodic session rebuild above.
            _trim_malloc_arena()

        if skipped_changed:
            settings.LOGGER.info(
                f"reencode_missing_faces: skipped {skipped_changed} face(s) that changed mid-run."
            )
        if skipped_backoff:
            settings.LOGGER.info(
                f"reencode_missing_faces: skipped {skipped_backoff} face(s) backing off after "
                f"repeated failures."
            )
        reencode_backoff.report(self._reencode_gave_up_this_run)
        self._reencode_gave_up_this_run = None
        if geometry_outcomes:
            settings.LOGGER.info(f"reencode_missing_faces: video face checks this run: {dict(geometry_outcomes)}")
        if video_q is not None:
            video_geometry.refresh_alerts(
                newly_flagged=geometry_outcomes[video_geometry.FAILED]
            )

    @property
    def video_geometry_models(self):
        """The two detectors the video-face check needs, loaded on first use."""
        if getattr(self, '_video_geometry_models', None) is None:
            self._video_geometry_models = video_geometry.load_geometry_models()
        return self._video_geometry_models

    def _check_video_face_geometry(self, face, ffprobe_cache, lvface_enabled):
        """One video face through video_geometry's check-and-fix, bounded by
        a per-face timeout (a timeout marks it FAILED, so a video that
        reliably hangs isn't retried every hour). Returns the outcome."""
        models = self.video_geometry_models  # loaded outside the per-face timeout
        try:
            with video_geometry.face_timeout(video_geometry.PER_FACE_TIMEOUT_SECONDS):
                outcome, detail = video_geometry.check_and_fix_video_face(
                    face, models, ffprobe_cache,
                    lvface_sizes=('B',) if lvface_enabled else (),
                    search=video_geometry.SWEEP_SEARCHES,
                )
        except video_geometry.FaceCheckTimeout:
            outcome, detail = video_geometry.mark_failed(
                face, f'timed out after {video_geometry.PER_FACE_TIMEOUT_SECONDS}s')
        except Exception as e:
            # Unexpected (check_and_fix handles read/search failures itself).
            # FAILED rather than left unchecked, so a bug can't retry the
            # same faces every hour; FAILED faces are counted in the sweep's
            # alert, and remediate_video_face_geometry --recheck-status
            # failed retries them once fixed.
            settings.LOGGER.error(f"video face {face.id}: geometry check crashed: {e}", exc_info=True)
            outcome, detail = video_geometry.mark_failed(face, f'{type(e).__name__}: {e}')
        if outcome == video_geometry.FAILED:
            settings.LOGGER.warning(f"video face {face.id}: geometry check failed: {detail}")
        return outcome

    def _backfill_lvface_video_encodings(self, collection=None, max_runtime_seconds=None,
                                          shard_index=None, total_shards=None):
        """Catches up Face.face_encoding_lvface_b for video-sourced faces
        missing it -- a standalone entry point kept for direct/test use;
        reencode_missing_faces() itself no longer calls this (2026-10-26)
        -- it folds video faces directly into its own combined, randomly-
        ordered queryset instead (see that method's own docstring for
        why), using the same _reencode_one_video_face()/
        _video_faces_queryset() helpers this method delegates to.

        Excludes confirmed .ignore/.realignore faces, the same reasoning
        as the image side (LVFace-B is meant to eventually replace
        face_encoding_512 outright, same usage pattern, so it follows
        the same "don't bother encoding confirmed junk" rule
        face_encoding_512 itself already follows).

        No PhotoCollection-floor equivalent exists for video yet
        (VideoFile has no PhotoCollection association at all -- a known,
        separate gap, see CLAUDE.md) -- collection is image-only, so a
        collection-scoped call (from apply_collection_floor_change) has
        nothing to say about video faces and skips this sub-pass
        entirely rather than silently sweeping the whole unscoped video
        backlog on a call meant to stay narrow.

        A video face has no standalone source file to decode the way an
        image face does, so its embedding is recovered by re-extracting
        the exact frame its thumbnail/box/kps already came from via
        video_face_pipeline.extract_frame_near_timestamp() (the same,
        already-hardened-through-3-real-bugs function backing the
        video-face "large image" viewer) -- face.kps is stored in that
        frame's own full-pixel coordinate space (see
        VideoFaceExtractor._set_face_box_and_thumbnail), so no new
        alignment logic is needed, just a straight
        lvface.embed_from_image_array() call once the frame is in hand.

        max_runtime_seconds bounds this call's own wall time (checked
        between faces, never mid-face). None means unbounded.

        shard_index/total_shards (added 2026-10-26, once the parallel
        image backfill was already running well, to stop leaving the
        whole video backlog completely untouched while that backfill
        holds reencode_missing_faces()'s own marker lock) partitions via
        the same _shard_annotation() hash as the image sweep above --
        a real id, no different from an image face's.

        No-ops entirely while settings.LVFACE_ENCODING_ENABLED is
        False."""
        if not settings.LVFACE_ENCODING_ENABLED:
            return
        if collection is not None:
            return

        start_time = time.time()
        video_faces = self._video_faces_queryset(shard_index=shard_index, total_shards=total_shards)

        ffprobe_cache = {}
        self._reencode_gave_up_this_run = []
        for face in video_faces:
            if max_runtime_seconds is not None and (time.time() - start_time) >= max_runtime_seconds:
                settings.LOGGER.debug(
                    f"_backfill_lvface_video_encodings: time budget ({max_runtime_seconds}s) reached, "
                    "stopping -- the next scheduled run will pick up where this left off."
                )
                break
            if reencode_backoff.gave_up(face.id):
                continue
            self._reencode_one_video_face(face, ffprobe_cache)
            _trim_malloc_arena()
        reencode_backoff.report(self._reencode_gave_up_this_run)
        self._reencode_gave_up_this_run = None

        # print(insight_detected_face)
# def extract_faces(filename: str) -> dict:
#     # Given a file name, use InsightFace to extract a dictionary of
#     # people and 512-dimensional vector encodings.

#     if not os.path.exists(filename):
#         raise FileNotFoundError(f"File {filename} not found")

#     img_numpy = common.open_img_oriented(filename, as_numpy=True)

    
#     s = time.time()
#     print(f"Starting encode at {s}")
#     faces = app.get(img_numpy)
#     print(f"Elapsed: {time.time() - s: .2f}")
    
#     return faces
