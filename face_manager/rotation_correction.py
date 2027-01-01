"""DB/model-touching orchestration for APPLYING a confirmed rotation
correction -- the counterpart to face_manager.rotation_audit (which
only ever detects). See CLAUDE.md's 2026-11-03/11-05/11-06 orientation-
detection write-up and face_manager.rotation_correction_geometry's own
docstring for the design.

The rotation itself is NEVER baked into the original file, and the full
pixel-level correction is applied only VIRTUALLY, at decode time, via
common.open_img_oriented's extra_rotation_degrees param (see
ImageFile.confirmed_rotation_override_degrees) -- the same chokepoint
every consumer (serving, face extraction, ingestion) already goes
through for EXIF orientation. That decode-time override is what makes
the image show correctly EVERYWHERE the instant a human confirms, with
no waiting on this module at all.

What THIS module does is the one remaining piece of real, necessary
work: a one-time transform of each EXISTING Face's box/kps into the
new (post-rotation) coordinate space, and regenerating their
thumbnails/ImageFile.thumbnail_small to match -- pure geometry and
array ops, no model inference, no re-encoding (empirically confirmed
unnecessary: a global rigid rotation + the matching kps transform
reproduces the identical insightface/LVFace-B embedding, since
face_align.norm_crop's kps-based alignment is itself rotation-
invariant -- see the 2026-11-06 session write-up). Once that transform
has landed and isProcessed is cleared, the STANDARD, already-scheduled
face_extraction pipeline naturally reconciles this image on its next
pass: it now decodes through the SAME rotation-aware chokepoint, so its
own already-tested Hungarian-matching logic correctly matches (not
duplicates) our already-transformed existing faces and adds any
genuinely missed one as a new row -- no bespoke reconciliation/
redetection code needed here at all.

Since 2026-12-31 a commit can be undone (api/rotation_review_views.py's
restore view), so the move runs in either direction: the image records
which rotation its faces are in (ImageFile.rotation_applied_degrees), and
this moves them to whatever the image is shown at now -- into a correction,
back out of one, or from one to another (quarter turns compose exactly, so
a face detected after a correction comes back out correctly too).
"""
from io import BytesIO

import cv2
import insightface
import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction

import common
from face_manager.rotation_correction_geometry import (
    rotation_between,
    transform_box,
    transform_kps,
)
from filepopulator.models import ImageFile, face_rotation_pending_q, image_rotation_lock_name

# The image fields run_rotation_correction() re-reads under the image's lock:
# where its faces are, where they should be, and isProcessed (saved with the
# correction, so it must be current, not as the sweep first loaded it).
_LOCKED_FIELDS = [
    'rotation_scan_state', 'proposed_rotation_degrees', 'rotation_applied_degrees',
    'rotation_correction_applied', 'isProcessed',
]

# A confirm or undo can land while the job is moving an image's faces; the
# job then goes again, up to this many times, before leaving it to the next
# run (the on-demand task dispatched by that confirm or undo).
MAX_PASSES_PER_IMAGE = 3


def _save_face_thumbnail(face, image, extractor, rotated_numpy, new_box, rotated):
    # get_square_face_img()/hash_numpy_array() are pure array-slice/
    # resize/hash operations -- no ONNX model call, despite living on
    # FaceExtractor. get_square_face_img() casts bbox to int internally,
    # so this doesn't need to pre-cast.
    insight_face_for_thumb = insightface.app.common.Face(bbox=np.array(new_box, dtype=np.int64))
    thumb = extractor.get_square_face_img(insight_face_for_thumb, image, rotated_numpy)
    _, buffer_img = cv2.imencode(".jpg", thumb)
    temp_thumb = BytesIO(buffer_img)
    temp_thumb.seek(0)
    thumb_hash = extractor.hash_numpy_array(thumb)
    suffix = '_rotated' if rotated else ''
    thumb_filename = f'{image.pixel_hash}_{image.file_hash}_facehash_{thumb_hash[:10]}{suffix}.jpg'
    face.face_thumbnail.save(thumb_filename, ContentFile(temp_thumb.read()), save=False)
    temp_thumb.close()


def apply_rotation_correction(image, extractor):
    """Moves every existing Face's box/kps from the rotation they're in
    (image.rotation_applied_degrees) to the one the image is now shown in
    (image.face_rotation_target_degrees: the confirmed correction, or none
    after a dismiss or an undo), and regenerates their thumbnails and
    ImageFile.thumbnail_small to match -- no re-encoding, no missed-face
    redetection (see this module's own docstring for why neither is
    needed). When the faces move INTO a correction, clears
    image.isProcessed so the standard, already-scheduled face_extraction
    pipeline reconciles this image on its next pass; moving them back out
    (an undo) needs no new detection pass, the original orientation having
    been processed already.

    Caller is responsible for the rotation_scan_state/
    rotation_applied_degrees bookkeeping -- this function only does the
    geometry/thumbnail side effects, and does NOT save() `image` itself
    (the caller decides which fields to persist and when, e.g. via
    update_fields). The caller must hold image_rotation_lock_name(image.id).

    Returns {'updated_face_ids': [...], 'faces_now_at': degrees}.

    All DB writes happen inside one transaction -- a failure partway
    through (e.g. a thumbnail write failing for the Nth of several
    faces) rolls back every Face change for this image rather than
    leaving it half-corrected. A half-corrected image would otherwise be
    genuinely unsafe to simply retry: a face already transformed once
    would get the SAME transform applied a SECOND time on retry (no way
    to tell "already corrected" from "not yet corrected" by inspecting a
    Face row alone), silently corrupting its box/kps instead of fixing
    them. Thumbnail FILE writes are not rolled back by this -- a stray
    orphaned file from a failed attempt is harmless, same as this
    project already tolerates elsewhere (content-addressed filenames).
    """
    from_degrees = image.rotation_applied_degrees
    to_degrees = image.face_rotation_target_degrees
    turn = rotation_between(from_degrees, to_degrees)
    if turn is None:
        return {'updated_face_ids': [], 'faces_now_at': to_degrees}

    # Decoded at the rotation the existing Face rows' stored box/kps are
    # in -- NOT the image's current rotation -- to get the dimensions
    # transform_box()/transform_kps() map from. This is the one place in
    # the whole pipeline that needs the faces' own geometry rather than the
    # image's current one.
    old_pil = common.open_img_oriented(image.filename, as_numpy=False, extra_rotation_degrees=from_degrees)
    if old_pil is None:
        raise RuntimeError(f"Could not decode {image.filename} for rotation correction.")
    old_w, old_h = old_pil.size

    # The FINAL pixels, via the same rotation-aware chokepoint every
    # other consumer uses (EXIF + the confirmed override, composed in
    # that order -- see common.open_img_oriented.apply_additional_
    # rotation's own docstring for why that's correct, not a double
    # application). Decoded as a PIL Image (not numpy) since
    # ImageFile._generate_thumbnail() below requires one; the numpy copy
    # face-thumbnail cropping needs is derived from it, not decoded a
    # second time.
    rotated_pil = common.open_img_oriented(
        image.filename, as_numpy=False, extra_rotation_degrees=to_degrees,
    )
    if rotated_pil is None:
        raise RuntimeError(f"Could not decode {image.filename} for rotation correction.")
    rotated_numpy = np.array(rotated_pil)

    with transaction.atomic():
        updated_face_ids = []
        for face in image.face_set.all():
            new_left, new_top, new_right, new_bottom = transform_box(
                face.box_left, face.box_top, face.box_right, face.box_bottom, old_w, old_h, turn,
            )
            new_kps = transform_kps(list(face.kps), old_w, old_h, turn) if face.kps else None

            # Clamp left/top to >=0 only - exactly the same asymmetric
            # invariant face_extract_encode.py's add_new_face() already
            # applies to a freshly-detected box (see its own 2026-11-09
            # incident writeup): Face.save() unconditionally rejects a
            # negative box_left/box_top, but has no equivalent ceiling on
            # box_right/box_bottom, and nothing downstream slices a pixel
            # array from the stored box columns directly (get_square_face_img
            # -- see _save_face_thumbnail below -- re-clamps independently
            # from whatever bbox it's handed). A pre-existing box whose
            # right/bottom edge already touched or ran past the original
            # image's edge (never caught - there's no such ceiling check)
            # maps to a negative left/top under a 90/-90 transform; without
            # this, that negative value hit Face.save()'s real validation
            # and rolled back the whole image's correction, retried forever
            # by the scheduled sweep with zero chance of success (2026-11-20
            # incident). kps is deliberately left untouched either way, same
            # reasoning as the original invariant: it feeds LVFace alignment
            # and must stay faithful to the real transformed geometry, not a
            # storage convenience, and the box/kps consistency constraint is
            # centroid-based so it already tolerates this on its own.
            new_box = (max(0, new_left), max(0, new_top), new_right, new_bottom)
            face.box_left, face.box_top, face.box_right, face.box_bottom = new_box
            if new_kps is not None:
                face.kps = new_kps

            _save_face_thumbnail(face, image, extractor, rotated_numpy, new_box, rotated=to_degrees is not None)

            # Only what this changes, so it can't revert a name/validation
            # set on the face in the meantime (audit item H2).
            face.save(update_fields=['box_left', 'box_top', 'box_right', 'box_bottom', 'kps', 'face_thumbnail'])
            updated_face_ids.append(face.id)

        image.image = rotated_pil
        image.width, image.height = rotated_pil.size
        image._generate_thumbnail()
        if to_degrees is not None:
            image.isProcessed = False

    return {'updated_face_ids': updated_face_ids, 'faces_now_at': to_degrees}


def run_rotation_correction(image_ids=None):
    """DB orchestration for apply_rotation_correction() -- the counterpart
    to face_manager.rotation_audit's run_rotation_audit(). Shared by
    correct_image_rotation (management command, manual trigger) and
    face_manager.tasks.correct_image_rotation_task (the scheduled Celery
    task), matching rotation_audit.py's own
    task-is-a-thin-wrapper-around-one-shared-function shape.

    Processes every ImageFile whose faces aren't in the rotation the image
    is shown in (ImageFile.face_rotation_pending): confirmed and not yet
    corrected, or no longer confirmed (an undo, or a dismiss after one)
    with its faces still corrected -- optionally narrowed to `image_ids`.
    No dry-run mode here (unlike run_rotation_audit) since there's nothing
    to preview beyond what KeyedImageView's rotation_preview type already
    shows a reviewer before they confirm.

    Returns {'corrected': int, 'failed': int, 'failures': [(id, str), ...],
    'busy': [ids]} -- busy: images another process held the lock on (the
    face scan, or another run of this), left for a later run.
    """
    # Imported lazily, not because it's heavy here (get_square_face_img/
    # hash_numpy_array are the only methods this module actually calls,
    # neither touches a model) but to avoid a real import-time cost this
    # function doesn't need: FaceExtractor.__init__() unconditionally
    # loads real ONNX models regardless of which methods end up called.
    from face_extract_encode import FaceExtractor

    queryset = ImageFile.objects.filter(face_rotation_pending_q())
    if image_ids is not None:
        queryset = queryset.filter(id__in=image_ids)
    images = [image for image in queryset.order_by('id') if image.face_rotation_pending]

    if not images:
        return {'corrected': 0, 'failed': 0, 'failures': [], 'busy': []}

    extractor = FaceExtractor()
    corrected, failures, busy = 0, [], []
    for image in images:
        # Per-image, not a single shared lock -- this function is called
        # from BOTH an immediate on-demand task (dispatched right after a
        # human confirms, for fast turnaround) and a periodic scheduled
        # sweep (a safety net for whatever the on-demand dispatch missed,
        # e.g. a lost broker message). A single shared lock would force
        # the fast path to wait out the whole sweep if they ever overlap,
        # defeating its own purpose; a per-image lock only ever excludes
        # two callers from double-applying the SAME row at once, which is
        # the actual risk (apply_rotation_correction() is not idempotent
        # against being run twice on an unflagged-in-between row).
        # The same lock find_and_encode_faces() takes per image, so faces
        # are never detected against one rotation while being moved to
        # another.
        with common.advisory_lock(image_rotation_lock_name(image.id)) as acquired:
            if not acquired:
                busy.append(image.id)
                continue

            moved = False
            for _ in range(MAX_PASSES_PER_IMAGE):
                # Re-check under the lock -- another caller may have already
                # moved this image's faces between this function's initial
                # query and acquiring the lock, and a confirm or undo may
                # have landed while the previous pass ran.
                image.refresh_from_db(fields=_LOCKED_FIELDS)
                if not image.face_rotation_pending:
                    break
                try:
                    # The faces and the record of where they are commit
                    # together: faces moved without it would be moved
                    # again by the next run.
                    with transaction.atomic():
                        result = apply_rotation_correction(image, extractor)
                        image.rotation_applied_degrees = result['faces_now_at']
                        image.rotation_correction_applied = result['faces_now_at'] is not None
                        image.save(update_fields=[
                            'thumbnail_small', 'width', 'height', 'isProcessed',
                            'rotation_correction_applied', 'rotation_applied_degrees',
                        ])
                except Exception as e:
                    failures.append((image.id, str(e)))
                    msg = f"ImageFile {image.id} ({image.filename}): rotation correction failed -- {e}"
                    settings.LOGGER.error(msg)
                    common.log_error('face_manager.rotation_correction', msg)
                    break
                moved = True
            if moved:
                corrected += 1

    return {'corrected': corrected, 'failed': len(failures), 'failures': failures, 'busy': busy}
