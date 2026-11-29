

#! /usr/bin/env python

import os
import PIL
from PIL import Image, ExifTags
import numpy as np
import django

# A human-confirmed rotation correction (ImageFile.rotation_scan_state/
# proposed_rotation_degrees -- see face_manager's rotation-review feature)
# is always one of these three discrete values -- the measured angle is
# snapped to whichever is closest before ever being applied as a real
# transform. Lives here (not in face_manager) because this is the single
# shared image-decode chokepoint every consumer already goes through for
# EXIF orientation, and the confirmed correction is applied the same way,
# right after it.
CANONICAL_ROTATIONS_DEG = (90.0, -90.0, 180.0)

# A human reviewer never actually thinks in signed angles -- asking the
# frontend to send a float just reintroduces a cw-vs-ccw sign-convention
# ambiguity ("does +90 mean clockwise?") that a plain direction word
# sidesteps entirely. Case/whitespace-insensitive; a few common synonyms
# per direction, not an exhaustive synonym dictionary.
ROTATION_DIRECTION_TO_DEGREES = {
    'cw': 90.0, 'clockwise': 90.0,
    'ccw': -90.0, 'counterclockwise': -90.0, 'counter_clockwise': -90.0, 'counter-clockwise': -90.0,
    '180': 180.0, 'half_turn': 180.0, 'halfturn': 180.0, 'flip': 180.0, 'upside_down': 180.0,
}


def circular_distance(a, b):
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def snap_to_canonical_rotation(degrees):
    return min(CANONICAL_ROTATIONS_DEG, key=lambda c: circular_distance(degrees, c))


def rotation_direction_to_degrees(direction):
    """Maps a human-chosen rotation direction -- 'cw', 'ccw', or '180'
    (plus a few common synonyms, case/whitespace-insensitive -- see
    ROTATION_DIRECTION_TO_DEGREES) -- to the one of CANONICAL_ROTATIONS_
    DEG it represents. Returns None for anything unrecognized (including
    a non-string, or a numeric angle -- this is deliberately NOT a
    degrees-validation function; a rotate-left/right UI only ever has 3
    real outcomes, and a plain direction string is the only shape it can
    ever actually produce).

    The audit's OWN measured proposals never go through this at all --
    they're real floats, never close to an exact quarter turn by
    construction, and are snapped via snap_to_canonical_rotation(), not
    matched against a direction word, when actually applied.
    """
    if not isinstance(direction, str):
        return None
    return ROTATION_DIRECTION_TO_DEGREES.get(direction.strip().lower())


def _pil_transpose_op(snapped_degrees):
    return {90.0: Image.ROTATE_90, -90.0: Image.ROTATE_270, 180.0: Image.ROTATE_180}[snapped_degrees]


def apply_additional_rotation(image, degrees):
    """Applies a human-confirmed rotation correction ON TOP OF whatever
    EXIF orientation has already been applied -- these are two
    independent corrections composed in the order they were actually
    measured in, not the same correction applied twice: the confirmed
    angle was measured from face landmarks detected on the ALREADY-EXIF-
    corrected image (every detection pass already decodes through this
    same module), so it is by construction the residual rotation EXIF
    correction did not fix (e.g. a camera with no orientation sensor).

    `degrees` of None (no confirmed correction -- the overwhelmingly
    common case) returns `image` unchanged.
    """
    if degrees is None:
        return image
    return image.transpose(_pil_transpose_op(snap_to_canonical_rotation(degrees)))


def apply_exif_orientation(image, orientation):
    """Apply the EXIF Orientation transform to a PIL Image, returning the
    corrected image. Handles all 8 standard values (1-8) via transpose(),
    which is the single source of truth going forward -- this used to be
    duplicated (and, in this module specifically, incompletely
    implemented -- only 3, 6, 8 via rotate(), silently doing nothing for
    2, 4, 5, 7) across common/open_img_oriented.py and
    filepopulator/models.py's ImageFile._init_image().

    orientation 0 is not a standard EXIF value, but is observed in
    practice (~1090 images in the live library) -- treated as equivalent
    to 1 (no rotation needed), same as "no EXIF orientation tag at all".
    Any other unrecognized value is also left untouched rather than
    guessed at.
    """
    if orientation in (0, 1):
        return image
    if orientation == 2:
        return image.transpose(PIL.Image.FLIP_LEFT_RIGHT)
    if orientation == 3:
        return image.transpose(PIL.Image.ROTATE_180)
    if orientation == 4:
        return image.transpose(PIL.Image.FLIP_TOP_BOTTOM)
    if orientation == 5:
        return image.transpose(PIL.Image.FLIP_LEFT_RIGHT).transpose(PIL.Image.ROTATE_90)
    if orientation == 6:
        return image.transpose(PIL.Image.ROTATE_270)
    if orientation == 7:
        return image.transpose(PIL.Image.FLIP_TOP_BOTTOM).transpose(PIL.Image.ROTATE_90)
    if orientation == 8:
        return image.transpose(PIL.Image.ROTATE_90)
    return image


def open_img_oriented(filename: str, as_numpy: bool, extra_rotation_degrees=None):
    # Open an image, get its metadata from the EXIF tag,
    # orient it, and then return as a numpy array.
    #
    # extra_rotation_degrees: a human-confirmed rotation correction (see
    # apply_additional_rotation's own docstring) -- applied AFTER EXIF
    # orientation, if given. The caller passes this explicitly (typically
    # ImageFile.confirmed_rotation_override_degrees) rather than this
    # function looking it up itself, since this is a generic, storage-
    # agnostic decode helper with no inherent DB dependency.
    
    if type(filename) == django.db.models.fields.files.ImageFieldFile:
#        data = filename.read()    
        image = PIL.Image.open(filename.file)
    elif type(filename) == str:
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File {filename} not found.")

        try:
            image = PIL.Image.open(filename)
        except Exception as e:
            print("EX", e)
            return None
    else:
        raise NotImplementedError(f"Type of filename is {type(filename)}")

    # Keep a handle to the ORIGINALLY opened image specifically so its
    # underlying file can be force-closed in the `finally` below --
    # convert()/transpose() reassign `image` to independent derived
    # objects, so closing/loading this original reference afterward can't
    # affect whatever ends up being returned.
    original_image = image

    # PIL.Image.open() parses the header lazily and succeeds even on a
    # truncated/broken file -- the real decode (and OSError) happens on
    # first actual pixel access, which any of convert()/rotate()/
    # np.array() below can trigger depending on exactly where the file is
    # damaged. Catch it around all of them, not just open() above, so this
    # function actually honors its documented "returns None on failure"
    # contract instead of raising partway through.
    try:
        if image.mode != 'RGB':
            # Grayscale ('L'), RGBA (alpha, flattened away), palette ('P'),
            # CMYK, etc. -- every consumer of this function's as_numpy
            # output assumes a plain 3-channel RGB array (face detection,
            # thumbnailing, the rotation classifier's ImageNet-normalized
            # tensor). Previously only 'L' was handled; an RGBA/P/CMYK
            # source silently passed through with the wrong channel count
            # (the as_numpy assert below only checks ndim==3, which an
            # RGBA array already satisfies) -- confirmed in production
            # 2026-11-28: a mislabeled-.jpg RGBA file (Critical Path
            # Logo.jpg) crashed every single audit_image_rotation_ml run
            # for 6 days straight on the same image, making zero forward
            # progress on the backlog.
            image = image.convert('RGB')

        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation]=='Orientation':
                break

        try:
            exif=dict(image._getexif().items())
        except Exception as e:
            exif = {}

        if orientation in exif.keys():
            image = apply_exif_orientation(image, exif[orientation])

        image = apply_additional_rotation(image, extra_rotation_degrees)

        if as_numpy:
            image = np.array(image)
            assert len(image.shape) == 3
    except OSError as e:
        print("EX", e)
        return None
    finally:
        # Pillow's own docs: Image.load() "will close the file associated
        # with the image" once decoded (unless draft() was used, which
        # nothing here does) -- but reading EXIF via _getexif() doesn't
        # necessarily trigger that, and neither convert() nor transpose()
        # guarantee the ORIGINAL file object gets closed just because the
        # local `image` variable was reassigned to a new object derived
        # from it. Left as-is, a tight loop calling this function over
        # many images (e.g. FaceExtractor.reencode_missing_faces()) leaks
        # one file descriptor per call -- confirmed in production
        # 2026-09-03: a 1,219-face batch hit "Too many open files" (ulimit
        # -n 1024) partway through, making 206 perfectly good images fail
        # with a misleading decode error. Forcing load() here explicitly
        # guarantees the close, is a harmless no-op if the file was
        # already fully loaded some other way, and never touches whatever
        # derived object is actually being returned.
        try:
            original_image.load()
        except Exception:
            pass
    return image

