#! /usr/bin/env python

# from django.core.management.base import BaseCommand
# from scipy import stats
# from time import sleep
# from torch.autograd import Variable
# from torch.utils.data import Dataset, DataLoader
# import collections
# import io
# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional
# import torchvision
# torch.backends.nnpack.enabled = False
from datetime import datetime
from django.conf import settings
from django.db.models import Count, Q, F
from django.db.models.functions import Abs
from face_manager import gallery_changes
from face_manager.models import Person, Face
from face_manager.safe_save import bulk_update_faces_if_unchanged, face_snapshot
from filepopulator.models import ImageFile
from tqdm import tqdm
import numpy as np
import os
import pandas as pd
import pickle
import time

# What a batch's new suggestions depend on (face_manager/safe_save.py):
# the face is still unconfirmed, and its rejected list is the one the
# suggestions were computed against.
CLASSIFY_SNAPSHOT_FIELDS = ['declared_name_id', 'rejected_fields']


class faceAssigner():
    """
    docstring for faceAssigner
    """

    def __init__(self, debug: bool = False):
        super(faceAssigner, self).__init__()

        self.DEBUG=debug
        # Faces whose new suggestions were dropped because they were
        # confirmed or had a suggestion rejected mid-run (audit item H2).
        self.skipped_changed_mid_run = 0
        self.ENCODINGS_PKL_FILE='/models/face_assign_preload.pkl'
        # How many days the encoding cache is trusted before load_encodings()
        # even bothers checking whether anything's changed (see that
        # method's own docstring for the full lifecycle -- a brand-new
        # qualifying person is picked up immediately regardless of this,
        # via the per-call top-up loop). Was 1 day; relaxed to 3 per the
        # user's request, since reads cost effectively nothing on SSD and
        # the real cost being traded off is write frequency/disk wear from
        # rebuilding the ~1GB cache file, not staleness risk for a pipeline
        # that already tolerates being hours behind on classification.
        self.CACHE_MAX_AGE_DAYS = 3
        self.USE_MIN_VALUE=True
        # Default empty -- real population happens in load_encodings()
        # (a live DB read, never cached). Set here too so a test that
        # constructs a faceAssigner directly and calls classify_
        # unassigned() without going through load_encodings() doesn't hit
        # an AttributeError.
        self.windowed_people = {}
        if self.USE_MIN_VALUE:
            self.IGN_VALUE = 999
        else:
            self.IGN_VALUE = 0

        self.MIN_NUM_FACES = 10
        self.NUM_DAYS = 180
        self.NUM_CLOSEST = 50
        self.NUM_TO_AVERAGE = 1
        self.N_COMPARISONS = 25

        # Gallery-size-adaptive accept/reject gate, replacing the old flat
        # ASSIGN_THRESH=0.6 applied to sim_max. Root cause: gating on a
        # single nearest-neighbor (sim_max) is maximally vulnerable to any
        # one noisy/mislabeled face in a person's gallery; switching to a
        # percentile (sim_99th, already computed below) helps, but a FIXED
        # percentile gets silently stricter as a gallery grows (rank scales
        # with sample size), crushing TPR specifically for the
        # most-photographed people -- exactly backwards, since those are
        # the people future photos keep landing on. Bucketing by gallery
        # size and calibrating sim_99th's threshold per bucket fixes that
        # unevenness. Boundaries/thresholds below are empirically derived
        # (not guessed) -- see CLAUDE.md's "Face-classification
        # outlier-rejection" section for the full experiment writeup
        # (441-person/273k-face gallery, 3000 negative + 15,621 positive
        # holdout queries). BUCKET_BOUNDARIES are upper-exclusive edges;
        # BUCKET_THRESHOLDS has one more entry than BUCKET_BOUNDARIES (the
        # last covers everyone at/above the final boundary).
        self.BUCKET_BOUNDARIES = [50, 200, 500]
        # Lowered 2026-09-17 for the 50-200/200-500/500+ buckets (bucket 0,
        # <50 faces, deliberately left at its original 0.558 per the
        # user's explicit call -- small galleries are noisier, no reason
        # to think they had the same slack the larger buckets did).
        # Original values: [0.558, 0.551, 0.486, 0.394]. Prompted by the
        # user noticing several thousand `.ignore`-proposed faces flagged
        # via the mobile review flow (`mobile_review_hidden=True`) sitting
        # with a meaningfully smaller margin-to-threshold (median ~0.085)
        # than the general `.ignore` population (median ~0.145) -- real
        # signal that some of these were probably-correct people being
        # held back by a threshold with room to spare, not a global
        # precision problem. A live -0.05 reclassification of the entire
        # ~105,712-face `poss_ident1=.ignore` population (proposals only,
        # never touches `declared_name` -- fully reversible, a full pre-run
        # snapshot was taken) landed a steady-state ~11-12% flip rate to a
        # real candidate once past the oldest (smallest-original-gallery)
        # faces, confirmed anecdotally by the user via direct spot-checks
        # of the resulting gallery clustering ("still getting good group
        # clustering at the end of the gallery... occasional false
        # alarms") -- kept per that explicit decision.
        self.BUCKET_THRESHOLDS = [0.558, 0.501, 0.436, 0.344]

        # Per-person threshold nudge on top of the size-only bucket gate
        # above -- added 2026-09-17 after the -0.05 cut produced 3 real
        # false-positive "hot spots" (David Redd, Emma, Elder Tim Call)
        # confirmed by direct visual inspection of their newly-flipped
        # candidates. Root-caused via a real investigation, not guessed:
        # two independent single-signal hypotheses were tried and BOTH
        # failed to predict real hot-spot-ness across the full ~442-person
        # likely-people population -- "hubness" (a candidate's centroid
        # being unusually close to the general population of faces) showed
        # literally no separation between the 3 confirmed hot spots and
        # people with zero real false positives; gallery cohesion alone
        # also failed once tested broadly (Joshua/Daniel Lewis have LOWER
        # cohesion than David Redd but are backed by 12,000+ faces and
        # never produce disproportionate flips). The combination that
        # actually explains all 3 real cases: a SMALL gallery (only ~19-
        # 431 faces, at the low end of its bucket) whose faces are either
        # too spread out in time (David Redd: cohesion 0.28, faces spanning
        # decades -- a real, correctly-labeled person tracked from
        # childhood to adulthood, but that time-span alone makes the
        # gallery's own p99 statistic unreliable) or too narrowly sampled
        # (Emma/Elder Tim Call: most of their gallery is one single real-
        # world session, so the p99 isn't measuring real person-to-person
        # variation at all). Both failure modes only matter when the
        # gallery is small enough that a percentile estimate over it is
        # inherently noisy -- confirmed by checking the ~30 OTHER people
        # this formula's early cohesion-only draft flagged as
        # theoretically risky: every one of them had ~0 real flips in the
        # actual -0.05 reclassification run, while David Redd/Emma/Elder
        # Tim Call had 5.6x-52x their own gallery size in real false-
        # positive flips -- confirming size-only cohesion checks aren't
        # sufficient, the SIZE-SCALED interaction is what actually matters.
        #
        # nudge = min(MAX_NUDGE,
        #             max(0, COHESION_FLOOR - cohesion) * scale * COHESION_WEIGHT
        #             + max(0, 1 - span_iqr_days/MIN_SPAN_DAYS) * scale * SPAN_WEIGHT)
        # where scale = min(1, sqrt(THRESHOLD_NUDGE_REFERENCE_N / gallery_size)) --
        # this is what actually keeps large diffuse galleries (Joshua/
        # Daniel Lewis, cohesion as low as David Redd's but 12,000+ faces)
        # from being penalized at all: the SAME cohesion gap contributes a
        # shrinking penalty as gallery_size grows, since a percentile
        # estimate over thousands of faces is trustworthy even when the
        # underlying cohesion is genuinely low, while the identical gap
        # over a few hundred faces is not.
        #
        # Validated against the real production population (442 likely
        # people) before shipping: all 3 confirmed hot spots land at or
        # above their ORIGINAL (pre -0.05 cut) threshold once nudged
        # (David Redd 0.436->0.516 vs original 0.486; Emma 0.558->0.638 vs
        # original 0.558; Elder Tim Call 0.501->0.544 vs original 0.551),
        # while the known-good huge galleries (Joshua/Daniel/Randy/
        # Nathaniel/Liam Lewis, each 11,000-29,000 faces) get a nudge under
        # 0.02 -- negligible relative to the bucket gap itself.
        self.THRESHOLD_NUDGE_REFERENCE_N = 50
        self.COHESION_FLOOR = 0.40
        self.COHESION_WEIGHT = 2.0
        self.MIN_SPAN_DAYS = 30
        self.SPAN_WEIGHT = 0.12
        self.MAX_THRESHOLD_NUDGE = 0.08
        # Bounds the O(n^2) cohesion computation for a huge gallery
        # (Nathaniel Lewis alone is 29,000+ faces) -- a random sample this
        # size is still a statistically solid mean-cohesion estimate; see
        # CLAUDE.md for the real sampling-variance check done before
        # relying on this.
        self.COHESION_SAMPLE_CAP = 300

        # Per-person windowed classification (Person.
        # use_windowed_classification) falls back to the whole gallery
        # when fewer than this many gallery members fall within the
        # configured date window of the query -- same "not enough data
        # to trust a narrower estimate" reasoning as the span_iqr_days
        # fallback above.
        self.MIN_WINDOW_SAMPLE = 5

        # How far below its own bucket threshold a face's closest-call
        # candidate needs to be before it's treated as "confidently far
        # from everyone" for ignore-weight purposes (see the "no match"
        # branch of classify_unassigned() below) -- beyond this margin,
        # further distance doesn't make it any more clearly not-a-match.
        self.IGNORE_WEIGHT_MARGIN_CLAMP = 0.3

        # How many "next-best guess" real-person candidates to populate
        # into poss_ident2../weight_2.. (see _populate_next_best_guesses())
        # whenever a face lands on .ignore (poss_ident1) instead of a real
        # match -- added 2026-11-16 per the user's own request, so a human
        # reviewing a flagged .ignore face gets below-threshold candidate
        # guesses to confirm/decline instead of only a bare reject. One
        # less than NUM_POSSIBLE_IDENTITIES, since slot 1 is always the
        # ignore/best-guess assignment itself.
        self.NUM_NEXT_BEST_GUESSES = Face.NUM_POSSIBLE_IDENTITIES - 1

        # Added 2026-09-21 after a real investigation into whether
        # Face.det_score (insightface's own detection confidence) helps
        # classification. It does NOT work as a standalone global signal
        # (weak separation across the whole population, and across the
        # general cohesion/span-nudged bucket) -- but combined with
        # CANDIDATE_MARGIN_FLOOR (below) it's a strong, validated signal
        # for exactly the failure mode that motivated this: a barely-
        # passing candidate (sim_99th only just above its own threshold)
        # on a poorly-detected face (partial view, extreme angle, motion
        # blur, or an outright non-face false detection). Real production
        # test against 5 known problem galleries (David Redd, Leslie
        # Williams, Emma, Elder Tim Call, Luca Wilson): confirmed-correct
        # matches (recomputed fresh via leave-one-out) rarely land below
        # this margin (2-32% depending on gallery, vs 62-100% of that same
        # gallery's currently-*proposed*, unconfirmed candidates) -- see
        # CLAUDE.md for the full investigation, including a real visual
        # false positive (a photo of toy building blocks, not a face at
        # all) that margin alone caught but det_score alone did not.
        # Swept det_floor x margin_floor as a grid against real leave-one-
        # out-recomputed ground truth: det=0.6/margin=0.03 sits right at
        # the best cut-vs-cost ratio (~5.7), cutting 78.4% of the known-
        # bad proposed population at a real but bounded cost (13.7% of
        # what would-be-correct matches also fall below this bar and get
        # reverted to .ignore -- not lost, just needing a human to
        # re-confirm on review). A face with det_score still NULL (not
        # yet reached by the ongoing backfill) skips this gate entirely --
        # preserves prior behavior rather than blocking classification for
        # the backlog.
        self.DET_SCORE_FLOOR = 0.6
        self.CANDIDATE_MARGIN_FLOOR = 0.03

        # Added 2026-10-20 after a real investigation into whether
        # Face.relative_size (a detection's size as a fraction of its
        # source image's shorter dimension -- see PhotoCollection's own
        # min_face_relative_size floor) helps classification the same way
        # det_score does above. Real leave-one-out ground truth (15,755
        # confirmed-correct matches recomputed fresh, 3,473 known-bad
        # proposals from the same 5 problem galleries as the det_score
        # investigation): corr(relative_size, margin) = 0.29 -- a real,
        # continuous effect, not a clean step function, so this is an
        # ADDITIONAL per-query margin requirement that decays to zero
        # above SIZE_NUDGE_REF_SIZE, not a hard floor like DET_SCORE_FLOOR.
        # A continuous linear decay clearly beat discrete size tiers at
        # matched cost in the sweep (e.g. 41.9% cut at 2.5% cost vs. the
        # best tiered config's 31.1% cut at the same cost) -- see
        # CLAUDE.md for the full grid.
        #
        # Also swept lowering CANDIDATE_MARGIN_FLOOR itself to see whether
        # the size term could free up "room" elsewhere -- it can't: the
        # size term is zero above SIZE_NUDGE_REF_SIZE by construction, and
        # real junk exists among LARGER faces too (even the largest-face
        # decile in the raw data still had an 11% known-bad-gallery rate),
        # so lowering the baseline for everyone let that junk flood back
        # in regardless of the size term (regret jumped to 97.7% the
        # moment the baseline dropped below 0.03). CANDIDATE_MARGIN_FLOOR
        # is catching real false positives the size signal can't explain
        # -- left unchanged.
        #
        # Chose the mild end of the validated range (cost=0.2%, cut=7.9%)
        # over a more aggressive point (e.g. ref=0.06/max=0.10, cost=2.5%/
        # cut=41.9%) after a real visual spot-check: at the more
        # aggressive setting, several of the faces that would newly fail
        # were genuinely clean, clearly-identifiable photos (not borderline
        # garbage) -- this system is already fairly performant, so a small,
        # low-risk edge was preferred over a bigger, riskier one. A face
        # with relative_size still NULL (not yet reached by a backfill, or
        # a video-sourced query) skips this term entirely, same convention
        # as DET_SCORE_FLOOR above.
        self.SIZE_NUDGE_REF_SIZE = 0.04
        self.SIZE_NUDGE_MAX = 0.02

        # LVFace-B secondary veto -- added 2026-11-10 after a real
        # investigation into "magnet gallery" false positives (David Redd,
        # Leslie Williams, Emma, Elder Tim Call, Luca Wilson -- the same 5
        # problem galleries DET_SCORE_FLOOR/CANDIDATE_MARGIN_FLOOR above
        # were validated against). insightface and LVFace-B are
        # independently-trained embedding spaces; for a gallery where
        # insightface's own embedding geometry is the specific problem
        # (not image quality), LVFace-B doesn't inherit that blind spot --
        # real validation found LVFace-B alone already captures ~all of
        # this benefit (near-identical to the bigger LVFace-L model), so
        # there's no reason to wait on L's much thinner coverage. Applied
        # as a VETO on top of insightface's already-chosen candidates
        # (not a parallel ranking system) -- cheap (only ever checked
        # against the handful of candidates that already passed the
        # margin gate above, not the whole roster) and fail-open: a query
        # face or candidate gallery without enough real LVFace-B data
        # simply skips this check rather than being blocked by it, same
        # convention as DET_SCORE_FLOOR's NULL handling. No bucketing by
        # gallery size (validated: TPR consistent 96-98% across every
        # size bucket tested at this threshold, unlike insightface's own
        # BUCKET_THRESHOLDS, which DOES need bucketing).
        self.LVFACE_VETO_THRESHOLD = 0.30
        self.LVFACE_VETO_MIN_GALLERY = 10
        # Caps how many of a candidate's real LVFace-B entries
        # load_encodings() keeps for the veto check -- found necessary
        # 2026-11-10: a real timing investigation (the veto added 9-16ms/
        # face, a genuine regression) traced most of that cost to
        # np.percentile() scaling with gallery size, and some candidates'
        # LVFace-B galleries are huge (up to 31,498 entries in real
        # production data; mean 715). Same SAMPLE_CAP value (300) this
        # project's own LVFace-B threshold-validation scripts already
        # used, on the grounds that a p99 estimate over a few hundred
        # samples is statistically indistinguishable from the same
        # estimate over the full population (already validated there,
        # not re-derived here) -- unlike COHESION_SAMPLE_CAP below, which
        # exists for an unrelated reason (bounding an O(n^2) cost, not a
        # percentile's own scaling).
        self.LVFACE_VETO_GALLERY_SAMPLE_CAP = 300

        # Added 2026-10-13 after a real investigation (prompted by the
        # user noticing video faces miss classification much more often
        # than image faces): video's detector (det_500m, a lighter model
        # than the image pipeline's multi-scale PyramidalDetector) runs a
        # systematically lower det_score even for genuinely good faces --
        # confirmed against the user's own "flagged for review" set (video
        # faces a human specifically flagged as "might actually be
        # someone" after being auto-.ignore'd): p10=0.517, median=0.608,
        # vs. the image-calibrated 0.6 floor above rejecting 47% of that
        # trusted-positive population outright. A separate, lower floor
        # for video queries keeps the same gate's intent (reject garbage/
        # non-face detections) without applying an image-calibrated bar
        # to a structurally different detector's score distribution.
        self.VIDEO_DET_SCORE_FLOOR = 0.5

        # How many of a candidate's own video-sourced faces are needed
        # before their video-only sub-gallery is trusted as its own
        # comparison target for a video-sourced query (see
        # video_embedding_dict/_build_video_concatenated_gallery()) --
        # below this, a tiny sample is no more reliable than noise (same
        # reasoning as the >=3 floor used elsewhere in this file for
        # cohesion/span stats).
        self.MIN_VIDEO_SUBGALLERY_SIZE = 3

        # execute()'s real bottleneck, confirmed empirically 2026-10-26:
        # classify_unassigned()'s one-matmul-per-face gallery comparison
        # (query_encoding @ self.all_embeddings, a (512,) @ (512, N) GEMV
        # against the whole ~300k-face gallery) is already vectorized
        # ACROSS CANDIDATES, but not across FACES -- a redo_all=True run
        # (110k+ faces) pays that GEMV cost once per face, serially.
        # Benchmarked against real production embeddings (302,944-face
        # gallery), uncontended: batching CLASSIFY_BATCH_SIZE faces'
        # encodings into one (M, 512) @ (512, N) GEMM call instead of M
        # separate GEMV calls gave an 8x speedup on the matmul itself
        # (16.36s -> 2.05s for 300 faces), bit-identical result (max abs
        # diff ~1e-15, ordinary float rounding) -- BLAS is far more
        # efficient per-FLOP on one big matrix-matrix multiply than on
        # many repeated matrix-vector ones. 200 chosen as a balance: the
        # temporary (M, N) similarity matrix costs ~484MB at M=200
        # against this gallery's real size, trivial against this
        # container's memory budget, while still giving BLAS a
        # meaningfully large batch to work with.
        self.CLASSIFY_BATCH_SIZE = 200

        # self.bogus_date = datetime(1990, 1, 1) # Very few images before that
        # self.bogus_date_utc = time.mktime(self.bogus_date.timetuple())
        self.ignore_person = Person.objects.filter(person_name=settings.SOFT_IGNORE_NAME)[0]
        self.ignore_person_id = self.ignore_person.id

        ########################################################
        # Get a list of likely matches for the faces we have - people with
        # a minimum number of assigned faces. 
        ########################################################

        criterion_ign = ~Q(person_name__in=settings.IGNORED_NAMES)
        criterion_unlikely = Q(further_images_unlikely=False)

        # assigned_people = Person.objects.annotate(c=Count('face_declared', filter=criterion_ign & criterion_unlikely)).filter(c__gt=self.MIN_NUM_FACES)
        # .active(): never suggest a person hidden for removal (merged away).
        assigned_people = Person.objects.active().annotate(c=Count('face_declared', filter=criterion_ign )).filter(c__gt=self.MIN_NUM_FACES)

        self.likely_people_ids = [p.id for p in assigned_people]
        self.num_likely_people = len(self.likely_people_ids)

        # Populated for real by load_encodings() -- initialized empty
        # here so classify_unassigned()'s threshold_dict.get(db_id, ...)
        # falls back cleanly to the plain bucket threshold for a
        # faceAssigner built without going through load_encodings() (unit
        # tests that set embedding_dict/norm_dict directly).
        self.threshold_dict = {}

        # Same reasoning, for the LVFace-B veto (see LVFACE_VETO_THRESHOLD
        # above) -- empty means the veto never finds a gallery to check
        # against, so classify_unassigned() falls back to its fail-open
        # default (skip the veto) for a faceAssigner built without going
        # through load_encodings().
        self.lvface_gallery_dict = {}

        # Same fallback reasoning, for the video-only sub-gallery (see
        # MIN_VIDEO_SUBGALLERY_SIZE below) -- an empty video_gallery_offsets
        # with a zero-width all_video_embeddings means a video-sourced
        # query just never finds a video sub-gallery match, same as
        # before this feature existed.
        self.video_gallery_offsets = {}
        self.all_video_embeddings = np.zeros((512, 0))
        self.all_video_norms = np.zeros(0)

        ########################################################
        # Map people to the likely earliest date they showed up in images,
        # using some outlier statistics.
        ########################################################
        # self.known_persons_to_dates()

    def _cached_person(self, person_id):
        """Person instance if person_cache has it (the normal case after
        load_encodings()), else the raw id -- Face.set_possible_person()
        accepts either, falling back to its own Person.objects.get() for
        the id case. The fallback matters for tests that build a
        faceAssigner and set embedding_dict/norm_dict directly without
        going through load_encodings()."""
        return getattr(self, 'person_cache', {}).get(person_id, person_id)

    def _p99_threshold_for_gallery_size(self, gallery_size: int) -> float:
        """Which bucket's calibrated sim_99th threshold applies to a
        candidate with this many confirmed faces. See BUCKET_BOUNDARIES/
        BUCKET_THRESHOLDS above for where these numbers come from."""
        for boundary, threshold in zip(self.BUCKET_BOUNDARIES, self.BUCKET_THRESHOLDS[:-1]):
            if gallery_size < boundary:
                return threshold
        return self.BUCKET_THRESHOLDS[-1]

    def _cohesion_and_span_nudge(self, cohesion: float, span_iqr_days: float, gallery_size: int) -> float:
        """The size-scaled cohesion/span correction added on top of the
        bucket threshold -- see THRESHOLD_NUDGE_REFERENCE_N's own comment
        above for the full investigation this came out of. Pure/testable
        in isolation: plain numbers in, plain number out, no DB access."""
        scale = min(1.0, np.sqrt(self.THRESHOLD_NUDGE_REFERENCE_N / gallery_size))
        cohesion_penalty = max(0.0, self.COHESION_FLOOR - cohesion) * scale * self.COHESION_WEIGHT
        span_penalty = max(0.0, 1 - span_iqr_days / self.MIN_SPAN_DAYS) * scale * self.SPAN_WEIGHT
        return min(self.MAX_THRESHOLD_NUDGE, cohesion_penalty + span_penalty)

    def _current_face_data_signature(self) -> int:
        """Cheap proxy for 'has anything changed since the cache was last
        built' -- total count of qualifying faces across all likely
        people. Not perfect (a same-day swap of one face for another
        wouldn't change the count), but Face has no modification
        timestamp to check against, and this is a single aggregate query
        rather than per-person work, cheap enough to run on every
        load_encodings() call."""
        has_long = ~Q(face_encoding_512=None)
        long_encoded = ~Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)
        return Face.objects.filter(
            Q(declared_name_id__in=self.likely_people_ids) & has_long & long_encoded
        ).count()

    def reset_possible_assignments(self):
        Face.objects.filter(~Q(poss_ident1=None)).update(poss_ident1 = None)
        Face.objects.filter(~Q(poss_ident2=None)).update(poss_ident2 = None)
        Face.objects.filter(~Q(poss_ident3=None)).update(poss_ident3 = None)
        Face.objects.filter(~Q(poss_ident4=None)).update(poss_ident4 = None)
        Face.objects.filter(~Q(poss_ident5=None)).update(poss_ident5 = None)
        Face.objects.filter(~Q(weight_1=0.0)).update(weight_1 = 0.0)
        Face.objects.filter(~Q(weight_2=0.0)).update(weight_2 = 0.0)
        Face.objects.filter(~Q(weight_3=0.0)).update(weight_3 = 0.0)
        Face.objects.filter(~Q(weight_4=0.0)).update(weight_4 = 0.0)
        Face.objects.filter(~Q(weight_5=0.0)).update(weight_5 = 0.0)
        Face.objects.filter(Q(declared_name__person_name=settings.BLANK_FACE_NAME)).update(rejected_fields = None)

    def load_encodings(self, reload_pkl_file: bool = False):
        """Loads (and persistently caches to self.ENCODINGS_PKL_FILE) the
        per-person embedding/norm data classify_unassigned() compares
        against, so a normal run doesn't re-fetch and re-vectorize
        hundreds of thousands of Face rows from the DB every time this
        task fires (currently hourly).

        Cache lifecycle: for CACHE_MAX_AGE_DAYS days after the cache was
        last built, it's trusted as-is and only topped up with any
        brand-new likely-people not seen before (people freshly crossing
        MIN_NUM_FACES) -- this top-up check runs on every call regardless
        of cache age, so a newly-qualifying person is never left out
        waiting for the age gate below, even on day 1 of 3. Once
        CACHE_MAX_AGE_DAYS days have passed since the cache was last
        built, do one cheap signature check
        (_current_face_data_signature()) -- if nothing has actually
        changed (no faces (re)assigned to any likely person since the
        last build), keep using the existing cache untouched (and don't
        rewrite the pickle file -- avoids paying disk-write wear for a
        rebuild nobody needs); if something did change, rebuild the whole
        cache from scratch (not just top up), since an existing person's
        gallery may have been added to or corrected, not just brand-new
        people appearing. This naturally catches "once every
        CACHE_MAX_AGE_DAYS days, if there was activity in that window"
        without a separate scheduled invalidation task -- it just
        piggybacks on whichever run happens first after the window ends.
        Reads cost effectively nothing on SSD (wear comes from writes,
        not reads), so CACHE_MAX_AGE_DAYS is really just trading "how
        stale can classify_unassigned()'s comparisons get before we
        force a full DB re-vectorization" against write frequency/disk
        wear, not read cost.
        """

        ss = time.time()

        self.candidate_dict = {}
        self.embedding_dict = {}
        self.norm_dict = {}
        self.threshold_dict = {}
        # Per-person LVFace-B gallery (see LVFACE_VETO_THRESHOLD's own
        # comment in __init__) -- a normalized (n, 512) array of that
        # person's real LVFace-B embeddings, built from the SAME per-
        # person query as embedding_dict below (no extra DB round trip).
        self.lvface_gallery_dict = {}
        # Per-person video-only sub-gallery (see MIN_VIDEO_SUBGALLERY_SIZE
        # and _build_video_concatenated_gallery()) -- only populated for
        # candidates with enough video-sourced faces to trust.
        self.video_embedding_dict = {}
        self.video_norm_dict = {}

        cache_is_valid = False
        if os.path.exists(self.ENCODINGS_PKL_FILE) and not reload_pkl_file:
            with open(self.ENCODINGS_PKL_FILE, 'rb') as ph:
                combo_dict = pickle.load(ph)

            cached_date = combo_dict.get('built_date')
            today = datetime.now().date()

            # 'threshold_dict'/'video_embedding_dict'/'lvface_gallery_dict'
            # missing means this cache predates the cohesion/span nudge,
            # the video sub-gallery, or the LVFace-B veto respectively --
            # force a full rebuild rather than silently falling back to
            # the flat bucket threshold (or no LVFace-B veto data at all)
            # for every candidate, since that's exactly the un-upgraded
            # behavior each of these features exists to replace.
            has_threshold_dict = (
                'threshold_dict' in combo_dict and 'video_embedding_dict' in combo_dict
                and 'lvface_gallery_dict' in combo_dict
            )

            if has_threshold_dict and cached_date is not None and (today - cached_date).days < self.CACHE_MAX_AGE_DAYS:
                cache_is_valid = True
            elif has_threshold_dict:
                cached_signature = combo_dict.get('signature')
                current_signature = self._current_face_data_signature()
                if current_signature == cached_signature:
                    print("Daily cache check: no face changes since last build -- keeping existing cache.")
                    cache_is_valid = True
                else:
                    print("Daily cache check: face data changed since last build -- rebuilding full cache.")
            else:
                print("Cache predates the cohesion/span threshold nudge, video sub-gallery, or LVFace-B "
                      "veto gallery -- rebuilding full cache.")

            if cache_is_valid:
                self.candidate_dict = combo_dict['candidate_dict']
                self.embedding_dict = combo_dict['embedding_dict']
                self.norm_dict = combo_dict['norm_dict']
                self.threshold_dict = combo_dict['threshold_dict']
                self.lvface_gallery_dict = combo_dict['lvface_gallery_dict']
                self.video_embedding_dict = combo_dict['video_embedding_dict']
                self.video_norm_dict = combo_dict['video_norm_dict']

        changed = not cache_is_valid

        # Cached galleries that can't be trusted any more (2026-12-28, with
        # merging people in one request - dev_facewire AUDIT.md H3): a person
        # who's no longer a likely candidate (deleted, merged away or hidden
        # for removal, or fallen below MIN_NUM_FACES) used to stay in the
        # comparison gallery until the cache was next rebuilt, up to
        # CACHE_MAX_AGE_DAYS later, and keep being suggested; and a person
        # whose gallery changed wholesale (a merge - face_manager/
        # gallery_changes.py) is rebuilt by the top-up loop below rather than
        # compared against the old copy. Read before any face data, so a
        # mark made while this runs is kept for the next run.
        marks_read_at = time.time()
        marked = gallery_changes.changed_since_marked()
        likely = set(self.likely_people_ids)
        for pid in set(self.embedding_dict) | set(self.candidate_dict):
            if pid not in likely or pid in marked:
                for d in (self.candidate_dict, self.embedding_dict, self.norm_dict, self.threshold_dict,
                          self.lvface_gallery_dict, self.video_embedding_dict, self.video_norm_dict):
                    d.pop(pid, None)
                if pid in likely:
                    changed = True

        for face_id in tqdm(self.likely_people_ids):

            if face_id in self.candidate_dict.keys() and \
               face_id in self.embedding_dict.keys() and \
               face_id in self.norm_dict.keys() and \
               face_id in self.threshold_dict.keys() and \
               face_id in self.lvface_gallery_dict.keys():
                # print(f'No need to process this face {face_id}')
                continue
            # print(f"Processing face {face_id}")
            changed = True

            faces_person = Q(declared_name__id=face_id)
            has_long = ~Q(face_encoding_512=None)
            long_encoded = ~Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)

            person_data = Face.objects \
                .filter(faces_person & long_encoded & has_long)
            data = person_data.values_list(
                'id', 'face_encoding_512', 'dateTakenUTC',
                'source_video_file_id', 'face_encoding_lvface_b',
            )

            df = pd.DataFrame(data, columns=[
                'id', 'face_encoding_512', 'dateTakenUTC',
                'source_video_file_id', 'face_encoding_lvface_b',
            ])

            # face_encoding_512 is halfvec-backed since the 2026-12-03
            # pgvector cutover (see CLAUDE.md) -- no separate mirror
            # field to prefer/fall back between anymore.
            cmp_embedding = np.array(df['face_encoding_512'].tolist())
            norm_list = np.linalg.norm(cmp_embedding, axis=1)
            self.embedding_dict[face_id] = cmp_embedding.T
            assert self.embedding_dict[face_id].shape[0] == 512
            assert self.embedding_dict[face_id].shape[1] == len(norm_list)
            self.norm_dict[face_id] = norm_list

            # LVFace-B gallery for the veto (see LVFACE_VETO_THRESHOLD's
            # own comment) -- a real subset of this same person_data pull
            # (partial LVFace-B coverage is expected and fine: the veto
            # is fail-open below LVFACE_VETO_MIN_GALLERY). Filtered in
            # Python, not via the DB query above, so partial LVFace-B
            # coverage never shrinks embedding_dict/threshold_dict (an
            # independent concern) -- only this dict.
            lv_sentinel = list(settings.NON_DETECTED_FACE_ENCODING)
            lv_mask = df['face_encoding_lvface_b'].apply(
                lambda v: v is not None and v != lv_sentinel
            ).to_numpy()
            if lv_mask.any():
                lv_embedding = np.array(df['face_encoding_lvface_b'][lv_mask].tolist())
                # Bounds the per-check cost for a huge gallery (see
                # LVFACE_VETO_GALLERY_SAMPLE_CAP's own comment) -- a
                # random subsample, not a truncation, so it doesn't
                # systematically favor whichever rows happened to be
                # fetched first.
                if lv_embedding.shape[0] > self.LVFACE_VETO_GALLERY_SAMPLE_CAP:
                    sample_idx = np.random.choice(
                        lv_embedding.shape[0], self.LVFACE_VETO_GALLERY_SAMPLE_CAP, replace=False
                    )
                    lv_embedding = lv_embedding[sample_idx]
                lv_norm = np.linalg.norm(lv_embedding, axis=1, keepdims=True)
                lv_norm[lv_norm == 0] = 1
                self.lvface_gallery_dict[face_id] = lv_embedding / lv_norm
            else:
                self.lvface_gallery_dict[face_id] = np.zeros((0, 512))

            # Video-only sub-gallery for this person (see
            # MIN_VIDEO_SUBGALLERY_SIZE's own comment in __init__) -- lets
            # a video-sourced query compare against same-source-type
            # exemplars too, where video-vs-video similarity for a
            # genuine match runs measurably higher than video-vs-image
            # (real investigation, 2026-10-13: 0.677 vs 0.597 mean,
            # leave-one-out against 52 validated video faces -- see
            # CLAUDE.md). Only kept when there's enough of them to trust.
            video_mask = df['source_video_file_id'].notna().to_numpy()
            if video_mask.sum() >= self.MIN_VIDEO_SUBGALLERY_SIZE:
                self.video_embedding_dict[face_id] = cmp_embedding[video_mask].T
                self.video_norm_dict[face_id] = norm_list[video_mask]
            else:
                self.video_embedding_dict.pop(face_id, None)
                self.video_norm_dict.pop(face_id, None)

            # Per-person threshold nudge -- see THRESHOLD_NUDGE_REFERENCE_N's
            # own comment (in __init__) for the full investigation this
            # came out of. Cohesion is measured over a bounded random
            # sample (cmp_embedding/norm_list already hold the WHOLE
            # gallery regardless of size, so sampling here is purely to
            # bound the O(n^2) pairwise-similarity cost for a huge
            # gallery -- no extra DB query). Span uses the already-
            # fetched dateTakenUTC column directly (epoch seconds), also
            # free.
            gallery_size = len(df)
            if gallery_size > self.COHESION_SAMPLE_CAP:
                sample_idx = np.random.choice(gallery_size, self.COHESION_SAMPLE_CAP, replace=False)
            else:
                sample_idx = np.arange(gallery_size)
            sample_normed = cmp_embedding[sample_idx] / norm_list[sample_idx, None]
            sample_sim = sample_normed @ sample_normed.T
            iu = np.triu_indices(len(sample_idx), k=1)
            cohesion = float(sample_sim[iu].mean()) if len(iu[0]) > 0 else 1.0

            dates = np.sort(df['dateTakenUTC'].to_numpy())
            if len(dates) >= 5:
                q25, q75 = np.percentile(dates, [25, 75])
                span_iqr_days = (q75 - q25) / 86400.0
            else:
                span_iqr_days = float(self.MIN_SPAN_DAYS)  # not enough data to call it "narrow"

            nudge = self._cohesion_and_span_nudge(cohesion, span_iqr_days, gallery_size)
            self.threshold_dict[face_id] = self._p99_threshold_for_gallery_size(gallery_size) + nudge

            # Drop the embedding column before caching: it's only ever
            # used transiently, right here, to build embedding_dict above
            # -- nothing downstream reads candidate_dict's own copy (see
            # CLAUDE.md for the full measurement). Storing 512 boxed
            # Python floats per face in an object-dtype DataFrame column
            # is drastically more expensive than the equivalent numpy
            # array already sitting in embedding_dict -- measured against
            # the real production cache: dropping this column cut load
            # time 13.7s -> 0.84s and steady-state resident memory
            # 7.08GB -> 2.80GB once loaded, and shrank the pickle file
            # itself from 2.4GB to 1.19GB.
            self.candidate_dict[face_id] = df.drop(columns=[
                'face_encoding_512', 'face_encoding_lvface_b',
            ])
            assert len(norm_list) == len(self.candidate_dict[face_id])

        if changed:
            all_dict = {'candidate_dict': self.candidate_dict,
                        'embedding_dict': self.embedding_dict,
                        'lvface_gallery_dict': self.lvface_gallery_dict,
                        'norm_dict': self.norm_dict,
                        'threshold_dict': self.threshold_dict,
                        'video_embedding_dict': self.video_embedding_dict,
                        'video_norm_dict': self.video_norm_dict,
                        'built_date': datetime.now().date(),
                        'signature': self._current_face_data_signature()}
            try:
                with open(self.ENCODINGS_PKL_FILE, 'wb') as ph:
                    pickle.dump(all_dict, ph)
            except:
                os.remove(self.ENCODINGS_PKL_FILE)
        gallery_changes.clear(marked, marks_read_at)

        # Per-person windowed-classification override (Person.
        # use_windowed_classification/classification_window_days) --
        # always a live DB read, never cached in the pickle: it's a
        # frontend-editable toggle that must take effect immediately,
        # independent of whether the embedding cache itself is still
        # valid. See the field's own docstring in models.py for the
        # empirical investigation (2026-10-25) this came out of --
        # validated per-person, not a general formula, since cohesion/
        # span/both combined all failed to reliably predict who actually
        # benefits.
        self.windowed_people = dict(
            Person.objects.filter(
                use_windowed_classification=True, id__in=self.embedding_dict.keys()
            ).values_list('id', 'classification_window_days')
        )

        self._build_concatenated_gallery()
        self._build_video_concatenated_gallery()
        self._build_person_cache()

        print(f"Dataframe preloading: {time.time() - ss:.2f} seconds")

    def _build_person_cache(self):
        """Pre-fetches every Person object classify_unassigned() could
        possibly pass to Face.set_possible_person() -- every likely
        candidate plus the ignore sentinel -- so that method can skip its
        own Person.objects.get() round trip. One query instead of up to
        5 per face across a 140k-face reprocess is a real difference.
        Cheap enough (a few hundred rows) to just rebuild every
        load_encodings() call rather than try to keep it incrementally
        in sync with the embedding cache."""
        ids = list(self.embedding_dict.keys()) + [self.ignore_person_id]
        self.person_cache = {p.id: p for p in Person.objects.filter(id__in=ids)}

    def _build_concatenated_gallery(self):
        """Concatenates every likely person's embedding matrix into one
        big (512 x N) array, with an offsets map recording which column
        range belongs to which person_id. classify_unassigned() then does
        ONE matmul against this whole array per query instead of looping
        over each of the ~441 candidates doing its own small np.dot() --
        the same technique (and the same real speedup) validated
        experimentally for the outlier-rejection analysis this design is
        based on; see CLAUDE.md. Cheap to rebuild (just concatenation, no
        DB access) every load_encodings() call, so it doesn't need its
        own cache-invalidation logic.

        Also concatenates each gallery face's dateTakenUTC into
        self.all_dates, same column alignment as all_embeddings/all_norms
        -- used by classify_unassigned() to restrict a windowed-
        classification candidate's comparison pool to gallery members
        near the query's own date (see Person.use_windowed_classification).
        Built for every candidate regardless of whether they're actually
        windowed (cheap -- already-fetched data, no extra DB access)
        rather than special-cased, to keep this function's one
        responsibility (build the concatenated arrays) simple."""
        person_ids = list(self.embedding_dict.keys())
        self.gallery_offsets = {}
        cursor = 0
        embedding_chunks = []
        norm_chunks = []
        date_chunks = []
        for person_id in person_ids:
            embeddings = self.embedding_dict[person_id]
            n = embeddings.shape[1]
            self.gallery_offsets[person_id] = (cursor, cursor + n)
            embedding_chunks.append(embeddings)
            norm_chunks.append(self.norm_dict[person_id])
            # .get() with a zero-filled fallback: some tests build a
            # faceAssigner by setting embedding_dict/norm_dict directly
            # and calling this method without ever populating
            # candidate_dict via load_encodings() -- harmless here, since
            # windowed_people (also unset in that path) would be empty
            # too, so these dates are never actually read.
            if person_id in getattr(self, 'candidate_dict', {}):
                date_chunks.append(self.candidate_dict[person_id]['dateTakenUTC'].to_numpy())
            else:
                date_chunks.append(np.zeros(n))
            cursor += n

        if embedding_chunks:
            self.all_embeddings = np.concatenate(embedding_chunks, axis=1)
            self.all_norms = np.concatenate(norm_chunks)
            self.all_dates = np.concatenate(date_chunks)
        else:
            self.all_embeddings = np.zeros((512, 0))
            self.all_norms = np.zeros(0)
            self.all_dates = np.zeros(0)

    def _build_video_concatenated_gallery(self):
        """Same technique as _build_concatenated_gallery(), over
        video_embedding_dict instead -- only the (smaller) subset of
        candidates with a trusted video-only sub-gallery (see
        MIN_VIDEO_SUBGALLERY_SIZE) end up with an entry in
        video_gallery_offsets. classify_unassigned() checks membership
        there before ever computing anything against this gallery, so an
        image-sourced query (which never consults this at all) pays zero
        extra cost."""
        person_ids = list(self.video_embedding_dict.keys())
        self.video_gallery_offsets = {}
        cursor = 0
        embedding_chunks = []
        norm_chunks = []
        for person_id in person_ids:
            embeddings = self.video_embedding_dict[person_id]
            n = embeddings.shape[1]
            self.video_gallery_offsets[person_id] = (cursor, cursor + n)
            embedding_chunks.append(embeddings)
            norm_chunks.append(self.video_norm_dict[person_id])
            cursor += n

        if embedding_chunks:
            self.all_video_embeddings = np.concatenate(embedding_chunks, axis=1)
            self.all_video_norms = np.concatenate(norm_chunks)
        else:
            self.all_video_embeddings = np.zeros((512, 0))
            self.all_video_norms = np.zeros(0)

    def execute(self, redo_all: bool = False) -> None:
        """
        DOCSTRING
        """

        if type(redo_all) != bool:
            raise TypeError(f"Type of redo_all must be boolean, is {type(redo_all)}.")

        unassigned_crit = Q(declared_name__person_name=settings.BLANK_FACE_NAME)
        has_long = ~Q(face_encoding_512=None)
        long_encoded = ~Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)

        # Get all of the images that have no declared name. If redo_all is True,
        # then we do all the faces, otherwise just the ones that don't have an
        # assignment for poss_ident1, i.e. that have been rejected in the GUI. 

        # select_related('declared_name'): classify_unassigned() checks
        # unassigned_face.declared_name.person_name on every face (the
        # concurrent-processing guard just below) -- without this, that's
        # a separate DB round trip per face on top of everything else.
        #
        # select_related('source_image_file', 'source_video_file'):
        # confirmed via direct profiling (2026-11-10) that Face.save()'s
        # box-dimension check reads self.source_image_file.height/width
        # (or the video equivalent) on every single call -- without this,
        # that's a SECOND per-face DB round trip (fetching the whole
        # ImageFile/VideoFile row) on top of the UPDATE save() itself
        # issues, doubling the real per-face DB cost for no reason (only
        # height/width are ever read). Exactly one of the two FKs is set
        # per row (Meta.constraints), so select_related'ing both is safe
        # and free for whichever one is actually NULL.
        select_related_fields = ('declared_name', 'source_image_file', 'source_video_file')
        if redo_all:
            unassigned = Face.objects.filter(unassigned_crit & has_long & long_encoded).select_related(*select_related_fields).order_by('?')
        else:
            no_suggestions = Q(poss_ident1__person_name=None)
            unassigned = Face.objects.filter(unassigned_crit & has_long & long_encoded).filter(no_suggestions).select_related(*select_related_fields).order_by('?')

        if self.DEBUG:
            unassigned = unassigned[:1001]
        num_unassigned = int(unassigned.count())
        # settings.LOGGER (not print) -- durable in the real log files,
        # not just celery's own ephemeral stdout (which is lost across a
        # container recreation/restart, confirmed a real gap while
        # investigating whether the weekly redo_all=True run had ever
        # actually fired, 2026-10-21).
        settings.LOGGER.info(
            f"classify_unassigned execute(redo_all={redo_all}): {num_unassigned} face(s) to classify."
        )

        # Always load encodings, regardless of batch size. This used to be
        # skipped for small batches (num_unassigned <= 100), leaving
        # embedding_dict/norm_dict/candidate_dict unset -- classify_
        # unassigned() unconditionally reads those, so any run with a
        # small batch crashed on every single face with AttributeError
        # (confirmed live in production). The cache above makes this
        # cheap for the common case anyway (same-day reruns just load the
        # pickle, no DB hit for the embedding data itself), so there's no
        # real cost to doing it unconditionally.
        self.load_encodings()

        batch = []
        progress = tqdm(total=num_unassigned)
        for u_img in unassigned.iterator():
            batch.append(u_img)
            if len(batch) >= self.CLASSIFY_BATCH_SIZE:
                self._classify_batch_safely(batch)
                progress.update(len(batch))
                batch = []
        if batch:
            self._classify_batch_safely(batch)
            progress.update(len(batch))
        progress.close()

        self._verify_classification_invariant()

    def _classify_batch_safely(self, faces):
        """Batches the two genuinely expensive steps in classify_
        unassigned() across every face in `faces`, instead of paying
        them once per face:

        1. The full-gallery matmul (see CLASSIFY_BATCH_SIZE's own
           comment) -- one (M, 512) @ (512, N) GEMM instead of M GEMVs.
        2. The per-candidate np.percentile(..., 99) call -- confirmed
           empirically (2026-10-26) to be the NEXT bottleneck once (1)
           was fixed (~0.045s/face vs. the matmul's ~0.0078s/face,
           against a real 446-candidate gallery). Flips the loop order:
           instead of "for each face: for each candidate: percentile"
           (M*P calls), do "for each candidate (P, fixed): percentile
           across every face in the batch at once" via
           np.percentile(batch_slice, 99, axis=1) -- one vectorized
           call per candidate instead of one per (face, candidate)
           pair. Windowed candidates (Person.use_windowed_classification
           -- a documented minority) can't share one call across faces,
           since the comparison pool depends on each face's own query
           date; those fall back to a per-face loop, scoped to just
           that one candidate across the batch, not all P of them.

        Per-face rejected candidates (Face.rejected_fields) are handled
        by masking that face's own row to -inf for each rejected
        person's column -- not literal 0, since a real similarity can
        be small or negative, so 0 could look like a plausible match
        against some loose threshold. -inf is mathematically inert
        no matter the threshold: it can never satisfy `sim_99th -
        threshold >= margin_floor`, never win an argmax, and never be
        picked as the "closest call" for the ignore-weight calculation
        (threshold - (-inf) = +inf, which np.min() correctly never
        selects as long as at least one real candidate exists).

        Everything past this point -- the det_score/margin gate,
        candidate ranking, the save -- stays exactly as classify_
        unassigned() already does it, unchanged; only the similarity/
        percentile computation is batched, by passing each face's
        finished row through to the existing per-face method."""
        # These faces were read when execute() started -- for the weekly
        # full pass, hours ago. If one has since been confirmed to
        # someone, or had a suggestion rejected, the save below leaves it
        # alone instead of putting a stale suggestion back on it (audit
        # item H2, face_manager/safe_save.py).
        snapshots = {f.id: face_snapshot(f, CLASSIFY_SNAPSHOT_FIELDS) for f in faces}

        # face_encoding_512 is halfvec-backed since the 2026-12-03
        # pgvector cutover (see CLAUDE.md).
        encodings = np.stack([np.array(f.face_encoding_512) for f in faces])
        norms = np.linalg.norm(encodings, axis=1)
        batch_similarity = (
            (encodings @ self.all_embeddings) / (self.all_norms[None, :] * norms[:, None])
        )

        person_ids = list(self.likely_people_ids)
        person_col = {pid: i for i, pid in enumerate(person_ids)}
        num_people = len(person_ids)
        num_faces = len(faces)

        sim99 = np.empty((num_faces, num_people))
        thresholds = np.empty(num_people)

        for col, db_id in enumerate(person_ids):
            lo, hi = self.gallery_offsets[db_id]
            thresholds[col] = self.threshold_dict.get(
                db_id, self._p99_threshold_for_gallery_size(hi - lo)
            )
            window_days = self.windowed_people.get(db_id)
            if window_days is None:
                sim99[:, col] = np.percentile(batch_similarity[:, lo:hi], 99, axis=1)
            else:
                date_slice = self.all_dates[lo:hi]
                for row in range(num_faces):
                    similarity = batch_similarity[row, lo:hi]
                    query_date = faces[row].dateTakenUTC
                    if query_date:
                        in_window = np.abs(date_slice - query_date) <= window_days * 86400
                        if in_window.sum() >= self.MIN_WINDOW_SAMPLE:
                            similarity = similarity[in_window]
                    sim99[row, col] = np.percentile(similarity, 99)

        # Video-sourced queries: a minority within the batch AND a
        # minority of candidates (those with a trusted video sub-
        # gallery, see MIN_VIDEO_SUBGALLERY_SIZE) -- cheap to handle as
        # a small per-face loop rather than batching, same reasoning
        # classify_unassigned() itself already used for this part.
        if self.all_video_embeddings.shape[1] > 0:
            for row, face in enumerate(faces):
                if face.source_video_file_id is None:
                    continue
                video_similarity = (
                    encodings[row] @ self.all_video_embeddings
                ) / (self.all_video_norms * norms[row])
                for db_id, (v_lo, v_hi) in self.video_gallery_offsets.items():
                    col = person_col.get(db_id)
                    if col is None:
                        continue
                    video_sim_99th = np.percentile(video_similarity[v_lo:v_hi], 99)
                    sim99[row, col] = max(sim99[row, col], video_sim_99th)

        faces_to_save = []
        for row, face in enumerate(faces):
            rejected_ids = face.rejected_fields if face.rejected_fields is not None else []
            row_sim99 = sim99[row].copy()
            for rid in rejected_ids:
                col = person_col.get(rid)
                if col is not None:
                    row_sim99[col] = -np.inf
            succeeded = self._classify_one_safely(
                face.id, face,
                precomputed_similarity=batch_similarity[row],
                precomputed_candidates=(person_ids, row_sim99, thresholds),
                save=False,
            )
            if succeeded:
                faces_to_save.append(face)

        # One bulk_update() for the whole batch instead of up to
        # CLASSIFY_BATCH_SIZE individual Face.save() calls -- see
        # classify_unassigned()'s save= docstring for why this is safe
        # (only poss_identN/weight_N ever change here). Confirmed via
        # direct profiling (2026-11-10) that Face.save() costs ~9-17ms/
        # face even after removing its own N+1 query, almost entirely
        # per-row UPDATE round-trip + redundant box/thumbnail
        # revalidation -- bulk_update collapses that to one query per
        # batch. batch_size=None (the whole list in one call) is safe at
        # CLASSIFY_BATCH_SIZE=200 -- Django's own bulk_update chunks
        # internally if ever given a much larger list. Only faces that
        # classified successfully (see _classify_one_safely's return
        # value) are included -- a face that raised partway through is
        # excluded entirely, matching the old per-face behavior where an
        # exception before the branch's final .save() meant nothing was
        # ever persisted for it.
        if faces_to_save:
            _POSS_IDENT_FIELDS = [
                f'poss_ident{i}' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)
            ] + [
                f'weight_{i}' for i in range(1, Face.NUM_POSSIBLE_IDENTITIES + 1)
            ]
            skipped = bulk_update_faces_if_unchanged(faces_to_save, snapshots, _POSS_IDENT_FIELDS)
            if skipped:
                self.skipped_changed_mid_run = getattr(self, 'skipped_changed_mid_run', 0) + skipped
                settings.LOGGER.info(
                    f"assign_faces: {skipped} face(s) in this batch were confirmed or had a "
                    f"suggestion rejected mid-run -- their new suggestions weren't saved."
                )

    def _verify_classification_invariant(self):
        """Safety net, run at the end of every execute() call: a face
        that's declared_name=blank, has a real (non-NULL, non-sentinel)
        encoding, and still has no poss_ident1 proposal should not exist
        after a normal pass -- every real success path through
        classify_unassigned() ends by calling set_possible_person() with
        something (a real candidate or the soft-ignore person, see that
        method's own branches). The only way a face stays in this state
        is an exception during classify_unassigned() (already logged
        individually by _classify_one_safely(), but easy to miss among
        everything else) or a genuine race (e.g. its source ImageFile
        was deleted mid-run -- confirmed real, 2026-10-05).

        Retries each once more here -- cheap, and resolves most transient
        cases within the same run instead of leaving them for the next
        scheduled run an hour later -- then records anything still
        unresolved via common.error_log.log_error(), so a genuinely
        persistent problem is visible in the frontend's error log
        instead of silently piling up (confirmed real need, 2026-10-21:
        investigating a user-reported gap between "faces with a
        proposal" and "total unassigned faces" found this exact
        invariant had no visibility when violated)."""
        unassigned_crit = Q(declared_name__person_name=settings.BLANK_FACE_NAME)
        has_long = ~Q(face_encoding_512=None)
        long_encoded = ~Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)
        no_suggestions = Q(poss_ident1__person_name=None)

        leftover_ids = list(
            Face.objects.filter(unassigned_crit & has_long & long_encoded & no_suggestions)
            .values_list('id', flat=True)
        )
        if not leftover_ids:
            return

        settings.LOGGER.warning(
            f"classify_unassigned() invariant check: {len(leftover_ids)} face(s) still have no "
            f"proposal despite a real encoding after this run -- retrying once."
        )
        for face in Face.objects.filter(id__in=leftover_ids).select_related('declared_name'):
            self._classify_one_safely(face.id, face)

        # Scoped to leftover_ids specifically -- NOT a fresh, unscoped
        # re-query. Real false-positive found in production (2026-10-21):
        # an unscoped query here can pick up brand-new faces that
        # face_extraction creates concurrently, in the window between
        # building leftover_ids and this check -- those were never
        # actually retried (never even existed when leftover_ids was
        # built), so reporting them as "still broken after a retry"
        # misdiagnosed an ordinary new, not-yet-classified face as a
        # persistent failure.
        still_broken = list(
            Face.objects.filter(id__in=leftover_ids)
            .filter(unassigned_crit & has_long & long_encoded & no_suggestions)
            .values_list('id', flat=True)
        )
        if still_broken:
            message = (
                f"{len(still_broken)} face(s) still have no proposal despite a real encoding, "
                f"even after a retry this run -- ids: {still_broken[:50]}"
                f"{'...' if len(still_broken) > 50 else ''}"
            )
            settings.LOGGER.error(f"classify_unassigned() invariant check: {message}")
            from common.error_log import log_error
            log_error('face_manager.assign_faces.execute', message)

    def _classify_one_safely(self, face_id, face, precomputed_similarity=None, precomputed_candidates=None, save=True):
        """Returns True on success, False if classify_unassigned() raised
        -- callers batching saves via bulk_update() (save=False) use this
        to exclude a face that failed partway through (e.g. mid-loop in
        the matched-candidate branch) from the write, since it may be
        left with partially-mutated, inconsistent in-memory field state
        that was never meant to be persisted (the old per-face save()
        path never wrote anything for such a face either, since the
        exception happens before that branch's own final .save()
        call)."""
        try:
            self.classify_unassigned(
                face,
                precomputed_similarity=precomputed_similarity,
                precomputed_candidates=precomputed_candidates,
                save=save,
            )
            return True
        except Exception as e:
            # A failure classifying one face must not abort the entire
            # scheduled run -- every other already-queued face in this
            # batch would otherwise silently never get classified
            # either. See classify_unassigned()'s array-sizing fix
            # above for the bug this specifically guards against.
            print(f"Exception classifying face {face_id}: {e}")
            settings.LOGGER.error(f"Exception classifying face {face_id}: {e}")
            return False

    def _populate_next_best_guesses(self, unassigned_face, metrics_array, exclude_id=None, save=True):
        """Fills poss_ident2../weight_2.. with the next-best REAL-person
        candidates by raw similarity, even though none of them cleared
        classify_unassigned()'s threshold/margin/det_score gate -- added
        2026-11-16 per the user's own request, so a human reviewing a
        `.ignore`-proposed (or flagged-for-review) face gets below-
        threshold candidate guesses to confirm/decline instead of only a
        bare reject. Doesn't touch poss_ident1/weight_1 -- callers set
        those (to the ignore person, or to the single best guess when
        ignore itself has been rejected) before calling this.

        metrics_array is the SAME [sim_99th, threshold, db_id] array
        classify_unassigned() already built for the gate check -- no new
        similarity computation here, just ranking numbers already in
        hand. `.ignore`/`.realignore` are never candidates in this array
        at all (excluded from likely_people_ids), so every row is a real
        person -- safe to populate directly.

        weight_N here is the candidate's raw sim_99th, clipped to [0, 1]
        (cosine similarity can go slightly negative for a genuinely
        dissimilar candidate, and set_possible_person() asserts
        weight >= 0) -- the SAME units stored for an actually-accepted
        match, so a human comparing a "confirmed candidate" face against
        a "below-threshold guess" face is looking at the same scale.

        exclude_id skips whichever candidate (if any) already became
        poss_ident1 this call. Clears every slot beyond what's actually
        filled this pass, so a stale guess from an earlier run (fewer/
        different candidates existed then) can't linger.
        """
        order = np.argsort(metrics_array[:, 0])[::-1]
        filled = 0
        for row_idx in order:
            if filled >= self.NUM_NEXT_BEST_GUESSES:
                break
            candidate_id = int(metrics_array[row_idx, 2])
            if exclude_id is not None and candidate_id == exclude_id:
                continue
            score = float(np.clip(metrics_array[row_idx, 0], 0.0, 1.0))
            filled += 1
            unassigned_face.set_possible_person(
                self._cached_person(candidate_id), 1 + filled, score, save=False
            )
        for poss_idx in range(2 + filled, Face.NUM_POSSIBLE_IDENTITIES + 1):
            unassigned_face.remove_poss_ident(poss_idx)
        if save:
            unassigned_face.save()




    def classify_unassigned(self, unassigned_face: Face, debug_face_id = None, precomputed_similarity=None, precomputed_candidates=None, save: bool = True) -> None:
        """
        DOCSTRING

        save=False skips every internal Face.save() call (every branch
        below only ever touches poss_identN/weight_N via
        set_possible_person(), never box/thumbnail/declared_name/etc.) --
        lets _classify_batch_safely() collect the touched-but-unsaved
        Face instances across a whole batch and write them with one
        Face.objects.bulk_update() instead of up to CLASSIFY_BATCH_SIZE
        individual Face.save() calls. Face.save() does real, unrelated
        validation (box bounds, a thumbnail-existence check) on every
        call regardless of which fields actually changed -- redundant
        here since classification never touches those fields, and a
        real, measured cost (see CLASSIFY_BATCH_SIZE's own comment history
        and the 2026-11-10 select_related fix just above in execute()).
        Callers that need the old per-face-save behavior (direct tests,
        the invariant-check retry, etc.) get it for free via the default.
        """
        if self.DEBUG:
            print("=" * 80)
            print("classify ", unassigned_face.id)
            
        if type(unassigned_face) != Face:
            raise TypeError(f"Type of object passed to self.classify_unassigned was {type(unassigned_face)}, should be {Face}")

        # This is to handle cases where multiple concurrent processes 
        # may be working simultaneously. 
        if unassigned_face.declared_name.person_name != settings.BLANK_FACE_NAME:
            print("Already assigned")
            return

        # (Used to compute date_taken/date_string here from
        # unassigned_face.source_image_file.dateTaken for a commented-out
        # debug print -- removed. It was otherwise unused, but triggered
        # a real per-face DB query for the source_image_file FK, since
        # execute()'s queryset doesn't select_related it.)

        # face_encoding_512 is halfvec-backed since the 2026-12-03
        # pgvector cutover (see CLAUDE.md).
        query_encoding = np.array(unassigned_face.face_encoding_512)
        query_encoding_norm = np.linalg.norm(query_encoding)
        # comparison_mat = np.ones((len(self.likely_people_ids), self.N_COMPARISONS)) * 999

        # Figure out if any possible people have already been rejected as possible
        # candidates. Their IDs should be excluded. 
        if unassigned_face.rejected_fields is not None:
            rejected_ids = unassigned_face.rejected_fields
        else:
            rejected_ids = []

        candidate_ids = list(set(self.likely_people_ids) - set(rejected_ids))

        if len(candidate_ids) == 0:
            # Every currently-"likely" person has already been rejected as
            # a candidate for this face -- there's nothing left to compare
            # against. Assign straight to the soft-ignore person rather
            # than running similarity math over zero candidates: with the
            # array now sized to len(candidate_ids) below (not the fixed
            # self.num_likely_people), a size-0 array here would make
            # np.max()/np.argmax() in the "no match" branch below raise
            # ValueError on an empty reduction.
            # Slots 2-5 are cleared too: anything left there from an
            # earlier run is someone a human has since ruled out
            # (dev_facewire AUDIT.md B3).
            for poss_idx in range(2, Face.NUM_POSSIBLE_IDENTITIES + 1):
                unassigned_face.remove_poss_ident(poss_idx)
            unassigned_face.set_possible_person(self._cached_person(self.ignore_person_id), 1, 1.0, save=save)
            return

        # Used below regardless of which branch builds metrics_array
        # (effective_det_floor's video/image choice is a property of
        # the query face itself, not of how its candidates were
        # computed).
        is_video_query = unassigned_face.source_video_file_id is not None

        # _classify_batch_safely() precomputes this face's whole row --
        # the gallery-wide similarity AND every candidate's sim_99th,
        # already max'd against its video sub-gallery where applicable,
        # already masked to -inf for this face's own rejected candidates
        # (see that method's own docstring for the real, measured
        # speedup and why -inf rather than 0) -- in one vectorized pass
        # across the whole batch. candidate_id_arr spans the FULL
        # likely-people roster in that case (not just this face's
        # non-rejected candidate_ids), since the -inf masking already
        # makes a rejected row mathematically unable to win any
        # downstream comparison -- it doesn't need to be filtered out
        # of the array as well. A direct caller (the invariant-check
        # retry, direct tests, etc.) still gets everything computed
        # fresh below, scoped to just this face's own candidate_ids.
        if precomputed_candidates is not None:
            precomputed_person_ids, precomputed_sim99, precomputed_thresholds = precomputed_candidates
            candidate_id_arr = np.array(precomputed_person_ids)
            metrics_array = np.stack(
                [precomputed_sim99, precomputed_thresholds, candidate_id_arr.astype(float)], axis=1
            )
        else:
            candidate_id_arr = np.array(candidate_ids)

            # Pre-populate a metrics array. Bug fix: this used to be sized to
            # self.num_likely_people (the *full* candidate roster) rather than
            # len(candidate_ids) (this face's roster minus whatever's already
            # been rejected for it) -- whenever a rejection had shrunk the
            # candidate list, the array's tail rows were left as stale
            # np.zeros() padding representing no real person. That padding
            # could pollute np.max()/np.argmax() below (a real similarity can
            # be negative, so a padded 0 can look like the best match), and
            # np.argmax() over the full-size array could return an index
            # beyond the end of the smaller candidate_id_arr, raising
            # IndexError -- which, since execute()'s per-face try/except was
            # commented out, aborted the *entire* scheduled assign_faces run,
            # not just this one face. Sizing to len(candidate_ids) keeps every
            # row real and every index in bounds.
            #
            # Columns: [sim_99th, per_candidate_threshold, db_id]. The gate
            # and ranking both use sim_99th now, not sim_max -- see
            # BUCKET_BOUNDARIES/BUCKET_THRESHOLDS above for why a flat
            # sim_max gate was replaced with a gallery-size-calibrated
            # percentile.
            metrics_array = np.zeros((len(candidate_ids), 3))

            # One big matmul against the whole gallery (all likely people,
            # not just this face's candidate_ids -- cheap either way, and
            # simpler than rebuilding a filtered matrix per face) instead of
            # a separate small np.dot() per candidate. Each candidate's
            # slice is then just cheap array indexing via gallery_offsets.
            if precomputed_similarity is not None:
                all_similarity = precomputed_similarity
            else:
                all_similarity = (query_encoding @ self.all_embeddings) / (self.all_norms * query_encoding_norm)

            # Video-sourced query: also compare against each candidate's
            # video-only sub-gallery, where one exists (see
            # MIN_VIDEO_SUBGALLERY_SIZE/_build_video_concatenated_gallery()).
            # Computed once here (zero cost for an image-sourced query, which
            # never touches this) rather than per-candidate below.
            all_video_similarity = None
            if is_video_query and self.all_video_embeddings.shape[1] > 0:
                all_video_similarity = (
                    query_encoding @ self.all_video_embeddings
                ) / (self.all_video_norms * query_encoding_norm)

            query_date = unassigned_face.dateTakenUTC

            for row_num, db_id in enumerate(candidate_ids):
                lo, hi = self.gallery_offsets[db_id]
                similarity = all_similarity[lo:hi]

                # Per-person windowed classification (Person.
                # use_windowed_classification/classification_window_days) --
                # restrict the comparison pool to gallery members within the
                # configured window of the QUERY's own date, instead of the
                # whole gallery. Validated empirically (2026-10-25, see
                # Person.use_windowed_classification's own docstring) as a
                # real false-positive-rate improvement for specific people
                # whose gallery spans a wide date range with genuine cross-
                # era appearance drift -- deliberately per-person, not a
                # general default, since no formula reliably predicts who
                # benefits. Falls back to the full gallery if the query has
                # no usable date or too few gallery members fall in-window.
                window_days = self.windowed_people.get(db_id)
                if window_days is not None and query_date:
                    date_slice = self.all_dates[lo:hi]
                    in_window = np.abs(date_slice - query_date) <= window_days * 86400
                    if in_window.sum() >= self.MIN_WINDOW_SAMPLE:
                        similarity = similarity[in_window]

                sim_99th = np.percentile(similarity, 99)

                # Take whichever of "this candidate's full gallery" or "this
                # candidate's video-only exemplars" scores this query higher
                # -- real investigation, 2026-10-13 (see
                # VIDEO_DET_SCORE_FLOOR's comment): video-vs-video similarity
                # for a genuine match runs measurably higher than video-vs-
                # image, so a video query gets an extra, same-source-type
                # path to clear the SAME threshold rather than a lowered bar.
                # Never applies to an image-sourced query (all_video_similarity
                # stays None), so the already-tuned image classification path
                # is completely unaffected.
                if all_video_similarity is not None and db_id in self.video_gallery_offsets:
                    v_lo, v_hi = self.video_gallery_offsets[db_id]
                    video_sim_99th = np.percentile(all_video_similarity[v_lo:v_hi], 99)
                    sim_99th = max(sim_99th, video_sim_99th)

                # threshold_dict (built in load_encodings(), see its own
                # comment) already includes the size-only bucket threshold
                # PLUS the per-person cohesion/span nudge -- falls back to the
                # plain bucket threshold only for a candidate somehow missing
                # from it (shouldn't happen in practice: every id in
                # gallery_offsets came from the same load_encodings() pass
                # that populates threshold_dict), rather than raising.
                candidate_threshold = self.threshold_dict.get(
                    db_id, self._p99_threshold_for_gallery_size(hi - lo)
                )

                metrics_array[row_num, :] = [sim_99th, candidate_threshold, db_id]
                if self.DEBUG and db_id == debug_face_id and debug_face_id is not None:
                    print("Row values: ", metrics_array[row_num, :])

        # Combined det_score + margin gate -- see DET_SCORE_FLOOR/
        # CANDIDATE_MARGIN_FLOOR's own comment in __init__ for the full
        # investigation. det_score gates the whole face at once (it's a
        # property of the query face being classified, not of any one
        # candidate); margin tightens the per-candidate accept condition
        # from "sim_99th > threshold" to "sim_99th at least
        # CANDIDATE_MARGIN_FLOOR above threshold". A face with det_score
        # still NULL (not yet reached by the ongoing backfill) skips the
        # det_score half of the gate rather than being blocked outright.
        # A video-sourced query uses VIDEO_DET_SCORE_FLOOR instead of the
        # image-calibrated DET_SCORE_FLOOR -- see that setting's own
        # comment for why the same absolute bar doesn't transfer.
        det_score = unassigned_face.det_score
        effective_det_floor = self.VIDEO_DET_SCORE_FLOOR if is_video_query else self.DET_SCORE_FLOOR
        passes_det_score_gate = det_score is None or det_score >= effective_det_floor

        # SIZE_NUDGE_REF_SIZE/SIZE_NUDGE_MAX -- see their own comment in
        # __init__. A continuous, query-level ADDITION to the margin
        # requirement (not a hard floor like det_score), decaying linearly
        # to zero at SIZE_NUDGE_REF_SIZE. relative_size is a property of
        # the query face itself, so like det_score it applies once, not
        # per-candidate. NULL relative_size (not yet backfilled, or a
        # video-sourced query) contributes no penalty.
        relative_size = unassigned_face.relative_size
        if relative_size is None:
            size_nudge = 0.0
        else:
            size_nudge = self.SIZE_NUDGE_MAX * np.clip(
                (self.SIZE_NUDGE_REF_SIZE - relative_size) / self.SIZE_NUDGE_REF_SIZE, 0, 1
            )
        effective_margin_floor = self.CANDIDATE_MARGIN_FLOOR + size_nudge

        if passes_det_score_gate:
            possible_idcs = np.where(
                metrics_array[:, 0] - metrics_array[:, 1] >= effective_margin_floor
            )[0]
        else:
            possible_idcs = np.array([], dtype=int)

        # LVFace-B veto (see LVFACE_VETO_THRESHOLD's own comment in
        # __init__) -- a real, independently-trained second embedding
        # space applied as a secondary check on top of insightface's
        # already-chosen candidates, not a parallel ranking system. Only
        # ever checked against the (typically 1-5) candidates that
        # already passed the margin gate above, so this stays cheap
        # regardless of total gallery count. Fail-open in both
        # directions: skipped entirely if this query face has no real
        # LVFace-B encoding yet (still backfilling), and skipped for one
        # specific candidate if THAT candidate's LVFace-B gallery is too
        # small to trust (LVFACE_VETO_MIN_GALLERY) -- neither case blocks
        # classification, it just behaves as if this veto doesn't exist
        # yet for that case.
        # lv_margin_by_idx records each surviving candidate's LVFace-B
        # margin (lv_p99 - LVFACE_VETO_THRESHOLD) for the ranking step
        # below -- NOT used to decide accept/reject beyond the veto
        # itself (that stays a strict pass/fail gate, per the user's own
        # explicit call: a blended score should only break ties among
        # already-accepted candidates, never let a strong score on one
        # signal buy back a candidate the other signal rejects -- see
        # CLAUDE.md's "tiered-confidence"/OR-gate findings for why a
        # blended ACCEPT criterion specifically underperforms a strict
        # AND). A candidate the veto fail-opened on (no LVFace-B data
        # either side) has no entry here, treated as a neutral 0 below.
        lv_margin_by_idx = {}
        # face_encoding_lvface_b is halfvec-backed since the 2026-12-03
        # pgvector cutover (see CLAUDE.md).
        query_lv_raw = unassigned_face.face_encoding_lvface_b
        if (
            len(possible_idcs) > 0
            and query_lv_raw is not None
            and query_lv_raw != settings.NON_DETECTED_FACE_ENCODING
        ):
            query_lv = np.array(query_lv_raw, dtype=np.float64)
            query_lv_norm = np.linalg.norm(query_lv)
            if query_lv_norm > 0:
                query_lv = query_lv / query_lv_norm
                keep = []
                for idx in possible_idcs:
                    candidate_id = int(metrics_array[idx, 2])
                    lv_gallery = self.lvface_gallery_dict.get(candidate_id)
                    if lv_gallery is None or lv_gallery.shape[0] < self.LVFACE_VETO_MIN_GALLERY:
                        keep.append(idx)  # not enough LVFace-B data to veto on -- fail-open
                        continue
                    lv_p99 = np.percentile(lv_gallery @ query_lv, 99)
                    if lv_p99 >= self.LVFACE_VETO_THRESHOLD:
                        keep.append(idx)
                        lv_margin_by_idx[idx] = float(lv_p99) - self.LVFACE_VETO_THRESHOLD
                possible_idcs = np.array(keep, dtype=int)

        if self.DEBUG:
            print(possible_idcs, "poss len is", len(possible_idcs))
            print(metrics_array[possible_idcs, :])
        if len(possible_idcs) == 0:
            # print("TODO: Assign to ignore person")
            metric_max = np.max(metrics_array[:, 0])

            if self.DEBUG:
                row = np.argmax(metrics_array[:, 0])
                print("Metric max: ", metric_max, metrics_array[row])

            if self.ignore_person_id in rejected_ids:
                if self.DEBUG:
                    print("Ignore person is rejected")
                # print("Need to reject the person")
                max_idx = np.argmax(metrics_array[:, 0])
                max_id = candidate_id_arr[max_idx]
                unassigned_face.set_possible_person(self._cached_person(int(max_id)), 1, metric_max, save=False)
                self._populate_next_best_guesses(unassigned_face, metrics_array, exclude_id=int(max_id), save=save)
            else:
                # This weight answers a different question than a real
                # match's weight does: not "how confident is this specific
                # match" but "how confidently can this face be ignored."
                # The frontend sorts by weight descending, so a face that's
                # far from EVERY candidate (a safe, obvious ignore) should
                # surface first; a face that nearly cleared someone's bar
                # (a genuinely marginal near-miss, worth a human's eyes)
                # should sort toward the back -- the opposite direction
                # from a real-match weight, deliberately.
                #
                # Uses each candidate's own margin below ITS threshold,
                # not a raw score -- comparing raw sim_99th values across
                # candidates wouldn't be apples-to-apples now that
                # thresholds vary by gallery-size bucket (a large-gallery
                # candidate scoring 0.39 against a 0.394 threshold is a
                # genuine near-miss; a small-gallery candidate scoring
                # 0.35 against a 0.558 threshold isn't close at all, even
                # though the raw scores look similar).
                margins_below_threshold = metrics_array[:, 1] - metrics_array[:, 0]  # >=0 for every row here
                closest_call_margin = np.min(margins_below_threshold)  # smallest gap = nearest to passing
                clamped_margin = np.clip(closest_call_margin, 0, self.IGNORE_WEIGHT_MARGIN_CLAMP)
                weight = clamped_margin / self.IGNORE_WEIGHT_MARGIN_CLAMP  # 0 (marginal) .. 1 (far from everyone)
                unassigned_face.set_possible_person(self._cached_person(self.ignore_person_id), 1, weight, save=False)
                self._populate_next_best_guesses(unassigned_face, metrics_array, exclude_id=None, save=save)
        else:
            scores = metrics_array[possible_idcs, 0]
            assign_ids = metrics_array[possible_idcs, 2].astype(np.int64)

            # Ranking (which already-accepted candidate becomes poss_
            # ident1 vs. 2 vs. ...) uses a COMBINED margin -- insightface's
            # own margin above its threshold, plus LVFace-B's margin above
            # ITS threshold -- so a candidate both signals are confident
            # about outranks one insightface alone is equally confident
            # about. This only changes ORDER among candidates that already
            # passed both gates, and what's actually SAVED as weight_N
            # stays insightface's own raw score (`scores` below,
            # unchanged) -- the combined margin is a ranking signal, not a
            # displayed confidence number, per the user's explicit call.
            #
            # A candidate missing a real LVFace-B margin (the veto fail-
            # opened for it -- no query encoding yet, or its own gallery
            # too small) substitutes its OWN insightface margin in place
            # of the missing term, rather than defaulting to 0 -- found
            # and fixed 2026-11-10 (per the user's own catch): defaulting
            # to 0 would systematically rank a missing-data candidate
            # BELOW an equally-confident candidate that happens to already
            # have LVFace-B, purely because of backfill timing, not match
            # quality. Substituting the insightface margin for itself
            # (equivalent to doubling it) keeps the combined score's scale
            # consistent whether one or two signals actually contributed,
            # with no bias either direction. This bias shrinks to nothing
            # as LVFace-B coverage approaches 100% going forward (every
            # new face gets it at extraction time already).
            insightface_margin = scores - metrics_array[possible_idcs, 1]
            lv_margin_arr = np.array([
                lv_margin_by_idx.get(idx, insightface_margin[i])
                for i, idx in enumerate(possible_idcs)
            ])
            combined_rank_score = insightface_margin + lv_margin_arr

            order = np.argsort(combined_rank_score)[::-1]
            order = order[:5]
            # save=False + one save() at the end: up to 5 calls here (one
            # per ranked candidate), and Face.save() does real validation
            # work (~20ms measured against production) -- 5 separate
            # saves per face was a real, avoidable cost multiplier across
            # a 140k-face reprocess.
            for precedence_idx, order_idx in enumerate(order):
                # print(assign_ids[order_idx], precedence_idx, scores[order_idx])
                candidate_person = self._cached_person(int(assign_ids[order_idx]))
                unassigned_face.set_possible_person(candidate_person, precedence_idx + 1, float(scores[order_idx]), save=False)
            # Clear the slots past the accepted candidates, the same as
            # _populate_next_best_guesses() does. Left alone, a face whose
            # earlier run was [.ignore, Bob, Carol, ...] and whose new run
            # accepts only Bob became [Bob, Bob, Carol, ...]
            # (dev_facewire AUDIT.md B3: 2,425 prod faces, growing).
            for poss_idx in range(len(order) + 1, Face.NUM_POSSIBLE_IDENTITIES + 1):
                unassigned_face.remove_poss_ident(poss_idx)
            if save:
                unassigned_face.save()

