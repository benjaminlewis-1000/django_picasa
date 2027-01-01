# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working conventions

**Don't touch `master` or this directory (`/home/benjamin/git_repos/django_picasa`) for exploratory/maintenance work.** This checkout is bind-mounted directly into the live `picasa_api` production container (`dockerize/.env`'s `DJANGO_FILES_ROOT` points here) — editing files here can affect what's actually running. Do this kind of work (tests, dependency upgrades, CI, bug investigation) in the `backend_upgrade` branch/worktree at `/home/benjamin/git_repos/django_picasa_dev` instead (see "Where things stand" below for what's already there). Only touch `master` directly for something the user explicitly asks to land on `master` right now.

**Standing rule for Claude specifically (2026-11-16): ALWAYS implement in `backend_upgrade`/`django_picasa_dev` first, test there, then merge/promote into `master` — never write a real feature's code directly against the `master` checkout, even when asked to "just get this done."** Found the hard way the same day this rule was added: real, uncommitted feature work (the `face_ignore_review` gallery view) had been written directly against `master`, and `backend_upgrade` had separately drifted 54 commits behind `master`'s own already-committed history (real work had been landing straight on `master` for a while, bypassing the usual promote-from-`backend_upgrade` flow entirely) — the combination meant a plain file copy from `master` into `backend_upgrade` crashed on a missing function (`below_collection_floor_q`) that only existed on the now-divergent `master`. Recovered by fast-forwarding `backend_upgrade` to `master`'s tip, resolving one real (if trivial) merge conflict, and confirming both checkouts were byte-identical before testing/merging — but the clean version of this workflow is to never let `master` get ahead of `backend_upgrade` in the first place. Going forward: branch/commit on `backend_upgrade`, run the real test suite in `picasa_api_dev_test`, merge into `master` only once green, and periodically verify `git merge-base --is-ancestor backend_upgrade master` holds (it should always be true) rather than assuming it.

**A host-wide nightly cron job auto-commits AND auto-pushes any dirty working tree in this repo, with no review.** `/home/benjamin/server_scripts/preserve_server_state/sync_git_repos.sh` runs daily at 3:30am via the host's own crontab (unrelated to anything in `dockerize/`), looping over every repo listed in `/home/benjamin/install_scripts/repos.txt` -- **this `django_picasa` checkout (`master`) is on that list** (`django_picasa_dev`/`backend_upgrade` is NOT). For each dirty repo it does a blind `git add -A && git commit -m "Automated backup commit <timestamp>"`, then pushes to `origin` if the branch is ahead. Found 2026-11-03 while investigating an "Automated backup commit" that had swept up a genuinely in-progress, not-yet-reviewed edit to `backfill_verified_kps.py` and silently pushed it to GitHub under a non-descriptive message -- not a bug in this project's own code, just a real operational fact worth knowing: **any edit left uncommitted in THIS checkout overnight will be auto-committed and auto-pushed with zero review by morning**, bypassing this project's own "test before merge before deploy" discipline entirely if someone isn't aware of it. Practical implications: (1) don't assume an uncommitted change here is safely "just sitting there" past 3:30am; (2) a commit titled "Automated backup commit" is a signal that whatever it contains was never deliberately reviewed/tested before landing, not evidence the change is finished or correct; (3) this is scoped to `master` only, not `backend_upgrade` -- genuinely in-progress work on this repo is safer parked in the `django_picasa_dev` worktree than left dirty in this one.

**Don't default a long-running, reasonably-safe one-off command to `--dry-run`.** Found 2026-11-10: launched `retonemap_hdr_video_thumbnails --dry-run` (a pure thumbnail-file-only regenerate, already designed to leave box/kps/embedding/identity/validation completely untouched) purely out of habit, with no specific risk it was actually guarding against. It ran for 4.5+ hours (I/O-bound scanning every HDR video in the library) before a `picasa_api` restart killed it mid-stream with zero usable output -- the entire run was wasted, and the real (non-dry) version had to be launched from scratch afterward anyway. **Rule going forward: for a command that's already designed to be safe/reversible (in-place fixups, additive backfills, anything this file's own "prefer in-place fixups" convention already covers) and that will plausibly run for a long time, just run it for real (with `--yes` if it has an interactive confirmation) instead of scoping with `--dry-run` first.** A dry-run still earns its keep when the command is newly-written/unvalidated, touches something hard to reverse (deletes, bulk reassignment, anything outside a single derived artifact), or when the scope number itself is what's being asked for -- but "let's see how many before we commit" is not, by itself, enough reason to burn hours of a safe command's own runtime on a pass that produces nothing durable.

**Deploying a code change to `master` is not complete until the affected long-running process is actually restarted.** `/code` being bind-mounted means an edited `.py` file is visible on disk immediately, but Python processes only read a module's code once, at interpreter/import time -- a `celery` worker, `celery beat`, or `gunicorn` that was already running keeps executing the *old* code in memory indefinitely, with no error or warning, until it's restarted. This has caused a real, confirmed production incident: the `missing_since` grace-period fix (commit `967067f`, landed 2026-10-05 10:10 EDT) sat committed but not yet running for long enough that the exact race it fixed hit a real photo in that window, permanently deleting a human-reviewed `ImageFile`/`Face` row before the fix was ever live. **Rule going forward: any edit that touches code executed by `celery worker`, `celery beat`, or `gunicorn` must be followed by actually restarting whichever of those processes runs that code** (`docker compose restart picasa` for a full restart, or the narrower kill+relaunch-in-place approach documented elsewhere in this file when avoiding disrupting the other process mid-task) -- not just committing and moving on. A pure data-only or docs-only change doesn't need this, but when in doubt, restart.

## Open TODOs (quick index)

A consolidated, easy-to-find list of everything still outstanding across this file — added
2026-09-04 after having to re-derive this list from a full-file grep sweep instead of it living
in one place. **Keep this section current going forward: add new open items here directly, not
only buried in a session's own narrative further down.** Full detail/context for each item is in
the dated write-up elsewhere in this file (search for a distinctive word from the bullet).

**Open questions / follow-ups:**
- **Video face thumbnails are checked for a clear face (2026-12-23, audit H6) -- how it works and
  what's open.** `Face.video_geometry_status` (NULL = not checked yet; ok / fixed / unresolved /
  failed), logic in `face_manager/video_geometry.py`.
  - **Check:** det_10g finds a face scoring 0.5 or more, centred, in the 200px thumbnail. It runs
    at both input sizes (128 and 640): at 640 alone it misses many faces that fill the
    thumbnail, which made the first live sweep fail 31% of faces instead of about 10%.
  - **Fix:** search ±1.5 s for a frame where the *same subject* (box overlap) passes the check.
  - **Extraction** picks a clear frame when a face is first saved.
  - **The hourly re-encode sweep** checks every NULL-status video face before LVFace.
    `_set_face_box_and_thumbnail` resets the status, so anything re-boxed gets re-checked.
    **Check only since 2026-12-23** (`video_geometry.SWEEP_SEARCHES = False`): its moves were
    putting two groups from one moment on the same frame and box. A failing face is recorded
    `unresolved` without moving it; `remediate_video_face_geometry` still searches by hand.
  - **Measured 2026-12-22:**
    - About 10% of video faces fail the check, and they're weak frames, not misplaced boxes.
    - With the same-subject rule, about a quarter of those have a clear frame nearby (fixed). The
      rest are unresolved: back of a head or profile throughout. Unresolved is recorded and
      keeps LVFace, but isn't alerted.
  - **Only `failed`** (unreadable video, timeout, crash) raises an ApplicationError: one per video
    from extraction, plus a rolling summary from the sweep.
  - **Commands:** `remediate_video_face_geometry --list failed|unresolved` lists faces;
    `--recheck-status failed` retries them.
  - **Open:**
    - Unresolved, unnamed faces (many are junk) could become a frontend review queue -- not built.
    - Video faces duplicating each other in the same frame: prevented at extraction and cleaned
      up 2026-12-23 (`dedupe_video_face_copies` now matches same-frame overlapping copies; sets
      with conflicting names are left for a person).
    - **Re-pin every older video face (2026-12-23/24, apply stage 2027-01-01): compute stage
      running; apply stage built, backlog not yet applied.** Re-run extraction and reconcile
      onto the existing faces, keeping human decisions, instead of more one-off fixes. Faceless
      videos run last.
      - **Compute stage** (`VideoFaceExtractor.compute_video_face_data`): everything expensive,
        in one pass -- decode, detect, track, each track's best 2 frames redetected with
        insightface + facenet + LVFace-B embeddings, the clear-thumbnail check and the 200px
        thumbnail crop; a track with no clear frame gets a nearby search (its own span) for one,
        saved as an extra frame. No grouping, no Face changes. Runs inside `video_face_extraction`
        after new videos (`tasks._run_repin_compute`, queue = processed videos not at the current
        `FACE_DATA_VERSION`, with faces first, faceless last); off switch
        `settings.VIDEO_FACE_REPIN_COMPUTE`. Timeouts count toward `MAX_VIDEO_TIMEOUT_RETRIES`;
        a failure is saved as a failed-status file (so it isn't retried) plus an ApplicationError.
        Estimate ~1.4x real time = ~2 weeks at 12.5 h/day.
      - **Storage** (`face_manager/video_face_data.py`): one `.npz` per video named after its
        `content_hash`, `b3/<hash>.npz` (256 folders -- OpenDrive lists each folder separately
        every night, ~0.05 s each), under `settings.FACE_PIPELINE_DATA_ROOT` = `/face_pipeline` in
        the container = `/mnt/fast_storage/backups/picasa/face_pipeline` on the host. One copy,
        sent offsite by the host's 1:30am `rclone sync` of `/mnt/fast_storage/backups` (mirrors
        deletes, so a mistaken wipe reaches offsite the next night; worst case is redoing the
        compute -- no human decisions live there). Not under `media_files` (Apache serves that).
        No path stored: `VideoFile.face_data_version` (saved version) and
        `face_pipeline_version` (applied to the faces) only (`filepopulator.0041`/`0042`). Rows
        sharing a hash share the file. Each run re-queues rows whose file is missing (more than
        50 missing -> ApplicationError instead, no reset).
      - **Version tracking:** `FACE_DATA_VERSION` is bumped by hand (= full recompute).
        `test_compute_code_fingerprint_is_pinned` fails when the compute code changes: bump the
        version, or re-pin `PINNED_COMPUTE_CODE_FINGERPRINT` if the output can't change. Model
        files / library / ffmpeg versions are recorded in each file and in `environment.json`;
        a change raises one ApplicationError.
      - **Apply stage** (`face_manager/video_repin.py`, rules in its docstring; the user's calls
        2027-01-01): regroup the saved tracks as extraction does, match each existing face to at
        most one group (box overlap near its thumbnail time, else embedding), and per group:
        one label among its faces (a name + unassigned copies -> the name; ignore + unassigned ->
        ignore) -> keep one face with that label, delete the copies; two different labels (two
        names, a name and an ignore, two ignore kinds), or a name carried only by a box match
        whose embedding disagrees -> conflict -> unassigned, for review in the usual places (no
        new frontend screen); no face -> a new unassigned face. Faces no group matched are left
        as they are. Kept faces get the group's box/kps/timestamps/embeddings (insightface
        centroid; LVFace-B mean; S/L cleared) and thumbnail from the saved crop (nothing is
        decoded); unassigned ones get their suggestions cleared so the hourly classifier
        proposes someone. No undo snapshots (the user: the nightly DB backups cover it). One
        transaction per video with its faces locked; re-applying changes nothing.
        - **New videos use it** (2027-01-01): `_process_new_videos` calls
          `VideoFaceExtractor.extract_video` = compute + save + apply; the extraction task no
          longer loads the classifier (the hourly run classifies). The frontend's reprocess
          (`video_ids`) now reconciles instead of deleting the video's faces.
          `process_video()`/`_compute_candidate_groups()` etc. are the old path, still used by
          `redetect_sar_affected_videos`/`improve_video_face_thumbnails` and their tests --
          remove once the backlog is applied.
        - **Backlog:** `manage.py repin_video_faces [--video-ids ..] [--limit N] [--dry-run]`
          applies every computed, not-yet-applied video (`face_pipeline_version` tracks it).
          `settings.VIDEO_FACE_REPIN_APPLY` (off) makes the re-pin compute queue apply each video
          right after computing it -- turn on once a first batch has been checked.
        - Expected from the 2027-01-01 read-only run over the 5,614 computed videos with faces:
          13,788 groups named, 13,744 ignore, 4,318 unassigned, 1,332 conflicts (2,045 named
          faces back to unassigned, 20 of them verified), 11,643 new faces; 6,067 duplicate
          faces deleted; 6,328 old faces unmatched and left alone.
    - **Fixed 2026-12-23: extraction's union step chained different people together.** Two
      tracks joined if either model's clustering grouped them, but the union never checked that
      the tracks weren't on screen at the same time, so it chained through one-sample tracks
      (video 8165: Liam and Nathaniel in one group holding 65 of 70 tracks). `_union_merge_groups`
      now refuses a join when any track on one side overlaps any on the other in time, trying
      the closest joins first. Faces already extracted keep their old grouping until the re-pin.
- **Web workers stay light (2026-12-25, audit P7/R1).** Each gunicorn worker used to load the
  whole ML stack (~730 MB: torch, torchvision, sklearn, insightface) via `face_manager.tasks`
  imports, and gained thread pools sized to all 28 cores (56 threads at start, ~118 after a
  day; the oldest, busiest workers were the ones that ignored SIGTERM on graceful reloads).
  Now ~160 MB and 2 threads:
  - The web side queues tasks by name (`common.task_by_name.TaskByName`), never by importing
    `face_manager.tasks`. Don't add imports of `face_manager.tasks`, `face_extract_encode`,
    `assign_faces` etc. to anything the URL conf reaches; `api/tests/test_web_imports.py`
    fails if `api.urls` or the face_source video helpers load torch/sklearn/insightface.
    (Left as is: a collection face-floor change still imports `face_manager.tasks` lazily from
    `PhotoCollection.save()` -- rare, admin-only.)
  - `video_face_pipeline.py`'s heavy imports are lazy stand-ins (`common/lazy_import.py`), so
    the function source -- which the re-pin code fingerprint hashes -- didn't change.
  - `picasa/wsgi.py` caps OpenBLAS/OpenMP/MKL/OpenCV at 1 thread, for gunicorn only.
- **Re-encode retry cap (2026-12-25, audit G1).** The hourly re-encode retried faces whose
  image/video can't be read every hour forever (13 faces, ~20 failures a day each). Now
  `face_manager/reencode_backoff.py` counts failures in the cache; after 5 a face is skipped
  for 30 days and one ApplicationError per run lists who gave up and why. A missing source
  file doesn't count. The 7 image faces among the current 13 are validated tags on 3 photos
  that only fail *strict* PIL decoding -- a tolerant decode would recover them (audit G2,
  not built).
- **Log rotation (2026-12-25, audit L1): a daily Celery beat task, `common.rotate_logs`
  (1:45am), runs the container's `logrotate` over `LOG_DIR/*.log`** (`common/log_rotation.py`:
  copytruncate, past 100 MB, 8 gzipped copies, state in `LOG_DIR/.logrotate.state`). No host
  setup. Run as root, logrotate skips a config file it doesn't trust (not root-owned, or
  group/world-writable -- everything under `/code` is host-owned) and still exits 0, so the
  config is written to a root-only temp file each run and any `error:` line counts as a failure
  (ApplicationError). Also removed the warnings every Python process logged at startup, and
  halved the per-new-face debug lines.
- **Known duplicate videos are no longer re-hashed by every scan (2026-12-25, audit S11).**
  `add_videos_from_root_dir()` now skips a `DuplicateVideoFile` path whose file is still the
  original's size (a size change still goes through `create_video_file()` as a replacement).
  It used to re-hash all ~2,200 of them (a full MD5 each) every two hours.
- **Bulk face actions run inside the request (2026-12-25, frontend audit B2).**
  `PATCH /api/faces/bulk_operation/` used to put the job on an in-process queue for a daemon
  thread (`bulk_thread`/`background_bulk_processor`, now removed) and reply
  `{job_submitted: true}` at once: errors were swallowed, a gunicorn reload lost queued jobs,
  and an undo could reach the DB before the action it undid. Now `api/bulk_faces.py` does it in
  one transaction before replying: lock the rows (`SET LOCAL lock_timeout '10s'`, else 503),
  plan each face with the old per-face rules, write with plain UPDATEs grouped by identical
  change (only changed columns; no `Face.save()`), and reply
  `{operation, applied: [{id, before, after}], skipped: [{id, reason}]}` -- before/after hold
  only the columns that changed, for undo (H1, next). A face already in the action's end state
  is applied with no change; one the action doesn't fit (changed since the page loaded it, or
  deleted) is skipped. Optional `request_id`: a retry with the same id gets the cached reply
  (Redis, 10 min). About 0.1-0.25 s per 1,000 faces on prod (was ~13 ms per face).
  - Checked against the old code on 5,800 real prod faces (rolled back): identical except 16
    faces suggesting the same person in two slots -- declining now removes both (the old code
    removed one, so the face stayed in that person's queue). **2,129 prod faces have a person
    suggested twice** -- a classifier-side bug, not yet looked at.
  - Same change: `face_to_new_person`/`set_as_person_thumbnail` work on video faces (crop the
    face's video frame, or its own thumbnail if the video can't be read; AUDIT_FINDINGS M12);
    `face_to_new_person` refuses a blank, over-long or already-taken name (400 with `error`);
    the non-admin visibility check counts distinct faces (M4).
  - Only dev_facewire/facewires_frontend call `bulk_operation` (not PhotoVerify or
    net_slideshow). Tests: `api/tests/test_bulk_operation.py`.
- **Undo/redo of face actions: `PATCH /api/faces/restore/` (2026-12-26, frontend audit H1).**
  `bulk_operation` and `face_to_new_person` also return `undo_token`: a bundle signed with
  `django.core.signing` (salt `api.bulk_faces.undo`, compressed, bound to the user, refused
  after 24 h) holding each changed face's full `STATE_FIELDS` row before the change and the
  columns the change wrote. The frontend keeps it in the tab's in-memory undo history and sends
  it back as `{undo_tokens: [...oldest first], direction: 'undo'|'redo', request_id}`.
  `bulk_faces.restore_faces` locks the faces (same 10 s lock timeout / 503) and restores a face
  **only if its whole review state is still exactly what the change left (undo) or found
  (redo)** -- comparing every STATE_FIELDS column, not only the changed ones, so it won't, say,
  send a face back to Unassigned that PhotoVerify has verified since. Otherwise it's skipped:
  `changed_since`, `not_found`, or `person_gone` (the state to restore names a deleted person --
  the FKs move a deleted person's faces to Unassigned, so a bundle can outlive its person). A
  face already in the target state is applied with no change. Restored values differ face by
  face, so they're written with one `UPDATE ... FROM (VALUES ...)` per column set (500 rows a
  statement), not per face. Several bundles in one request (send to a new person = the
  `face_to_new_person` bundle + the bulk one) apply in one transaction, newest first for undo.
  Bad/expired bundle -> 400 `{error}`, someone else's -> 403, faces outside a non-admin's
  collections -> 403 (re-checked at restore time).
  - This replaced the frontend firing a different action as the "reverse", which damaged
    faces (send to ignore undone by a hard ignore, confirm by "remove from person") --
    `api/tests/test_undo_reversals.py` was the proof and now passes; the broader tests are in
    `api/tests/test_face_undo.py` (no `subTest` there: a subTest failure can't be pickled back
    from a `--parallel` worker, which crashes the run and leaves the test DB behind).
  - No migration; no server-side storage. Signing uses `SECRET_KEY`, so rotating it voids
    any open tab's undo history (harmless - undo just says the bundle isn't valid).
  - Since 2026-12-29 (with the merge, below): a `face_to_new_person` bundle carries
    `new_person`; undoing it hides that person (`remove_after`) once they have no faces or
    suggestions left, so `api.remove_hidden_people` deletes them a day later and the name is
    free (the reply lists them in `hidden_people`); redo unhides them first, refused (409) if
    someone has taken the name. `restore` refuses a merge bundle (that's `/people/undo_merge/`).
- **Held deletions are confirmed from the frontend's bell (2026-12-28, frontend audit F1).** The
  removal-pass guard (`filepopulator/removal_guard.py`) holds off on deleting rows when a root is
  missing/empty, when more than half of a root vanishes, or when `REMOVAL_CONFIRM_COUNT` (500)+
  files go missing in one pass, and raises a `filepopulator.removal_guard.mass_missing` /
  `.root_unavailable` `ApplicationError`. A mass_missing alert waits for two passes in a row
  (2026-12-24: a folder moved while a scan ran looked like 815 photos vanishing for one pass) and
  is dismissed once a later pass no longer sees it; since 2026-12-28 a root_unavailable alert is
  dismissed once the root is usable again.
  - **Confirming:** `filepopulator/removal_confirm.py`, shared by the bell's "Review deletion"
    dialog and `manage.py confirm_removed_files --root '<folder>'` (report only; `--yes` deletes;
    a whole root also needs `--whole-root`; container paths: `/photos`, `/lewis_parents`,
    `/videos/...`). Only DB rows go, plus the app's own thumbnails/face crops/transcodes/face data
    (`ImageFile`/`VideoFile`/`Face.delete()`); the library mounts are read-only in the container.
  - **Endpoints** on `ApplicationErrorViewSet`, admin (`is_staff`) only:
    `GET <id>/removal_report/?folder=` (photos, videos, faces, tagged faces and whose, subfolders,
    sample paths, unreadable count, a `fingerprint` of exactly which rows, `whole_root` reason,
    `confirm` = what it takes, `job`); `POST <id>/confirm_removal/ {folder, fingerprint,
    confirm_root?, confirm_count?}` -> 202 and a Celery task (`filepopulator.confirm_removed_files`);
    `GET <id>/removal_status/` (still answers after the alert is dismissed). The folder must be the
    alert's root or inside it. A changed fingerprint is a 409 with the new report.
  - **No schema change.** Which root an alert is about (`alert_root()`, also the alert list's
    `held_root` field) comes from the same text the guard already uses to find its own alerts
    (`mass_missing_alert_key()`/`root_alert_key()` in removal_guard.py) -- keep those keys if the
    messages are reworded; `AlertRootTests` fails otherwise.
  - **The deletion** holds both scan advisory locks (so a scan can't be part-way through
    re-pointing moved files - the old command didn't, and could have deleted rows a move was about
    to re-point), re-checks the fingerprint, and re-checks each file right before its row goes
    (one that's back is kept). If a scan holds the locks it re-queues itself every minute for up to
    6 hours. Progress lives in the cache (`removal_confirm.job.<alert id>`); a job with no progress
    for 30 minutes counts as dead. When nothing under the root is missing any more, its alerts are
    dismissed. A failure logs a `filepopulator.removal_confirm` alert.
  - **Whole root** (root missing/empty, or more than `REMOVAL_BLOCK_FRACTION` of its photos or
    videos, `whole_root_reason()`): the app needs the root's path and the file count typed, and
    only allows it 24h (`WHOLE_ROOT_WAIT`) after the oldest open *whole-root* alert for that root
    (root_unavailable, or a mass_missing whose message has `BAD_DISK_WORDING`) - an older,
    smaller alert doesn't start the clock, and one with no such alert can't be confirmed in the
    app at all. Per the user: harder to delete a full root, since that's usually a disk that
    didn't mount.
  - Tests: `filepopulator/tests/test_removal_confirm.py`, `api/tests/test_held_removals.py`.
- **Merging people in one request (2026-12-29, frontend audit H3/M9).** `api/person_merge.py`
  (module docstring has the rules): `POST /api/people/<source>/merge/ {target_id, request_id?}`,
  `POST /api/people/undo_merge/ {undo_token, request_id?}`, `GET /api/people/<source>/merge_preview/`
  (`{faces, verified, suggestions, rejections}`); `is_staff` only. The frontend used to do it
  with one `assign_face_to_person` per face, for the first 2,000 only, un-verifying each and
  leaving suggestions and the empty source behind.
  - One transaction, faces locked like the bulk actions (10 s, else 503), found with three
    separate queries (declared / any suggestion slot / `rejected_fields @>`; an OR would scan the
    table). Declared faces move and keep `validated` (cluster group cleared); suggestions move in
    their slot, still suggestions; "not the source" becomes "not the target" except on a face
    that ends up the target's; the target isn't suggested where they're declared or ruled out;
    faces not naming the source aren't touched. The target keeps their own details.
  - **`Person.remove_after`** (migration 0031, nullable): the source is hidden, not deleted, so
    the merge can be undone. `Person.objects.active()` leaves hidden people out of the people
    lists (frontend, names-only, mobile), the timeline, windowed classification and the
    classifier's candidates; `bulk_operation`/`assign_face_to_person` refuse a hidden person
    (409 `HIDDEN_PERSON_MESSAGE`); a hidden person's name is free (rename, new person). Celery
    beat `remove_hidden_people` (hourly at :25, task `api.remove_hidden_people`) deletes people
    25 h after hiding (the undo window + 1 h): it drops their stray suggestions first (the FK
    would otherwise make them suggestions of Unassigned), and puts back - with an alert - anyone
    who has faces declared to them after all.
  - Undo = the bulk_faces bundle format with `kind: 'merge'`; brings the source back (refused if
    someone has their name, or they're deleted), then the usual whole-state compare-and-restore.
    The token is ~35 bytes per changed face (1.7 MB for the biggest person), so `undo_merge` uses
    `LargeJSONParser` (64 MB cap): DRF 3.18's JSONParser reads `request.body`, which enforces
    `DATA_UPLOAD_MAX_MEMORY_SIZE` (2.5 MB).
  - The classifier's 3-day embedding cache: a merge marks both people in
    `face_manager/gallery_changes.py` (Redis key `face_manager.galleries_changed`), and
    `assign_faces.load_encodings` rebuilds marked people's cached galleries (and drops people no
    longer likely) on its next run, clearing only marks older than its read.
  - Prod, rolled back (2026-12-29): the biggest person (33,120 faces + 14,887 suggestions,
    49,699 faces changed) merges in ~15-20 s and undoes in ~17 s, every face back exactly.
  - Deploy needs: `migrate` (0031), gunicorn HUP, Celery worker restart (new task) **and a beat
    restart** (new schedule entry). Tests: `api/tests/test_person_merge.py`,
    `face_manager/tests/test_merge_classifier_cache.py`.
- **Suggestion slots left over from a face's previous run (2026-12-29, frontend audit B3).**
  `classify_unassigned()`'s "some candidates pass" branch wrote only as many `poss_identN` slots
  as passed and never cleared the rest, unlike `_populate_next_best_guesses()` ("nobody passes").
  A face first classified `[.ignore, Bob, Carol, ...]` and later accepted for Bob alone became
  `[Bob, Bob, Carol, ...]`: 2,425 prod faces had one person in two slots (growing ~75 a day),
  and the old copies were stale guesses besides. The "every candidate rejected" branch had the
  same gap (it left ruled-out people behind `.ignore`). Both now clear the slots they don't fill.
  No cleanup was run: the weekly full re-classify (`classify_unlabeled_all_weekly`, Mon 01:04)
  rewrites every unassigned face's slots. Tests: `test_classification.py`
  `AcceptedMatchClearsLeftoverSlotsTests`. Needs a Celery worker restart.
- **Geocoding's cheap distance box was too narrow east-west (2026-12-29, frontend audit B1).**
  `find_nearest_metro`, `find_nearest_named_place` and `_find_nearby_precise_geocode` skipped
  places by `abs(dlon) > radius_km / 111`, but a degree of longitude is `111*cos(lat)` km, so
  places due east/west in the outer quarter to third of a radius (US/Europe latitudes) were
  dropped before their real distance was checked. Now `_surely_farther_than()`: the longitude
  allowance uses the most poleward latitude the circle reaches, plus 10%, and handles the
  ±180 meridian. **Existing `GeocodeCache` rows were not recomputed** (the backfill only does
  new coordinates). A read-only prod check found 979 of 21,996 cached coordinates (3,365
  photos) would get a different `nearest_metro_name`, 432 of them going from none to a city
  (243 to Provo); 91 of the 979 are hand-corrected (`metro_override`) and 187 validated as-is,
  which a recompute should skip. The user decided (2026-12-30) not to recompute. Tests:
  `test_geocoding.py` `EastWestSearchBoxTests`. Needs gunicorn HUP + Celery worker restart.
- **Person edits (2026-12-29, frontend audit L24/L26).** `rename` checks the name
  case-insensitively, like `face_to_new_person` (changing the case of your own name is fine),
  and `rename`/`set_birth_date`/`toggle_further_unlikely` clear the 25 s people-list cache on
  commit (`person_merge.clear_person_list_cache`), as a merge does.
- **Rotation Review commits can be undone (2026-12-31, frontend Undo/Redo).**
  `rotation_review/bulk_action/` now returns `undo_token` (signed, salt
  `api.rotation_review.undo`, a day old at most: each changed image's
  `ROTATION_REVIEW_FIELDS` before and after) and takes `request_id`;
  `PATCH rotation_review/restore/ {undo_token, direction}` puts an image back only if it's still
  as the commit left it (undo) or found it (redo), else `skipped` (`changed_since`/`not_found`).
  - **New column `ImageFile.rotation_applied_degrees`** (migration 0043, filled from the confirmed
    angle for every already-corrected image): which rotation the image's faces (box, kps,
    thumbnails) and `thumbnail_small` are in. `rotation_correction_applied` is kept equal to
    "that is not None". `face_rotation_target_degrees` is where they should be (the confirmed
    angle snapped, or None); `face_rotation_pending` = the two differ; `face_rotation_pending_q()`
    finds candidates (inexact for an off-quarter confirmed angle; the property decides).
  - `face_manager/rotation_correction.py` now moves faces from wherever they are to wherever they
    should be (`rotation_between`; quarter turns compose exactly): into a correction, back out
    (an undo, or a dismiss after one), or between two. Going back out doesn't clear `isProcessed`.
    Faces and the record of where they are commit in one transaction (they didn't before: a
    failure between would have moved them twice). Under the image's lock it re-reads and goes
    again if a confirm/undo landed mid-move (`MAX_PASSES_PER_IMAGE`); a locked image is returned
    as `busy`, and the on-demand task retries those every 10 s, 30 times.
  - **The face scan takes the same per-image lock** (`filepopulator.models.
    image_rotation_lock_name`, in `face_extract_encode._hold_image_rotation_lock`), re-reads the
    image's rotation (the list was loaded when the run started), and skips an image whose faces
    are pending - detecting then would match new detections against faces in the other rotation.
  - The bulk action refuses only a confirm that's finished (confirmed, faces moved there); an
    undone image can be committed again at once. Dispatch of the job is on commit, for images
    left pending. (A box that ran past the photo's edge used to be trimmed there by a
    correction and come back trimmed; no longer, see the next entry.) A rolled-back prod check of
    75 photos / 957 faces: every face back after undo + redo except that trimmed case; ~0.12 s
    per photo.
  - Tests: `api/tests/test_rotation_undo.py`, `face_manager/tests/test_rotation_undo.py`.
    Deploy: migrate, gunicorn HUP, Celery worker restart.
- **Face boxes aren't cut at the photo's edge (2027-01-01, dev_facewire AUDIT.md F3/M13/L28,
  user's call).** A photo face's box is what the detector found, on every side. It used to be
  cut at the left/top (`Face.save()` refused a negative value there), so every face running off
  those edges lost part of its box (on prod, at least 2,821 boxes at 0 have a landmark past that
  edge); a rotation correction cut whatever overhang a turn moved onto the left/top, and an undo
  brought it back cut; and the face scan clamped all four sides of a face it found again, so a
  confirmed rotation's rescan re-cut them. Boxes already cut stay cut until the scan re-detects
  their photo.
  - **`Face.save()`** (photo faces): the box may run past any edge but must reach the photo
    (`face_manager.models.box_overlaps_photo`: edges are pixel positions, so a box that passes
    still passes after any quarter turn - `test_uncut_boxes.py` checks every small box). Checked
    when a save inserts the face or names a box column in `update_fields` (the face scan, the
    correction), **not on a plain `save()` of an existing face** - that's how review actions save
    (`associate_person`), and one prod face (1080319, `.ignore`) has a box entirely below its
    photo. **Video faces keep the old rule** (nothing negative, no size check): 1,329 video boxes
    on prod run past `VideoFile.width/height`, which they aren't measured in.
  - `rotation_correction.apply_rotation_correction` doesn't clamp, and sets the image's new
    width/height *before* moving its faces (their boxes are checked against it).
  - Face scan: `add_new_face`, `update_existing_face_to_insightface` and
    `update_list_of_no_matching_detects` store the box as found; `relative_size` is the whole
    face's. **`update_list_of_no_matching_detects`'s "measured in the swapped frame" delete
    (M13)** used to fire when a box didn't fit inside the photo but fit the swapped frame - true
    of a real face cut off by the right/bottom edge of a portrait photo (270 faces on prod, 20
    named; none deleted yet). Now only when the box's centre, and its landmarks' centre if it has
    landmarks, are outside the photo and inside the swapped frame: 4 faces on prod, none named.
  - **Rotation Review dispatch (L28):** if `correct_image_rotation_ids_task.delay` (or the lookup
    before it) fails once a commit/undo is saved - Redis down - it's logged and left to the
    hourly sweep (`face_manager.correct_image_rotation`, which has never had to catch one since
    2026-11-06; keep it, it's the recourse for this and for a worker dying mid-job, since tasks
    aren't acks_late). It used to turn the saved change into a 500, and the client's retry got
    no undo token.
  - Checked on prod (rolled back, 2027-01-01): 97 corrected photos (every one with a face past an
    edge, plus 60 random) undone and redone, all 296 faces back exactly (38 of them past an edge
    while undone), median 0.115 s per photo; the new stale rule on all 275 faces any version of
    it flags: 4 deleted, none changed; stored vs decoded size on 250 random photos with faces: 0
    mismatches. **The check's rolled-back deletes wrote 4 "Deleting Face ..." lines to prod's
    `picasa_important.log` at 11:07:07-09 (faces 1080319, 1484019, 1496992, 1503795) - those
    faces were not deleted.**
  - Tests: `face_manager/tests/test_uncut_boxes.py` (incl. the real detector on a photo cropped
    so its face runs off the left edge), the edge classes in `test_face_extraction.py`,
    `api/tests/test_rotation_undo.py`'s `Dispatch*` classes.
- **Session status snapshot (2026-11-09/10) -- several threads in progress at once, noted here so
  they're not lost.** Search "box clamping without kps consistency" and "centroid check, not
  per-point" for the full write-ups behind the constraint-related items below.
  - **Image kps backfill (`backfill_verified_kps --lvface-sizes=B`) still running** (~14,162
    image faces still missing kps as of 2026-11-10). **Needs a recheck now that
    `face_kps_within_box_margin` has been redesigned** (centroid + edge-relaxation + 20% margin,
    far looser than the original per-point 25% design) -- an earlier investigation into this same
    backlog found ~74% of a sample "genuinely dead" (no detectable face anywhere near the stored
    box, even via crop-redetect) under the OLD constraint; some of that population may actually
    recover under the new one and just hasn't been retried since the fix landed. Worth a fresh
    sample-based check before assuming the dead-tail percentage still holds.
  - **DONE (2026-11-10): the kps-missing and LVFace-B-missing populations are now backfilled in
    one joined pass, not two separate campaigns.** `backfill_verified_kps.py`'s trigger query
    previously only selected an image if it had a kps-missing face -- the much larger,
    separate population (**205,375 image faces that already have kps but were never given
    LVFace-B**, older than the LVFace-B feature itself) was never touched at all, which is
    exactly why LVFace-B image coverage (72.6%) had been lagging far behind kps coverage
    (98.2%) despite the same job running. Fixed by broadening the trigger to also select on any
    requested LVFace size being missing, plus a new `_save_lvface_only()` fast path that
    computes the embedding directly from a face's already-trusted `kps` -- skipping
    detection/IOU-matching entirely for faces that don't need it. A mixed image (one kps-missing
    face, one LVFace-only face) now resolves both in a single pass. Tested (5 new dedicated
    tests plus the existing 44-test class, all passing), merged to `master`, and the live
    production job (PID 3965147, started 16:16 with the old code) was killed and relaunched
    (PID 3995621, 21:29) with the identical flags so it actually picks up the new logic --
    confirmed via its own first log line: trigger population jumped from the old kps-only scope
    to **53,921 images** to process. Live coverage as of 2026-11-10 (pre-relaunch baseline, not
    yet re-measured post-relaunch): overall 74.1% (617,622/833,234), image 72.6%, video 96.0%
    (essentially done on the video side already).
  - **Orientation classifier training** (`train_rotation_classifier`) still running in 90-minute
    bursts, needs continued relaunching as each one finishes. val_acc progression so far: 0.75
    (run3) -> 0.84 (run4).
  - **Orientation validation via face landmarks** (`rotation_audit.py`'s scheduled task) running
    normally. **Correction (2026-11-10): human review IS actively happening**, contradicting an
    earlier note here that claimed zero reviews -- that note was stale (true only briefly right
    after the 2026-11-06 deploy triggered a full backlog re-scan, before anyone had gotten to it
    yet). Live `rotation_scan_state` counts as of 2026-11-10: 10 `confirmed`, 86
    `dismissed_not_rotated`, 4,628 `flagged` (still awaiting review), 269,623 `not_scanned`.
  - **DONE (2026-12-20): self-healing celery worker supervisor is live.** The 2026-12-20
    `docker compose up -d --force-recreate` (for the localhost port binds and log caps) picked
    up the current `startup.sh`, so the worker now runs under `dockerize/supervise_celery_worker.py`
    and `common.check_schema_freshness`'s WorkerShutdown gets relaunched automatically.
    Practical upshot for deploys: a warm `kill -TERM <celery worker main pid>` is now enough to
    restart the worker onto new code -- the supervisor relaunches it ~5s after it exits (note
    the 5-restarts-in-10-minutes cap). The supervisor's own command line contains
    `celery -A picasa worker`, so don't mistake it for a stale worker when checking `ps` start
    times after a restart.
  - **Error-to-video linking feature (tie `ApplicationError` rows to their source `VideoFile`,
    human-dismiss-with-resolution-status design) -- fully designed through several rounds of user
    feedback this session, never explicitly approved to build.** No schema change made yet,
    per this file's own "plan before schema changes, wait for yes" standing rule.
  - **Retry-cap safety net for image face_extraction, proposed but not built.** Mirrors
    `VideoFile`'s `face_extraction_failed`/timeout-count pattern -- came up when 2 images were
    found permanently stuck (hourly retried forever, zero chance of success). That SPECIFIC root
    cause got fixed directly (the constraint redesign above), but the general gap -- nothing caps
    retries for any *future* stuck image, for a different reason -- remains open.
- **Flagged (2026-11-06), not yet needed: the rotation-review ML classifier (`ImageFile.
  RotationSignalSource.ML_CLASSIFIER`, planned as a second signal source alongside the current
  landmark-geometry one -- see `face_manager/rotation_audit.py`/`rotation_geometry.py`) must NOT
  share the same auto-invalidation mechanism as the landmark path once it's built.** The current
  `rotation_scan_logic_hash` (`ImageFile`, sha256 of `rotation_audit.py` + `rotation_geometry.py`
  source) is correct for the landmark path specifically because that scan is cheap pure geometry
  on already-stored kps -- re-running the WHOLE backlog on every unrelated code edit costs nothing
  real. A model-based classifier is genuinely expensive (real inference per image), so the same
  "any source-line change anywhere re-triggers everyone" behavior would be wrong for it -- editing
  something unrelated in the same file would force a full, costly re-run. Needs its own, separately
  -tracked staleness field (e.g. a model/weights-version hash distinct from the landmark hash) so
  the two signal sources invalidate independently -- not scoped or built, since the classifier
  itself doesn't exist yet.
- **Reported (2026-11-05), not yet investigated: HDR video-face thumbnails look washed out again
  (face 1146073, flagged by the user).** Possibly a regression of an HDR tone-mapping fix from an
  earlier session (the user recalled something about 12-bit vs. 10-bit handling) -- not yet
  located in this file's own history, not reproduced, not root-caused. Check this specific face's
  source video's color/bit-depth metadata (`ffprobe`) and compare against whatever HDR handling
  `extract_frame_near_timestamp()`/the thumbnail pipeline currently has before assuming anything.
- **Three backfill/remediation jobs running concurrently (2026-11-03) -- see "session status
  snapshot" write-up (search "WIP backfill_verified_kps edit") for the full picture, including
  live progress numbers.** Two `backfill_verified_kps --lvface-sizes=B --shard-index {0,1}
  --total-shards 2` shards (general population, no `--person-ids`) and one
  `remediate_video_face_geometry`. **Real risk flagged, not yet fixed**: the two image-backfill
  shards are currently running WITHOUT the `--max-faces-per-image`/`--max-image-pixels`/
  `--max-aspect-ratio` safety caps that guard a real, confirmed-unrecoverable hang (2026-10-27) --
  worth relaunching with those caps restored. All three write to an attached pty, not a log file
  -- check progress via direct DB queries, not log tailing. **Also outstanding**: a live,
  uncommitted WIP edit to `backfill_verified_kps.py`'s trigger filter (broadens it from
  "faces with a real encoding" to "any face missing kps") sits only in an auto-generated backup
  commit, not yet reviewed/tested/merged -- don't assume it's finished or correct without
  re-checking. Generalizing the resume-commands into something more durable than re-typing a long
  `docker exec -d` line is also flagged as wanted but not designed.
- **DONE (2026-12-03): pgvector/halfvec cutover is fully live in production -- the 4 embedding
  columns are now halfvec-typed under their ORIGINAL names, not a separate `_hv` mirror.** The
  originally-planned phases 5-8 (verify, migrate `assign_faces.py`'s reads to a mirror field,
  bake-in, drop the old columns) were superseded by a simpler approach the user proposed directly:
  rather than migrating every read/write site to prefer a second field, `ALTER TABLE ... RENAME
  COLUMN` swapped column identity instead -- the already-fully-backfilled `_hv` column was renamed
  into the field's own live name, and the old float32 column was renamed aside to `_f32_legacy`
  (kept, not dropped -- an in-database safety net during bake-in). Since the column *name* never
  changed, every one of this codebase's existing read/write call sites needed zero changes -- this
  is what makes it safe: there's no longer any risk of a new halfvec-only face being silently
  excluded from classification eligibility by a stale mirror-field check (the exact risk that
  originally blocked just turning off the float32 dual-write). See migration
  `face_manager/migrations/0027_pgvector_halfvec_cutover.py` (a `SeparateDatabaseAndState` wrapping
  plain `RunSQL` renames, so Django's own migration state matches what `makemigrations` would have
  generated while the actual SQL run is a pure, instant, non-rewriting rename) and commit `b2e900b`
  for the full write-up of what changed and why. Deployed same day: migration applied live,
  gunicorn/celery both restarted to pick up the new code, verified healthy (zero new
  `ApplicationError` entries since the restart, `check_schema_freshness()` clean, a live query
  against the renamed column returns the correct type/count). **DONE (2026-12-23): the 4
  `_f32_legacy` columns were dropped** (migration `face_manager.0030`), after a 20-day bake-in.
  Checked first:
  - nothing read them (code, API, admin, scripts, client repos);
  - no DB object depended on them;
  - the only values held only there were 2,668 embeddings deliberately cleared from
    confirmed-ignore faces.

  They held about 2.4 GB of the 5.7 GB face table; `picasa_db_2026-12-23.tar.zst` and earlier
  backups still contain them. The disk space only comes back when the table is rewritten (the
  monthly vacuum swap, or `VACUUM FULL`). LVFace-S/L are still stuck flat (~5% coverage,
  nothing actively populating them beyond one-off investigation work) -- not blocking, unaffected
  by this cutover either way.
- **LVFace-B threshold re-validated at scale (2026-11-10), and the earlier "<0.4% FPR" figure
  does not hold once measured realistically -- HOW to integrate it into the live
  `classify_unassigned()` pipeline is still a genuinely open, unmade decision.** Re-ran the
  2026-10-31 leave-one-out methodology at current scale (461 validated galleries, size
  10-25,984, vs. 152 before; 1,500-face negative sample drawn from the 187,022 confirmed-
  `.ignore`/`.realignore` faces that now have LVFace-B). Gallery-size bucketing still isn't
  needed -- TPR is consistent (96-98%) across every size bucket at threshold=0.30. But FPR,
  measured as "does this junk face clear the bar against ANY of the 461 galleries" (the real
  production exposure for a single global threshold, not one gallery in isolation), is far
  worse than the earlier figure: at threshold=0.30, **TPR 97.3%, FPR 10.5%** (vs. the earlier
  "<0.4%", almost certainly measured per-gallery rather than max-over-all-competing-galleries).
  Tightening the threshold trades TPR away fairly linearly with no clean elbow (0.40 -> TPR
  94.7%/FPR 6.5%; 0.45 -> TPR 92.0%/FPR 5.7%) -- getting FPR down near insightface's own
  0.03-0.4% range will likely need a second signal (margin-above-threshold, a det_score floor --
  the same combo that fixed insightface's magnet-gallery false-positive problem on 2026-09-21),
  not a bare cosine cutoff alone. **Confirmed the halfvec mirror (`face_encoding_lvface_b_hv`)
  gives functionally identical results to the float32 field** (TPR 97.30% vs 97.34%, FPR 10.47%
  vs 10.53% at threshold=0.30) -- the dual-write/pgvector migration's precision tradeoff holds up
  under this real workload too. Validation script committed: `scratch_validate_lvface_threshold.py`.
  See the 2026-11-03 "session status snapshot" entry for the integration options already
  considered (replace insightface entirely / require agreement between both / use as a secondary
  gate) and current coverage numbers.

  **Margin-gate sweep (same day, `scratch_validate_lvface_threshold_margin.py`): det_score floor
  is nearly a no-op (nothing in this DB has `det_score < 0.5`, confirmed 2026-09-21); margin
  (own-person p99 minus best-OTHER-person p99) is the real lever, but with a low ceiling.** Best
  cut/cost ratio sits around margin=0.08 (cuts ~1.8x more FPR than TPR given up). At
  threshold=0.30: margin=0.00 -> TPR 96.1%/FPR 10.1%; margin=0.08 -> TPR 93.8%/FPR 7.0%;
  margin=0.18 -> TPR 88.2%/FPR 3.9% (floor -- further margin barely moves FPR past this point).
  Margin-gating alone does not get LVFace-B anywhere near insightface's own 0.03-0.4% FPR range.

  **Agreement-gating test (same day, `scratch_validate_lvface_agreement.py` +
  `scratch_validate_lvface_agreement_negatives.py`): real, but modest, FPR improvement -- capped
  by how correlated the two embedding spaces actually are.** Positive side (461 people, paired
  leave-one-out insightface+LVFace-B scores on the SAME real confirmed faces): correlation 0.892.
  AND-gating (both must pass) costs 2-2.7pp of real TPR vs. LVFace-B alone (e.g. at
  LV-thresh=0.26/IF-thresh=0.40: AND=96.6% vs. LV-alone~97%); OR-gating only recovers ~1.2-1.4pp
  extra TPR over LVFace-B alone. **Negative side could NOT be tested with stored data** (confirmed
  2026-11-10: insightface's `face_encoding_512` is already cleared for every confirmed-ignore
  face via `clear_confirmed_ignore_face_encodings()` -- see the TODO right below) --
  worked around by freshly re-encoding insightface via the SAME kps-replay mechanism
  `FaceExtractor.reencode_missing_faces()` already uses in production (`rec_model.get(img,
  insightface.app.common.Face(kps=kps_arr))`), entirely read-only/in-memory, for a bounded
  500-face sample. Real result at threshold=0.30/0.40: LV-alone FPR 11.0%, insightface-alone
  (bare threshold, NOT the production margin/det_score-gated version -- not apples-to-apples with
  the "<0.4%" figure elsewhere in this file) FPR 10.6%, **AND-gate FPR 8.2%** -- a real ~20-25%
  relative cut, consistent across every threshold tested (0.22/0.26/0.30/0.35), but capped by a
  0.837 correlation between the two signals even on junk faces -- they largely agree on the same
  hard/ambiguous cases, so agreement-gating is a real but non-dramatic win, not a free lunch.

  **The tiered-confidence design was simulated end-to-end (2026-11-10, `scratch_validate_
  lvface_tiered.py`) and the result is a clean negative: a raw-score "closeness" medium tier is
  a losing trade at every width tested, with a cleaner (n=2,000 negatives, Wilson 95% CIs,
  cached raw scores for free re-sweeping) FPR estimate than the earlier "muddy" 500-face one.**
  At LV_thresh=0.30/IF_thresh=0.40, the plain AND-gate baseline is TPR 96.47% [96.1-96.8%], FPR
  6.40% [5.4-7.6%]. Sweeping the medium tier's "how close counts" cutoff from 0.002 (barely any
  slack) up to 0.12: the TPR-recovered-per-FPR-added ratio never exceeds ~0.32 (best at
  shortfall=0.03: +0.51pp TPR for +1.60pp FPR) and is as low as 0.16-0.24 at the tightest
  cutoffs tested -- there's no sweet spot, tight or loose, where rescuing "close" near-misses is
  a good trade. Likely cause: near-threshold negatives are nearly as dense as near-threshold
  positives (consistent with the margin-sweep finding above that negatives cluster close to
  threshold too, not cleanly separated from it) -- rescuing "close" on raw score pulls in almost
  as much junk as real matches, even at a 0.002 cutoff. **The plain AND-gate remains the best
  operating point found across every experiment run today** (margin-gating, agreement-gating,
  tiered) -- better than LVFace-B alone (TPR 97.3%/FPR 9.8%) or OR-gating (TPR 97.5%/FPR 11.7%).
  Untested, and a plausible next step if tiering is still wanted: a MARGIN-based "close"
  (relative to each query's own best-competitor gap, the stronger lever from the margin sweep)
  rather than a raw-threshold-shortfall "close" -- this specific negative result only rules out
  the literal raw-score interpretation, not every possible tiered design.

  **Status: investigation only, nothing built or integrated.** Given today's results, AND-gating
  looks like the strongest candidate so far; the actual integration decision (replace / AND-gate
  / a margin-based tiered variant) is still the user's to make -- do not implement any change to
  `classify_unassigned()`/`assign_faces.py` until that decision is made.
- **TODO, deliberately deferred: clear LVFace-B encodings for confirmed-`.ignore`/`.realignore`
  faces, mirroring `clear_confirmed_ignore_face_encodings()`'s existing insightface-only
  behavior.** Currently LVFace-B is NOT cleared for confirmed-ignore faces at all (confirmed
  2026-11-10: insightface's `face_encoding_512` is correctly 0% populated there, but LVFace-B
  sits at 65.8%/187,008 and climbing as the joined kps+LVFace backfill works through them) --
  a real, growing gap against the established "don't keep embeddings for confirmed-junk faces"
  policy. **Deliberately NOT fixed yet, per explicit instruction**: this exact population is the
  negative-pool test data the threshold-design work above depends on -- clearing it out now
  would remove the only large, real "confirmed not a match" sample available for tuning LVFace-B
  thresholds/margins. Revisit once the LVFace-B threshold/integration decision above is actually
  settled and the migration (if any) is live.
- **PhotoVerify 429 investigation -- real findings, not yet resolved.** See the 2026-11-03
  "session status snapshot" entry (search "PhotoVerify 429"). Backend throttle logic confirmed
  correct; root cause looks like an intermittent client-side bug (PhotoVerify sometimes doesn't
  attach its own Authorization header, not a backend problem) -- needs reporting to whoever owns
  that mobile client. TEMP diagnostic logging is still live in production (`api/views.py`'s
  `KeyedImageView.get_throttles()`) and verbose -- remove once actually closed out.
- **Orientation-detection signal (2026-11-03) -- validated real and cheap (free landmark-angle
  geometry on already-stored `Face.kps`, no new ML model), not built.** See the dated write-up
  (search "a cheap (no new ML model) orientation-detection signal") for the validation numbers and
  real limits. Would need a new read-only audit management command; not scoped.
- No automated "did last night's backup actually run" freshness check exists — the current
  restore-testing only validates a backup file once it's promoted into weekly retention, which
  says nothing about a night the backup silently never ran at all (this has already happened
  once, caught only because the user happened to notice a file hadn't shrunk).
- A looser classification threshold specifically for faces with `.ignore` already in their reject
  list was brainstormed but never validated or built.
- **On-demand retry workflow for failed IMAGES, mirroring the video one -- scoped but not built
  (2026-10-22).** The video version (`VideoFaceExtractionViewSet`, `/api/video_face_extraction/`
  -- list currently-failed videos + retry specific/all via Celery) was built and deployed the
  same day; the user asked for the image equivalent and explicitly said to park it as a TODO
  rather than build it immediately, after a real design wrinkle surfaced: unlike video, there
  are two distinct "failed image" populations needing different retry mechanics, not one.
  (1) `ImageFile.image_load_failed=True` (a row exists, but can't currently be decoded) --
  the direct video analog, EXCEPT that this flag can be set by two different code paths with
  different implications: `face_extract_encode.py`'s decode-failure branch (face extraction
  couldn't open it) vs. `filepopulator/scripts.py`'s ingestion-time re-scan (a previously-good
  photo that's since become unreadable on disk) -- the second path never touches `isProcessed`
  at all, so a retry that only resets `isProcessed=False` and re-queues into
  `find_and_encode_faces()` would silently no-op for that case; a real retry needs to re-attempt
  the actual decode/save path, not just re-queue face extraction. (2) `FailedImageFile` rows --
  files that never became an `ImageFile` at all (ingestion itself failed) -- retrying these means
  re-running ingestion against a bare file path, not an id on an existing row, a meaningfully
  different shape than either of the above. **Also found while scoping this**: the decode-failure
  except block in `face_extract_encode.py` (~line 260) does NOT call `log_error()` -- a real gap
  against the same-day "errors must bubble to ApplicationError" standing rule, worth fixing
  whenever this TODO is picked up (or sooner, independently).
- The ~8 real multi-hour digitized-tape videos (2000.mpg, Christine Funeral.mpg, etc., up to
  ~2.75hrs each) that hit `PER_VIDEO_TIMEOUT_SECONDS` (30min) during face extraction and fail
  outright -- worth considering splitting these into shorter chunks (e.g. via `ffmpeg -ss`/`-t`
  segments) before/during face extraction rather than raising the timeout further, since the
  per-video timeout exists for a reason (catches genuine hangs, see the `-fps_mode passthrough`
  fix below) and a multi-hour single pass is a lot of at-risk work to lose to one bad frame.
  Brainstormed 2026-09-14, not scoped or started. **Update 2026-09-15/16**: the user moved the 4
  worst offenders (`1991 really.mpg`, `1992 lewis.mpg`, `New 1998.mpg`, `2000.mpg`) out of
  `Lewis_family_videos` to re-cut into smaller clips externally -- no re-cutting tooling built on
  this side yet. `Lewis_family_videos` itself was removed from `VIDEO_ROOTS`/scanning entirely at
  the user's request (2026-09-16) until that re-cutting work is ready; its 77 `VideoFile` rows
  (0 attached faces) were deleted. `Christine Funeral.mpg` (164.8min) and
  `dad_life_stories_fireside.mp4` (45.1min) are currently untouched since the whole folder is out
  of scan scope now regardless.
- Video-face classification investigation (2026-10-13/14, not yet written up in the dated
  narrative below -- just living in session transcripts so far): `VIDEO_DET_SCORE_FLOOR`/video
  sub-gallery boost added to `assign_faces.py`; `backfill_video_det_score` built and run (71%
  recovered, 28,936/40,789); `classify_unlabeled_all_weekly` re-enabled; a full `redo_all=True`
  reclassification run completed (confident video proposals 3,015 -> 8,149). Still open from
  that investigation:
  - The lower-`det_thresh`/wider-`pad_pct` retry pass on the ~11,853 video faces still missing
    `det_score` -- built (`--det-thresh`/`--pad-pct` flags) and bench-tested, but deliberately
    not run at scale (every score it would recover is, by construction, below
    `VIDEO_DET_SCORE_FLOOR`, so it only replaces an uninformed NULL-skip with an honest gate
    block -- more principled, not something that unblocks more faces).
  - `Face.mobile_review_hidden` never gets cleared once a face reaches a final declared state
    (confirmed to a real person, or hard-confirmed `.ignore`/`.realignore`) -- found via all 811
    "flagged for review, no proposal" video faces turning out to already be fully resolved, just
    stuck showing up in the review queue. Fix identified (clear the flag whenever `declared_name`
    changes away from the blank sentinel), not built -- user declined for now.
  - 1,378 flagged-for-review video faces still sit on an `.ignore` proposal even after the
    reclassification run above -- not investigated further.
- **`VideoFile` has no `PhotoCollection` association at all** -- flagged 2026-10-20, not scoped.
  `PhotoCollection`/`Directory.collection`/`ImageFile.collections` are all image-only right now;
  `below_collection_floor()`'s detection-floor gating, the `/api/server_stats/` `by_collection`
  breakdown (added 2026-10-20), and anything else collection-scoped currently has nothing to say
  about videos -- a video's faces/stats are always lumped into the global/ungrouped totals
  regardless of which library (default vs. Lewis Parents, etc.) it actually came from. Worth a
  real design pass: likely a `VideoFile.directory` already resolves a collection the same way an
  `ImageFile`'s does (if `VideoFile`s are rooted under `VIDEO_ROOTS` separately from
  `PHOTO_ROOT`/collection root directories, the existing `PhotoCollection.resolve_for_path()`
  longest-prefix match might already "just work" once a `collection` FK is added -- not confirmed).
## DONE (2026-10-08): removed `thumbnail_big`/`thumbnail_medium` (zero real consumers, 28.4GB
reclaimed)

Closed the side-quest TODO (added 2026-10-05): checked every real client this backend serves
(`dev_facewire`/`facewires_frontend`, `net_slideshow`, `PhotoVerify`) and found **zero** references
to `thumbnail_big`/`thumbnail_medium` or the `full_big`/`full_medium` API types anywhere -- every
"show me the full photo" path already goes through `KeyedImageView`'s `slideshow` type (live-
resizes the original file) instead, confirmed via an explicit comment in `dev_facewire`'s own
`gallery.jsx` explaining exactly that choice. On the video side these fields were never even
populated (`VideoFile`'s Phase 2 thumbnailing was never built) -- 0 of 6,120 videos had them set.
Real cost of keeping them: **21GB (`thumbnails_big`) + 7.4GB (`thumbnails_med`) = 28.4GB**, growing
with every new photo, plus two extra resize+encode+write operations on every single `ImageFile`
save (on top of the compounding-resize bug already fixed 2026-09-18).

**Removed**: both model fields (`ImageFile` and `VideoFile`, migration `filepopulator.0019`);
generation in `_generate_thumbnail()` (now only produces `thumbnail_small`); the `full_big`/
`full_medium` `KeyedImageView` types and their branches (`api/views.py`); the two fields from
`api/serializers.py`'s `ImageFileSerializer`/`ImageSummarySerializer`; the big/medium handling in
`delete_old_thumbnails()`/`instance_clean_and_save()`'s existence asserts/`ImageFile.delete()`/
`VideoFile.delete()` (`filepopulator/scripts.py`, `filepopulator/models.py`); Django admin's
`thumbnail_big`-based preview (`filepopulator/admin.py`), switched to `thumbnail_small` instead
(100px instead of 500px -- not part of the real review workflow, that's all frontend, just an
admin-page convenience). `thumbnail_small`/`full_small` are completely untouched (still the one
real consumer, the Folders tab's grid view).

**Migration structure, deliberate**: `thumbnail_big_path`/`thumbnail_med_path` (the `upload_to`
callables) are kept in `models.py`, unused by any current field, specifically because migrations
`0001` and `0007` serialize a direct reference to them -- removing the functions would break a
from-scratch `migrate` (fresh CI/dev database replaying the full history) the moment it reached
either of those historical migrations. The actual file deletion (reclaiming the 28.4GB) is a
`RunPython` step *inside* migration `0019` itself, run before the `RemoveField` operations, using
the historical model state (which still has the fields at that point in the migration graph) --
deliberately not a separate management command, since that would have needed coordinating "run
this against the old code, then deploy the new code, then migrate" across a confusing window
instead of one atomic, self-contained migration.

Full fast suite (`--parallel 8`): 482/483 passing (one pre-existing, unrelated flaky video-ingestion
test, confirmed flaky independent of this change by running it alone twice).

**Bigger, deliberately unscoped features:**
- Slideshow metadata overlay (photo date + location shown alongside the image).
- Video support — Phase 0 (infra) and Phase 1 (`VideoFile` model + ingestion) landed 2026-09-07.
  Phase 3 (face detection/clustering) was designed 2026-09-08 and built/deployed the same day
  (schema, `video_face_pipeline.py`, the `video_face_extraction` task) -- this bullet previously
  said the schema/pipeline code was "not yet written," which stopped being true the same day it
  was written; corrected 2026-10-14. Phase 3's own classification quality has had substantial
  further work since (det_score floor, video sub-gallery boost, backfills -- see the quick
  index above). Phases 2/4/5 (thumbnailing, API, transcode) genuinely not started. See the dated
  write-ups below for the full design.

**Frontend (out of scope for this repo — no visibility into that codebase from here):**
- "Mark image for deletion" button for the slideshow.
- "Failed to open" image list surface (backend data — `image_load_failed`/`FailedImageFile` — is
  ready; frontend work never started).
- Frontend UI for the upload endpoint below (DONE on the backend, 2026-09-10 — see the dated
  write-up further down; frontend work itself is out of scope for this repo).
- A status page — requested 2026-09-07, not scoped. `/api/server_stats/` (`StatsViewSet` /
  `ServerStatsSerializer`) already exists and surfaces some of this (image/face counts, percent
  processed, estimated time remaining) but was built for a different purpose; worth checking
  whether it's sufficient as-is or needs new backend fields once the frontend design is known.

(Resolved items -- fixed tests, the Django 6.1 upgrade, pruned-stale brainstormed ideas, etc. --
have been cleared from this index once actually done; their full write-ups remain in the dated
narrative below, findable by searching a distinctive word.)

**Video support — design pass + Phase 0 (2026-09-07).** Full design discussed with the user before
any code: a separate `VideoFile` model (not a shared base with `ImageFile` -- too many
photo-specific EXIF fields to drag along, and it'd force a risky refactor of every existing
`ImageFile` call site) mirroring `ImageFile`'s field *names* deliberately (`thumbnail_big`,
`filename`, `dateTaken`, etc.) so code can duck-type across both via a `Face.source_media` property
later. `Face` gets a second nullable FK (`source_video_file`, alongside the existing
`source_image_file`), not a `GenericForeignKey` -- two plain FKs keep `select_related`, the
covering indexes added earlier this session, and referential integrity intact; a `CheckConstraint`
(`Q(source_image_file__isnull=False) ^ Q(source_video_file__isnull=False)`) enforces exactly one
source per face. Crucially, **no primary-key harmonization is actually needed** --
`ImageFile.pk`/`VideoFile.pk` are separate sequences in separate tables, so there's no collision to
resolve, and everything identity-related (`Person`, `declared_name`, `poss_identN`, the whole
`assign_faces.py` classification pipeline, verification clustering) is already orthogonal to
"photo vs. video frame" and needs zero changes -- it just counts `Face` rows regardless of source.

**Metadata reality check, done before committing to any tooling**: exposure/aperture/ISO/focal-
length/flash/light-source have no standard video equivalent at all (a per-exposure photo concept;
video is a continuous stream, consumer devices essentially never embed per-clip camera settings) --
a real, structural loss, not a tooling gap. Orientation is recoverable but via a rotation matrix in
the container's track header, not an EXIF enum -- needs its own parsing, can't reuse
`apply_exif_orientation()`. GPS and creation-date are generally recoverable. Tooling split
deliberately two ways rather than one: `ffmpeg`/`ffprobe` for frame extraction and stream info (the
right tool for that), `exiftool` for the metadata specifically (GPS and camera-make/model in
particular are meaningfully more reliable out of exiftool's tag database than ffprobe's, across the
range of real camera/phone manufacturers) -- same shape as this project already uses PIL for
image decode and a separate GPS-conversion helper for EXIF GPS math. Real per-file verification via
`ffprobe`/`exiftool` against actual library samples is planned for Phase 1, before any parsing logic
is written (same discipline HEIC support used -- 8 real samples before committing to an assumption
-- skipping it is exactly how the original IOU-matching bug happened).

**Face detection phasing, deliberately NOT started yet (holding at the user's explicit request)**:
Phase 3 in the plan below is sparse frame-sampling through the *existing*, unchanged
`PyramidalDetector`, accepting near-duplicate faces per person per clip as a known MVP limitation
(the existing `verification_cluster_group` review tooling already helps here) rather than building
new cross-frame tracking machinery up front. Real tracking (collapsing same-face-across-frames
before it reaches classification, via the same `linear_sum_assignment` primitive this session's
IOU-matching rewrite already uses) is an explicit Phase-3.5, not Phase 1.

**Phased build plan**:
- **Phase 0 (infra, no app code) -- DONE, landed this session.** Real host directories confirmed to
  exist and be readable (`/mnt/data/samba_share/Video/{Our_Home_Videos,Lewis_family_videos}`) --
  the shared parent also has unrelated sibling folders (`Marco Polos`, `Movies`, `TV`, a loose
  `t.mp4`) the user does NOT want scanned, and doesn't want to reshape the directory layout right
  now to avoid them. Resolved as: **one bind mount of the shared parent**
  (`VIDEO_ROOT=/mnt/data/samba_share/Video` in `.env`, `${VIDEO_ROOT}:/videos:ro` in
  `docker-compose.yaml`) plus an explicit **`VIDEO_ROOTS` allowlist in settings**
  (`picasa/settings.py`) naming only the two wanted subfolders -- simpler than two separate mounts,
  and the unwanted siblings are just never walked since nothing outside the list is ever
  `os.walk()`'d. `FILEPOPULATOR_SERVER_VIDEO_DIRS = VIDEO_ROOTS + [PHOTO_ROOT]` also covers videos
  interspersed in the existing photo tree (confirmed some are). `ffmpeg` and `exiftool` (package
  `libimage-exiftool-perl`) added to `Dockerfile_picasa`, built and verified in a throwaway image
  (`ffmpeg`/`ffprobe`/`exiftool` all run correctly) before touching the real image. Real `.env` on
  the host updated with the new `VIDEO_ROOT` line (additive, harmless until the container is
  actually recreated with the new compose file -- not yet done, see below). Full fast suite:
  320/320 passing.
  - **Small unrelated bug fixed along the way**: `filepopulator/tasks.py`'s `load_images_into_db()`
    had its own `celery_app.control.inspect().active()` guard checking for a task named
    `'face_manager.populate_files_from_root'` -- a name that never existed (the task is actually
    registered as `'filepopulator.populate_files_from_root'`), so the check could never trigger.
    Removed entirely rather than just fixing the string, since it's also redundant:
    `add_from_root_dir()` already holds its own real Postgres advisory lock covering every entry
    point, the same reasoning that already removed an equivalent racy check from
    `face_manager.tasks.process_faces()`.
  - **DONE (2026-09-07): rebuilt `picasa_img` and recreated `picasa_api`** with the new mount and
    binaries. `docker compose build picasa` then `docker compose up -d --force-recreate picasa`
    (`db_picasa` was also recreated as part of the same compose operation -- verified data fully
    intact afterward, row counts matched). Verified live: `/videos` mount present and correctly
    shows the parent's full contents (including the unwanted siblings -- `VIDEO_ROOTS` is what
    actually scopes ingestion, not the mount), `ffmpeg`/`ffprobe`/`exiftool` all run correctly,
    `manage.py check` clean, all expected Celery tasks still registered, a `person_list` smoke
    test still returns 200.
- **DONE (2026-09-07): Phase 1 -- `VideoFile` model, ingestion, and scheduled task.**
  `FailedVideoFile` (mirrors `FailedImageFile` exactly) + `VideoFile`
  (`filepopulator/migrations/0007_failedvideofile_videofile.py`) -- thumbnail fields included now
  even though Phase 2 populates them, to avoid a second migration later.
  `VIDEO_EXTENSION_REGEX` sized against a **real extension survey** of the actual mounted
  directories (`find ... | sed 's/.*\.//' | sort | uniq -c`), not guessed: real video extensions
  turned out far broader than assumed (`mp4`, `mov`, `mpg`, `avi`, `m2ts`, `mts`, `wmv`, `3gp`/
  `3gpp`, `m4v`, `mkv`), and the same directories are full of non-video clutter that needed
  explicit exclusion -- `.bif` (2334 files, Roku trick-play thumbnails), `.modd`/`.moff` (JVC
  camcorder sidecar metadata), `.thm` (thumbnail sidecars).

  **Real per-file metadata verification, done before writing any parsing logic** (via `ffprobe`/
  `exiftool` against one real sample per extension) -- confirmed the design's assumptions and
  surfaced two things that changed the actual implementation:
  - `creation_time` is present via `ffprobe` for phone-shot formats (mp4/mov/3gp) but **absent**
    for camcorder/older formats (mpg/avi/wmv/m2ts/mts/m4v) -- a real, structural gap, not a
    tooling failure. `exiftool` recovered `DateTimeOriginal` **and** `Make`/`Model` for a real Sony
    `.MTS` file where `ffprobe` found nothing at all -- confirms the two-tool split was the right
    call. One real `.mpg` file had **no recoverable metadata whatsoever** (confirmed via both
    tools) -- a genuine permanent gap for some old digitized home movies, handled by falling back
    to `guess_date_from_filename()` (reused directly from the image pipeline -- many of these
    video filenames embed a capture timestamp the exact same way phone photo filenames do) and
    finally `timezone.now()` with `dateTakenValid=False`, the **same fallback order
    `ImageFile._get_date_taken()` already uses** (initially assumed a file-mtime fallback instead;
    checked the actual code and corrected course before implementing).
  - **A real, in-progress bug caught by testing against real files, not synthetic ones**: a global
    `exiftool -n` flag (chosen to force clean decimal GPS output) also disabled print-conversion
    for `Make`, and the same real Sony file has an undecoded numeric `Make` tag that came out as
    the meaningless raw code `264` under `-n` instead of the correct `"Sony"` string `exiftool`
    gives without it. Fixed with exiftool's per-tag `#` suffix (`-GPSLatitude#`/`-GPSLongitude#`)
    to force numeric output for *only* those two tags, leaving `Make`/`Model`/dates on their
    normal human-readable decoding.
  - **A second real bug, same discovery pass**: `dateutil.parser.parse()` was tried as the
    date-parsing fallback (for exiftool's `'2018:12:14 20:15:14-04:00 DST'` shape) and silently
    defaulted the date portion to **today()** while still parsing the time correctly -- no
    exception raised, so it wasn't merely untested, it was actively wrong and undetected until
    manually inspecting the output. Fixed by using explicit `strptime` formats (including a
    `%z`-aware one for the numeric-offset case) instead of dateutil, after stripping a trailing
    zone-name word (`"DST"`) neither format expects.
  - `Rotation` needed no override -- already a clean signed-degree integer from exiftool without
    `-n`, confirmed against the same real iPhone file that showed `ffprobe`'s own side-data
    rotation disagreeing in sign (90 vs. -90) -- exiftool is used as the sole source for rotation,
    never mixed with ffprobe's.

  **`filepopulator/video_scripts.py`** (`create_video_file()`, `add_videos_from_root_dir
  (root_dirs: list)` -- own advisory lock name `filepopulator.add_videos_from_root_dir`, loops
  `FILEPOPULATOR_SERVER_VIDEO_DIRS` under one lock acquisition rather than one call per root) +
  new `filepopulator.populate_videos_from_root` Celery task (own schedule, 30 minutes past every
  hour, offset from the photo scan; matches the existing one-task-per-concern pattern rather than
  folding into `load_images_into_db()`). **Deliberate scope cut, not an oversight**: no
  `delete_removed_videos()` equivalent yet -- a `VideoFile` row for a file that's since vanished
  from disk isn't cleaned up automatically.

  **Tested against all 8 real sample files** (one per real extension, staged at
  `/mnt/fast_storage/appdata/django_picasa/test_suite/sample_photos/video_samples/` -- the
  established real-fixture convention, reachable at `/photos/video_samples` the same way
  `heic_stub`/`corrupted` already are) with **zero failures** after the two bugs above were fixed,
  correct dates/GPS/camera-info/rotation recovered exactly where expected and absent exactly where
  the source genuinely has nothing embedded. `VideoIngestionTests` (11 new tests, `filepopulator/
  tests.py`) covers ingestion, root-discovery, re-run idempotency, multi-root walking, a
  nonexistent-file failure case, and GPS/camera-info recovery when present; a synthetic
  `ci_fixtures/video_stub/synthetic.mp4` (one-second solid-color pattern, no embedded metadata,
  generated via `ci_fixtures/generate_fixtures.py`'s new `build_video()`) backs the same tests in
  CI, which also gained `ffmpeg`/`libimage-exiftool-perl` in its system-library install step.
  `ParseExifVideoDateTests` (5 new tests) unit-tests the date-parsing fix directly, including the
  exact real-world string that broke `dateutil`. Full fast suite: 331/331 passing (320 baseline +
  11 new).
  - **DONE, same day: deployed to production and validated against real data end-to-end.**
    Sequenced migrate-then-restart (safe here since it's purely additive -- new tables never break
    currently-running old code, unlike the earlier column-drop case that needed the opposite
    order). Verified live: `manage.py check`/`migrate --check` clean, new task registered
    (`celery inspect registered`), and a real, non-synthetic smoke test -- ran
    `add_videos_from_root_dir()` against one real folder
    (`/videos/Our_Home_Videos/Phone/2025/thanksgiving`) rather than just the 8-sample set: **42
    real videos ingested with zero failures**, all `Apple iPhone 12 mini`, all correct dates
    (Nov 26-29 2025, ~19.7 minutes total), 41 of 42 with GPS. Left these as real, permanent data
    (not test artifacts to clean up) -- this is genuine partial backfill, not a throwaway check.
  - **DONE, same day: `MIN_VIDEO_DURATION_SECONDS` (default 3s) excludes short clips** (Live
    Photos/motion clips, accidental taps), per the user's request, added *before* running the full
    library backfill so short junk wouldn't need cleanup afterward. Checked via `ffprobe`'s
    duration before the more expensive `exiftool` call (cheaper to rule out a short file than a
    normal one), recorded via `FailedVideoFile` with an "Excluded: duration Xs is below the Ys
    minimum" message rather than silently skipped -- reuses the same mtime-check mechanism that
    already stops a real failure from being retried every scan, and keeps the exclusion visible/
    trackable rather than silently invisible. Not a hypothetical: one real fixture
    (`PICT0335.AVI`, an old digitized home-movie snippet, genuinely 2.1s) and the CI synthetic
    stub (1s) both already exercise this path, so `VideoIngestionTests` was rewritten to partition
    fixtures by actual measured duration rather than assume every fixture clears the bar -- real
    regression coverage, not fixtures chosen to avoid the new behavior. Full fast suite: 332/332
    (331 + 1 new exclusion-specific test).
- **IN PROGRESS right now (started 2026-09-07, ~15:04 America/New_York): full production video
  backfill running.** Kicked off manually (not waiting for the hourly schedule) via
  `docker exec picasa_api python manage.py shell -c "from filepopulator.video_scripts import
  add_videos_from_root_dir; from django.conf import settings;
  add_videos_from_root_dir(settings.FILEPOPULATOR_SERVER_VIDEO_DIRS)"`, running detached
  (`docker exec -d`, so no captured stdout log -- monitor via `VideoFile`/`FailedVideoFile` row
  counts and `docker exec picasa_api ps aux | grep manage.py` instead). Covers all three
  `FILEPOPULATOR_SERVER_VIDEO_DIRS` roots (`Our_Home_Videos`, `Lewis_family_videos`, and
  `PHOTO_ROOT` for interspersed videos) against the real library (~6,300+ real video files by
  extension count, thousands more `.bif`/`.modd`/`.moff`/`.thm` correctly excluded by extension).
  Progress snapshot at last check: 769 `VideoFile` + 168 `FailedVideoFile` (most likely the new
  duration-exclusion, not real failures -- not yet broken down). **When this finishes**: report
  final counts/stats to the user (duration exclusions vs. real failures, date range, camera
  makes/models seen, GPS coverage, total footage) -- this was explicitly why the user wanted the
  backfill run now instead of waiting on the schedule ("so we can get more info on the library").
  Nothing else is blocked on this finishing -- Phase 2 (thumbnailing) can start independently
  whenever revisited.
- **Phase 2 (not started)**: thumbnailing via one extracted `ffmpeg` frame, reusing the existing
  thumbnail-generation code unchanged once a PIL Image exists; handle the rotation matrix here.
- **Phase 3 (design/investigation started 2026-09-07, no code yet, holding on implementation at
  the user's request): sparse-sampled video face detection.** Original plan (superseded) was to
  reuse the existing `PyramidalDetector` as-is; the user instead wants a real single-pass
  detector for video (no multi-scale pyramid -- video's own frame-to-frame redundancy already
  covers what the pyramid buys for stills) combined with clustering (same complete-linkage
  approach as `verification_clustering.py`) plus IOU-based track-stitching (the same
  `linear_sum_assignment` primitive the image reconciliation rewrite already uses) to merge
  broken same-person tracks across a clip, then drop tiny/transient clusters (someone in frame
  for only a couple sampled hits) via a group-size floor. Clustering/tracking design itself not
  yet finalized -- what's below is real benchmarking to size the problem before designing it
  further.

  **Real per-frame benchmark, against 2 real 1080p phone-video fixtures** (`IMG_0760.MOV` 229
  frames/30fps, `VID_20190608_170520884.mp4` 304 frames/29.9fps, both from the real video-samples
  fixture dir), run serially (concurrent runs were tried first and rejected -- ONNXRuntime's own
  CPU intra-op threading already spans many cores per single call, confirmed via `ps aux` showing
  700-1200% CPU for one process alone, so two concurrent benchmark runs just contended for the
  same cores and produced inflated, unusable numbers for both):
  - Baseline (`FaceAnalysis(name='buffalo_l')`, default `.prepare()`): **832-1039ms/frame**.
  - Forcing a real single detector scale (`det_size=(640,640)` explicitly -- default
    `.prepare()` silently runs `DEFAULT_DET_SIZES = [(128,128),(640,640)]`, a built-in
    double-scale pass, not a true single pass, confirmed via `insightface.model_zoo.scrfd`
    source): only **764-974ms/frame**, a small win -- the extra (128,128) pass is cheap since
    it's tiny, so this wasn't where the real cost was.
  - **Real dominant cost, found by inspecting `FaceAnalysis.get()`'s source directly**: it runs
    every loaded non-detection model against every detected face unconditionally --
    `landmark_3d_68` (`1k3d68.onnx`, 143MB) and `landmark_2d_106` (`2d106det.onnx`, 5MB) included.
    A full-codebase grep confirmed **neither landmark output is read anywhere in this repo, on
    the image side either** -- pure wasted compute inherited from `FaceAnalysis(name='buffalo_l')`
    being constructed with no `allowed_modules` filter. Left alone on the image side (stable,
    not touched per the user's explicit instruction) but no reason to carry into new video code.
  - **Lightweight combo, real per-frame timing: 263-344ms/frame (~3x the baseline)** --
    `allowed_modules=['detection','recognition','genderage']` (drops both landmark models) AND
    swaps the detector for `buffalo_s`'s `det_500m.onnx` (2.5MB SCRFD-500MF, downloaded and
    verified working) in place of `buffalo_l`'s `det_10g.onnx` (16.9MB SCRFD-10GF) -- same
    `Face` object interface (bbox/kps/det_score) so it drops straight into the same recognition
    call unmodified. **Recognition stays `w600k_r50.onnx` (buffalo_l's), never swapped** --
    verified the resulting embedding is still real 512-d output (`shape=(512,), norm=18.33`),
    numerically the same model as the image pipeline's own encodings, so video faces will be
    directly comparable to existing `Person` galleries with no separate embedding space. The
    lighter detector does find fewer faces per frame than `det_10g` (expected, lower-capacity
    model) -- an explicit, accepted tradeoff per the user ("we want the encodings to be
    consistent... but the detector can be less capable").
  - **No native batch-inference path exists** in this installed insightface version (1.0.1) --
    `SCRFD.detect()` is single-image only, no multi-frame tensor dimension. Not pursued: CPU
    inference already spans many cores per single call (same reasoning behind this session's own
    earlier multi-threading revert for image classification -- numpy/ONNX matmul already
    multi-threads internally, so Python-level parallelism just oversubscribes the same cores).
  - **Full-library scope, at the lightweight per-frame cost, against the real backfilled library**
    (237.5 hours total footage, 6,946 videos, ~2min average): sampling every frame is not viable
    (~213 days single-threaded); every 10th frame ~21 days; every 20th frame ~11 days; every 30th
    frame ~7 days. This is a one-time-backfill sizing problem, not an ongoing-cost one -- a new
    video going forward costs only ~55s at a stride-20 sample rate for an average ~2-minute clip,
    same "backlog vs. steady-state" shape as the original image face-extraction backfill.
  - **Resolved: the sequential design.** Rather than "stitch vs. cluster" as alternatives, they're
    sequential stages, resolving a real chicken-and-egg problem raised mid-investigation (bbox+kps-
    only candidates have no embeddings, so pure embedding clustering can't be the first pass):
    **Stage 1** IOU tracking (geometry only, no embeddings) chains raw detections into tracklets
    across consecutive sampled frames -- zero recognition cost spent. **Stage 2** drops
    short/transient tracklets by a length floor before ever paying for recognition -- cheaper than
    filtering after clustering. **Stage 3** encodes only survivors, sparsely (a couple
    representative frames per tracklet, not every frame). **Stage 4** embedding-based stitching
    (with a hard cannot-link constraint) merges tracklets IOU couldn't bridge (occlusion, a cut,
    re-entering frame) and classifies the merged result against the existing `Person` gallery.

  - **DB storage: bbox+kps candidates cost ~15-20x less per row than a full `Face` row.** Measured
    directly against production `face_manager_face` (not estimated): a full row averages **2,125
    bytes** (2,067 of that is `face_encoding_512` alone; `kps`: 61 bytes; box columns: 16 bytes
    combined). A lean candidate table (video FK + frame index + box + kps, no embedding) lands
    around **~100-150 bytes/row**. At stride-20 across the full library (~1.28M sampled frames,
    ~1-1.4 faces/sampled-frame in the real fixtures) that's **~1-2M candidate detections costing
    ~150-300MB temporarily**, vs. 2-4GB if every raw detection stored a full embedding.

  - **Compute: no real "recompute penalty" from the two-pass design.** Pure detection-only
    (`det_500m`, bbox+kps, no recognition/genderage): **37-46ms/frame**. Recognition-only
    re-encode via kps-replay (`rec_model.get(img, Face(kps=...))`, the same trick
    `reencode_missing_faces()` already uses): **~142-144ms/face**. Full detect+recognize+genderage
    together: **279-369ms/frame** -- backing that out, **genderage alone costs ~90-120ms/face**,
    roughly as expensive as recognition itself. **Genderage is dropped entirely for video**:
    `Face.detected_age`/`detected_gender` both have real defaults (`-1`/`"unknown"`), not required
    fields, and this project's own earlier birth-year-cutoff investigation already found real
    doubt about whether `detected_age`'s output is usable at all (a known preschooler's median
    came back 46) -- little is given up by skipping it here that wasn't already questionable for
    images. Net: detect-only (37-46ms/frame, paid once regardless of face count) -> cluster/filter
    -> recognition-only re-encode survivors (142-144ms/face, paid only for faces that matter)
    costs about the same or less total compute than committing to full detect+recognize+genderage
    for every raw detection up front, since the two expensive parts are deferred until you know
    which detections survive.

  - **Two real, confirmed extraction-pipeline bugs found via testing against real fixtures, not
    assumed** (both while re-benchmarking with real formats beyond the two phone videos):
    1. **`cv2.VideoCapture` silently corrupts frames on `.mpg`/`.mts`/`.m2ts` content** -- produces
       all-black frames with no error raised (confirmed: a frame `cv2` returned had `mean=0.0`;
       the identical timestamp extracted via `ffmpeg` gave `mean=121.0` and a real detected face).
       This is exactly why every earlier per-frame timing number in this write-up came from
       `cv2.VideoCapture` and needed correcting -- **confirmed against real production data: ~624
       files (500 `.mpg` + 124 `.mts`/`.m2ts`, ~9% of the library) are at risk.** Fixed by
       switching frame extraction to a single `ffmpeg` subprocess per video, piping raw frames
       (`-f rawvideo -pix_fmt bgr24 pipe:1`) rather than using `cv2.VideoCapture` at all.
    2. **`ffmpeg`'s raw pipe auto-applies the container's rotation side-data**, so a ±90°/270°-
       rotated video's actual output frame dimensions are swapped from `ffprobe`'s raw stream
       width/height. Assuming the un-rotated dimensions when reshaping the raw byte buffer
       produces severely garbled frames (confirmed visually -- a diagonal-shear artifact, not
       recognizable content) and silently zero detections, not an error. Fixed by checking
       `ffprobe`'s `stream_side_data` rotation and swapping width/height before reshaping whenever
       rotation is ±90/270. Re-verified against the real `IMG_0760.MOV` fixture (rotation=-90):
       correctly recovers a normal, upright real photo and all 10 real faces once fixed.
    3. **Black-frame sanity check, built and validated**: probe the first ~10 sampled frames per
       video, flag the video if >=50% come back near-zero mean pixel value (`< 1.0`). All 6 real
       fixtures passed clean after the two fixes above -- this is the guard that would have caught
       the original `cv2` corruption immediately (as "video flagged, needs investigation") instead
       of silently reporting "no faces found." Not yet wired into the real ingestion pipeline --
       validated only in the investigation scripts so far.
    4. **Corrected detection-only cost, post-fix, across 6 real diverse videos** (phone MOV/MP4,
       AVCHD MTS/M2TS, old MPG, WMV): **38-82ms/frame** -- consistent with, not wildly different
       from, the earlier (bugged) `cv2` numbers, but now trustworthy.

  - **Track fragmentation is real and substantial with plain IOU tracking alone** (0.67s between
    samples, boxes grown 25% before computing IOU, `iou_thresh=0.3`) -- most tracks are singletons;
    only a minority survive length>=2. Real per-video breakdown (tracks / % surviving >=2 frames):
    `IMG_0760.MOV` 3 tracks/33%, `VID_2019...mp4` 14/14%, `00023.MTS` 32/56%, `20191005...m2ts`
    12/33%, `20120309...mpg` 14/29%, `Bear Hands.wmv` 9/67% -- directly motivating Stage 4 as
    necessary, not optional.

  - **Levers tried, in order of actual value per unit cost (parameter sweep + two follow-up
    experiments, all against real fixtures):**
    - *Lowering the IOU threshold* (0.3->0.2->0.1) and *growing boxes more before matching*
      (25%->50%) each help a little, unevenly by content, with diminishing/overlapping returns
      when combined (e.g. on `00023.MTS`, `iou>=0.3,grow=50%` ~= `iou>=0.2,grow=25%`; at
      `iou>=0.1` further growing boxes made zero additional difference). Neither is a big lever on
      its own.
    - *Sampling twice as often* (0.67s -> 0.33s between samples) gives a real but more modest
      continuity win than raw sample-count numbers suggest -- **track length in sample-count
      trivially doubles with 2x the sample rate regardless of any real improvement** (a units
      artifact, correctly caught mid-investigation), so the honest metric is real TIME SPAN of the
      longest track: `00023.MTS` 4.67s->8.68s (1.86x), `VID_2019mp4` 1.34s->1.68s (1.25x) -- real,
      but content-dependent and smaller than it first looked. Cost: detection-only time scales
      close to the expected ~2x (confirmed by isolating decode-only vs. detect-only wall time:
      decode is a large FIXED cost since the current extraction decodes every frame in the video
      regardless of stride, e.g. `00023.MTS` decode-only stayed ~24-26s at both sample rates while
      detect-only genuinely went 4.41s->10.56s) -- an earlier claim that "total cost barely
      increased" was an artifact of decode dominating this specific unoptimized implementation,
      not a real property of sampling rate; a version that skips decoding unsampled frames
      entirely (e.g. `ffmpeg`'s own `-vf select=...` frame-selection filter) would scale total
      cost close to 2x with 2x the sample rate, same as detection does here. Not yet built.
    - **Gap tolerance -- the best lever found, and free.** Allowing a track to survive up to K
      consecutive missed sampled frames before closing (matching resumes against the last known
      box) improves real continuity at ZERO extra detection cost (same samples, smarter linking
      only). `00023.MTS` max real span: 4.67s (K=0) -> **9.34s (K=1)** -> 8.01s (K=2) -- note this
      is **not monotonic**: more tolerance doesn't always help further, since the optimal
      bipartite matching can resolve a different pairing as tolerance loosens, shifting which
      segments link rather than only ever adding more. `VID_2019mp4`: length in *samples* stayed
      flat at 3 across K=0/1/2 while real span still climbed 1.34s->2.01s->3.35s, confirming gap
      tolerance bridges real time between existing detections rather than manufacturing new ones.
      Recommended as the first lever to reach for, ahead of sampling rate or IOU/box-growth
      tuning.

  - **Stage 4 (embedding stitching) prototyped and visually validated against a real fixture.**
    Design: for each surviving tracklet, encode a representative embedding at its start and end
    (recognition-only kps-replay); build a cost matrix of end-to-start cosine similarity between
    every ordered pair of tracklets, with a **hard cannot-link constraint** -- any pair that
    overlaps in time (or isn't in the right order) gets an disallowed cost, never eligible to
    merge, regardless of embedding similarity (ground truth: the same person can't be in two
    places at once) -- then a single `linear_sum_assignment` call resolves the optimal set of
    stitches at once, thresholded at cosine similarity `>=0.4`. Union-find merges chains of
    pairwise stitches into final groups. **Real result against `00023.MTS`'s gap=1 tracks: 26 raw
    tracks -> 19 groups.** The biggest merge chained 5 separate tracks across gaps up to 9.34s
    into one continuous **21.35-second span** (more than 2x the best result gap-tolerant IOU
    tracking alone achieved). **Visually confirmed correct**, not just numerically plausible --
    pulled and inspected face crops from all 5 segments (same glasses, same hair, same reclined
    profile pose throughout) -- this project's own established discipline (the `.ignore`-bucket
    clustering investigation found numerically-clean clusters that were visually incoherent) made
    this check necessary, not a formality, and here it held up.

  - **Full-track (m*n) matching instead of start/end-only representatives -- investigated
    2026-09-07, real improvement confirmed, but surfaced a deeper structural problem with
    bipartite matching itself (see below).** Motivated by a direct question: rather than encoding
    only each tracklet's first/last face, encode EVERY face in a tracklet and compare all m*n
    face pairs between two tracklets, using an aggregate (max/mean/median/percentile) as the
    tracklet-to-tracklet score. This is the same question this project already answered for
    `classify_unassigned()` (max/1-NN found "maximally vulnerable to any single noisy face,"
    percentile-gating held up better) -- worth re-testing here since track sizes (2-8 faces) are
    much smaller than a `Person` gallery (hundreds+), where that logic was established.
    - **Real result**: all four aggregates (max/mean/median/p75) agreed on one clearly valuable
      stitch the start/end-only baseline missed entirely -- confirms full m*n comparison is a
      real improvement, not just start/end-only being "good enough."
    - **But max-similarity specifically pulled in 2 more borderline stitches that mean/median
      rejected** -- visually checked via saved face crops (this project's own established
      discipline: numerically-clean-looking merges have been visually wrong before, e.g. the
      `.ignore`-bucket clustering investigation). Both disputed pairs were infant faces --
      plausibly the same baby, genuinely hard to call even by eye, exactly the low-information
      case this project's outlier-vulnerability concern was originally about.
    - **p90 did NOT behave as an intermediate safety margin between mean and max, as hoped** --
      it produced an IDENTICAL result to pure max (same 16 groups, accepted both disputed
      pairs). Root cause: with only 2-8 faces per track, the 90th percentile of a small m*n
      matrix often collapses to (or very near) the actual max value -- there simply aren't enough
      data points to spread a percentile meaningfully away from the extreme. The "percentile
      protects against outliers" logic that worked for `classify_unassigned()` assumed
      hundreds-to-thousands of gallery faces; it doesn't transfer cleanly to comparing two small
      tracks. A genuinely intermediate option (e.g. top-k average with a small fixed k, or
      requiring >=2 pairs above threshold) was identified but not yet tried.

  - **Bipartite (Hungarian) matching for stitching is the wrong tool structurally, not just
    mistuned -- root-caused via a real diagnostic, not assumed.** Started from a concrete
    observation: the same visually-identical person (glasses, reclined pose) appeared split
    across 4 separate final groups in the contact-sheet review (real crops pulled and inspected,
    not just counts) that should have chained into one identity. Dumped the actual similarity
    values for the specific missed boundary pairs: **0.759 and 0.658 -- both comfortably above
    the 0.40 threshold**, so this was never a threshold problem. `linear_sum_assignment` forces a
    COMPLETE permutation across all n tracks (every row assigned to some column); with mostly-
    disallowed (1e6-cost) entries and only a sparse few real candidates, the solver can be forced
    to sacrifice a genuinely good pair to avoid an even-worse forced pairing elsewhere in the
    matrix -- a real, structural failure mode of naive Hungarian matching on a mostly-sparse cost
    matrix, not a parameter to tune away.
    - **Tried: dummy "stay unmatched" padding** (standard optional-assignment trick -- pad the
      cost matrix with a same-cost "remain unmatched" option per track, at exactly the
      similarity threshold, so the solver is never forced to accept worse-than-threshold). First
      attempt had a real bug (only zeroed the DIAGONAL of the dummy-to-dummy block instead of the
      whole block, which incorrectly re-introduced the same forced-sacrifice problem via a
      different path -- caught by testing, produced 0 stitches at all, obviously wrong). Once
      fixed, it recovered more real matches, but surfaced a NEW, different problem:
    - **Leapfrogging**: with "stay unmatched" available, the solver is free to pick the
      objectively-highest-raw-similarity pair ANYWHERE in the video, with zero preference for
      temporal proximity -- produced nonsensical long-distance stitches (e.g. a track near the
      very start matched to one near the very end, skipping right over a much closer, more
      sensible candidate in between). Confirmed this isn't an assignment-strategy artifact:
      **iterative re-solving** (repeatedly solve, accept threshold-passing stitches, remove those
      tracks, repeat) reproduced the exact same 16-group result as one-shot matching and still
      missed the known-good 0.759 link -- traced to a real bug of its own (conflating a track's
      sender-role and receiver-role as a single "matched, remove entirely" state, when a mid-chain
      track legitimately needs both an incoming AND an outgoing link simultaneously; fixed by
      tracking sender/receiver availability separately) -- and even fixed, round 2 still suffers
      the SAME forced-full-permutation problem on whatever's left, just on a smaller pool, so
      iterating doesn't structurally fix anything. **Pure greedy** (repeatedly take the single
      best remaining candidate pair, no assignment-forcing at all) was tried as the simplest
      alternative and made leapfrogging WORSE, not better (a track at the very start of the clip
      matched to one at the very end, sim=0.866) -- confirming the missing ingredient across
      every variant tried is the same: none of them have any notion of temporal proximity.
    - **Tried: restricting candidates to a maximum real-time gap, plus a threshold sweep**
      (10s/15s/unlimited cutoffs x 0.40/0.35/0.30 thresholds, 9 combos on the plain one-shot
      solver). Gap cutoff had ZERO effect in any combo (the real max useful gap in this fixture
      is 9.34s, safely under every cutoff tested, so nothing was ever actually excluded) --
      confirming the missing 0.759 link is NOT explained by gap size at all. Lowering the
      threshold only added one new, unrelated low-confidence link; the known-good link stayed
      missing across all 9 combos, confirming (again) the failure is the forced-permutation
      stealing problem, not a threshold or gap issue.
    - **Tried: gap-restriction combined with dummy-padding together** (the two independently-
      diagnosed fixes, combined). Did not converge to a clean result either -- produced MORE
      groups than the plain one-shot baseline (21 and 20 vs. 16), and the leapfrogging problem
      reappeared at the 15s cutoff (a start-of-clip track matched to one 14.68s later). Diminishing
      returns from continuing to patch the bipartite-assignment formulation with more constraints.
    - **Conclusion, and the actual next step**: the real mismatch is structural, not a tuning gap
      -- bipartite assignment limits every track to at most ONE link in and ONE link out, but the
      real problem (one person reappearing 3+ separate times across a video, with OTHER people's
      tracks interleaved between appearances) is inherently a **many-to-one grouping problem**,
      which no combination of gap cutoffs, dummy padding, iteration, or greedy selection can fix
      by construction. The project already has the right tool for this shape of problem:
      `verification_clustering.py`'s complete-linkage clustering (used for `Face.
      verification_cluster_group`), which naturally handles "one identity, many separate
      appearances" without any one-in/one-out limitation. Plan: apply that directly to
      tracklet-level representative embeddings, enforcing the cannot-link constraint by forcing
      temporally-overlapping tracklet pairs to an infinite/disallowed distance before clustering,
      rather than continuing to force this into an end-to-start bipartite matching formulation.

  - **Clustering tried (2026-09-07): confirms the problem is NOT the matching algorithm --
    every method tried, bipartite or clustering, fails to consolidate this video's known-hard
    case, pointing at embedding variability itself as the real limiter, not algorithm choice.**
    Built `AgglomerativeClustering(linkage='complete', metric='precomputed')` over EVERY
    individual face embedding across all 26 tracklets (not track-level representatives), with
    cannot-link enforced by forcing temporally-overlapping cross-track pairs to a disallowed
    (1e6) distance in the precomputed matrix. **First run found a new bug before ever reaching
    the real question**: 15 of 26 tracks got split across multiple cluster labels internally,
    despite every face within one track being same-person by construction (that's what the IOU
    tracker guarantees) -- complete linkage's strict worst-pair-must-clear-threshold rule was
    rejecting even a track's own natural pose/lighting variation, since intra-track pairs had
    been left at raw computed distance instead of being forced together. **Fixed with a
    must-link constraint** (force `dist=0` for same-track pairs, alongside the existing
    cannot-link forcing for overlapping cross-track pairs) -- re-run confirmed 0 internally-split
    tracks, so the must-link fix is necessary and sufficient for internal consistency.
    - **But the corrected result still didn't consolidate the known case**: 26 tracks -> 21
      groups at the project's own default `cos_threshold=0.6`, and a full sweep down to a very
      loose 0.35 (`AgglomerativeClustering` distance threshold up to 1.14, well past any value
      this project has used elsewhere) **never merged the four scattered appearances of one
      real person (a glasses-wearing woman) together** -- they stayed as separate groups at
      every single threshold tested, while OTHER unrelated tracks increasingly blobbed together
      as the threshold loosened (a 6-track group appeared by cos=0.55) -- the classic
      single-criterion tradeoff (loosen enough to catch the real merge you want, and you catch
      wrong merges elsewhere first). Root cause: complete linkage requires the WORST pairwise
      distance across every frame in both tracks to clear threshold; with all-frames-per-track
      (not just start/end reps), one bad frame (motion blur, extreme angle, partial occlusion) in
      either track is enough to permanently block the merge, no matter how good every other frame
      pair looks. This is the same "worst-case sensitivity to outlier frames" problem the earlier
      max-vs-mean/median m×n investigation already flagged, just showing up from the opposite
      direction here (too conservative for genuine merges, instead of too lenient for disputed
      ones).
    - **Tried average linkage instead (same must-link/cannot-link-constrained precomputed
      matrix)**, since averaging dilutes a single bad-frame outlier rather than being blocked by
      it outright. Recovered more of the target merges as the threshold loosened (2 of 4 by
      cos=0.55, one further one folded into a same-labeled 6-track group by cos=0.45) -- but
      **visual verification via a contact sheet (representative middle-frame crop per track,
      grouped by final cluster label) showed the same person was STILL split across 3 separate
      groups at cos=0.5** (groups of tracks `(0,120)+(880,880)+(1000,1080)+(2040,2280)+(3200,3320)`
      vs. `(160,280)+(640,960)+(1120,1120)+(1400,1440)+(2840,2840)` vs. the lone `(3080,3160)` --
      all three visually confirmed as the identical woman, same glasses, same setting) -- despite
      average linkage's known risk of over-merging *different* people once loosened far enough to
      catch this (partially already visible: cos<=0.45 started folding unrelated tracks into a
      shared 6-track group). Per this project's own established discipline (numerically-clean
      groupings have been visually wrong before, and the reverse -- numerically-plausible
      non-merges hiding a real same-person split -- is just as much a trap), this was checked by
      eye, not assumed from group counts alone.
    - **Conclusion: this is not a linkage-criterion or threshold-tuning problem at all.** Every
      approach tried across this entire investigation -- one-shot bipartite matching, dummy-padded
      optional assignment, iterative re-solving, pure greedy, gap-restricted variants, complete-
      linkage clustering, and average-linkage clustering, at every threshold from strict to very
      loose -- fails to fully consolidate this one real, hard case (a person whose appearances are
      scattered non-adjacently through a clip with long gaps and highly variable pose/lighting
      between them). The common thread is that ALL of these methods reduce a track's identity down
      to a single aggregate similarity number (max, mean, a worst-case, an average) compared
      against a single global threshold -- and for a person with this much real per-frame
      variability, no single number/threshold combination cleanly separates "same person, just a
      bad frame" from "different person, coincidentally similar." Fixing this for real would need
      either better/more consistent per-frame embeddings (not a stitching-algorithm change at all)
      or genuinely new signal beyond raw embedding similarity (e.g. the co-occurrence/temporal-
      context priors already brainstormed-but-unscoped for the image pipeline's own outlier-
      rejection work, or a two-stage human-assisted merge suggestion rather than a fully automatic
      one). **This validates, rather than overturns, the project's original Phase 3 MVP decision**
      (see this section's own opening paragraph): accept near-duplicate/split-identity entries per
      person per clip as a known limitation for the first shippable version, leaning on the
      existing `verification_cluster_group` review tooling for human cleanup, rather than blocking
      Phase 3 on solving fully-automatic cross-gap stitching -- which this investigation now shows
      is a substantially harder, open-ended problem than originally scoped, not a matter of
      picking the right algorithm or threshold. Real cross-frame tracking beyond simple IOU+gap-
      tolerance remains explicitly Phase 3.5, not Phase 3, per the project's existing phasing.

  - **Real, confirmed bug found and root-caused (2026-09-07): raw-pipe frame extraction never
    deinterlaces, producing visible combing/blocking artifacts on any moving subject in an
    interlaced source video -- this, not a transition, is what the user actually spotted as
    "encoding artifacts" on a contact sheet.** Started from the user's own correction ("It's not
    a transition, just some faces on the contact sheet had some encoding artifacts, some
    interleaving I think") after an initial hypothesis (a same-location-neighbor-frame check to
    catch spurious detections from editing transitions) came back clean against two real
    fixtures with no editing cuts, so didn't actually test the real concern. Checked
    `ffprobe`'s `field_order` directly against all 8 real fixtures: **`00023.MTS`,
    `20120309182349.mpg`, and `20191005094939.m2ts` are all `field_order=tt`** (top-field-first
    interlaced) -- exactly the same three formats already flagged elsewhere in this file as
    needing the `ffmpeg` raw-pipe fix for `cv2`'s frame-corruption bug (mpg/mts/m2ts, ~624 real
    files, ~9% of the library). The other 5 sample formats (wmv/mov/avi/3gp/mp4) came back
    `unknown` or `progressive`. **Visually confirmed via a real face crop**: extracted the same
    frame from `00023.MTS` twice, once via the current raw-pipe command
    (`ffmpeg -i ... -f rawvideo -pix_fmt bgr24 pipe:1`, no deinterlace) and once with
    `-vf yadif=0` inserted -- the raw version shows clear blocky/combed distortion on a moving
    subject at the frame's edge (a baby's face, genuinely in motion at that instant), while the
    deinterlaced version is visibly clean at the same crop. The neighbor-frame consistency check
    originally built to investigate transitions is a real but separate, complementary safeguard
    (it would catch severely corrupted per-detection embeddings after the fact); it does not fix
    the actual root cause here, which is upstream in extraction itself.
    - **Fix, not yet applied to any real pipeline code** (this remains investigation-only, same
      as the rest of Phase 3): insert `-vf yadif=0` (or `bwdif=0`, generally regarded as
      somewhat higher quality, at the same call-site cost) into the `ffmpeg` raw-pipe command
      whenever the source's `ffprobe`-reported `field_order` isn't `progressive`/absent --
      gate on that check rather than deinterlacing unconditionally, since running a deinterlace
      filter on already-progressive content can still alter/blend frames unnecessarily. `yadif`'s
      default mode (`mode=0`, `send_frame`) outputs one deinterlaced frame per input frame
      (not one per field), so frame indices/strides/timestamps used elsewhere in this pipeline
      (IOU tracking, sample stride math) stay unaffected by turning this on.
    - **Checked: deinterlacing also recovers real missed detections, not just cleaner embeddings
      on already-found faces -- confirmed on the fixture with the most motion/faces.** Ran the
      lightweight `det_500m` detector across every sampled frame of all 3 confirmed-interlaced
      fixtures, once raw and once with `-vf yadif=0`. `00023.MTS` (by far the busiest fixture,
      the same one used throughout this whole tracking/stitching investigation): **85 -> 94 total
      detections across the same 84 sampled frames (+9, +10.6%)** with deinterlacing -- a real,
      meaningful recall gain, consistent with the visual finding above (a combed/corrupted frame
      can plausibly hide a face from the detector entirely, not just degrade its embedding once
      found). The other two fixtures (`20120309182349.mpg`: 19->18; `20191005094939.m2ts`:
      17->18) showed only noise-level ±1 differences -- not a meaningful signal either way, but
      also both have far fewer sampled frames (6 and 42) than `00023.MTS`'s 84, so this may just
      be too small a sample to show the same effect, not evidence the effect is absent there.
      **Not yet done**: visually spot-checking the 9 newly-recovered `00023.MTS` detections to
      confirm they're genuine faces and not false positives introduced by whatever `yadif` does
      to frame content in some other way -- worth doing before treating this recall number as
      final, though the combing-artifact mechanism already visually confirmed above makes a real
      recall gain the more likely explanation than new false positives.
    - **Re-ran the full clustering association (both linkage types, same threshold sweep, same
      must-link/cannot-link-constrained matrix) on `00023.MTS` with `-vf yadif=0` applied, to see
      whether cleaner embeddings fix the earlier consolidation failure -- real improvement, but
      NOT a full fix.** 31 tracks now (up from 26 pre-deinterlace, consistent with the +9
      recovered detections). **Complete linkage at the project's own default `cos_threshold=0.6`
      now produces a real 6-track merged group**
      (`(0,120)+(880,880)+(1000,1080)+(1960,1960)+(2040,2240)+(3200,3320)`) where before
      deinterlacing the same threshold left these as isolated singletons/small pairs -- a
      genuine, meaningful consolidation gain from the cleaner embeddings alone, with zero
      threshold changes. **But it's still not the full answer**: a contact-sheet visual check
      (same discipline as before) showed the SAME real person (a glasses-wearing woman) still
      split across **3 separate groups** even at the more lenient average-linkage/cos=0.5 pass --
      the 6-track group above, a second 5-track group
      (`(160,360)+(640,960)+(1960,1960)+(2480,2480)+(2840,2880)`) that's visually identical to
      the first, and a lone singleton (`(3080,3160)`), also visually her. Complete linkage at
      cos=0.6 only ever recovered the first cluster -- the second cluster's tracks stayed
      unmerged singletons at that threshold, not merged with the main group or each other.
      **Conclusion: deinterlacing is a real, worth-doing fix in its own right (recovers missed
      detections, produces cleaner embeddings, measurably improves consolidation at the
      project's own default threshold with zero other changes) -- but it does not resolve the
      deeper track-stitching problem already concluded above.** The same person can still
      fragment across multiple visually-identical groups even with clean, deinterlaced input,
      confirming the earlier conclusion (this is a real per-appearance embedding-variability
      limit -- pose, expression, lighting across genuinely different moments in the clip -- not
      an artifact of any single upstream data-quality bug). Both fixes belong in the eventual
      real pipeline (deinterlacing for its own clear, independent benefit; the MVP acceptance of
      split-identity entries for the deeper problem it doesn't solve) -- neither supersedes the
      other.

  - **Ideas 1-3 tried together (2026-09-07), plus a 4th (the user's own suggestion) that
    reframes the whole problem -- real, meaningful progress on the first three, and the 4th is
    a genuinely different, more promising angle than continuing to chase track-to-track
    stitching.** All four tested together against the same deinterlaced `00023.MTS`:
    1. **Re-detect/re-encode each track's representative frame(s) with the full `buffalo_l`
       `det_10g` detector** (already loaded anyway, as part of the recognition `FaceAnalysis`
       app) instead of only ever using the lightweight `det_500m` detections from the bulk
       per-frame sampling pass -- cheap, since only ~2 frames per track (not every sampled
       frame) need the heavier pass.
    2. **Pick each track's best 2 frames by a cheap quality score** (`det_score * box_area`)
       instead of feeding every frame (which is what fed complete linkage's worst-pair
       sensitivity) or an arbitrary middle frame into the distance matrix.
    3. **Added a clothing/torso color-histogram (HSV) as an auxiliary signal**, combined with
       the face-embedding distance.
    4. **The user's own idea**: classify each track's representative embedding against the REAL
       production `Person` gallery (the actual `classify_unassigned()` machinery, not a
       reimplementation) to see whether tracks that don't merge with each other inside the video
       independently converge on the same already-confirmed real person.

    **Ideas 1+2 together gave real, measurable progress**: at complete-linkage cos=0.5, the
    previously-unmergeable `(3080,3160)` singleton (isolated across every method tried all
    session, including after deinterlacing alone) now merges into a real 7-track group. A
    contact-sheet visual check confirmed the glasses-woman is now split across only **2** groups
    (down from 3-4 before) -- real progress, though still not full consolidation. Crop quality
    is visibly sharper than every earlier contact sheet in this investigation, consistent with
    `det_10g` producing better boxes/kps than `det_500m` on these specific frames.

    **Idea 3 (clothing histogram) did not help, and made things measurably worse**: at the same
    thresholds, adding the naive HSV-histogram distance term produced MORE groups, not fewer
    (17 vs. 11 at average-linkage/cos=0.5) -- the crude implementation (a fixed-height crop
    below the face box) likely picks up inconsistent background/blanket/lighting per frame
    rather than a stable clothing signal, adding noise rather than a genuine second independent
    signal. Not pursued further in this form; a real implementation would need a proper
    person/torso detector, not a fixed offset below the face box.

    **Idea 4 is the standout result of this whole investigation, and reframes the problem
    rather than incrementally improving on it.** Saved each of the 31 tracks' representative
    embeddings (averaged over their best-2-frame reps, computed with `det_10g`) and classified
    them, read-only, against the REAL live production gallery (440 likely people, 281,971 real
    gallery faces) using the exact same `sim_99th`-vs-gallery-size-bucket-threshold gate
    `classify_unassigned()` already uses (called only `faceAssigner.__init__()`/
    `load_encodings()`/`_build_concatenated_gallery()` directly -- never `classify_unassigned()`
    itself or any `.save()`, so this stayed strictly read-only against production; embeddings
    were transferred between the dev/test container and the live `picasa_api` container via
    base64 over `docker exec`, since `docker cp` writes through a filesystem view this session's
    sandboxed shell can't see -- see the workaround noted where first hit). **Every one of the
    13 tracks visually confirmed as the glasses-wearing woman -- spread across the entire
    clip, never fully consolidated by any clustering method tried all session -- independently
    classified to the SAME real person, "Jessica Lewis," with strong, unambiguous confidence
    (similarity 0.5-0.63, comfortably clear of the 0.394 threshold, zero competing
    candidates)**. The baby's tracks, by contrast, were genuinely ambiguous -- bouncing between
    3 close candidates ("Gwendolyn Lewis"/"Nathaniel Lewis"/"Liam Lewis," scores within
    0.02-0.03 of each other) and even pulling a different family's children as the closest
    match on a couple of tracks -- consistent with this project's already-known difficulty
    classifying young children (siblings look alike as infants), not a new video-specific gap.
    **Conclusion: rather than continuing to invest in fully solving in-video track-to-track
    stitching, classifying each track directly against the existing real-person galleries
    (built from years of real photos, with far more appearance-variability coverage than one
    video clip alone could ever provide) already solves the consolidation problem outright for
    anyone well-represented in the gallery -- sidestepping the track-stitching problem entirely
    rather than solving it.** The remaining difficulty (the baby's ambiguous 3-way split) is the
    SAME already-known gallery-classification limitation the image pipeline already has for
    young children, not a new problem introduced by video. This suggests Phase 3's real design
    should lean on gallery classification as the primary consolidation mechanism, with
    in-video track/cluster stitching kept only as a cheap first pass (to avoid re-classifying
    the same track's every single frame) rather than as the mechanism relied on for full
    identity consolidation.

  - **Re-ran the same ideas-1-3 pipeline at 2x sample density (2026-09-07), per the user's own
    request -- the best in-video consolidation result of the entire investigation.** Halved the
    stride (`fps * 20/30 / 2`, giving 50 tracks instead of 31) with everything else unchanged
    (deinterlaced, det_10g re-detect on best-2-frame reps, same threshold sweep). At
    `face+clothing`/average-linkage/cos=0.5, **a single 17-track group now consolidates nearly
    all of the glasses-woman's appearances** (`0-120, 140-200, 280-420, 640-820, 1060, 1120,
    1540, 1700, 1960, 2480, 2540, 2820-2900, 2980, 3080-3160, 3200-3340`) -- visually confirmed
    clean via a contact sheet, no contamination in the sampled crops. This is a real step
    change from every earlier attempt this session (which topped out at 2-3 separate groups for
    her, even combining every other idea tried) -- denser sampling gives IOU tracking more
    continuity to work with, directly reducing the frame-to-frame gaps that were the root cause
    of fragmentation. (One baby-track group's crops showed a possible partial contamination --
    one crop in a 6-track baby group had what looked like a stray glasses edge -- not fully
    confirmed, worth a closer look if this stride is adopted.)
    - **Gallery cross-check reconfirmed the same result independently**: re-ran the read-only
      production classification (same method as before) against all 50 of the new tracks --
      virtually every track in the new 17-track group matches "Jessica Lewis" with strong
      confidence (0.5-0.63 similarity), the same person identified before, now with even more
      redundant confirmation across more, denser track samples. **Also surfaced a new, distinct
      detail the lower sample density had missed**: one track (span `2340,2340`) confidently
      matches a THIRD real person, "Emma" (sim99=0.576 vs. threshold=0.558, a small 19-face
      gallery) -- a genuinely different person appearing briefly in this clip that hadn't been
      flagged in the 1x-density run at all. This is itself a point in favor of gallery
      cross-checking over pure in-video stitching: a person who appears only once, briefly, and
      isn't visually similar to anyone else in the clip has no chance of being "stitched" to
      anything internally, but is still directly and correctly identifiable against the existing
      gallery from a single track alone.
    - **Practical cost note**: 2x sampling means 2x the detection cost for the same video length
      (per the earlier stride-cost analysis in this file) -- worth weighing against the real
      consolidation gain when finalizing Phase 3's shipped stride, not treated as a free win.

  - **Follow-up (2026-09-07): root-caused the baby's specific fragmentation directly, and tested
    (and rejected) a targeted local-recrop recovery idea.** Prompted by the user's own question
    ("was it just that it wasn't detected sometimes?"). Reconstructed the full per-sampled-frame
    detection log (not just track spans) at 2x stride and checked every track-to-track boundary
    directly against it. Confirmed a real mix of causes, correcting an oversimplification from
    the prior answer: some apparent "baby gaps" are actually just a DIFFERENT concurrent person
    (the woman) being detected in between, not a missed baby link at all (e.g. the single-frame
    track at sample 40, a small 31,803px box, is followed by 4 frames of a much larger,
    differently-positioned box that matches the woman's own track almost exactly) -- track spans
    alone conflate this, real per-frame detection logs don't. But genuine multi-frame detector
    dropouts are also real and common: 20 sampled frames across the video have ZERO detections
    at all (not a linking failure, an outright miss), including 4-in-a-row (samples 1320-1380,
    ~1.3 real seconds) and 3-in-a-row (samples 2260-2300) stretches.
    - **Tested the user's proposed fix: re-run detection on just a ~3x-larger crop (100% padding
      each side, "200% bigger") centered on the track's last known box, for every one of those 20
      zero-detection frames** -- testing whether the misses were a resolution/scale problem
      (a face too small relative to the full 1920x1080 frame for `det_500m` to find, but
      recoverable once effectively zoomed in, since the crop still gets resized up to the
      detector's own 640x640 input). **Result: only 1 of 20 recovered a face.** Not a resolution
      problem for the other 19.
    - **Visually confirmed why, via 4 representative crops**: a genuine, complete absence (the
      baby had moved entirely out of that spatial region -- one crop shows only a crib mobile and
      blinds, another only blinds, no face anywhere in frame); a real face turned fully away from
      camera (the back of the head, visible hair only -- no 2D detector, at any resolution, finds
      a face with zero facial features presented); and one edge case that was actually a
      different real crop-boundary issue (the WOMAN partially cut off at the crop's edge, not a
      baby miss at all). **None of these are fixable by searching harder in the same spatial
      region at higher effective resolution** -- the information a face detector needs (a
      forward-facing face) simply isn't present in that frame, at that location, for that
      reason.
    - **Follow-up (same day): tested the user's homography idea too -- a real, but ultimately
      misleading, improvement that a closer visual check corrected.** If the camera itself
      panned/shook (common in handheld home video), the subject could still be genuinely in
      frame, just spatially shifted -- a fixed-location search would miss it even if perfectly
      detectable. Estimated a global frame-to-frame homography (ORB features + RANSAC, typically
      100-800 inlier matches) between each track's last real frame and its gap frame, warped the
      last known box through it to get a motion-corrected predicted location, and searched there
      instead. **Raw result looked like a real win: 3/20 recovered vs. the static crop's 1/20 --
      a 3x improvement.** But visually inspecting all 3 "recoveries" (drawing the detected box on
      the actual crop) told a different story: **all three are the WOMAN's face, not the baby's**
      -- in every one, the baby's own head is visible in the same crop, genuinely turned away
      from the camera, still completely undetected. The apparent improvement was an artifact of
      the search region (whether static or motion-shifted) happening to also cover a different,
      easier-to-detect adult face nearby -- not a real baby recovery at all.
      **Corrected conclusion: the true baby-specific recovery rate is 0/20, under BOTH static and
      homography-corrected search.** This is more decisive than the raw numbers first suggested,
      and closes out the "can smarter spatial search recover the baby" question for this
      investigation -- no amount of relocating WHERE to search fixes a frame where the actual
      problem is that no forward-facing baby face exists at all. Hardening detection/tracking
      further has real diminishing returns for a subject that turns away and moves this much
      within a clip -- reinforces (rather than reopens) the standing conclusion above: leaning on
      gallery classification per surviving track, rather than continuing to invest in keeping a
      fast-moving/frequently-turned-away subject continuously tracked, is the more promising
      direction for Phase 3.

  - **Follow-up (same day): tested the user's optical-flow/tracker idea too -- a genuine visual
    tracker (not just re-detection) that follows the object itself frame-by-frame, independent
    of whether a face is oriented toward the camera. This produced the THIRD consecutive
    "apparent recovery, actually the wrong person" result, now a clear pattern worth stating as
    its own conclusion.** `cv2`'s CSRT/KCF/MedianFlow trackers need opencv-contrib, not present
    in this environment's build (only `TrackerMIL`, plus three deep-learning trackers needing
    external model files not downloaded) -- used `TrackerMIL`, seeded on each track's last known
    box, updated through EVERY raw (undecimated) frame across the gap (not just the sparse
    stride samples), checked against the real next detection's box via IOU at the far end.
    - **First pass (pure open-loop tracking, no mid-gap correction) got 2/14 gaps bridged
      (IOU>0.3)** -- a real, nontrivial-looking result. The user's own follow-up question caught
      a real gap in the test before it was over-interpreted: **"did we reinitiate when we lost
      the track then found a face again?"** -- correctly identifying that the test as originally
      built never checked for or used a fresh detection mid-gap to correct drift; it was pure
      open-loop tracking from one endpoint to the other with no correction opportunity, which
      would especially hurt the longest gaps (up to 160 raw frames, ~2.7s, with zero real anchor
      point in between).
    - **Visually checking the 2 "successes" first, before building the more complex
      reinitialize-on-reacquire version, immediately explained why they succeeded: both are
      the WOMAN's face, not the baby's** -- one crop shows the baby's head clearly present but
      turned away, completely untracked; the other shows only the baby's arm, no head visible at
      all. The tracker had drifted onto (or was tracking, from the start, a box that actually
      included/favored) the adjacent, larger, more consistently front-facing adult, not the
      harder subject the gap was nominally about. **True baby-specific bridging success: 0
      (of however many of the 14 gaps genuinely belong to the baby, which is fewer than 14 once
      the woman's own easier gaps are excluded).**
    - **This is now the THIRD independent method (static re-detection, homography-corrected
      re-detection, and continuous appearance tracking) where an apparent "recovery" turned out,
      on visual inspection, to be the wrong person entirely** -- not three separate weak
      results, but one consistent pattern: whenever a search region is widened, relocated, or
      tracked forward in time near where the baby was last seen, it reliably catches the nearby
      easier adult face instead, because she is more often correctly-oriented and more visually
      stable than the baby is at exactly the moments the baby's own detection fails.
    - **Built the reinitialize-on-reacquire version anyway, per the user's explicit request,
      rather than treating it as moot** -- and it surfaced two more real, useful findings rather
      than just reconfirming the negative. First, a real bug: `cv2.TrackerMIL.init()` crashes
      (`assertion failed: !posSamples.empty()`) when reinitialized on a degenerate box (out of
      frame bounds or too small after clamping) -- fixed by clamping the reacquired box to frame
      bounds and requiring a minimum 10px size before reinitializing. Second, and more
      important: **re-ran detection on every raw frame within each gap (not just the sparse
      stride samples) and reinitialized the tracker whenever a fresh detection appeared near its
      current position** -- this also exposed exactly how contaminated the earlier "14 gaps"
      figure was: only 4 of the 14 are genuine baby-to-baby (same-identity) transitions at all,
      using the already-known gallery-classification labels by span; the other 10 are secretly
      a handoff between the woman and the baby (or, in 2 cases, woman-to-woman) -- gaps that can
      never be a valid "bridge" since they're different physical people, confirming exactly why
      the prior two "successful bridges" (both later shown to be her) were never going to be
      baby recoveries in the first place.
    - **Real result on the 4 genuine baby-to-baby gaps: 1/4 bridged successfully (IOU=0.523),
      visually confirmed correct this time** -- red (tracked) and green (real next detection)
      boxes both land on the baby's own face, held up in the air against a plain background,
      clearly separated from the woman's face below. **This is the first genuinely-confirmed
      baby-specific recovery in this entire investigation**, softening the otherwise consistent
      "search strategy never helps" pattern from the three prior methods -- under the right
      circumstances (the baby isolated against a simple background, not immediately adjacent to
      the woman's own face), continuous tracking with periodic re-detection-based correction
      really can carry a track through a real multi-frame detection gap.
    - **But this remains a narrow, not general, result: 3 of 4 genuine gaps still failed even
      with reinitialization** (two ended at IOU=0.000, one very low at 0.074) -- the technique
      works when conditions are favorable, not as a general fix for the baby's fragmentation.
      Combined with the still-real underlying causes established earlier (genuine absence from
      the region, face turned fully away, frequent close adjacency to the more dominant adult),
      this qualifies rather than overturns the standing conclusion: detection/tracking hardening
      has a real but limited ceiling for a subject this mobile, and gallery classification per
      surviving track remains the more broadly reliable direction for Phase 3 -- but a future
      real implementation may still be worth including a lightweight reacquire-tracking pass as
      a cheap, occasionally-effective supplement, not a replacement, for it.

  - **Final combined-pipeline test (2026-09-08), per the user's request to "test everything, try
    to get the groups low": every validated win from this session run together, plus a real
    lesson about trusting group-count numbers without exhaustively re-verifying every group.**
    Combined: deinterlacing, 2x sample density, plain IOU tracking, a properly-verified
    reinitialize-on-reacquire bridging pass (this time gated on BOTH spatial IOU AND a real
    embedding-similarity check via det_10g re-detect+encode on both sides of the candidate merge
    -- not hardcoded gallery labels, which don't exist for a fresh video in real use), best-2-
    frame det_10g re-detection for representative embeddings, and the same must-link/cannot-link
    complete/average-linkage clustering sweep. Clothing histogram (idea 3) excluded, already
    shown to hurt.
    - **Bridging step: 0/4 spatial candidates survived the embedding check this run** -- all 4
      failed at the det_10g redetect stage itself (couldn't even re-find a face in the padded
      crop), even though the live det_500m-based reacquire loop had found something there with
      decent IOU. This is a real, informative result, not a bug: it shows these specific
      borderline cases are sensitive enough to flip between "found" and "not found" depending on
      which detector model looks at them, and the stricter verification correctly refused to
      merge on that shaky a basis -- appropriately conservative behavior, even though it means
      the earlier session's 1/4 narrow win didn't reproduce under this run's specific frames.
      Track count stayed at 50 (no bridging merges applied).
    - **Clustering alone reached the lowest group counts of the whole investigation as the
      threshold loosened: 13 groups (cos=0.45) -> 10 (0.40) -> 8 (0.35) -> 6 (0.30), average
      linkage.** The woman's own two groups (4-track and 15-track) stayed completely stable
      across this entire sweep -- never merging with each other at any threshold tested, all the
      way down to 0.30 -- confirming (again) that her own split is a real, threshold-independent
      limit, not something a looser cutoff fixes. All of the *additional* merging as the
      threshold loosened happened among the smaller baby-labeled groups instead.
    - **Real, corrected finding from visually re-checking every group at every threshold, not
      just the largest ones: a genuine false merge exists, and it was there earlier than first
      caught.** At cos=0.30, one group (spans `220,940,1260,2340,2740,3200`) clearly shows the
      woman's face (glasses, unmistakable) mixed into what should be an all-baby group. Checking
      backward through looser-to-tighter settings, this exact group (same span membership) is
      present unchanged all the way from cos=0.30 up through cos=0.45 -- meaning it was NOT a
      new failure introduced by pushing the threshold lower; it was already there in the very
      first (13-group, cos=0.45) contact sheet checked this run. On the first pass, one crop in
      that group had been called "possibly just blur/background, hard to tell" rather than
      correctly flagged -- a real miss in the visual-verification discipline this project
      otherwise follows carefully, not a new bug in the pipeline. Given this same group's
      membership is also identical to what the standalone (pre-combined) 2x-stride run reported
      as its own 6-track group at cos=0.5, this same contamination was almost certainly *already*
      present in that earlier "15 groups, spot-checked clean" result too -- the spot-check that
      run only closely inspected the largest, most obviously-interesting group (the 17-track
      glasses-woman cluster), not every single smaller group.
    - **Conclusion: mechanically minimizing the group count is not a viable path to a lower,
      genuinely correct answer -- it trades real correctness for a smaller-looking number, and
      the trade can be invisible unless every single group is re-verified, not just the largest
      or most interesting ones.** This reinforces, more sharply than any single result so far,
      the project's own established discipline (visual verification before trusting a cluster
      count) -- and specifically that "verify the big groups" is not sufficient; small groups
      need the same scrutiny, since a false merge can hide there just as easily and be easy to
      miss at a glance. **The gallery-classification approach (idea 4) remains the only method
      in this entire investigation that achieves both a low count (all of one person's scattered
      tracks collapsing to a single real identity) and zero observed contamination risk** --
      confirming it as the right primary mechanism for Phase 3, with in-video clustering kept as
      a cheap pre-filter (to avoid re-classifying every single frame) rather than trusted as the
      source of a final, low group count on its own.

  - **Generalization check across other real videos of comparable length (2026-09-08), per the
    user's question ("this video is difficult, what about others?").** Every result in this
    investigation up to this point came from a single fixture (`00023.MTS`, 112s) -- worth
    checking whether its specific difficulty (a person who turns away/moves constantly,
    fragmenting badly, plus 3 similarly-aged siblings making even gallery classification
    genuinely ambiguous for one of them) is typical or unusual. Ran the same combined pipeline
    (deinterlace-if-needed, 2x density, IOU tracking, det_10g re-detect on best-2 frames,
    clustering sweep, gallery cross-check) against the two other real fixtures closest in length:
    - **`20191005094939.m2ts` (56s, interlaced, HD)**: only 18 raw tracks (vs. `00023.MTS`'s 50)
      -> 9 groups at average/cos=0.5. **Gallery cross-check was dramatically cleaner**: 15 of 18
      tracks (83%) confidently and unambiguously matched a single real child, "Nathaniel Lewis,"
      with the one remaining track (a brief adult cameo) correctly and separately matching
      "Jessica Lewis" -- the same woman from `00023.MTS`, appearing in a different family video,
      which is exactly what a real family library should produce. No 3-way sibling ambiguity
      here at all -- confirms `00023.MTS`'s baby-classification difficulty is a real property of
      that specific case (multiple similarly-aged siblings), not a general weakness of the
      gallery-classification approach itself.
    - **`Bear Hands.wmv` (245s, low-resolution 576x432, older/degraded wmv1 footage with real
      decode corruption -- `ffmpeg` logged genuine macroblock errors during extraction, not just
      warnings)**: only 10 raw tracks despite being by far the longest video tested -> 6 groups.
      Contact-sheet crops were visibly blurry, small, and color-shifted, making visual
      verification alone much harder than on the other two videos. **Gallery cross-check
      surfaced a different, genuinely new failure mode: 0 of 10 tracks matched anyone at all**,
      and not narrowly-missed -- similarities were uniformly very low (0.15-0.24, well under the
      0.394 threshold, not close). This is NOT the same problem as the baby's ambiguity (multiple
      close candidates); it's either genuine strangers not covered by this family's gallery, or
      (more likely, given the visibly degraded source and the real decode corruption) embeddings
      too noisy from poor input quality to match confidently even if the person is in the
      gallery. **Real, newly-surfaced caveat for Phase 3: gallery classification's reliability is
      itself conditional on decent embedding quality** -- it isn't a magic fix that works
      regardless of source video quality, and old/degraded/low-resolution footage may need to be
      flagged as lower-confidence or handled differently rather than assumed to benefit the same
      way clean HD footage did in the other two tests.
    - **Overall conclusion**: `00023.MTS`'s difficulty was real but not universal -- one other
      video (the m2ts clip) validated the whole approach cleanly and even more convincingly than
      the hard case did, while the third (the degraded wmv) surfaced a genuinely different,
      independent limitation (source quality, not identity ambiguity) worth tracking separately.
      Phase 3's eventual design should account for both failure modes as distinct, expected
      cases -- not treat `00023.MTS`'s specific baby-sibling-ambiguity problem as the only thing
      to solve for.

  - **Tried a genuinely different embedding CNN alongside insightface (2026-09-08), per the
    user's question ("what if we used another CNN?")** -- `facenet-pytorch`'s
    `InceptionResnetV1(pretrained='vggface2')`, a different architecture trained on a different
    dataset, installed with `pip install facenet-pytorch --no-deps` (plain `pip install` would
    have pulled ~2-3GB of redundant CUDA wheels since `torch`/`torchvision` were already present
    for other reasons in this environment). Both models were fed the IDENTICAL aligned crop per
    face (`insightface.utils.face_align.norm_crop` at the real 5-point kps, 112px -- the
    resolution insightface's own template requires -- then resized to 160px for facenet's input)
    so the embedding model was the only variable, run against the same `00023.MTS` tracks used
    throughout this investigation.
    - **The core finding replicates under a second, independent model: the glasses-woman still
      splits into 2 stable groups under facenet too** (a 6-track and a 13-track group, at every
      threshold tested 0.6 down to 0.3) -- real, convergent evidence that this specific split is
      a genuine embedding-variability property of her actual appearances in this video, not an
      artifact of insightface's particular training data or architecture.
    - **But the two models don't agree on everything -- their clustering compositions genuinely
      differ**, especially for the smaller, harder-to-place tracks. Most notably: the specific
      false merge found in the combined-pipeline test (insightface's group mixing her face into
      spans `220,940,1260,2340,2740,3200`) does NOT reproduce identically under facenet -- `(940,
      940)` lands as its own clean singleton instead of joining that group, and `(220,240)`
      separates out cleanly with no contamination visible in either. This doesn't prove facenet
      is more accurate in general (not independently verified against ground truth beyond visual
      inspection, and it has its own different small-group placements that weren't individually
      checked), but it demonstrates the two models are not making identical mistakes.
    - **This points at a real, promising direction not yet built: agreement-gated merging** --
      only trust a track-to-track (or track-to-gallery) merge when independently-trained models
      concur, rather than relying on any single embedding space's judgment call alone. Given the
      two models here already disagreed on exactly the case that was shown to be a real false
      merge, requiring agreement is a plausible, concrete way to catch at least some of the
      contamination risk this investigation's clustering approach keeps running into -- worth a
      real, systematic test (not just this one spot-check) before being treated as validated.

  - **Tried the opposite of agreement-gating too (2026-09-08), per the user's explicit
    preference for this use case ("I'm OK with a few wrong merges, I'd rather have few
    faces")**: union-merge instead of intersection -- two tracks merge into the same final group
    if EITHER model's own clustering (insightface OR facenet, same must-link/cannot-link
    constraints, same cos=0.5 threshold) placed them together, combined via union-find over all
    50 tracks. **Real, large win for this specific goal**: 15 groups (insightface alone) and 11
    groups (facenet alone) collapsed to just **5 final groups** -- and critically, **all 19 of
      the glasses-woman's track spans across the whole video merged into one single, completely
      clean group** (visually confirmed via contact sheet -- no baby contamination in any of the
      10 sampled crops), finally achieving the full single-identity consolidation that eluded
      every method tried earlier in this investigation (bipartite matching, complete/average
      linkage at any threshold on either model alone, deinterlacing, 2x sampling, reinit-tracking
      bridging).
    - **The known cost showed up exactly where predicted, and only there**: one of the other 4
      groups (13 tracks, otherwise all baby crops) shows her glasses at the edge of 2 of the 10
      sampled crops -- the same specific false merge already found in the insightface-alone
      combined-pipeline test, which survived here because union-merge can only ADD merges beyond
      what either model does alone, never remove a mistake either one makes independently. The
      other 3 groups (6, 11, and 1 track) showed no contamination in their sampled crops.
    - **Conclusion: union-merge is a real, working technique for exactly the tradeoff the user
      asked for** -- large group-count reduction, with contamination risk concentrated (not
      spread evenly) since it only ever inherits mistakes that already existed in at least one
      single-model result, rather than inventing new ones. For a use case that explicitly
      prioritizes fewer final identities over avoiding all false merges, this is the best result
      of the whole investigation on that specific axis -- the opposite finding from the
      agreement-gating idea above, and both are legitimate choices depending on which failure
      mode (missed consolidation vs. occasional wrong merge) is more costly for the actual
      product use case.

  - **Batch-ran the union-merge pipeline across 12 more real videos (2026-09-08), per the user's
    request to check beyond the one video this whole investigation was built on.** Selected from
    the real production library (`Our_Home_Videos/2019`, read-only -- `ffprobe`'d a random sample
    of 40 real files down to 12 with duration roughly comparable to `00023.MTS`, 50-280s each),
    copied into the dev/test container via a direct `docker exec cat | docker exec tee` pipe
    (never touching a host path, since `docker cp` writes through a filesystem view this
    session's sandboxed shell can't see -- the same workaround noted earlier in this file). All
    12 processed successfully in one batch (~25 minutes total, models loaded once): confirmed
    **production stayed completely unaffected throughout** (checked directly after the user
    asked mid-run -- `picasa_api` uptime, CPU/memory, and a live `/api/images/` request all
    normal; every operation involved was a plain read `cat`, nothing that touches or restarts
    the container).
    - **A striking, consistent numeric pattern held across all 12 videos**: facenet produced
      FAR fewer groups than insightface at the identical cos=0.5 threshold, every single time
      (e.g. 49 vs 16, 36 vs 9, 30 vs 12, 25 vs 15) -- never once the other way around. This is
      too consistent to be per-video noise; it means the two models' raw cosine-similarity
      distributions aren't naturally comparable at the same threshold value (facenet's same-
      person similarities apparently cluster tighter/higher at this crop size and normalization
      than insightface's do) -- worth remembering before assuming facenet is simply "the more
      accurate" model based on group count alone; the difference is at least partly a
      threshold-calibration artifact, not necessarily better identity discrimination.
    - **Union-merge group counts across all 12** (tracks -> insightface-alone / facenet-alone /
      union): 92->49/16/**8**, 60->25/15/**8**, 42->22/10/**6**, 50->30/12/**8**, 22->5/4/**3**,
      41->16/8/**8**, 28->8/4/**3**, 21->7/3/**2**, 116->36/9/**5**, 22->7/4/**3**,
      29->16/5/**4**, 28->11/5/**3** -- union always at or below the smaller individual model's
      count (mathematically guaranteed, confirmed empirically: video 3 hit union=fn exactly,
      meaning insightface's own clustering added nothing beyond what facenet already merged on
      its own that time), with real additional consolidation beyond either single model in most
      of the other 11.
    - **Visually spot-checked 2 of the 12** (not an exhaustive per-video audit -- time-boxed
      given 12 already-heavy pipeline runs): one video dominated by a single child across nearly
      the whole clip (97 of 116 tracks landed in one union group, visually consistent throughout,
      one ambiguous-looking crop in a separate 10-track group flagged but not conclusively
      resolved) and one showing 3 genuinely distinct real people (a child plus two different-
      haired adults) cleanly separated with no visible cross-contamination in any of the 3 final
      groups -- a clean, correct multi-person case, not just a single-dominant-subject one.
    - **Conclusion: the union-merge approach's group-count reduction generalizes well beyond the
      one hard video this session was built around**, and the two spot-checks (a single-dominant-
      subject case and a genuine multi-person case) both looked visually sound. **Caveat, stated
      plainly rather than glossed over**: only 2 of 12 were actually visually verified end to
      end -- the other 10 are trusted on the numeric pattern and the two spot-checks' consistency
      alone, not individually confirmed. Given this session's own repeated lesson (a false merge
      was found in a "spot-checked clean" result earlier by not checking every group), the
      remaining 10 videos' union results should be treated as provisionally promising, not fully
      validated, if this work is picked up again.

  - **Still open, deliberately deferred**: the ffmpeg-side frame-selection optimization (skip
    decoding unsampled frames) -- worth revisiting once real Phase 3 usage shows decode cost
    actually matters at scale. Everything else from the investigation above (stride, gap
    tolerance, aggregation, schema shape) has now been folded into a settled design below.

- **Phase 3 design, agreed (2026-09-08), following the whole investigation above.** Reuses the
  existing `Face` model rather than a parallel `VideoFace` model -- a video-derived face plugs
  directly into the same classification/tagging/gallery pipeline every image-derived face
  already uses (`poss_identN`, `declared_name`, `validated`, `rejected_fields`, thumbnails, bulk
  review), rather than needing its own parallel machinery.
  - **Granularity: one `Face` row per final union-merge group, not per track.** The user's own
    framing: "I'm not aiming for complete accuracy, just an idea of who's likely in videos" --
    given that, the per-track granularity originally proposed (for later un-merging a wrong
    union-merge decision) isn't worth the extra complexity.
  - **New schema fields**: `source_video_file` (FK to `VideoFile`, nullable, sibling to the
    existing `source_image_file`, with the existing planned `CheckConstraint` extended to a
    two-way XOR); `video_first_timestamp_seconds` / `video_last_timestamp_seconds` (nullable
    `FloatField`s -- just first/last appearance, no full segment list, per the user's call that
    completeness isn't the goal here). Everything else on `Face` (`face_encoding_512`, `kps`,
    box fields, thumbnails, `poss_identN`/`weight_N`, `declared_name`, `validated`,
    `rejected_fields`, `verification_cluster_group`) is reused unchanged.
  - **Ingest pipeline** (per `VideoFile`, run once at ingestion, not a live/on-demand
    computation): (1) deinterlace-if-needed (gate on `ffprobe`'s `field_order`), sample at 2x
    the original stride, detect with `det_500m`; (2) IOU-track (grow 25%/IOU 0.3/gap-tolerance
    1 sample); (3) per track, best-2-frames-by-`det_score*area`, re-detect each with `det_10g`,
    encode with insightface; (4) cluster under insightface embeddings (average linkage, cos=0.5,
    must-link same-track/cannot-link temporally-overlapping tracks) and separately under facenet
    embeddings (same constraints) -- facenet computed transiently, never stored, matching the
    user's call that it isn't worth persisting; (5) union-find over both clusterings ->
    `video_track_group`; (6) pool every member track's representative-frame embeddings, take the
    mean, **trim any frame whose cosine similarity to that mean falls below a threshold** (in the
    neighborhood of the existing classification thresholds, e.g. ~0.3-0.4 -- exact value not yet
    pinned), recompute the mean from survivors -- this becomes the group's stored
    `face_encoding_512`; (7) classify that centroid against the real gallery via the existing
    `classify_unassigned()` bucketed-threshold gate, unchanged -- a confident match populates
    `poss_ident1`/`weight_1` only (never `declared_name` directly), since **auto-matched groups
    still go through the same human confirmation pass**, per the user's explicit call; (8)
    thumbnail selection: if confidently matched, compute each pooled candidate frame's own
    `sim_99th` against that specific matched person's gallery and pick the highest-scoring frame;
    if unmatched, **just pick the largest-box frame** (no quality-score formula needed, per the
    user's simplification); (9) materialize the `Face` row -- box/kps from the selected
    thumbnail frame, thumbnails generated via the existing image-thumbnail code path,
    `face_encoding_512` set to the trimmed centroid, `video_first_timestamp_seconds`/
    `video_last_timestamp_seconds` from the group's overall min/max, `source_video_file` set,
    `declared_name` left at the blank sentinel.
  - **New scheduled task**: a `face_manager`-side Celery task analogous to `face_extraction`,
    processing unprocessed `VideoFile` rows, same advisory-lock/`isProcessed` convention used
    elsewhere in this codebase.
  - **Explicitly out of scope for the backend**: the bulk-review UI is a frontend
    responsibility (confirmed with the user), no backend endpoint changes anticipated beyond
    what already exists for `Face` bulk operations.
  - **Dependency landed and deployed the same day**: `facenet-pytorch==2.6.0` added to
    `Dockerfile_picasa` (both branches) via `pip3 install --no-deps` -- its own package metadata
    pins `torch<2.3`/`torchvision<0.18`/`Pillow<10.3`, directly conflicting with what's already
    pinned in this image (`torch==2.13.0`/`torchvision==0.28.0`/`Pillow==12.3.0`); a plain
    `requirements.txt` entry would have failed to resolve or downgraded those. Verified in a
    throwaway build first (imports cleanly, produces correct 512-d output, doesn't disturb the
    already-pinned versions) and via the real fast test suite (334/334 passing) before touching
    the live image. Pretrained weights (`20180402-114759-vggface2.pt`, ~107MB) pre-fetched at
    build time into `/root/.cache/torch/checkpoints/` rather than left to download at runtime --
    confirmed the container actually runs as root (the `user`/`usergrp` created in the
    Dockerfile is unused, no `USER` directive ever switches to it), so this cache path is the one
    that's actually hit later. Real `picasa_img` rebuilt and `picasa_api` recreated; verified
    live afterward: `facenet_pytorch` imports and loads from cache with no download,
    `manage.py check`/`migrate --check` clean, a real `/api/images/` request still returns the
    expected `403`, and all Celery tasks (including the not-yet-video-specific ones) still
    registered. No schema/migration/pipeline code has been written yet -- this lands the runtime
    dependency only, ahead of the actual feature code described above.

  - **DONE (2026-09-08): Phase 3 schema + pipeline built and tested on `backend_upgrade`.** `face_manager/migrations/0011_face_source_video_file_and_more.py`
    adds `Face.source_video_file` (nullable FK to `VideoFile`, CASCADE),
    `video_first_timestamp_seconds`/`video_last_timestamp_seconds` (nullable `FloatField`s), and
    a `CheckConstraint` enforcing exactly one of `source_image_file`/`source_video_file` --
    `Face.save()`'s box-dimension check updated to read height/width from whichever source is
    actually set (previously hardcoded to `source_image_file`, which would have crashed on any
    video-sourced row). Migration applied cleanly against the real dev DB (confirms every
    existing row already satisfies the new constraint) and against a fresh test DB.
    - **`face_manager/video_face_pipeline.py`** implements the full agreed design: deinterlace-
      if-needed + 2x-density sampling + `det_500m` detection, IOU tracking, per-track best-2-
      frame `det_10g` re-detection + insightface encoding, dual clustering (insightface and
      facenet, transient/never stored) with the same must-link/cannot-link constraints validated
      throughout this investigation, union-merge, one-pass trimmed-mean centroid (drop pooled
      frames below a 0.35 cosine-similarity floor to the plain mean, recompute from survivors),
      and gallery classification -- reusing `classify_unassigned()` completely unmodified rather
      than re-deriving its branch logic. Thumbnail selection is two-phase to resolve the real
      chicken-and-egg dependency (classification needs an already-saved Face row; the row's
      thumbnail choice depends on the classification result): create+save with a provisional
      largest-box thumbnail first, run the real `classify_unassigned()`, and only if it produces
      a confident match (`poss_ident1` not one of the ignore sentinels) re-pick the thumbnail as
      whichever pooled frame has the highest `sim_99th` against that *specific* matched person's
      own gallery slice and re-save.
    - **Deliberately structured as pure functions (`_iou_track`, `_cluster_track_faces`,
      `_union_merge_groups`, `_trimmed_centroid`) separate from the Django/ONNX orchestration
      layer (`VideoFaceExtractor`)** -- the pure functions take plain lists/arrays, have no video-
      decode or DB dependency, and are unit-tested directly with synthetic embeddings (the same
      `_embedding()` near-orthogonal-base-direction helper `VerificationClusterGroupTests`
      already uses), while the orchestration layer is exercised only by a real-inference
      integration test.
    - **New task**: `face_manager.video_face_extraction` (`face_manager/tasks.py`), same
      Postgres-advisory-lock convention as `face_extraction` -- processes every
      `VideoFile.objects.filter(isProcessed=False)` row, marks `isProcessed=True` regardless of
      success/failure (same "don't retry a failure forever" reasoning as the image pipeline's
      corrupted-file handling; a real per-video failure is logged, not yet surfaced anywhere an
      operator would see it without checking logs -- no `FailedVideoFile`-style tracking added
      for face-extraction-specific failures, a deliberate scope cut). **Deliberately NOT added to
      `CELERY_BEAT_SCHEDULE` yet** -- building and testing the pipeline is a smaller, safer step
      than turning it loose on the real, multi-thousand-file production video library
      automatically; scheduling (and the real backfill this implies) is left as a separate,
      explicit decision for whenever the user is ready.
    - **Testing**: 19 new tests in `face_manager/tests.py` -- 15 fast, pure-function unit tests
      (`VideoFaceIOUTrackingTests`, `VideoFaceClusterTests`, `VideoFaceUnionMergeTests`,
      `VideoFaceTrimmedCentroidTests`) covering track linking/gap-tolerance, must-link/cannot-
      link clustering, union-vs-intersection merging, and outlier-trimmed centroids; plus 2
      slow-tagged real-inference tests (`VideoFaceExtractorRealInferenceTests`) against the real
      `IMG_0760.MOV` fixture (7.6s, already used elsewhere in this investigation), following the
      same `ENCODINGS_PKL_FILE`-override convention `LoadEncodingsCachingTests` already
      established for a test environment where `/models/` doesn't exist. Full fast suite:
      349/349 passing (334 baseline + 15 new). Real-inference run confirmed correct, sane
      behavior end to end against a genuine video: 1 face group produced (this clip is
      essentially one person throughout, so a single clean union-merge group is the CORRECT
      outcome, not a bug), falling back correctly to the `.ignore` sentinel with weight 1.0 since
      the dev DB's tiny synthetic gallery has no real match for this person -- exercising the
      "no confident match, keep the provisional largest-box thumbnail" branch exactly as
      designed.

- **Phase 4 (not started)**: `VideoFileSerializer`/viewset, a `media_type` discriminator for the
  slideshow/frontend to branch `<video>` vs `<img>` (frontend side out of scope for this repo).
- **Phase 5, newly identified (2026-09-07), not started -- transcode pipeline, likely required
  before Phase 4 is actually usable.** Prompted by the user asking about progressive-playback
  slideshow integration. HTML5 `<video>` already supports progressive playback for free via HTTP
  byte-range requests (the browser buffers the first chunk and starts playing before the rest
  streams in) -- but that only works if (a) the codec is browser-playable at all, which most of
  this library's real source codecs are NOT (`.wmv`, `.avi`, `.mts`, `.mpg` all need transcoding
  to H.264/mp4 first -- `.mp4`/`.mov`/`.m4v` from phones may already qualify, not yet checked),
  and (b) the mp4's `moov` atom (metadata) is at the front of the file (`ffmpeg -movflags
  +faststart`), or the browser must download the whole file first just to find it. So Phase 4
  likely can't just be a thin serializer/viewset over the original files -- it probably needs a
  real transcode step (new output files, own disk footprint, own processing time/queue) ahead of
  it. **Deliberately waiting on the full backfill (in progress, see above) to finish before
  scoping this** -- want real numbers (total footage/duration, codec breakdown across the actual
  library) to estimate transcode disk space and processing time before designing this phase.

  **Real numbers now in (2026-09-07), backfill and `VideoFile.file_size_bytes` both done.**
  Added `file_size_bytes` (`BigIntegerField`, migration `filepopulator.0008`, populated via
  `os.path.getsize()` in `create_video_file()`) plus a one-time `backfill_video_file_size`
  management command for rows ingested before the field existed -- deployed (migrate-then-restart,
  additive column, safe) and run for real: **6,946/6,946 rows backfilled, 0 files missing from
  disk**. Real library footprint: **647.6 GB total, 95.5 MB average file size**. Codec x size
  breakdown: h264 366.7GB (4,456 files) + vp9 0.3GB (38 files) = **~367GB already browser-native,
  no transcode needed**; the remaining **~281GB would need transcoding** for universal playback --
  mpeg4 130.5GB (only 96 files -- old high-bitrate camcorder footage, huge per-file average),
  hevc 68.7GB (821 files, Safari-native but not universal), mjpeg 34.4GB (849 files), mpeg2video
  38.0GB (89 files), mpeg1video 8.2GB (411 files), h263/wmv1-3 ~0.9GB combined (186 files). So
  **roughly 57% of the library is already web-playable as-is** -- Phase 5's transcode pipeline
  mainly needs to cover the other ~281GB, not the whole library. Still not designed/started --
  this closes out the scoping-data gap, not the phase itself.

**Backend geocoding — implemented, just needs test coverage.** Nominatim-based reverse geocoding
was fully backfilled and runs on a schedule (`filepopulator.geocode_new_images`), but per the
user (2026-09-04) has no test exercising it yet. Add real test coverage for the geocoding path
(likely mocking the Nominatim HTTP call, given its rate-limit policy) before considering this
fully done.

**DONE (2026-09-10): fixed a real Nominatim rate-limit incident (a batch of "unknown" locations
turned out to be swallowed real failures, not genuine empty results), added a 150m proximity-reuse
optimization to make the resulting backfill cheap, found and fixed a real chain-drift bug in that
same optimization (caught before wide rollout, but real production data was briefly corrupted and
had to be remediated), and re-enabled the hourly task.** Root causes (all in
`filepopulator/geocode.py`, fixed and deployed to `master`):
- geopy's `RateLimiter` defaults to `swallow_exceptions=True` -- a real transient failure
  (timeout/429/network blip) after retries was silently converted to `None`, indistinguishable
  from "Nominatim genuinely found nothing here." Fixed: `swallow_exceptions=False` on both the
  reverse (batch) and forward (interactive-correction) limiters.
- Locality extraction was too strict (only `city`/`town`/`village`/`hamlet`/`suburb`) -- relaxed
  to also accept `municipality`/`county`/`state_district`/`borough` before giving up. Plus a new
  offline last-resort fallback, `find_nearest_named_place()` (nearest place in `major_places.csv`
  regardless of population), marked via `GeocodeCache.locality_is_approximate` so nothing
  downstream mistakes it for a real precise geocode.
- **The actual severity culprit**: `_get_nominatim_geocode()`/`_get_nominatim_forward_geocode()`
  built a brand-new `RateLimiter` on every single call -- once per coordinate inside
  `run_geocoding_backfill`'s loop. `min_delay_seconds` is enforced via *instance* state
  (`RateLimiter._last_call`), so a fresh instance had never made a call before and every
  coordinate got waved through with zero actual delay -- the "N seconds between requests" was
  never really happening across a batch run, which is very likely what got the server's IP
  rate-limited/blocked in the first place. Fixed: both limiters are now module-level singletons,
  built once and reused for the process's lifetime. Delay raised to 15s (4/min), matching
  Nominatim's stated usage policy for "scripts running continuously or at regular intervals."
- Interactive correction path made fail-fast (`max_retries=0`) -- a rate-limited retry-with-wait
  was taking 23+ seconds, blowing past axios's 15s client timeout and losing the specific error
  message in the frontend.
- The hourly `geocode_new_images` Celery task was temporarily disabled while the above landed and
  the rate-limit cooldown was confirmed cleared (a plain `requests.get(...)` against Nominatim
  returning 200, not 429) -- **re-enabled same day** once confirmed.

**Proximity-reuse optimization, added because the real remaining backlog (~1278 uncached
coordinates) looked far more expensive than it actually was.** A photo library has a lot of
"wandered the same block across visits" GPS noise -- `GeocodeCache.ROUND_DECIMALS` only collapses
coordinates into ~11m cache-key cells, so two shots 50-100m apart still land in different cells
and would each cost a separate Nominatim call under the old code. Measured against real production
data before building anything: of 1278 then-uncached coordinates, 1059 were within 150m of an
already-successfully-geocoded coordinate, and clustering the true "new area" points against each
other got the real minimum Nominatim-call count down to 208 -- roughly 52 minutes at 15s/call,
not the ~5.3 hours a naive 1-call-per-coordinate estimate implied. `GEOCODE_REUSE_RADIUS_KM = 0.15`
(tight enough to be confident it's the same address/block, not just "same neighborhood") --
`_find_nearby_precise_geocode()` checks a coordinate against every already-known PRECISE (real
Nominatim tag, never the offline fallback) result before calling Nominatim, copying
locality/county/state/country/display_name directly if one's found within radius, no network call
consumed. Candidates are loaded once from `GeocodeCache` at the start of a run and grown in-place
as the run resolves its own coordinates, so later coordinates in the same run can reuse earlier
ones too, not just rows that predate the run.

**Real chain-drift bug found and fixed the same day, before wide rollout but not before some real
production data was briefly corrupted.** The first version of the reuse optimization above added
EVERY resolved coordinate -- including ones resolved via the reuse check itself, not just genuine
Nominatim results -- back into the reuse-candidate pool. That lets a sequence of points spaced just
under the 150m radius apart (a completely realistic shape for a real GPS trace along a street or
across someone's regular haunts in a metro area) each individually pass the "within 150m of the
previous point" check while drifting arbitrarily far, hop by hop, from the one real Nominatim
result the whole chain actually traces back to -- caught by the user asking directly whether the
reuse check could chain this way before the feature had been running long. **Confirmed as a real,
already-manifested bug, not just a theoretical risk**: the production backfill had been running
for ~40 minutes with the buggy code before the fix landed. Direct verification against the rows it
had already written found a coordinate 14m from a genuine, already-cached "Fairborn" anchor that
had been labeled "Beavercreek" instead -- inherited through a multi-hop chain rather than found
against its own actual nearest real anchor. **Fixed**: a reused result is never added back to the
candidate pool -- only genuine, Nominatim-confirmed results (loaded at start, or produced by a real
call during the run) ever seed further reuse, so any reused row's actual distance to the reason it
got its answer is always bounded by the reuse radius itself, never a multi-hop accumulation.
Covered by a new regression test (`test_reuse_does_not_chain_through_a_previously_reused_result`)
that reproduces the exact shape (three points ~100m apart in a line; the third must not inherit
the first's locality through the second). **Data remediation**: since this was the very first run
of a brand-new feature, every row with `raw_response IS NULL, lookup_failed=False,
locality_is_approximate=False, geocoded_at` set was unambiguously a reuse-hit from the buggy run --
821 such rows were deleted outright (`ImageFile.geocode` is `on_delete=models.SET_NULL`, so linked
images just fall back to needing re-geocoding, no cascade risk) rather than trying to cherry-pick
only the provably-wrong ones, since the detection method used to find the one confirmed-bad row
could easily have missed subtler cases where a chained value happened to coincidentally match a
genuine nearby anchor's name. The backfill was re-run with the fixed code afterward.

**Also added the same day: retrying previously-failed coordinates.** `run_geocoding_backfill`'s
"what's missing" query only checked whether a coordinate had *any* `GeocodeCache` row at all --
once a coordinate got a row, even a `lookup_failed=True` one, it was permanently treated as
"already cached" and never retried, even after whatever caused the failure was long since
resolved. Found 80 real production rows stuck this way, all `Non-successful status code 429` --
exactly the rate-limit storm this session's other fixes addressed. Now retries every
`lookup_failed=True` row (updating the existing row in place rather than creating a new one,
avoiding the unique `(lat, lon)` constraint), processed before brand-new coordinates each run.

**Status at end of session**: the corrected backfill was re-launched against production
(`docker exec -d picasa_api ... > /tmp/geocode_backfill2.log`) and was still running when this
session wrapped up. Check `GeocodeCache.objects.filter(lookup_failed=True).count()` (should trend
toward 0, modulo any genuinely-still-rate-limited retries) and the log's `FINAL:` line for the
real succeeded/failed/reused_nearby/retried counts if picking this up again.

**DONE (2026-09-04): stripped out the legacy `rest_framework_simplejwt` auth path.** The user
believed the external client project that depended on it (`/api/token/obtain/`,
`/api/token/refresh/`) had since dropped that dependency. Checked production logs before touching
anything: only 3 hits ever (within available log retention) to `/api/token/obtain/`, all on
2026-08-28 (about a week prior), all `Unauthorized` (failed auth attempts, not successful logins),
zero hits ever to `/api/token/refresh/`, and nothing at all in the week since — supported removing
it. **Important distinction preserved**: `PyJWT` itself (the `import jwt` package) is NOT related
to `rest_framework_simplejwt` and was correctly left alone — it's a separate, actively-live
dependency used by `api/authentication.py`'s `AutheliaOIDCAuthentication` (validates the
PhotoVerify mobile app's Authelia OIDC bearer tokens, RS256/JWKS). Removed: `rest_framework_
simplejwt`/`rest_framework_simplejwt.token_blacklist` from `INSTALLED_APPS`; `JWTAuthentication`
from `REST_FRAMEWORK['DEFAULT_AUTHENTICATION_CLASSES']`; the whole `SIMPLE_JWT` settings dict;
`TokenPairSerializer` (`api/serializers.py`) and `TokenPairWithUsername` (`api/views.py`); the
`token/obtain/`, `token/obtain` (redirect), and `token/refresh/` URL patterns (`api/urls.py`,
along with the now-unused `RedirectView` import); the 3 tests exercising the old endpoint
(`AuthenticationTests.test_token_obtain_with_valid_credentials`/
`test_token_obtain_with_bad_credentials_rejected`/`test_jwt_access_token_authenticates_requests`
in `api/tests.py`) and 1 in `picasa/tests.py`
(`test_jwt_signing_key_is_the_django_secret_key`); `djangorestframework-simplejwt==5.5.1` from
`dockerize/requirements.txt` (`PyJWT==2.13.0` and `cryptography` both kept — still real
dependencies, unrelated to this removal). Two stale comments in `api/authentication.py` that
referenced the old path as a "fallback" were also updated. **Deliberately not done**: the
`token_blacklist` app's DB tables were left in place rather than dropped (removing an app from
`INSTALLED_APPS` doesn't require dropping its tables, and there's no urgency); the Docker image
wasn't rebuilt to actually uninstall `djangorestframework-simplejwt` from `site-packages` (harmless
now that nothing imports it, just present-but-unused — a normal image rebuild whenever one next
happens will pick up the trimmed `requirements.txt`). Full fast suite: 317 tests total (4 fewer
than before, as expected from the removed tests), 315/317 passing — same 2 pre-existing,
unrelated failures as always.

## What this is

A self-hosted Django + DRF photo library and face-tagging system ("django_picasa"). It indexes a photo tree on disk, extracts EXIF/GPS metadata and thumbnails, runs a face-detection/recognition pipeline (insightface/ONNX, formerly dlib/torch) to find and cluster faces across photos, and exposes everything through a REST API consumed by a separate frontend and a slideshow client. Background work (indexing, face extraction, classification) runs as Celery tasks on a schedule via `django-celery-beat`.

## Commands

- Run dev server: `python manage.py runserver`
- Run all tests: `python manage.py test`
- Run one app's tests: `python manage.py test filepopulator` / `python manage.py test face_manager` / `python manage.py test api`
- Run a single test case/method: `python manage.py test filepopulator.tests.ImageFileTests.test_thumbnails`
- Migrations: `python manage.py makemigrations && python manage.py migrate`
- Celery worker (required for indexing/face tasks to actually run): `celery -A picasa worker -l info`
- Celery beat (schedules the periodic tasks below): `celery -A picasa beat -l info`
- Docker (prod-like): `dockerize/docker-compose.yaml`; dev stack: `dockerize_dev/docker-compose.yaml`

There is no dedicated lint/format config in the repo; match existing style in the file you're editing.

## Environment / settings

`picasa/settings.py` branches heavily on `IN_DOCKER` and `PRODUCTION` env vars — non-Docker local dev uses hardcoded local paths/DB creds near the top of the `else` branch, Docker reads everything from env vars (`DJANGO_SECRET_KEY`, `DB_NAME`/`DB_USER`/`DB_PWD`, `DOMAINNAME`, `API_DOMAIN`, `FRONTEND_DOMAIN`, `TAILSCALE_HOST_IP`, `DOCKER_HOST_IP`, `PICASA_API_KEY`, `AUTHELIA_SECRET`, etc.). `DJANGO_SECRET_KEY` is required in both branches. When adding a new required setting, wire it into both branches or it will break local dev or Docker.

Auth in production goes through Authelia via `allauth`'s OIDC provider (see the config block and `picasa/adapters.py`); locally there's no SSO, so DRF's session/token/JWT auth classes carry local dev. The slideshow client bypasses normal auth entirely via `X-Slideshow-Key` / `?key=` checked against `SLIDESHOW_API_KEY` (see `api/permissions.py`'s `HasSlideshowKeyOrAuthenticated`) — any view meant to be reachable by the slideshow needs that permission class explicitly.

CORS/CSRF are locked to specific domains/regexes (`exploretheworld.tech` subdomains, plus the Tailscale/Docker host IPs) — don't loosen these to wildcard without asking, and remember any new frontend origin needs to be added to both `CORS_ALLOWED_ORIGIN_REGEXES` and `CSRF_TRUSTED_ORIGINS`.

## Architecture

Four Django apps, in a rough pipeline:

- **filepopulator** — the ingestion layer. `Directory` and `ImageFile` models track the photo tree; `scripts.py` walks `FILEPOPULATOR_SERVER_IMG_DIR` (`PHOTO_ROOT`), hashes files (pixel hash + file hash) to detect new/moved/changed/duplicate images, extracts EXIF/GPS, and generates big/medium/small thumbnails. Runs as scheduled Celery tasks (`tasks.py`): `populate_files_from_root`, `update_dir_dates`, `check_mod_dates`.
- **face_manager** — the ML pipeline. `Person` and `Face` models (the latter stores bounding boxes, 128-d and 512-d face encodings as Postgres `ArrayField`s, up to 5 weighted "possible identity" guesses, validation/rejection state). `face_extract_encode.py` (extraction) and `pyramidal_detector.py` (multi-scale detection with NMS) find faces in unprocessed `ImageFile`s; `assign_faces.py` (`faceAssigner`) classifies/clusters detected faces against known `Person`s. Runs as scheduled Celery tasks: `face_extraction`, `assign_faces`, `set_face_counts`. Has many one-off `management/commands/` for retraining, reassigning, XMP export, etc. — `management/commands/deprecated/` is dead code, don't build on it. `face_manager/dep/` is old/experimental model code (dlib, custom CNNs), also not part of the live pipeline.
- **api** — the DRF layer everything else talks to. `views.py` mixes standard `ModelViewSet`s (images, directories, faces, people) with JWT token endpoints, Authelia session state, and slideshow-facing endpoints; the bespoke `APIView`s for mobile tagging workflows (`ConfidentUnlabeledView`, `UnlabeledMobileInfo`, `ResetFace`, `MobileNameList`) were split out into `api/mobile_views.py` (2026-08-24) while fixing two bugs in them, since `views.py` had grown large. `permissions.py` defines the slideshow-key bypass used across the mobile/slideshow endpoints. Custom exception handling lives in `picasa/exceptions.py` (redirects unauthenticated API calls to login).
- **picasa** — project settings/URLs/celery app, plus the Authelia social-account adapter (`adapters.py`) that handles subdomain redirects after SSO login.

`train_classify` exists but is largely superseded by `face_manager`'s current insightface-based pipeline — check whether code there is still live before extending it.

The `image_face_extractor` git submodule (separate `faceTagging` repo) is referenced by older docs/scripts (`steps.txt`) as a standalone GPU-side face-processing server; the in-process `face_manager` pipeline is what's actually wired into Celery now.

## Data model notes

- `Face.declared_name` and the five `poss_identN` fields all use `on_delete=models.SET(get_default_blank_person)` — deleting a `Person` doesn't cascade-delete their faces, it reassigns them to the sentinel "no face assigned" person (`settings.BLANK_FACE_NAME`). That sentinel `Person` must always exist; `get_default_blank_person()` assumes it does rather than safely creating it (the fallback branch has bugs — don't rely on it running).
- `ImageFile.directory` uses `on_delete=models.PROTECT` — you cannot delete a `Directory` while it still has images; `Face.source_image_file` uses `CASCADE` — deleting an `ImageFile` deletes its faces.
- `Face.save()` and `Person.delete()`/`Face.delete()` do real validation and filesystem side effects (removing thumbnail files from disk) — don't bypass `save()`/`delete()` with `.update()` or raw queries when those invariants matter.
- `ImageFile.save()` unconditionally recomputes the pixel MD5 hash (`_generate_md5_hash()`, which fully decodes the image) on *every* save, not just creation — any `.save()` call on a row whose file has since become corrupted on disk will raise, not just initial ingestion of a bad file.
- Known open gaps (see `todos.txt`): no confirmed cascade behavior when an `ImageFile` is deleted vs. its associated faces in all code paths; some `settings.LOGGER.error("Need better handling on foreign_key")` markers indicate known-rough edges in `face_manager` tasks.

## Testing

There's a full test suite now (`api`, `face_manager`, `filepopulator`, `common`, and `picasa` itself — `train_classify` untouched). `picasa` isn't in `INSTALLED_APPS` (it's the project, not an app), so its tests run via dotted path rather than app label:
```
python manage.py test --exclude-tag=slow --parallel 8   # fast unit/model/API tests only -- use --parallel by default, see below
python manage.py test --tag=slow                        # real ML inference tests (face_manager only) -- do NOT add --parallel here, see below
python manage.py test picasa.tests common                # project-level + shared-util tests
```
**Always run the fast suite with `--parallel 8`, not serial, on this 24-core machine** — validated
2026-09-18: real wall time dropped from ~800s serial to ~250-300s at `--parallel 8` (diminishing
returns tested up to 8; not worth going higher given per-worker DB-setup overhead). This needed two
real fixes first (both landed, safe to rely on now): `api/views.py`'s background bulk-processor
thread no longer starts at import time (a DB connection it held used to get duplicated across
`--parallel`'s forked workers, causing `InterfaceError: connection already closed`); `filepopulator/
similarity.py`'s `run_phash_backfill()` now detects a daemonic caller (`multiprocessing.current_
process().daemon`) and falls back to single-process instead of crashing (Python hard-blocks a
daemonic process from spawning its own `multiprocessing.Pool`, and Django's own `--parallel`
workers are daemonic). If a `--parallel` run ever reports an opaque `TypeError: cannot pickle
'traceback' object` instead of a real failure, install `tblib` first (not yet in `requirements.txt`
as of this writing) to see the actual error. **Do not add `--parallel` to the slow-tagged real-
inference suite** without separately re-validating it -- it wasn't tested under `--parallel` this
session and loads heavy ONNX models per test class already.

**Known-flaky tests, re-confirmed via real isolation re-runs 2026-10-30** (each passes cleanly
alone -- not a real bug, just test-isolation noise; earlier "2 pre-existing failures" references
elsewhere in this file predate these specific ones and may no longer be accurate given how much
has changed):
- `filepopulator.tests.test_video.VideoIngestionTests.test_multiple_roots_are_all_walked` --
  intermittent, cause not fully chased down.
- `api.tests.test_review_queue.IgnoreReviewFlaggedUnverifiedCountTests.
  test_person_list_num_unverified_excludes_flagged_for_ignore` -- intermittent under `--parallel`.
- `api.tests.test_media_serving.KeyedImageViewTests.test_unauthenticated_without_access_key_rejected`
  -- fails under a full SERIAL run specifically (`429 != 404`), from throttle-state (DRF rate
  limiter) accumulating across many tests sharing one long-lived process with no reset between
  them; passes every time in isolation or under `--parallel` (where each worker's process is
  shorter-lived). A real gap if ever investigated further: no test currently resets DRF's throttle
  cache between cases. **Confirmed 2026-11-06 this isn't specific to that one test** -- a different
  test using the same `AccessKeyMediaThrottle` (`api.tests.test_media_serving.
  RotationPreviewKeyedImageTests.test_unauthenticated_without_access_key_rejected`, added that
  session) hit the identical `429 != 404` failure under a real `--parallel 8` run, confirming the
  root cause is general throttle-state accumulation (whichever test happens to run late enough in
  a given worker to have accumulated enough hits), not something tied to one specific test name.
- `face_manager.tests.test_backfill_commands.BackfillVerifiedKpsTests.
  test_resuming_with_lvface_enabled_does_not_skip_a_kps_only_face` -- intermittent, seen
  repeatedly across `--parallel 8` runs throughout 2026-11-06's session; cause not yet chased
  down (not previously listed in this section despite being hit many times that day).
- **FIXED (2026-11-06): `/tmp/img_validation` collisions in `filepopulator.tests.
  test_ingestion_core`.** Previously documented here as merely "a leftover directory from an
  interrupted prior run" -- re-investigated after it recurred mid-session with a SECOND distinct
  symptom (`shutil.Error: File exists` during `copytree`, and separately `OSError: Directory not
  empty` during `rmtree`) inside the same single `--parallel` run, which a stale-leftover theory
  can't explain. Real root cause: `ImageFileTests.setUp()` (per-test-method) and `DirectoryTests.
  setUpTestData()` (per-class) both hardcoded the identical literal path `/tmp/img_validation` --
  under `--parallel`, Django distributes different test classes to different forked worker
  processes sharing this container's one `/tmp`, so one worker's `rmtree`/`copytree` of that path
  could race against another's at the exact same instant. Fixed by giving each a genuinely unique
  directory via `tempfile.mkdtemp()` instead of a fixed path -- no collision is possible by
  construction, and `DirectoryTests` also gained a `tearDownClass` to actually clean up (it had
  none before). If this exact failure shape (a missing-file error that looks unrelated to what the
  test is actually doing) ever resurfaces elsewhere, check for another hardcoded shared `/tmp` path
  used by more than one test class first.

`face_manager/test_face_cache.py` caches real `PyramidalDetector` output keyed on `sha256(image bytes) + sha256(pyramidal_detector.py source)`, so repeat runs against an unchanged image with an unchanged detector skip the CPU cost entirely (~4s → ~0.01s per image). Change either the image or the detector's code and the cache key changes automatically.

**`face_manager/tests.py` was split into a `face_manager/tests/` package (2026-10-29)** -- the
single file had grown to 7328 lines/63 classes and repeated large edits to it that session
triggered real, reproducible working-tree corruption (hundreds of lines silently lost mid-write,
3 times in a row, root cause never identified -- see that day's write-up). Split by feature area
into `test_core_models.py`/`test_face_extraction.py`/`test_classification.py`/`test_lvface.py`/
`test_video_frame_geometry.py`/`test_video_pipeline.py`/`test_video_tasks.py`/
`test_backfill_commands.py`, each 200-1600 lines, with shared fixtures (`make_face`/`make_person`/
`make_image`/`_tiny_jpeg_bytes`/`_embedding`/etc.) in `tests/__init__.py`. Mechanical split only,
verified lossless (AST-based extraction, exact expected test count match). **A dotted-path
reference to a face_manager test now needs the submodule name**: `face_manager.tests.
test_video_pipeline.RedetectConfidenceFallbackTests`, not the old flat `face_manager.tests.
RedetectConfidenceFallbackTests` -- `manage.py test face_manager` (module-wide, no dotted path)
is unaffected and still discovers everything in the package automatically.
`filepopulator/tests.py` (6008 lines) and `api/tests.py` (3942 lines) are the next-largest files
in the repo and good candidates for the same treatment if they hit the same issue -- not yet
split as of this writing.

**Bootstrapping a fresh DB from scratch — fixed 2026-08-25** (see "Fixed bugs" for the full writeup): `api/views.py` used to run a module-level query (`Person.objects.filter(person_name='.ignore')[0]`) assuming the `.ignore`/`.realignore`/`_NO_FACE_ASSIGNED_`/etc. `Person` rows already existed, with nothing in the codebase creating them. Now fixed two ways together: the lookups are `SimpleLazyObject`-wrapped (defers the query past import time), and `face_manager/migrations/0003_seed_sentinel_people.py` creates the rows automatically as part of `manage.py migrate`. `ensure_sentinel_people()` in `api/tests.py` still exists as a defensive no-op for tests but is no longer the only thing creating these rows.

**Dev/test infra lives outside this repo entirely**: a separate git worktree at `/home/benjamin/git_repos/django_picasa_dev` on branch `backend_upgrade` (isolated from whatever `picasa_api`/`db_picasa` are running live) with its own `db_picasa_dev`/`task_redis_dev`/`picasa_api_dev_test` Docker containers (plain `docker run` on a dedicated `picasa_test_net` network, not `dockerize_dev`'s compose file — that Dockerfile is stale/broken, missing its own `requirements.txt` and still installing dlib/`face-recognition` instead of insightface). `picasa_api_dev_test` runs from the same `picasa_img:latest` image as production (so dependencies match exactly) with `sleep infinity` as its command — exec into it (`docker exec picasa_api_dev_test bash -c "cd /code && python manage.py test ..."`) rather than expecting it to serve anything. If these containers have been torn down, they're cheap to recreate: fresh `postgres:16-alpine`/`redis:7-alpine` containers, migrate, then seed the sentinel `Person` rows (see `ensure_sentinel_people()` in `api/tests.py` for exactly which ones and why). Real (non-synthetic) fixture data — 500 sampled real photos, the 5 known-corrupted JPEGs pulled from production logs with `NOTES.md`, `.heic` samples, filepopulator's real `test_imgs_filepopulate` — lives under `/mnt/fast_storage/appdata/django_picasa/test_suite/` on the host (used for local/manual runs, especially the `slow`-tagged real-inference tests); separate, small, git-committed *synthetic* equivalents live in `ci_fixtures/` in the repo itself, used only by CI (see below).
**Where things stand (as of 2026-08-25)**: all of the test/CI/dependency work below is committed to `backend_upgrade` and pushed to `origin/backend_upgrade`. PR #43 (`backend_upgrade` → `master`) is open to trigger the first real CI run — see "Planned work" for what's still outstanding before an actual merge/deploy. `master` separately got a small, unrelated CORS/CSRF fix + this file, plus (2026-08-25) the `.github/workflows/tests.yml` file itself, added directly so PR-triggered CI runs can fire at all (GitHub won't run a `pull_request`-triggered workflow the first time if the workflow file doesn't already exist on the base branch).

**Fixed bugs:**
- **`ResetFace.patch()` and `ConfidentUnlabeledView.get()` in `api/mobile_views.py`** (moved here from `api/views.py`, see the `api` architecture note above): `ResetFace.patch()` had no `return` statement, so DRF's `dispatch()` got `None` back instead of a `Response` and raised `AssertionError` — crashed on **every single call**, not an edge case. Fixed by returning a small JSON success body; also dropped a `@action(...)` decorator left over on it, which is a DRF-router-only decorator that does nothing on a plain `APIView`. `ConfidentUnlabeledView.get()` did `unlabeled[0].weight_1`/`unlabeled.last().weight_1` unconditionally (an unused sanity-check `assert`, not part of the response) — `unlabeled[0]` raised `IndexError` the moment there were zero unlabeled faces, which is the *goal* state of the tagging workflow, not a rare edge case. Fixed by just returning whatever ids exist, including none.
- **Open redirect in `picasa/adapters.py`'s `SubdomainRedirectAdapter.get_login_redirect_url()`** (found by a follow-up bug-hunt pass, not the original test-writing session): the post-login `?next=` check was `'facewire.exploretheworld.tech' in next_param` — plain substring containment, not host validation — so `next=https://evil.example/?x=facewire.exploretheworld.tech` passed and would have redirected a freshly-authenticated user's browser to an attacker-controlled host. Now parses `next_param` and validates the actual hostname against `^([a-zA-Z0-9_-]+\.)*exploretheworld\.tech$` (same pattern `CORS_ALLOWED_ORIGIN_REGEXES` already uses), trusting any real `exploretheworld.tech` subdomain rather than only the one hardcoded `facewire` case; a relative path (no host to spoof) is allowed through as-is, same as Django's own `next`-handling convention.
- **EXIF orientation handling was duplicated across three implementations, one of them wrong.** `common/open_img_oriented.py` only handled EXIF orientations 3, 6, 8 (via `rotate()`), silently doing nothing for 2, 4, 5, 7; `filepopulator/models.py`'s `ImageFile._init_image()` had its own separate, *correct* 8-value implementation (via `transpose()`); `face_manager/problem_photos.py` had a third copy (deprecated/dead — hardcoded a path to a different machine, unreferenced anywhere — deleted rather than merged). Consolidated into one shared `apply_exif_orientation(image, orientation)` in `common/open_img_oriented.py` (exported from `common/__init__.py`), using the correct 8-value logic; both `open_img_oriented()` and `ImageFile._init_image()` now call it instead of maintaining their own copies. Also explicitly treats orientation `0` (not a standard EXIF value, but present on ~1,090 images in the live library) the same as `1` — no rotation — rather than leaving it to fall through unhandled.

  **Real-world impact turned out to be tiny**, checked against the live DB before doing this work (204,685 total images): orientations 1/3/6/8 (already correct under the old code) cover 203,593 images; of the four previously-broken values, 2, 4, and 5 have **zero** occurrences in the whole library, and 7 has exactly **2** (`ImageFile` ids `315617` and `316082`, 1 and 2 `Face` rows respectively — detection did find faces on both, just at the wrong coordinates since the image was never rotated for them). Given that, no bulk backfill/reprocessing migration was built — once this lands on `master`, just reprocess those two specific images by hand (clear their `isProcessed`/existing `Face` rows and let `face_extraction` redo them; expect to re-tag the 3 faces on them, which is fast for 2 photos). See "Planned work" for the port-to-master TODO.

- `filepopulator` ingestion-side corrupted-file handling — `ImageFile._generate_md5_hash()`/`common/open_img_oriented.py`/`create_image_file()`/`add_from_root_dir()`. This turned out to be three separate decode-failure points, not one:
  1. `ImageFile._generate_md5_hash()`'s except clauses caught `TypeError`/`PIL.Image.DecompressionBombError` but not the plain `OSError` a corrupted JPEG actually raises. Now also catches `OSError`, falling back to `cv2.imread()` like the other branches (which is more tolerant of truncation than PIL and sometimes succeeds outright); if that also fails, raises one clear `OSError` instead of a downstream `AttributeError`.
  2. `_generate_thumbnail()` (called from `ImageFile.save()`) re-decodes the image via PIL to resize it and can raise `OSError` independently, *even when* `_generate_md5_hash()` above already succeeded via its `cv2.imread()` fallback — a second, separate failure point inside `instance_clean_and_save()` that needed its own handling.
  3. `common/open_img_oriented.py`'s try/except only wrapped the initial `PIL.Image.open()` call, which succeeds even for a truncated/broken JPEG (PIL parses the header lazily) — the real decode error surfaced later, unguarded, at `image.rotate()`/`np.array(image)`. Now the whole post-open block is wrapped, so it genuinely returns `None` on failure as documented (also fixes a real crash risk in `api/views.py`, which calls this directly to serve images).

  On top of catching these, failures are now recorded rather than silently retried forever: two new `ImageFile` fields, `image_load_failed`/`image_load_error` (added for the face_extraction fix below), are reused for a **previously-good photo that becomes unreadable** (its existing row is flagged via `.update()`, not `.save()`, to avoid re-triggering the same decode); a new model, `FailedImageFile` (filename/error/mtime), tracks a **file that's never successfully ingested** (no `ImageFile` row can exist for it — `.save()` needs a successful decode for width/height/thumbnails). `add_from_root_dir()` skips retrying a `FailedImageFile` entry whose mtime hasn't changed, but retries it (and clears the record on success) once the file's mtime does change. One more real gap found and fixed along the way: `create_image_file()`'s "pixel hash changed → delete old row, save replacement" branch used to delete the existing good row *before* attempting to save the replacement — if the new content turned out to be corrupted, that lost the row entirely with nothing to replace it. `instance_clean_and_save()` now returns `(success, error)` so this branch can save-then-delete instead, keeping (and flagging) the old row if the replacement fails.
- `face_manager/face_extract_encode.py` `find_and_encode_faces()`: the `except Exception: ... continue` around image loading used to never set `isProcessed = True`, so a file that fails to decode (corrupt JPEG) was retried by the scheduled face-extraction task forever, on every run. Fixed by setting `isProcessed = True` (stop the retry) and the `image_load_failed`/`image_load_error` fields above, so the failure is recorded instead of silently no-op'd. Uses `ImageFile.objects.filter(pk=...).update(...)` rather than `img_obj.save()` deliberately: `save()` unconditionally re-decodes the image via `_generate_md5_hash()`, which would raise an uncaught `OSError` on the same corrupted file right there in the failure handler. Verified against the 5 real corrupted files pulled from production logs (`face_manager/tests.py` `FaceExtractorCorruptedImageTests`).
- `filepopulator/models.py` `Directory.average_date_taken()`/`beginning_date_taken()`: used `timezone.utc`, an attribute removed from `django.utils.timezone` in the Django version this app now runs (6.0). Not hypothetical: the scheduled `filepopulator.update_dir_dates` Celery task crashed with this exact `AttributeError` on every single run, confirmed via `docker logs picasa_api`, never getting past the first `Directory` (no per-item try/except in `update_dirs_datetime()`), so directory date aggregation had been completely non-functional since the upgrade. Fixed with `pytz.utc` (already imported in this file) rather than `datetime.timezone.utc` — the module's own `from datetime import datetime` shadows the `datetime` module name with the class, so `datetime.timezone.utc` isn't reachable here.
- `face_manager/models.py` `Face.remove_poss_ident()` (used by `associate_person`/`set_possibles_zero`/`clear_person`): used to clear a `poss_identN` FK by poking `self.__dict__['poss_identN_id'] = None` directly instead of `self.poss_identN = None`, so Django 6's `Model.save()` FK-cache reconciliation silently restored the old value — `poss_identN` was never actually cleared. Now uses real `setattr()`/`getattr()`, matching how `reject_association()` always did it correctly. Also added `Face.NUM_POSSIBLE_IDENTITIES = 5` as the single source of truth (the `associate_person`/`set_possibles_zero` call-chains now loop over it instead of hardcoding `remove_poss_ident(1)` through `(5)`), plus a Django system check (`face_manager/apps.py`, `face_manager.E001`) that fails `manage.py check`/startup loudly if the model's actual `poss_identN`/`weight_N` field pairs ever stop matching that constant. Note: `set_possible_person()` and `reject_association()` still hardcode `5`/`range(1, 6)` via `eval`/`exec` — not touched, out of scope for this fix, would need a separate pass if `NUM_POSSIBLE_IDENTITIES` is ever actually changed.

**All 6 bugs originally found by the initial test-writing pass are now fixed** (the last two, below, plus the 4 above). None have been ported to `master`/deployed yet — see the TODOs in "Planned work".
- `api/views.py` `filteredImagesView.get()`: if query params were present but none were `people`/`year_start`/`year_end` (e.g. just `?key=...`), `p_query` stayed `None` and `ImageFile.objects.filter(None)` raised `TypeError` instead of returning "all images" like the no-params case does. Fixed by explicitly falling back to `ImageFile.objects.all()` when `p_query is None`, same as the no-params branch.
- `api/views.py` `bulk_thread()`: the bare `except: print(...)` around `Face.objects.get(id=face_id)` had no `continue`, so a bad/stale `face_id` let execution fall through to the operation branches with `face` either unbound (`UnboundLocalError` on the first list entry) or still holding the *previous* iteration's `Face` (silently operating on the wrong face for later entries) — either way swallowed by `background_bulk_processor()`'s blanket except. Fixed by catching `Face.DoesNotExist` specifically and adding the missing `continue`.

**Fixed this session (2026-08-24), breaking the "not fixed yet" pattern above because the
frontend (`dev_facewire`) hit it directly through its new undo/redo feature — not one of the
bugs the test suite above already found/documented:**
- `api/views.py` `bulk_thread()`'s `close_assigned` branch called `Face.reject_association()`
  unconditionally. That method only knows how to cross a candidate off a face's `poss_identN`
  "possible match" list, and asserts `current_person_id` is actually one of those candidates.
  That's correct when declining a proposed match, but `close_assigned` is also fired from
  "Remove from person" and (as of `dev_facewire`'s new undo/redo) undoing a `confirm_proposed` —
  both cases where the face is already **declared** to `current_person_id`, never a
  `poss_identN` entry, so the assert raised every time. That exception propagated out of
  `bulk_thread()` into `background_bulk_processor()`'s blanket `except Exception: print(...)`,
  silently swallowed — the queued job was just dropped, no error surfaced anywhere, and the
  face never actually moved. Fixed by checking which case it actually is: if
  `current_person_id` is a `poss_identN` candidate, still decline it via `reject_association`
  (unchanged); if it's the face's actual `declared_name`, reassign to `blank_person`
  (`_NO_FACE_ASSIGNED_`) via `associate_person()` instead — same mechanism `close_unassigned`
  already uses to reassign a face to `.ignore`. Covered by two new tests in
  `api/tests.py::FaceViewSetTests` (`test_bulk_close_assigned_on_declared_face_clears_name_tag`,
  `test_bulk_close_assigned_on_possible_match_still_declines_it`) that call `bulk_thread()`
  directly rather than going through the real `bulk_operation` HTTP endpoint + background
  queue/thread, since that path's own timing/DB-connection isolation isn't something a test
  should depend on. **This is only on `backend_upgrade`/`picasa_api_dev_test`, not `master`/the
  live `picasa_api` container** — the production API `dev_facewire`'s UI actually talks to
  (`picasa.exploretheworld.tech/api`) still has the original bug until this is ported to
  `master` and deployed. See `dev_facewire/CLAUDE.md`'s "Currently in progress / open" for the
  frontend-side note about this.
- Testing gotcha found while verifying the above (not itself an app bug, just a trap for
  future test runs): `api/views.py` starts a non-daemon background worker thread at *import*
  time (`work_thread = threading.Thread(target=background_bulk_processor); work_thread.start()`)
  running `while True: ...` forever. Once any test imports `api.views` (directly, or indirectly
  via the first request through DRF's URL routing), that thread keeps the whole `manage.py
  test` process alive even after every test has finished and results have printed — it just
  sits there, alive, never exiting on its own. Looks exactly like a hung test run (a `ps`
  snapshot shows low/flat CPU time, state `S`, blocked on a futex) when it's actually already
  done. Confirmed by killing the process after `Ran N tests ... OK` was already sitting in the
  (unflushed, pipe-buffered) output. Not chased further as an app fix - just know to check
  whether results already printed before assuming a `manage.py test` run is stuck, and expect
  to `kill` it rather than wait for a natural exit.

**Not a bug, just dead code worth knowing about**: `picasa/custom_cors.py`'s `LocalNetworkCorsMiddleware` is fully commented out of `MIDDLEWARE` in `settings.py` — not currently active. No tests were written for it since testing inactive code would be misleading; if it's ever re-enabled, write tests for it then.

## Dependencies

`dockerize/requirements.txt` was trimmed and pinned on `backend_upgrade` (both branches have carried the same pinned file for a while now, as of later merges this session -- this note originally said `master` was still the untouched, unbounded `>=` original, which stopped being true a while ago): originally 15 packages removed as "zero references anywhere in the codebase" (`coloredlogs`, `dj-database-url`, `django-celery-beat`, `django-celerybeat-status`, `django-rest-framework` [a dead/unrelated stub package — not `djangorestframework`, which stays], `django-timezone-field`, `ExifRead`, `importlib-metadata`, `pgi`, `piexif`, `psycopg2-pool`, `python-dotenv`, `python-xmp-toolkit`, `SCons`, `twilio`), and every remaining package pinned `==` to the exact version that passed all 93 fast tests. **Correction (2026-08-26)**: `ExifRead`/`piexif` were wrongly included in that "zero references" list and had to be added back — that check only looked for direct imports in our own code, missing that `gpsphoto` (which we do use, for GPS EXIF extraction) imports both itself (`import exifread`, `from piexif import load, dump`) without declaring them in its own `setup.py`'s `install_requires` (empty/broken packaging on GPSPhoto's part). Invisible locally because `picasa_img:latest` already had both installed from before the trim — only surfaced once CI actually ran `pip install -r requirements.txt` into a genuinely clean environment, which is exactly the kind of gap a real CI run is for. Actually-zero-reference removals (the other 13) still stand. Deliberately pinned Django to `6.0.8`, not the newer `6.1` that `pip install --upgrade` offered — upgrading to 6.1 (with scipy bumped to 1.18.1 alongside it) made the test suite hang indefinitely partway through `filepopulator`'s duplicate-detection tests; root cause not confirmed (Django vs. scipy), not chased further, just avoided. If picking this back up: reproduce in a throwaway container (not `picasa_api_dev_test`), and getting a real stack trace will need `--cap-add=SYS_PTRACE` on the container so `py-spy dump` can attach (it couldn't, last time).

**RE-INVESTIGATED 2026-09-05: could not reproduce the hang at all.** Followed the throwaway-container instructions above properly this time (a genuinely separate container off `picasa_img:latest`, `--cap-add=SYS_PTRACE`, not `picasa_api_dev_test`). Two separate tests, both clean:
1. **Runtime upgrade** (`pip install --upgrade django scipy` inside the throwaway container, landing 6.1.1/1.18.1): the specific duplicate-detection tests named in the original report passed individually, the *entire* `filepopulator` fast module passed (83/83, ~103s), and the *entire* fast suite passed (318/318, no hang, exit 0).
2. **A real image build** with `Django==6.1.1`/`scipy==1.18.1` pinned in a scratch copy of `requirements.txt`, using the actual `Dockerfile_picasa` (fresh Ubuntu base, nothing cached from the working image): `pip install -r requirements.txt` — the step that actually installs Django/scipy — completed with zero errors, both times it was run. The build did fail, but at a *later*, unrelated step (`apt install postgresql`, hitting a genuine `404` fetching `libfdisk1` from `security.ubuntu.com` — a stale/out-of-sync Ubuntu package mirror, reproduced identically twice, nothing to do with Django or Python dependencies at all).

**Conclusion: Django 6.1 does not appear to actually be blocked by anything found this session.** Two live explanations for the original report, neither chased further: (a) it was a misdiagnosis of an unrelated environment hiccup (plausibly this same kind of transient apt/mirror issue) at the time, or (b) the actual trigger was specific to the *old* versions of the duplicate-detection tests named in the report -- which were substantially rewritten this session as part of the `DuplicateFile.original` work (see above), so a Django-6.1-specific interaction with that old test code, if real, may simply no longer exist.

**DONE (2026-09-05): upgraded to Django 6.1.1 / scipy 1.18.1 for real, deployed to production.**
`dockerize/requirements.txt` cut over on both branches. Hit the same `libfdisk1` mirror 404 again
on a real deploy-targeted build (not just the earlier scratch test) -- fixed properly this time,
since it would have blocked *any* rebuild of this image going forward, Django or not:
`Dockerfile_picasa` now runs a fresh `apt update` immediately before the `postgresql` install
instead of relying on the one cached at the top of the file from whenever that layer was last
built (Docker's layer caching can leave that index stale relative to what the mirror currently
serves, which is exactly what happened -- a pinned package version had since been pruned from
`security.ubuntu.com`). Validated thoroughly before touching production: built a real image from
`backend_upgrade` off the actual `Dockerfile_picasa`, spun up a dedicated container from it
(separate from `picasa_api_dev_test`), and ran the genuinely complete test suite -- fast and slow,
including real ML inference -- **326/326 passing**. Deployed by rebuilding the real `picasa_img`
via `docker compose build` from `master`'s `dockerize/` and recreating `picasa_api`. Verified live
in production afterward, not just via `manage.py check`: `django.VERSION` confirms `(6, 1, 1, ...)`,
zero unapplied migrations (`migrate --check` clean, no framework-bump migrations needed), and a
real smoke test against `/api/images/` and `/api/person_list/` both returned the expected `403`
for an anonymous request with no errors in the logs. Also corrected a stale doc claim in this same
section: `dockerize/requirements.txt`
on `master` was said to still be the original unbounded `>=` file, untouched deliberately -- it
isn't anymore, both branches have carried the same pinned file for a while now (merged along with
everything else moving between the branches this session).

**RE-INVESTIGATED 2026-09-05: could not reproduce the hang at all.** Followed the throwaway-container instructions above properly this time (a genuinely separate container off `picasa_img:latest`, `--cap-add=SYS_PTRACE`, not `picasa_api_dev_test`). Two separate tests, both clean:
1. **Runtime upgrade** (`pip install --upgrade django scipy` inside the throwaway container, landing 6.1.1/1.18.1): the specific duplicate-detection tests named in the original report passed individually, the *entire* `filepopulator` fast module passed (83/83, ~103s), and the *entire* fast suite passed (318/318, no hang, exit 0).
2. **A real image build** with `Django==6.1.1`/`scipy==1.18.1` pinned in a scratch copy of `requirements.txt`, using the actual `Dockerfile_picasa` (fresh Ubuntu base, nothing cached from the working image): `pip install -r requirements.txt` — the step that actually installs Django/scipy — completed with zero errors, both times it was run. The build did fail, but at a *later*, unrelated step (`apt install postgresql`, hitting a genuine `404` fetching `libfdisk1` from `security.ubuntu.com` — a stale/out-of-sync Ubuntu package mirror, reproduced identically twice, nothing to do with Django or Python dependencies at all).

**Conclusion: Django 6.1 does not appear to actually be blocked by anything found this session.** Two live explanations for the original report, neither chased further: (a) it was a misdiagnosis of an unrelated environment hiccup (plausibly this same kind of transient apt/mirror issue) at the time, or (b) the actual trigger was specific to the *old* versions of the duplicate-detection tests named in the report -- which were substantially rewritten this session as part of the `DuplicateFile.original` work (see above), so a Django-6.1-specific interaction with that old test code, if real, may simply no longer exist. Not yet decided whether to actually cut over `requirements.txt` to 6.1 -- this only re-opens the option, it doesn't commit to it.

## Follow-up bug audit (2026-08-24)

After the original test-writing pass's 6 bugs were all fixed, a further audit pass covering
previously-unreviewed areas (`face_manager/assign_faces.py`, untouched `api/views.py` mobile
endpoints, `filepopulator/scripts.py`'s remaining functions, `picasa/adapters.py`,
`api/permissions.py`) found more. Working through these one at a time, at the user's request:

- [x] **Open redirect in `picasa/adapters.py`** — fixed, see "Fixed bugs" above.
- [x] **`ResetFace.patch()` and `ConfidentUnlabeledView.get()`** — fixed, see "Fixed bugs"
  above. Also split all 4 mobile-app-facing views out of `api/views.py` into
  `api/mobile_views.py` while touching them (they were the entire `/api/mobile/...` URL group).
- [x] `reject_association_app_api()` (`api/views.py`) — removed rather than fixed, per the
  user's call. Had the same unguarded-assert root cause as the already-fixed `close_assigned`
  bug (calls `Face.reject_association()` unconditionally, which asserts the person is a
  `poss_identN` candidate, crashing with an unhandled 500 if passed an actual `declared_name`
  instead) — but checking both frontend repos this project has access to (`dev_facewire`,
  `facewires_frontend`), neither one actually calls this endpoint or its
  `disassociate_patch_url` (only `dev_facewire`'s `CLAUDE.md` mentions it in passing, while
  explaining the *other*, already-fixed `close_assigned` bug). Confirmed dead code, so it was
  deleted rather than fixed. `UnlabeledMobileInfo` (`api/mobile_views.py`) no longer includes
  `disassociate_patch_url` in its response, since it pointed at this now-removed route.
  `Face.reject_association()` itself is untouched and still live — `bulk_thread()`'s
  `close_assigned` branch still calls it for the "decline a candidate" case.
- [x] `SOFT_IGNORE_NAME` mismatch — fixed by collapsing the two identities rather than teaching
  `close_ignored` about a second one. `.another_ignore` (created by the scheduled `assign_faces`
  task for low-confidence auto-suggestions) and `.ignore` (the sentinel a human assigns via
  `close_unassigned`) were separate `Person` rows, so `bulk_thread`'s `close_ignored` — which
  only recognized `.ignore`/`.realignore` — could never promote a classifier-suggested face to
  hard-ignore. `SOFT_IGNORE_NAME` now equals `.ignore` directly. Code fix ships on
  `backend_upgrade`; the data side (92,780 faces with `declared_name='.another_ignore'`, 115,410
  with `poss_ident1` set to it, per a real production count) needs the
  `merge_another_ignore_into_ignore` management command run against production — see "Planned
  work" — before/alongside deploying this.
- [x] Orphaned `Face` thumbnail files on every scheduled cleanup — fixed. `filepopulator/
  scripts.py`'s `delete_removed_photos()` deletes `ImageFile` rows whose file vanished from
  disk; `Face.source_image_file`'s `CASCADE` meant Django's bulk-SQL cascade delete skipped
  `Face.delete()`'s override (which removes the thumbnail file from disk), silently orphaning
  it. `ImageFile.delete()` now explicitly deletes each related `Face` first (invoking `Face`'s
  own `delete()` override) before deleting itself, fixing every instance-level `ImageFile`
  deletion call site at once (`delete_removed_photos()`, `create_image_file()`'s duplicate/
  hash-mismatch branches), not just this one. Note: `filepopulator/management/commands/
  cleanDB.py`'s `models.ImageFile.objects.all().delete()` is a separate, bigger version of the
  same root cause (a bulk queryset `.delete()` skips instance `delete()` entirely, no override
  can fix that) — not touched, since that command is a deliberate full-wipe dev tool where
  leftover files likely don't matter as much.
- [ ] `classify_unassigned()` array-sizing bug (`face_manager/assign_faces.py`) — a
  stale-sized zero-padded array can pollute a max-similarity calculation, and can raise
  `IndexError` in a specific combination (rejected candidates + `.another_ignore` in the
  rejected set). Compounded by `execute()`'s per-face error handling being commented out, so
  any exception here aborts the *entire* scheduled `assign_faces` run, not just one face.
- [x] **DONE (2026-09-07): `find_and_encode_faces()`'s IOU-matching branch rewritten to use
  optimal bipartite matching instead of hand-rolled case analysis.** Original bug (found
  2026-08-26): when an `ImageFile` already has existing `Face` rows and this run's detector finds
  a different count, the mismatch was handled by several hand-written cases left as hard failures
  by the original author (`NotImplementedError`, `ValueError`, bare `assert`s) for combinations
  believed unreachable but weren't. Per-image containment was fixed same-day (commit `4613c84`) so
  one bad image no longer aborted the whole scheduled batch -- but the underlying logic itself
  stayed broken until now.

  **Investigated before touching anything, per the user's own instinct that this reconciliation
  logic might just be a leftover from the one-time dlib->insightface migration.** That instinct
  was half right: `reset_all_images()`/`starting_reset()` -- the only methods that reset
  `isProcessed=False` in bulk *without* deleting existing faces first -- are referenced (commented
  out) only in `encode_library_to_insightface.py`, exactly the historical migration command, and
  nothing live calls them. But a narrower, still-real live user was found:
  `cleanup_chronically_unmatched_faces` deletes only the *specifically bad* faces on an image,
  leaving other good ones in place, then marks the image for redetection -- a real, if occasional,
  trigger for `n_existing > 0 && n_detect > 0`. Checked the cost of instead just deleting
  everything on affected images (the simpler alternative): among orientation-6/8 images with more
  than one face, 76,325 faces total, 32,771 already validated -- real human work that a
  delete-everything simplification would put at risk. Kept the reconciliation capability rather
  than removing it.

  **Fix**: replaced the whole hand-rolled branch (~170 lines: one-to-one case, "not one-to-one"
  `NotImplementedError`, the `min(max_ious) < thresh` case with its own nested tiebreak-or-raise
  logic, `tiebreak_overlapping_bboxes()` entirely) with `scipy.optimize.linear_sum_assignment`
  (the Hungarian algorithm) on a cost matrix built from the existing/detected box IOUs -- finds the
  single globally-optimal pairing across the whole matrix at once, instead of resolving each
  contested match in isolation via nearest-center-distance. Also fixes a real correctness bug the
  old tiebreak had: when two detected boxes both overlapped one existing face, the losing
  candidate was silently dropped rather than added as its own new face (its column-max was already
  nonzero from overlapping the contested row, so it never qualified as "new" under the old logic
  either) -- confirmed as the likely cause of a real production failure
  (`20220611_102953.jpg`, `"1 is not >= 2"`, 2026-08-26 log). The new code guarantees every
  detected face becomes either a real match update or a new `Face` row -- never silently dropped --
  by construction (any detected column not claimed by an above-threshold assignment is
  unconditionally added as new). Tested: full fast suite 320/320, full `face_manager` slow (real
  ML inference) suite 8/8, including `test_rematched_existing_face_gains_kps_from_update_path`
  (real re-detection against a real image, must rematch existing Face rows by id, not duplicate
  them). Also re-verified directly against the real production case that originally surfaced the
  bug: reset `20220611_102953.jpg` to `isProcessed=False` (2 existing faces, `_NO_FACE_ASSIGNED_`)
  and reprocessed it live with the new code -- see the deploy note below for the result.
- [x] Misleading log message in `check_file_mods()` (`filepopulator/scripts.py`) — fixed. Was
  logging `filename` (leftover from an earlier, unrelated loop) instead of `modfile` on
  failure. Cosmetic only, didn't affect behavior, just made debugging real failures misleading.
- [x] `MobileNameList` (`api/mobile_views.py`) was an unfinished stub returning hardcoded
  placeholder data (`['a','b','c','d']`) — fixed. Now queries real `Person` names, excluding
  the sentinel/ignore rows via `settings.IGNORED_NAMES`.

## Planned work

**DONE (2026-09-04): investigated user-reported "near-exact overlap" duplicate faces; found and
fixed a real race condition, plus a new open TODO.** Started from the user noticing duplicate/
near-duplicate detected faces in the frontend. Quantified against real production data (pairwise
IOU over all images with 2-8 faces, ~566k pairs checked): 3,745 same-image Face-row pairs with
IOU > 0.9 (nearly all exactly 1.0 -- pixel-identical boxes). Two distinct causes found, confirmed
via the user's own two example faces (1060610/1076848) plus a broader id-delta analysis:
- **Root cause #1, ~72% of pairs (2,681), FIXED: a real race condition in
  `find_and_encode_faces()` (`face_manager/face_extract_encode.py`)**, not a pyramid-detector/NMS
  bug -- `pyramidal_detector.py`'s own `nms(iou_threshold=0.1 or 0.3 depending on caller)` looked
  correctly aggressive and wasn't implicated. The real gap: `find_and_encode_faces()` pulls
  `ImageFile.objects.filter(isProcessed=False)` and only marks `isProcessed=True` *after* fully
  processing an image -- nothing claims the row up front. Two concurrent invocations (from ANY
  entry point) processing the same never-before-processed image would each see `n_existing=0`,
  each run detection independently (deterministic, so pixel-identical boxes), and each call
  `add_new_face()` -- producing exactly the doubled rows found. The only existing guard was in the
  Celery task wrapper (`tasks.py`'s `process_faces()`), checking `celery_app.control.inspect().
  active()` -- a classic check-then-act race (two tasks starting close together can each see "0
  others running" before either registers) that also didn't apply at all to a direct call (e.g.
  `manage.py shell`, a management command) bypassing the Celery wrapper entirely. Confirmed via
  id-delta analysis: 2,681 of the 3,745 pairs had ids within delta <=5 of each other (682 adjacent,
  delta<=1) -- exactly the signature of two near-simultaneous processes each inserting the same 2
  faces back-to-back; the remaining ~1,064 pairs had much larger id deltas (up to 14,528), a
  separate, still-unidentified "reprocessed without clearing old faces" mechanism (see the TODO
  below).
  - **Fix, discussed and agreed with the user (who correctly flagged that a naive "mark done
    before actually done, then unset on failure" claim scheme is fragile)**: a new
    `common/advisory_lock.py` -- a Postgres advisory-lock context manager (`pg_try_advisory_lock`/
    `pg_advisory_unlock`, key = `zlib.crc32(name.encode())`), non-blocking, tied to the DB session
    rather than any row/file. Unlike a per-row "claim" flag, there's no separate unclaim-on-failure
    path to get wrong -- the lock is released automatically on any exit from the `with` block
    (including via exception) and, critically, also automatically by Postgres itself if the
    holding connection ever drops (crash, OOM-kill, container restart) -- no timeout/heartbeat
    logic needed. Scoped only to whatever name is passed in; doesn't touch any table, row, or other
    Postgres locking machinery, and has zero effect on any other lock name (verified: a lock on one
    name can be held while a different name is acquired freely, and it doesn't block ordinary
    queries at all -- only another `advisory_lock()` call using the *same* name).
  - **Applied to two tasks, per the user's explicit request to generalize beyond just this one
    fix**: `find_and_encode_faces()` (`face_manager.find_and_encode_faces` key) -- refactored into
    a thin `find_and_encode_faces()` wrapper that acquires the lock and skips (logging a warning)
    if already held, calling the unchanged original body (now `_find_and_encode_faces_locked()`)
    only once acquired; and `filepopulator/scripts.py`'s `add_from_root_dir()`
    (`filepopulator.add_from_root_dir` key), **replacing** the old `settings.LOCKFILE`
    file-based lock entirely -- that mechanism was a plain `os.path.isfile()` check-then-create
    with no wait/retry/timeout, and (per an already-known-but-unactioned TODO) a hard kill/OOM/
    container restart mid-run could leave the lockfile behind forever, silently no-op'ing every
    future scheduled run ("Locked!" then return) with no alerting -- the advisory lock closes that
    gap too, for free. `tasks.py`'s `process_faces()` had its now-redundant-and-racy `inspect().
    active()` check removed (the advisory lock inside `find_and_encode_faces()` supersedes it and
    is atomic). `settings.LOCKFILE` itself was left defined but is now dead, same as the
    already-unused `FACE_LOCKFILE`/`CLASSIFY_LOCKFILE` settings next to it -- not cleaned up.
  - Tested on `backend_upgrade`/`picasa_api_dev_test`: 6 new `common.tests.AdvisoryLockTests`
    (uncontended acquire, reacquire after release, release-on-exception, cross-session contention
    and release via a genuinely separate `psycopg2` connection -- Postgres advisory locks are
    reentrant *per session*, so simulating real contention requires a second connection, not
    another `with advisory_lock(...)` on the same one), 1 new
    `filepopulator.tests.ImageFileTests` case (`add_from_root_dir` does nothing at all while
    another session holds its lock, then works normally once free), and 1 new `face_manager.
    tests.FaceExtractorCorruptedImageTests` case (same shape, against real `find_and_encode_
    faces()` with real detection). Full fast suite: 290/292 passing (the same 2 pre-existing,
    unrelated failures as before -- fixture path availability and float32-precision rounding).
    Merged to `master` and deployed 2026-09-04 (`picasa_api` restarted to load the new code --
    no migration needed, no model/schema changes involved).
  - **RESOLVED (2026-09-04): root cause #2, the ~1,064 far-apart-id same-image duplicate pairs, is
    NOT a separate bug -- it's the same race condition at bulk-import scale.** The 98 distinct
    images involved don't scatter randomly across the library; they cluster into a handful of
    contiguous `ImageFile`-id ranges (sizes 23, 34, 68, 109), each corresponding to one bulk-import
    event -- e.g. the 109-image cluster is entirely `/photos/Completed/Pictures_finished/2018/
    Family Pictures/Erica Farewell/*`. That's the signature of a large batch of freshly-ingested
    photos landing in the DB with `isProcessed=False` all at once, then getting caught by the
    exact same race as root cause #1: two overlapping `find_and_encode_faces()` runs each
    independently working through the big unprocessed batch, colliding on many of its images. The
    larger id deltas simply reflect how many *other*, unrelated faces each run inserted before
    happening to reach the shared images -- not a different trigger. The advisory-lock fix above
    already fully covers this case too, regardless of batch size, since it prevents a second
    concurrent invocation from starting at all. No separate fix was needed.
  - **DONE (2026-09-04): `dedupe_overlapping_faces` management command, cleans up the duplicate
    rows already sitting in the database from both flavors above.** Finds groups of mutually-
    overlapping (IOU > 0.9, single-linkage via connected components) `Face` rows on the same
    image, collapses each group to one survivor, deletes the rest via real `Face.delete()` (not a
    bulk queryset delete, so thumbnail files get cleaned up too), and recomputes `Person.num_faces`/
    `num_possibilities`/`num_unverified_faces` for anyone affected. Survivor preference, in order:
    already-**validated** (never discard a completed human verification) > **has a real label**
    (`declared_name` isn't the blank sentinel -- added per the user's specific request, since a
    common real scenario is a human tagging one copy of a duplicate pair without knowing the other
    copy existed, leaving it blank forever) > has **kps** populated (lets a later reencode
    reproduce the exact embedding without re-detecting) > lowest id as a final deterministic
    tiebreaker. `--dry-run`/`--yes` flags match this repo's established cleanup-command
    convention. 12 tests covering the connected-components grouping, each survivor-preference
    criterion individually and their priority ordering, re-run-finds-nothing idempotency, and
    thumbnail-file cleanup. Dry-run against real production data (no upper cap on faces-per-image,
    unlike the earlier ad hoc investigation script which capped at 8 and undercounted): 8,264
    duplicate groups, 8,368 Face rows to delete. **Run for real against production 2026-09-04:
    8,368 duplicate faces deleted, face counts recomputed for 227 affected people, ~1 minute.
    Confirmed clean afterward -- a second `--dry-run` immediately found 0 groups.**
- **DONE (2026-09-04): the duplicate-ImageFile bug above, root-caused and fixed.** Confirmed via
  the user's own example (faces 1060610/1076848, on `ImageFile`s 340565 and 346648): same
  `pixel_hash` MD5 (`c3e6fce0cc3c8adeb545380d44acc826`), same dimensions, same `dateTaken`,
  different paths -- already flagged in `SimilarImagePair` (`hamming_distance=0`) since 2026-08-27,
  and (crucially) already correctly recorded as a `DuplicateFile` too. **Root cause**:
  `create_image_file()`'s "pixel_hash matches an existing, still-present file" branch
  (`filepopulator/scripts.py`) correctly created the `DuplicateFile` record but was **missing a
  `return` statement**, so execution fell through to the bottom of the function and created a full
  `ImageFile` row for it anyway, every single time -- every real duplicate got BOTH correctly
  flagged AND incorrectly given its own row. The same gap existed in the sibling `len(exist_with_
  same_hash) > 1` branch (multiple existing rows already share the hash) when none of them had a
  missing file to "move into." Fixed by adding the missing `return`s in both branches.
  **Secondary fix, per the user's explicit choice when asked**: rather than trusting a bare
  `pixel_hash` MD5 match as sufficient proof of duplicate content, added a real pixel-level
  verification (`_pixel_arrays_match()`) -- re-decodes the candidate file and compares actual
  pixel arrays before trusting the hash, so a (deliberately synthetic, essentially impossible for
  real photos) MD5 collision between two genuinely different images still correctly creates its
  own row rather than being wrongly discarded as a duplicate. This preserves an existing test
  (`test_same_pixel_hash`) that constructs exactly such a collision on purpose. Three other
  existing tests (`test_same_picture_two_paths`, `test_image_path_changes_two_instances`,
  `test_move_id_stay_same`) had explicitly asserted the OLD (buggy) two-rows-for-one-photo
  behavior as their documented "expected outcome" -- rewritten to assert the corrected behavior
  instead, plus `test_bulk_add`'s blanket "every fixture file becomes its own ImageFile row"
  assertion loosened to "becomes an ImageFile OR a recorded DuplicateFile," since the real
  validation fixture directory has always contained a deliberate duplicate pair. Full fast suite:
  305/307 passing (same 2 pre-existing, unrelated failures as always).
  - **Existing contamination, mocked up (dry-run), not yet cleaned up: `filepopulator/management/
    commands/merge_duplicate_imagefiles.py`.** Fixing the bug going forward doesn't undo the
    1,197 already-contaminated `ImageFile` rows sitting in production (an `ImageFile` whose own
    filename also has a `DuplicateFile` record). Real risk found before building anything: **5,009
    faces sit on those 1,197 rows, 1,190 of them validated, 4,190 carrying a real label** -- a
    human tagged these without knowing the photo was a duplicate, so a naive "just delete the
    contaminated rows" cleanup would have destroyed real completed work. Per the user's explicit
    call ("we should keep all the info we have"), the command instead: finds each contaminated
    row's "primary" (another `ImageFile` sharing the same `pixel_hash`, itself not flagged as a
    duplicate), reassigns every `Face` on the duplicate over to the primary
    (`Face.objects.filter(...).update(source_image_file=primary)` -- bulk, valid since the two
    rows are pixel-identical and share width/height), then **collapses any resulting same-image
    duplicate face pairs on the primary** by reusing `dedupe_overlapping_faces`'s own grouping/
    survivor-preference logic directly (imported, not reimplemented) -- since the two source
    images are pixel-identical, a face present on both will usually land at the same box after the
    transfer, needing the same validated > labeled > kps > lowest-id collapse. Finally deletes the
    now-empty duplicate `ImageFile` row (`ImageFile.delete()` already cleans up its own thumbnail
    files and any remaining faces properly). A contaminated row whose primary can't be found
    (already separately removed, etc.) is deliberately left alone rather than guessed at. 6 new
    tests (transfer, collapse-prefers-validated, unresolved-left-alone, dry-run-no-op, person-count
    recompute on a losing collapse, re-run-finds-nothing), full fast suite still green (311/313,
    same 2 pre-existing failures). **Dry-run against real production data: 1,197 contaminated rows
    -- 948 resolvable (a clear primary found), 249 unresolved (no primary found, left alone), 4,202
    faces would be transferred.** **Run for real 2026-09-04: 948 merged and deleted, 4,202 faces
    transferred, 4,096 of those collapsed as exact-duplicate pairs on the primary (nearly all --
    expected, since the two source photos were pixel-identical), ~106 survived as genuinely new
    faces only one of the two copies had detected, 48 people's face counts recomputed. App healthy
    afterward; remaining contaminated count matched the 249 unresolved exactly.**
    Investigated the 249 unresolved further at the user's request: **247 of them have no other
    ImageFile row sharing their content at all** -- their primary was deleted at some point (e.g.
    `delete_removed_photos()` ran after the original file vanished from disk), leaving the
    duplicate-flagged copy stranded with nothing to merge into (but nothing lost either -- there
    was only ever the one surviving copy). **The other 2 are a single reciprocal-flagging pair**
    (`.../Kings Island/20251025_194106.jpg` and `.../cbbbc672-...-copied-media~2.jpg`) -- both real
    photos exist, but each independently ended up with its own `DuplicateFile` record pointing at
    the other, so the command's safety check (only pick a primary that isn't itself flagged)
    excludes both. Not fixed -- a narrow, 2-row edge case, noted here rather than chased further.
  - **DONE (2026-09-04): `DuplicateFile.original` FK, closing the root design gap the 247-of-249
    case above exposed.** `DuplicateFile` previously stored only a bare `filename` -- no reference
    at all to which primary `ImageFile` it was a duplicate of, so there was no way to notice "the
    primary this pointed at just got deleted." Added `original = ForeignKey(ImageFile,
    on_delete=CASCADE, null=True)` (migration `filepopulator.0006_duplicatefile_original`),
    populated by `create_image_file()`'s two duplicate-recording branches going forward. The
    `CASCADE` is the actual point: when a primary `ImageFile` is later deleted, its `DuplicateFile`
    records now go with it automatically, freeing the surviving duplicate file to be genuinely
    re-ingested as a real photo the next time it's scanned -- exactly the gap that stranded the
    247. (The reverse direction -- the *duplicate* file being deleted instead -- needs no special
    handling: the primary stays completely valid either way, and a `DuplicateFile` row whose own
    path no longer exists is harmless, inert clutter, not a correctness problem.)
    **`backfill_duplicatefile_original`**: one-time (safely re-runnable) command resolving the
    ~17,330 pre-existing `DuplicateFile` rows that predate this field -- for each with `original`
    still NULL: if its own file is gone, delete the row (moot either way); if the file decodes and
    exactly one `ImageFile` shares its `pixel_hash`, set `original`; if none do, delete the row
    (same reasoning as the 247 case -- frees the sole surviving copy); if the file exists but fails
    to decode, or more than one current `ImageFile` shares the hash (ambiguous), leave it alone
    rather than guess. 12 new tests total (FK population on both create_image_file() branches,
    CASCADE-on-primary-delete, and the backfill's four outcomes -- resolved / file-gone-deleted /
    no-primary-deleted / corrupted-left-alone -- plus dry-run and re-run idempotency). Full fast
    suite: 319/321 passing (same 2 pre-existing, unrelated failures).

**DONE (2026-09-04): cut `faceAssigner`'s daily encoding cache from 7.08GB to 2.80GB resident
memory and 13.7s to 0.84s load time (both measured against the real production cache).** Started
from the user asking whether the day-scoped encoding cache (`load_encodings()`,
`/models/face_assign_preload.pkl`) could be made to persist in memory across runs, and how much
RAM that would take -- "just a couple gigs?" Investigated empirically rather than guessing:
production's actual cache file was 2.4GB on disk; loading it took 13.71s and left the process
holding **7.08GB resident RAM** (`VmRSS`, confirmed real and not reclaimable transient overhead
via `gc.collect()`/`malloc_trim` -- neither changed it). That's well more than "a couple gigs,"
and the gap turned out to be a genuine bug, not requirements: `candidate_dict` (built inside
`load_encodings()`) stored every face's 512-d embedding a *second* time -- as a Python `list` of
512 individually-boxed floats inside a pandas object-dtype DataFrame column -- duplicating the
exact same data already held compactly in `embedding_dict` (a packed numpy array). A full-codebase
grep confirmed `candidate_dict`'s own embedding column is never read by anything except the very
next few lines of `load_encodings()` itself, which builds `embedding_dict`/`norm_dict` from it and
then never touches it again -- pure redundant storage, just in a ~8x-more-expensive form (a Python
list of boxed floats vs. a packed array). Verified this was the actual cause, not a red herring,
before touching code: dropping that one column from the loaded pickle and re-measuring showed
current `VmRSS` fall from 7.08GB to 2.80GB immediately. Fixed by never storing that column in the
first place -- `load_encodings()` now drops it from each person's cached DataFrame right after
using it to build `embedding_dict` (`face_manager/assign_faces.py`). Re-measured against a
from-scratch save/load of the corrected structure: pickle file 2.4GB -> 1.19GB, load time 13.7s ->
**0.84s (a real ~16x speedup)**, resident memory 7.08GB -> 2.80GB -- matching the user's original
"couple gigs" estimate once the redundant copy was gone. No functional change: the one existing
test asserting `len(candidate_dict[person_id])` still passes (row count is unaffected by dropping
a column). Full fast suite: 317/317 passing.
- **Separately, also fixed while investigating the batch-size question that prompted this**:
  `faceAssigner.execute()`'s old <=100-unassigned-faces bug turned out to already be fixed (see
  the corrected TODO entry above) -- confirmed no batch-size gate remains anywhere in the file.
- **Genuine in-memory persistence across Celery task runs (not just a faster per-run disk
  reload) was discussed but not built.** `picasa_api`'s Celery workers run with
  `--max-tasks-per-child 3` -- each worker process is killed and replaced after 3 tasks, so a
  plain module-level Python cache would only survive ~3 task runs regardless, not reliably "until
  tomorrow." Real persistence across many runs would need a dedicated worker/queue for
  `face_manager.assign_faces` with `--max-tasks-per-child` effectively unlimited, holding the
  cache as a module-level global (checked against the same day/signature invalidation
  `load_encodings()` already uses) -- a bigger, deliberately-deferred change (new queue routing, a
  dedicated worker process, reasoning about what happens if that worker crashes mid-day). Given
  the disk-reload path now costs well under a second, the user opted for the smaller fix above
  instead of taking this on.
- **DONE (2026-09-04): relaxed the cache-staleness window from 1 day to 3
  (`faceAssigner.CACHE_MAX_AGE_DAYS`)**, per the user's follow-up question about SSD wear.
  Confirmed reads cost essentially nothing on SSD wear-wise (wear comes from program/erase
  cycles, i.e. writes; reads only cause "read disturb," a well-managed background concern
  handled transparently by drive firmware) -- so the real tradeoff `CACHE_MAX_AGE_DAYS` controls
  is write frequency (how often the ~1.1GB cache file gets rewritten), not read cost. A brand-new
  qualifying person (freshly crossing `MIN_NUM_FACES`) is still picked up immediately regardless
  of this window -- the per-call top-up loop in `load_encodings()` already ran unconditionally on
  every call before this change and still does, so this didn't need any new logic, just
  confirming the existing behavior covered it. 2 existing tests (`test_next_day_no_changes_keeps_
  cache`/`test_next_day_with_changes_rebuilds_cache`) hardcoded a 1-day offset to simulate
  staleness and would have silently stopped exercising the stale path at all under the new
  3-day window -- renamed and parameterized against `CACHE_MAX_AGE_DAYS` instead of a literal
  `timedelta(days=1)`, plus a new test added for the "still within the (now 3-day) window"
  case explicitly. Full fast suite: 318/318 passing.

**Face-classification outlier-rejection: investigation and ideas (2026-08-27).** Started from a
real user observation: `face_manager/assign_faces.py`'s `classify_unassigned()` is good at
correctly matching faces to known people, but frequently proposes outlier faces as matches too.
Investigated via a real experiment methodology -- `.ignore`/`.realignore` confirmed faces used as
known-outlier ("negative") queries, leave-one-out on real confirmed faces as "positive" queries,
scored against the actual 441-person/273k-face gallery `assign_faces.py` uses. Findings and open
ideas, so a future session doesn't have to redo this from scratch:
- **IMPLEMENTED, DEPLOYED, AND REPROCESSED (2026-08-27/28): gallery-size-adaptive `p99` gate, 4
  buckets.**
  `classify_unassigned()` currently gates accept/reject on `sim_max` (line ~300-312) -- a pure
  1-nearest-neighbor comparison, maximally vulnerable to any single noisy/mislabeled face in a
  person's gallery. The code already computes `sim_99th` per candidate but only uses it as the
  display "weight," never as the actual gate. A single global swap from `sim_max` to `sim_99th`
  helps FPR but costs TPR unevenly -- a much bigger, size-dependent re-run (up to 50 leave-one-out
  holdouts per person, 3000 negatives, `p99` computed via one batched `np.percentile` call per
  candidate rather than N separate calls) found the TPR cost is concentrated almost entirely on
  large-gallery people (TPR 91.5%->60.9% for 1000+-face people at `ASSIGN_THRESH=0.6`, vs
  85.2%->84.4% for 10-25-face people, essentially free there). Root cause: percentile rank scales
  with sample size, so a fixed percentile is silently stricter for people with more faces --
  exactly backwards from what's wanted, since large/growing galleries are the ones future photos
  keep landing in. **Final design**: split the 441-person gallery into 4 buckets by face count --
  `[10,50)`, `[50,200)`, `[200,500)`, `[500+)` -- each with its own `p99` threshold calibrated to
  its own target TPR, searching *within* that bucket only (not the full mixed population, which
  matters -- see below). Chosen thresholds/targets, from the fully cached experiment data:
  `[10,50)` thresh=0.558 (target 90% TPR), `[50,200)` thresh=0.551 (90%), `[200,500)` thresh=0.486
  (90%), `[500+)` thresh=0.394 (target bumped to **95%** specifically for this bucket, per user
  request to further protect TPR for the most-photographed/fastest-growing people -- costs the
  system ~0.4pp of total FPR, deliberately accepted). **Critical methodological correction made
  mid-investigation**: an early "blended FPR" metric (positive-count-weighted average of each
  bucket's own marginal FPR) *looked* like bucketing cut total FPR to a third (2.97%->1.00% for a
  3-bucket version) -- this was wrong. A real unassigned face gets checked against all buckets at
  once (identity unknown in advance), so the metric that matters is the *joint/union* FPR
  (fraction of negatives accepted by *any* bucket), which came out at 2.9-3.3% -- essentially
  identical to the original single-threshold `p99` approach. **Bucketing's real, validated value
  is TPR fairness across gallery sizes at roughly the same total FPR cost, not a lower total FPR**
  -- confirmed by sweeping the joint FPR across TPR targets 70-95%, where bucketed and unbucketed
  track each other almost exactly at every point. Also confirmed (properly, holding TPR fixed
  this time, unlike an initial flawed attempt that let TPR collapse to "prove" a false win): adding
  `p50` as a second AND-condition alongside `p99` does not meaningfully help in any bucket
  (largest observed gain: 1.03%->0.97% FPR at matched 90% TPR, well within noise for a 3000-sample
  test) -- consistent with the logistic-regression finding below that percentiles of the same
  distribution are too correlated to combine for real gain. **Implemented and live in
  production.** The full 140,479-face unassigned-face library was reprocessed overnight
  (`faceAssigner().execute(redo_all=True)`, ~8 hours, single-threaded -- see the reverted
  multi-threading note below): 16,547 faces (11.8%) got a confident real-person suggestion,
  123,933 (88.2%) fell back to `.ignore` -- the ignore-heavy split is expected and intentional,
  trading auto-match volume for a much lower false-positive rate, exactly as designed. Only 1
  face failed (thumbnail file missing from disk, unrelated to this change -- confirmed isolated
  via a random sample, not systemic; fixed by deleting it and its sibling face on the same image,
  one of them a previously-confirmed "Gwendolyn Lewis" tag now needing re-confirmation, and
  marking the image `isProcessed=False` for redetection). **User's own anecdotal read after the
  reprocess: "the face classification is looking a LOT better."**
  - **Speedup work done alongside the reprocess, all kept except threading**: batched
    `Face.save()` calls (`Face.set_possible_person()` gained a `save=False` option --
    `classify_unassigned()` could call it up to 5x per face, each a real ~20ms validated save);
    removed a fully-dead per-face `source_image_file.dateTaken` fetch (computed for a
    commented-out debug print, never otherwise used, but still triggered a real query); added
    `select_related('declared_name')` to `execute()`'s queryset (checked on every face, wasn't
    prefetched); vectorized the per-candidate comparison into one big matmul against a
    concatenated gallery matrix instead of ~441 separate small ones
    (`_build_concatenated_gallery()`); and cached `Person` objects (`_build_person_cache()`) so
    `set_possible_person()` skips its own `Person.objects.get()` round trip. **Multi-threading
    (`num_threads` param, `ThreadPoolExecutor`) was tried and reverted** -- measured against the
    real reprocess, 6 threads gave no real speedup over the single-threaded-but-optimized version
    (~5 it/s either way) despite high CPU usage, most likely because numpy's matmul already uses
    multiple BLAS threads per call, so N Python threads oversubscribe the same cores rather than
    dividing work. Not worth the added complexity (thread-local DB connection handling,
    `TransactionTestCase`-only test coverage) for zero measured benefit.
  - **Real bug caught and fixed mid-implementation, not by a test**: the "trueing up" pass
    (`Person.objects.all()`, recomputing `num_faces`/`num_possibilities`/`num_unverified_faces`)
    briefly ended up inside the per-face helper during the threading work instead of staying in
    `execute()` -- ran once per face instead of once per `execute()` call, turning the reprocess's
    ETA from ~10 hours into ~92 projected. Caught by watching the real run's rate, not by the test
    suite (existing coverage only checked final counts, not call counts) -- a regression test
    (`ExecuteTrueingUpTests`) was added afterward and is kept even post-threading-revert.
- **Tested and rejected: combining multiple percentiles (p50/p75/p90/p95/p99/max) via logistic
  regression.** AUC barely improved over `p99` alone (0.968 vs 0.967) -- percentiles of the same
  similarity distribution are too correlated with each other to add real complementary signal.
  Top-k averaging (top-10/top-25) was *worse* than plain percentiles, likely because a fixed-k
  average dilutes badly for people whose galleries are barely above `MIN_NUM_FACES=10`, while a
  percentile automatically scales with each person's own gallery size.
- **Validated: same-person cosine similarity decays substantially with photo date gap** (0.544
  mean similarity at 0-3mo gap vs 0.285 at 15+yr gap, correlation -0.37, 3.4M same-person pairs
  across 318 people). Real, strong effect -- but:
- **Tested and rejected (for accept/reject purposes): general date-windowing** (only compare
  against a candidate's own faces within N years of the query, N in 1-10). TPR barely moved,
  FPR didn't improve. Explained by a follow-up measurement: windowing does cut the average
  candidate field size a lot (e.g. only ~41% of 440 people survive a 1-year window) but the
  people most likely to cause false positives -- those with large, temporally-broad galleries --
  survive *any* window width, so windowing filters out people who were never going to win
  anyway, not the actual troublemakers. Caveat: tight windows leave few points per candidate, so
  the windowed metric falls back to `max` (noisier), which may itself be part of why it didn't
  help -- not fully isolated from the small-sample-instability confound.
- **Tested and blocked by a separate data-quality problem: birth-year-based hard cutoff.**
  `Face.detected_age` (insightface, populated on 631,874/637,960 faces already) can estimate a
  person's birth year as `median(photo_year - detected_age)` across their gallery -- precise to
  well under a year for people with 1000+ faces (bootstrap 95% CI ~0.9yr), but investigation
  found the *aggregate* precision doesn't mean the estimate is *accurate*: a known-preschooler
  ("Liam Lewis") had 99.6% of his 17,485 confirmed faces show `detected_age > 15` (median 46) --
  and two other people with very different presumed true ages (Nathaniel, Benjamin) showed
  nearly identical medians (42, 46). That consistency suggests `detected_age` may not be a
  usable per-photo age signal for this pipeline at all (possibly landing in a narrow band
  regardless of true age -- face-crop quality/resolution feeding the age model, or a bug in how
  the value is read from insightface's output, not investigated further). **Tabled by the user
  pending a visual sanity-check** (pull a handful of real face thumbnails next to their
  `detected_age` and eyeball whether it's remotely plausible) before reviving this idea.
- **Separately discovered, real, previously-undocumented bug: `Face.dateTakenUTC` corruption.**
  ~7,177+ faces have wildly corrupted dates (one as far back as year 0102 AD), and there are
  large clusters of many *distinct* source images sharing one identical to-the-second timestamp
  (e.g. 415 distinct images all at `2000-10-20 12:06:30`, all `.realignore` faces) -- not
  plausible for real photography, smells like a fallback/default-date bug rather than genuine
  EXIF data. Not investigated further this session (worked around via a sane `[1990, 2027]`
  bound for the birth-year experiments); worth a real look given it could affect other
  date-dependent logic (`Directory.average_date_taken()`, the geocode/date-decay work, etc.).
- **Per-person calibrated threshold: superseded by the 4-bucket design above**, which is a
  coarser (gallery-size-based, not fully per-person) version of the same idea and is now
  data-validated and spec'd -- no need to separately pursue a per-person version unless the
  4-bucket design proves insufficient in practice.
- **Tested and rejected: covariance-aware (Mahalanobis) distance.** Tried a diagonal-only
  approximation (per-dimension variance, not a full 512x512 covariance -- see the practical
  blocker below) as a feature alongside `max`/percentiles/gap-features in a logistic regression,
  restricted to large-gallery (200+ faces) people where there's enough data to estimate even the
  diagonal reliably. Single-feature AUC=0.976, *worse* than `p99` alone (0.988), and it got a
  near-zero, wrong-signed coefficient in the combined model -- didn't pull its weight. A full
  (non-diagonal) Mahalanobis distance was never tried -- would need shrinkage estimation (e.g.
  Ledoit-Wolf) or PCA dimensionality reduction to be estimable at all given most of this gallery's
  people have far fewer faces than the 512 embedding dimensions -- but given the diagonal version
  already underperformed, a full version isn't an obvious next step without a reason to expect
  the *correlations* between dimensions (the part diagonal ignores) to carry the missing signal.
  **Dropped from the TODO list (2026-09-04) per the user's call**: a full 512x512 covariance
  would be underspecified for most people's actual gallery sizes anyway (needing shrinkage/PCA
  just to be estimable at all, per above), and the already-tried diagonal approximation gave no
  reason to expect the full version would help -- not worth pursuing.
- **Brainstormed, not yet tried**:
  - **Co-occurrence / social-context prior** -- if other faces in the *same photo* are already
    confidently identified, and those people are frequently photographed together with a given
    candidate (siblings, spouse, etc.), that's a real prior signal independent of the embedding
    entirely (how early Picasa/Google Photos boosted tagging accuracy). Bigger lift -- needs new
    co-occurrence-statistics infrastructure, not scoped.
  - **Directory/event context prior** -- faces from the same source folder or day tend to
    recur; if a directory is already heavily populated with a specific family group's confirmed
    faces, that shifts the prior for an unlabeled face in that same directory. Also not scoped.
  - **Cluster-then-recover the `.ignore` bucket -- investigated 2026-09-03, real progress, still
    open.** Started from the idea above (cluster within `.ignore`/suggested faces to recover TPR
    lost to the conservative gate) but evolved once real experiments started: the actual driving
    goal became "reduce human review cognitive load" more than "recover matches automatically" --
    grouping visually-similar faces so a person can spot-check a whole run at once, not
    necessarily reconstructing per-person identity.
    - **Methods tried against the ~100,405-face `poss_ident1=.ignore` (suggested, not confirmed)
      population**, sampled at n=10k-40k throughout: HDBSCAN (`eom` selection kept collapsing into
      one dominant blob covering up to ~40% of the sample the moment `min_cluster_size>=3`; `leaf`
      selection avoided the blob but fragmented into tiny 3-15-face pieces with 90%+ noise;
      `max_cluster_size` capping HDBSCAN's `eom` output revealed a real structural gap -- capped
      output plateaus identically across a wide range of cap values, e.g. Erica's own gallery
      showed *zero* change from cap=100 to cap=200 -- there's no smooth continuum of medium
      clusters hiding inside the blob, just "small pieces" or "the whole blob," nothing between).
      kNN-graph + Louvain community detection and kNN + plain connected-components were also
      tried and both reproduced the same one-dominant-blob failure mode (classic single-linkage
      chaining: A-B-C-D all merge transitively even if A and D aren't alike). DBSCAN with epsilon
      derived from the already-calibrated `classify_unassigned()` cosine thresholds (0.4–0.6) did
      the same. **Complete-linkage agglomerative clustering (`sklearn.cluster.
      AgglomerativeClustering(linkage='complete', distance_threshold=..., metric='euclidean')` on
      L2-normalized embeddings) was the one method that never produced a giant blob**, at any
      threshold or scale tested (confirmed at both a single person's ~15k-face gallery and 10k/20k
      chunks of the real heterogeneous `.ignore` population) -- because it requires the *worst*
      pairwise distance within a candidate cluster to still be under threshold, not just one
      bridging pair, which structurally blocks the chaining every single-linkage-family method
      (DBSCAN, connected-components, Louvain, HDBSCAN's own mutual-reachability core) suffered
      from. `average` linkage sits in between -- less bloblike than single-linkage, but still
      blobbed badly at large n (Erica: max cluster 8222 at cos=0.4, vs. complete linkage's max
      500 at the same threshold on the same data).
    - **Verdict on the `.ignore` population specifically: abandoned.** Chunking 100k into 10k or
      20k pieces (accepting some cross-chunk matches would be missed) and running complete linkage
      at cos_threshold=0.5 found real structure (10k chunks: 4,519 groups, 24.6% of the population
      grouped, ~5 min total; 20k chunks: 4,940 groups, 27.3% grouped, ~11 min -- diminishing
      returns on chunk size, same shape as everything else in this investigation) -- but visually
      inspecting real contact sheets of the resulting groups (built from real production face
      thumbnails, both at cos=0.5 and a stricter cos=0.7) showed the groups were NOT
      single-identity -- e.g. the largest 0.5-threshold group (36 faces) was multiple different
      (related) family members mixed together, not one person, even at 0.7. The user's own
      conclusion: not worth pursuing further for this population -- these embeddings are simply
      too unreliable/low-information (matches this population's already-known skew toward
      small/blurry/low-quality detections) for similarity-based grouping to reliably separate
      individuals, regardless of algorithm or threshold.
    - **Pivoted to confirmed people's own UNVERIFIED faces instead -- this direction looks
      genuinely promising and is what's being built now.** Tested complete linkage (thresholds
      0.65/0.7/0.75) on real confirmed galleries spanning size buckets: Mack Holyoak (14),
      Cutler Kid (35), Elder Thomas (63), Benjamin Stevens (106), Angie (242), Alissa Lewis (963),
      Peter Van Katwyk (1818), Erica Bradshaw (14,983). At cos=0.7, contact sheets of Erica's
      5 biggest resulting sub-clusters (sizes 99, 84, 59, 43, 38) showed 4 of the 5 genuinely
      visually coherent (real, consistent-looking sub-groups/eras of the same person) -- **the
      user's own read: "pretty coherent."** The one exception (the 99-face group) looked
      scattershot despite being the most stable/reproducible cluster boundary across every method
      tried (HDBSCAN uncapped, the `max_cluster_size` sweep, and complete linkage all
      independently drew the same line around it) -- investigating why led to a real, separate bug
      fix (see below): those 99 "faces" were real, distinct photos that all happened to carry the
      literal same placeholder sentinel embedding, not genuine visual similarity.
    - **Real bugs found and FIXED via this investigation, both already merged to
      `master`/`backend_upgrade` and deployed:**
      1. **`reencode_missing_faces()` only matched NULL `face_encoding_512`, missing a second,
         larger population of broken faces.** `update_list_of_no_matching_detects()`
         (`face_extract_encode.py`) stamps `settings.NON_DETECTED_FACE_ENCODING` (`[-999]*512`)
         onto a face whose box wasn't matched to any detection during a full-image reprocessing
         pass -- a real, declared-to-a-real-person face left with a garbage embedding, not NULL,
         so invisible to the original filter and not `.ignore`/`.realignore` either. Found: 1,207
         faces database-wide had this sentinel; the existing `cleanup_chronically_unmatched_faces`
         command (scoped to a narrower, already-fixed orientation-6/8 bug) only caught 1 of them.
         Fixed by extending `reencode_missing_faces()`'s selection query to also match the
         sentinel value directly (`Q(face_encoding_512__isnull=True) |
         Q(face_encoding_512=settings.NON_DETECTED_FACE_ENCODING)`), treating it the same as NULL.
      2. **File-descriptor leak in `common/open_img_oriented.py`, found while actually running the
         fix above against the real 1,219 affected faces.** The run hit `[Errno 24] Too many open
         files` partway through (`ulimit -n` 1024), making 206 perfectly good images fail with a
         misleading "decode error" -- not corruption, resource exhaustion. Root cause: Pillow's
         `Image.load()` is documented to close the underlying file once decoded, but neither
         `_getexif()` (metadata-only read) nor `convert()`/`transpose()` (each returns an
         independent new object) guaranteed that ever happened for the file object
         `PIL.Image.open()` originally returned -- a tight loop over many images (exactly what
         `reencode_missing_faces()` and `find_and_encode_faces()` both do) leaked one fd per call.
         Fixed by keeping a reference to the originally-opened image and calling `.load()` on it
         in a `finally` block regardless of which code path ran -- harmless no-op if already
         loaded some other way, never touches whatever derived object is actually returned.
      Both fixes covered by regression tests (`ReencodeMissingFacesTests`, `OpenImgOrientedTests`)
      and confirmed against real production data: re-ran `reencode_missing_faces()` against
      production after the sentinel-query fix landed (1,219 eligible faces, ~22 min), hit the fd
      leak partway through (206 failures), fixed the leak, re-ran against just the 206 remaining
      -- see whether that final re-run's result got recorded below if this note wasn't updated
      again afterward.
    - **DONE (2026-09-03/04): `Face.verification_cluster_group` nightly clustering feature,
      built as planned, merged to `master` and deployed.** New
      nullable `IntegerField` on `Face` (migration `0008_face_verification_cluster_group`),
      populated by `face_manager/verification_clustering.py`'s `cluster_all_unverified_faces()`
      -- complete-linkage clustering (`sklearn.cluster.AgglomerativeClustering(linkage='complete',
      metric='euclidean')` on L2-normalized embeddings, cos threshold **0.6 default** (changed
      from the original 0.7 via 0.65 -- see the dated note below), configurable via a function
      argument, `dist = sqrt(2 - 2*cos_sim)`) run independently **per real person**
      (never mixing galleries, one `AgglomerativeClustering` call per person) over
      `eligible_faces_queryset()`: **unverified** (`validated=False`), **valid-encoding**
      (excludes NULL and the `NON_DETECTED_FACE_ENCODING` sentinel), **non-ignore**
      (`declared_name__person_name` not in `settings.IGNORED_NAMES`) faces. Group ids are
      0-indexed per person (independent across people, no global uniqueness) and assigned only to
      clusters of size >=2; singletons and ineligible faces are left/reset to `NULL`. Wired into a
      new `face_manager.cluster_unverified_faces` Celery task (`face_manager/tasks.py`, same
      already-running-lock-check pattern as the other scheduled tasks here), scheduled nightly at
      1am Eastern (`CELERY_BEAT_SCHEDULE['cluster_unverified_faces']`, `picasa/settings.py`) --
      deliberately ahead of `db_picasa`'s 2am daily backup and 3am-Monday vacuum-swap jobs so
      nothing overlaps. Each run clears **every** `Face.verification_cluster_group` value db-wide
      first, then rebuilds from scratch (no attempt to preserve group identity night-to-night, per
      the original plan). **The "clear immediately on reassignment" requirement is implemented in
      three places, not the originally-planned two**: `Face.associate_person()` and
      `Face.verify_person_in_image()` as planned, plus `Face.reset_to_pool()` -- found while
      implementing that `reset_to_pool()` is a third, actively-used (`api/mobile_views.py`)
      assignment-changing path distinct from `associate_person()`, so it needed the same hook to
      actually satisfy the "any time a face's assignment changes for any reason" requirement.
      Tested via 9 new cases in `face_manager/tests.py::VerificationClusterGroupTests` (synthetic
      512-d embeddings clustered around near-orthogonal base directions, not real face data):
      distinct-cluster-ids-plus-singleton-stays-null, per-person id independence, and every
      exclusion (`validated=True`, ignored sentinel names, NULL encoding, sentinel encoding) each
      checked individually, a nightly-clears-stale-groups case, and one hook test per
      reassignment path. Full fast suite run afterward: 279/281 passing, the 2 failures pre-existing
      and unrelated (a corrupted-image fixture path not mounted in that exec context, and an
      already-known float32-precision rounding assertion) -- confirmed neither touches this
      feature's files. Deployed to production (`face_manager.0008` migrated, `picasa_api`
      restarted -- confirmed `face_manager.cluster_unverified_faces` registered in `celery
      inspect registered` afterward) and run once immediately as a manual backfill
      (`cluster_all_unverified_faces()` via `manage.py shell`) rather than waiting for the first
      1am scheduled run. **Real backfill result (2026-09-04): 30 people clustered, 37,812 of
      65,383 eligible faces (57.8%) grouped, ~2m36s wall time** -- well under the ~10-minute
      estimate from the original 65,371-face scoping count (49 people at scoping time vs 30
      actually producing a real group here; the rest were either singletons or already covered
      by `MIN_NUM_FACES`-style small-gallery exclusions upstream, not investigated further).
      Largest galleries grouped: Nathaniel Lewis (6,578 grouped faces), Liam Lewis (5,689),
      Jessica Lewis (2,955), Gwendolyn Lewis (2,633), Benjamin Lewis (1,850). The frontend surface
      for actually using this (grouped review UI) was out of scope for this repo -- confirmed by
      the user (2026-09-05) that it's since been built on the frontend side.
      **Real backup-restore rehearsal, same day (2026-09-04)**: at the user's request, restored
      that morning's `picasa_db_2026-09-04.tar.zst` (02:03am backup, predating both the migration
      and the backfill above) into a scratch DB, verified row counts matched exactly
      (638,116 faces / 206,666 images), then promoted it to replace live `picasa` (old DB kept
      aside as `picasa_prerestore_2026_09_04`, `picasa_api` stopped/restarted around the swap,
      same mechanism as `weekly_vacuum_swap.py`), re-applied migration `0008`, and re-ran the
      clustering -- got the identical 30-people/37,812-faces result, confirming the whole
      pipeline (migrate + cluster) works cleanly against a real restored backup, not just the
      already-live DB. The three parked DB generations (`picasa_prerestore_2026_09_04`,
      `picasa_prevacuum_2026_08_31`, `picasa_pre_reset_2026_08_26`) were dropped afterward at the
      user's request, once satisfied with the result -- only `picasa` remains.
      **Threshold walked down 0.7 -> 0.65 -> 0.6, same day (2026-09-04)**: the user asked to see
      each looser threshold's real effect in turn (the 0.65/0.7 comparison had been tested during
      the original investigation, but only via cached experiment data, never as a real production
      run). Each step re-ran `cluster_all_unverified_faces(cos_threshold=...)` against live
      production -- same 30 people every time, coverage of the 65,383 eligible faces climbing
      each step: 37,812 (57.8%) at 0.7, 41,756 (63.9%) at 0.65, 46,236 (70.7%) at 0.6. At 0.6 the
      user visually spot-checked real groups in the frontend (not just the raw counts) and called
      it good -- kept. `DEFAULT_COS_THRESHOLD` in `verification_clustering.py` is now `0.6`, so
      the nightly 1am task uses it going forward too, not just these one-off runs. No contact-sheet
      audit at 0.6 was done outside the frontend spot-check -- worth remembering if quality
      complaints ever come in, since the original investigation's own visual-coherence checks
      (at 0.7, on Erica's gallery) don't automatically extend to a looser threshold.
  - **Looser branch for faces with `.ignore` already in their reject list (2026-08-28).** A face
    whose `rejected_fields` contains `.ignore` means a human previously declined an *auto-
    proposed* soft-ignore for it -- i.e. someone already looked and said "no, this is a real
    person, not noise." The user's hypothesis: these faces are disproportionately likely to
    belong to one of the large-gallery people (the ones with enough photos that `.another_ignore`/
    `.ignore` kept getting auto-suggested for their harder shots), so it's worth giving this
    specific subset its own classification pass with looser (lower) `p99` thresholds than the
    standard 4-bucket gate, rather than only ever comparing them at the same conservative
    operating point as a brand-new unlabeled face. Complements the "cluster-then-recover the
    `.ignore` bucket" idea just above but is narrower/cheaper to try first: no new clustering
    infra needed, just a query for `rejected_fields` containing `.ignore` plus a second gate
    threshold (or bucket set) applied only to that subset. Not scoped or started -- would want to
    validate empirically first (same TPR/FPR methodology as the original bucket-threshold work)
    that this subset's true-positive rate at a loosened threshold is actually higher than a
    random unassigned face's, before shipping a change that's easy to mis-tune.
- Experiment scripts and cached data (gallery embeddings, negative pool, full per-query/per-
  person/per-percentile profiles, all keyed by person/face id with dates attached) live only in
  `/tmp` inside `picasa_api` and the session's own scratchpad -- not committed anywhere, will need
  rebuilding if a future session picks this up (see this file's own description of the caching
  approach if reconstructing).

**Where things stand (2026-08-27, end of session)**: a lot landed this session, all merged to
`master` and live in production (`backend_upgrade`/`master` fully in sync at `98981e9`):
- **DB restore from a 2-day-old snapshot, fully promoted to live.** A frontend bug forced a
  restore of `picasa_db_2_day.tar` (`pg_dump -Ft`, dumped 2026-08-24 22:00). Restored into a
  scratch DB first, verified (migrations, row counts, ORM sanity checks, known-problem images),
  then re-ran the full post-restore checklist against it (`.another_ignore` merge, null-island
  GPS normalization, the 1,647-face chronic-cleanup -- now a real `cleanup_chronically_unmatched_
  faces` command, not an ad hoc script) before promoting it to replace live `picasa` via
  `ALTER DATABASE ... RENAME`. The **old pre-restore DB is preserved**, not dropped, as
  `picasa_pre_reset_2026_08_26` -- still sitting in `db_picasa` as a safety net; worth deciding
  later whether/when it's safe to actually drop.
- **Reverse geocoding fully backfilled**: 3,333/3,333 coordinates, 0 failures, ~8.6 hours
  overnight. 52,736+ images linked. Found and fixed a real concurrency bug along the way (the
  recurring hourly `geocode_new_images` task crashing every run on `IntegrityError` when it
  raced the one-time backfill -- both trying to cache the same coordinate).
  `NOMINATIM_CONTACT_EMAIL` needed setting in `.env` (was getting 403'd with the placeholder).
- **Storage cleanup on `face_manager_face`** (the single biggest table by far): removed the
  unused legacy `face_encoding` (128-d dlib) column, and converted `face_encoding_512` from
  double precision to single precision (`real`) -- insightface's embeddings are natively
  float32, verified with a full-population, zero-lossy-rows round-trip check across all 633k+
  production rows before implementing. Combined: **~609MB freed** (2496MB -> 1887MB), each
  requiring `VACUUM FULL` afterward to actually reclaim (not just `ALTER`/`DROP COLUMN`, which
  alone don't shrink the table).
- **DB backup rebuilt**: dated `picasa_db_YYYY-MM-DD.tar.zst` files (directory-format dump +
  external multi-threaded `zstd`, ~2x faster than `pg_dump`'s own single-threaded compressor),
  plus a tiered daily/weekly/monthly retention pruner (`prune_backups.py`) -- keep 7 daily, one
  per ISO week through ~5 weeks, one per month through 3 months, delete anything older. Verified
  end-to-end (real backup, real restore, row counts compared). **User asked to check back on
  this over the next few days** once it's had a chance to run for real across day/tier
  boundaries -- see the `backup-retention-check` memory if picking this up in a future session.
- **Gotcha found and documented**: single-file Docker bind mounts (`picasa_api`'s `startup.sh`,
  `db_picasa`'s `postgres_bak.sh`/`prune_backups.py`) go stale on any edit that replaces the file
  rather than editing in place (this session's own `Write` tool does this) -- needs
  `docker compose up -d --force-recreate <service>`, not a plain restart, to actually pick up.
  (Historical note: this spot used to list 4 "not yet started" items -- HEIC non-1-orientation
  handling, assign_faces.py's small-batch embedding_dict AttributeError, nulling
  face_encoding_512 for .ignore/.realignore, and the 29 duplicate ImageFile rows. Checked
  2026-10-14: all 4 were actually resolved elsewhere in this file's later dated entries, just
  never crossed off here -- exactly the kind of staleness the quick index at the top of this
  file exists to prevent. Removed rather than left stale.)

- **RESOLVED elsewhere (2026-10-14): manual override tool for nearest-metro geocoding
  mismatches.** Built outside this repo (frontend + whatever backend surface it needed) -- not
  this backend's concern anymore. Original problem description kept below for context only.
  fallback (`filepopulator/geocode.py`'s `find_nearest_metro()`) picks the *largest* populated
  place within the nearest qualifying radius band, not the most globally recognizable one --
  spot-checked real production data 2026-08-27 and found a handful of cases where that diverges
  from what a person would actually pick: Pisa, Italy resolves to Livorno (20km, real and
  populous, but Florence -- the far more famous nearby city -- is ~80km away, outside the search
  radius); a Heathrow-area London coordinate resolves to "Brent" rather than "London" itself for
  the same reason. Small in number, but real. Wants a way to manually override/pin a specific
  coordinate's metro (or precise locality) result, likely a frontend-facing tool backed by a
  small API surface here (not scoped yet -- this repo doesn't have frontend visibility in this
  session; needs a design pass covering both the override UI and the backend endpoint/storage
  for it, e.g. an `is_manual_override` flag or similar on `GeocodeCache`). Requirements gathered
  so far (2026-08-27), not yet designed:
  - A real API endpoint for the frontend to call (not scoped -- which `api/` view, auth, etc.).
  - The override's stored shape must match `nearest_metro_name`/`nearest_metro_distance_km`'s
    existing format exactly, so downstream consumers can't tell a manual pin apart from an
    algorithm-produced one without checking the override flag specifically.
  - Validate the override against a real place (reject unknown/typo'd countries, states,
    localities) rather than accepting arbitrary free text -- likely reusing
    `filepopulator/data/major_places.csv` (or a broader gazetteer if that's too narrow for
    arbitrary manual entries) as the source of truth for what counts as valid.
  Not started.
- **DONE (2026-09-07): HEIC files with a non-1 EXIF orientation are now handled instead of
  failing loudly.** Found 2026-08-26: a user rotated a real HEIC (`IMG_9370.HEIC`) via an external
  tool that only flipped the orientation tag (to 8) without re-encoding pixels (raw dimensions
  unchanged) -- unlike every real HEIC sample tested when this guard was originally built, where
  libheif always baked the rotation into the pixels at decode and reset the tag to 1.
  `_init_image()`'s HEIC-specific guard (`filepopulator/models.py`) used to deliberately raise
  `OSError` on any non-1 orientation rather than guessing, flagging the file
  `image_load_failed=True` instead of processing it. Before changing anything, visually confirmed
  applying the tag-8 rotation to `IMG_9370.HEIC`'s actual pixels via `apply_exif_orientation()`
  (the same shared helper JPEG already uses) produces the correct upright image -- sent both the
  raw (sideways) and rotated decodes to the user for a direct visual check, confirmed correct.
  Fixed by simply removing the guard's `raise OSError` -- `_init_image()` already calls
  `apply_exif_orientation()` unconditionally further down for every image regardless of format, so
  a non-1 HEIC orientation now just gets rotated like any other image, no HEIC-specific rotation
  logic needed. The separate multi-frame (Live Photo/burst) guard is untouched -- still genuinely
  unsupported, still fails loudly. **Broader validation beyond the one production file**, per the
  user's request: wrote a round-trip test (`test_all_orientation_codes_round_trip_correctly_on_
  real_photos`) that takes each of the 8 real HEIC fixtures (all naturally orientation 1),
  simulates what each of the 7 non-identity EXIF orientation codes' "as-captured" raw pixels would
  look like (the exact mathematical inverse of `apply_exif_orientation()`'s own transform for that
  code), and confirms `apply_exif_orientation()` restores the original upright pixels exactly --
  56 combinations (8 photos x 7 codes), all pixel-exact matches, not just dimension/shape checks.
  Replaced the old `test_orientation_guard_fails_loudly_on_non_one_orientation` test with
  `test_non_one_orientation_is_rotated_and_ingests_successfully` (confirms a non-1-orientation HEIC
  now ingests successfully with correctly swapped width/height, no `FailedImageFile` record).
  Full fast suite: 322/322 passing. Not a JPEG problem: JPEG's orientation-changed case was already
  correctly handled by `create_image_file()`'s "same pixel hash, different orientation" branch
  (stale faces cleared, row updated in place, redetection triggered).
- **Gotcha: single-file Docker bind mounts go stale on any edit that replaces the file (rename over
  original) rather than editing in place** — found 2026-08-26 while iterating on
  `dockerize/postgres_bak.sh` (bind-mounted into `db_picasa` at `/etc/periodic/daily/postgres_bak_sh`,
  see docker-compose.yaml). The container's mount stays attached to the *inode* that existed at
  container-create time; a `docker restart` does NOT refresh it, and even `docker compose up -d`
  won't either if compose sees no config diff (same volumes list, same image) — only
  `docker compose up -d --force-recreate <service>` (or an equivalent recreate) actually
  re-establishes the mount against the current file. Applies to `picasa_api`'s `startup.sh`
  bind mount too, and any other single-file bind mount added the same way. Always verify with
  `docker exec <container> cat <path>` after editing one of these, don't assume a plain restart
  picked it up.
- **Rebuilt the DB backup script (2026-08-26)** — `dockerize/postgres_bak.sh` now does
  `pg_dump -F d --compress=none -j 4` (directory format, uncompressed) piped through
  `tar | zstd -T0 -12` (external, multi-threaded compression) instead of `pg_dump`'s own
  single-threaded `-Z` compressor. Measured against the live ~2.4GB DB: previous approach
  (custom format, `-Z 6` gzip) took 17m23s for a 3.43GB backup; this one took ~11.5m (6m9s dump +
  5m24s compress) for 2.28GB — better on both time and size, though the size win is mostly
  incidental (this DB's data, `face_manager_face`'s high-entropy float embeddings, doesn't
  compress much under *any* single-threaded algorithm — measured `pg_dump`'s own `-Z zstd:9` and
  `-Z 6` both landing close to or above the live table's own already-TOAST-compressed on-disk
  size; the real, reliable win here is speed from genuine multi-core use). Verified end-to-end:
  real backup run, decompress + `pg_restore -j 4` into a scratch DB, row counts compared against
  live. Restore is a different shape now (extract then `pg_restore` a directory, not
  `pg_restore` a single file directly) -- see the comment at the top of `postgres_bak.sh` for the
  exact commands.
- **DONE (2026-08-31): `face_encoding_512` cleared for confirmed `.ignore`/`.realignore` faces.**
  What was a deferred TODO ("we'll build to it") turned into a full mini-project once picked back
  up. Landed in stages, all on `backend_upgrade` then merged/deployed to `master`/`picasa_api`:
  - **`Face.kps`** (new nullable field, migration `0007_face_kps`): the 5 landmark points
    InsightFace's detector produces, in the source image's absolute pixel coordinates. Populated
    going forward by `add_new_face()`/`update_existing_face_to_insightface()`
    (`face_extract_encode.py`). Exists specifically so a face's embedding can be **exactly**
    reproduced later (verified empirically: ~1.0 cosine similarity against a same-run reference,
    via `rec_model.get(img, Face(kps=...))` directly, no re-detection at all) rather than only
    approximately.
  - **`FaceExtractor.reencode_missing_faces()`** (`face_manager.reencode` Celery task, hourly):
    re-encodes any face with `face_encoding_512` NULL that isn't declared `.ignore`/`.realignore`
    — deliberately ignores the `reencoded` flag (that tracks pipeline provenance, not embedding
    presence). Uses the exact kps-replay path when available; otherwise crops tightly around the
    known box and runs a single detection pass on just that crop (validated against real
    `.ignore`/`.realignore` faces specifically, since they skew smaller than assigned faces:
    median ~0.97 cosine similarity, but a real tail — ~1 in 6 such faces find no detection at all).
    Deliberately never falls back to full-image detection + IOU-matching — not worth the cost for
    a face already this hard to redetect in isolation. A face with no detection at all gets
    `settings.REENCODE_DEFAULT_ENCODING` (a neutral, unit-norm vector, every component
    `sqrt(1/512)`) instead of being left NULL forever.
  - **`clear_confirmed_ignore_encodings` management command** + **`Face.clear_confirmed_ignore_face_encodings()`**
    (the shared write both it and the new `face_manager.clear_ignored_encodings` hourly task call):
    nulls `face_encoding_512` only for faces **confirmed** (`declared_name`) to
    `.ignore`/`.realignore` — never faces merely **suggested** (`poss_ident1` only,
    `declared_name` still the blank sentinel). `classify_unassigned()` only ever writes
    suggestions to `poss_ident1`, never to `declared_name` — `declared_name` reaching
    `.ignore`/`.realignore` always means a human confirmed it via `associate_person()` (`close_
    unassigned`/`close_ignored`/`confirm_proposed`). Validated against real production data
    before running for real: 228,912 confirmed faces had an encoding, 114,656 suggested-only
    faces correctly excluded, 0 overlap between the two sets. **Backfill run for real on
    2026-08-31**: cleared all 228,912 (~442MB reclaimable, not yet reclaimed — see the vacuum
    TODO below). All of them currently have no `kps` (the field had only just been deployed),
    so all rely on the approximate crop-recovery path if ever reassigned away from
    `.ignore`/`.realignore` — accepted deliberately per the user's own reasoning that these faces'
    embeddings were already poor enough to not have matched anyone in the first place.
  - **Real gap found and fixed along the way**: `bulk_thread`'s `close_assigned` ("Remove from
    person") branch, when removing a face's actual `declared_name` (not declining a
    `poss_identN` candidate), called `associate_person(blank_person.id)` but never recorded
    anywhere that the former person had been explicitly removed — `classify_unassigned()` was
    free to immediately re-propose the exact same assignment (e.g. re-suggesting `.ignore` right
    after a human took a face out of it) on its very next run. Fixed by extracting
    `reject_association()`'s existing append/dedupe `rejected_fields` logic into a reusable
    `Face.add_to_rejected_fields()`, called with the former person's id before
    `associate_person()` in that branch (same `save()`, no extra write).
  - **TODO: after a few days, verify ONLY `.ignore`/`.realignore` encodings were actually
    cleared** — spot-check that no other `declared_name` population was accidentally touched by
    either the one-off command or the new hourly task, and that `.ignore`/`.realignore` faces
    confirmed *after* the backfill are also getting cleared by the new scheduled task as
    expected (not just the initial one-time backfill population). Requested explicitly by the
    user as a follow-up check, not done yet.
  - **DONE (2026-08-31): manual `VACUUM FULL` + weekly low-downtime automation + backup-restore
    testing, all built, tested, and deployed.**
    - **One-off manual `VACUUM FULL face_manager_face`**, run right after the confirmed-ignore
      backfill above: 2324MB → 1312MB (~1GB reclaimed — more than the ~442MB estimate, since it
      also cleaned up other accumulated bloat). Took under a minute; app verified healthy
      immediately after.
    - **`dockerize/weekly_vacuum_swap.py`**: the ongoing, low-downtime replacement for running
      `VACUUM FULL` in place (which would exclusive-lock `face_manager_face`, the most
      actively-written table, for its whole runtime — fine as a rare manual op, not nightly).
      Dumps+restores the live DB into a scratch DB (piped `pg_dump | pg_restore`, no intermediate
      file — a freshly-restored table has no bloat, so no separate `VACUUM FULL` is needed on the
      copy), verifies row counts on a handful of real tables across apps, then (`--promote` only)
      stops `picasa_api`, renames the live DB aside (`picasa_prevacuum_YYYY_MM_DD`, kept for 2
      generations rather than dropped immediately) and the scratch DB into its place, restarts,
      and health-checks the restart — aborting loudly before touching anything live if
      verification fails at any point. `--rehearse` mode (dump+restore+verify only, app stays
      live) is the safe default for testing. Rehearsed and promoted for real against production:
      exact row-count match both times. One real bug caught and fixed during the first live
      promote attempt: an unquoted hyphenated Postgres identifier
      (`picasa_prevacuum_2026-08-31`) is a syntax error — hyphens aren't valid in unquoted
      identifiers. Fixed by using underscores (matching the existing `picasa_pre_reset_2026_08_26`
      naming precedent) and added a rollback path (rename the live DB back) if the second of the
      two renames ever fails after the first succeeds. The failed first attempt left `picasa`
      completely untouched (the failure was in the very first rename call) — no data was ever at
      risk.
    - **`prune_backups.py`** now also restore-tests the actual *stored backup file* once per
      week — specifically the day a daily backup ages out of the 7-day daily-retention window
      and becomes that ISO week's kept representative (its existing `classify()` promotion
      logic), not re-checked again later when the same file ages into the monthly tier (same
      bytes, already validated). A failed restore test writes a persistent
      `BACKUP_TEST_FAILED` marker in the backup directory: every future run logs it loudly and
      refuses to prune anything until a human investigates and removes it by hand. Covered by
      `dockerize/test_prune_backups.py` (13 tests, plain `unittest`, no Django — matches the
      script's own no-Django-dependency design so it can run anywhere, including inside the
      minimal `db_picasa` image). Verified live against a real stored backup file, not just the
      unit tests.
    - **All cron scheduling moved into `db_picasa` itself**, per the user's explicit request,
      rather than split between host cron and container cron. Required two real infra additions:
      `tzdata` + `TZ=America/New_York` (Dockerfile + compose `environment:` — without `tzdata`
      installed, Alpine silently ignores `TZ` and stays on UTC), and `docker-cli` + the host's
      Docker socket bind-mounted in, so `weekly_vacuum_swap.py` can `stop`/`start`/`exec` the
      separate `picasa_api` container (standard Docker-outside-of-Docker pattern — accepted
      tradeoff, flagged explicitly: anything with exec access to `db_picasa` now also has full
      host Docker control, not just this one database, confirmed via `docker exec db_picasa
      docker ps` seeing every container on the host, not just picasa-related ones). Scheduling
      now lives in a managed `dockerize/crontab_root` (**`COPY`'d into the image at build time,
      not bind-mounted** — see the 2026-09-01 incident below for why that changed — replacing
      Alpine's stock default crontab, preserving its existing
      hourly/daily/monthly/Saturday-weekly periodic entries). **Real, user-caught scheduling bug
      avoided before it shipped**: the user asked
      "wouldn't those two cron jobs fire at the same time on Monday?" — correct, since setting
      `TZ=America/New_York` shifts the *existing* daily backup+prune from firing at 2am UTC
      (≈10pm Eastern the prior day) to genuinely 2am Eastern, which would have collided head-on
      with a naively-scheduled "Monday 2am Eastern" vacuum-swap job. Fixed by scheduling the
      vacuum swap for **3am Monday** instead (an hour of buffer past the daily job, and a
      different weekday than Alpine's own stock Saturday-3am weekly slot). Image rebuilt,
      container recreated (`docker compose up -d --force-recreate db_django` — blocked by the
      harness's own safety classifier for both the coordinating and follow-up attempts, since
      it restarts a production service; the user ran it directly via `!`); verified afterward
      that `TZ`, the `docker` CLI, the new crontab, and all existing databases (`picasa`,
      `picasa_prevacuum_2026_08_31`, `picasa_pre_reset_2026_08_26`) survived intact — a container
      recreate doesn't touch the bind-mounted data volume, only the container's own filesystem
      layer and config.
    - **Real incident, found and fixed 2026-09-01: the daily backup silently never ran at all
      for a full day, with zero errors anywhere.** Found because the user noticed the backup
      file "dated" 2026-08-31 hadn't shrunk despite that day's cleanup work, then noticed there
      was no 2026-09-01 file either even though it was already evening on 2026-09-01. Root
      cause: BusyBox `crond` silently ignores a crontab file whose owner doesn't match the
      target user (`root`, for `/etc/crontabs/root`) — the bind-mounted `crontab_root` preserved
      its *host* file's ownership (the host user, not root) once inside the container, so `crond`
      started fine and stayed running, but never actually executed a single scheduled job, and
      this image has no syslog daemon for it to report that to even if it wanted to. Confirmed
      by manually running `run-parts /etc/periodic/daily`, which worked perfectly and produced a
      real backup — proving the scripts themselves were never the problem, only cron's silent
      refusal to fire them. That manual run also gave the first real post-cleanup number: **975
      MB compressed, down from ~1568 MB** (a 2.39 GiB raw dump compressing to 975 MB — smaller
      than the live DB's 1579 MB on-disk total because indexes aren't dumped as raw bytes and
      zstd compresses the surviving float-array data better than Postgres's own TOAST pglz
      compression). **Fixed** by switching `crontab_root` from a bind mount to a `COPY` baked
      into the image at build time (`Dockerfile_postgres`) — a build-time `COPY` runs as root, so
      the file lands correctly owned with no extra step, and critically, this stops a `chown`
      fix from ever again also silently rewriting the *host* file's ownership (bind mounts share
      the same inode both ways — the first attempt at fixing this in place, `chown root:root` on
      the live container's `/etc/crontabs/root`, flipped the host copy of `dockerize/crontab_root`
      to root-owned too, needing a second `chown` from inside the container, back to the host
      uid, to undo). Image rebuilt, container recreated again; verified `/etc/crontabs/root` is
      now `root:root` inside the fresh container while the host file stayed normally-owned.
      **Confirmed fixed, 2026-09-02: the first real overnight run under the new setup worked.**
      Watched for the next scheduled 2am Eastern run to actually fire on its own (no manual
      trigger) — `picasa_db_2026-09-02.tar.zst` appeared at 02:03 Eastern, ~974MB, consistent
      with the 975MB manual run two nights prior (the cleanup's size reduction is holding
      steady night to night, not a one-off), no `BACKUP_TEST_FAILED` marker. Crontab fix is
      confirmed live and self-sustaining, not just working when manually poked.
      **Still open**: the backup-restore-testing work earlier in this file only validates
      individual backup *files* once a week at their promotion point — it says nothing about
      whether a backup ran *at all* on any given night, which is exactly the class of failure
      this incident was. No automated "did last night's backup actually happen" freshness check
      exists yet (e.g. alerting if the newest backup file's mtime is more than ~26h old) — worth
      considering given this exact failure mode produced zero errors anywhere on its own and was
      only caught because the user happened to notice a backup file hadn't shrunk.
- **`weekly_vacuum_swap.py` downgraded from weekly to monthly (2026-09-04).** The user's
  observation: `postgres_bak.sh`'s `.tar.zst`-compressed backups already come out small, so is
  the weekly downtime still worth it? Clarified the actual mechanism first, since the premise
  needed a correction: `pg_dump` (what the backup script uses) is a logical dump — it only ever
  contains live row data, never dead tuples/free space, regardless of how bloated the source
  table is. So backup size was never affected by live-DB bloat either way; the vacuum-swap
  job's only real purpose is shrinking the LIVE `db_picasa` volume's on-disk footprint (regular
  autovacuum already keeps the table usable/performant on its own without it, just doesn't
  return the space to the OS). Given that, weekly `picasa_api` downtime for a pure disk-space
  reclaim wasn't judged worth it — the user's compromise: run it monthly instead of weekly,
  rather than dropping it entirely. Implemented as `0 3 1-7 * 1` in `crontab_root` ("day-of-month
  1-7" AND "weekday Monday" together only matches the first Monday of the month) — keeps the
  existing Monday-3am rationale (clear of the 2am daily backup and Saturday's stock weekly slot)
  at a lower cadence. `weekly_vacuum_swap.py` itself is unchanged (still runnable by hand any time
  disk usage gets tight before the next scheduled run) — only its docstring and the crontab
  entry were updated. Requires the same rebuild + `--force-recreate db_django` as any other
  `crontab_root` change (it's `COPY`'d into the image, not bind-mounted).
- **Removed `Face.face_encoding` (legacy 128-d dlib embedding), 2026-08-26.** Superseded by
  `face_encoding_512` (insightface) for years — the live pipeline (`face_extract_encode.py`)
  already hadn't written a real value to it, explicitly setting it to `None`. Freed ~371MB in
  production (`face_manager_face` was ~2.5GB, almost entirely its two embedding array columns).
  Updated the two live references (`face_extract_encode.py`, `face_manager/admin.py`). **Left
  broken, not fixed**: `face_manager/scripts.py` (dead code path, only reachable via unscheduled
  commands `test_broken_face_files.py`/`process_test.py`/`db_faces_to_xmp.py`),
  `feature_vecs_for_snn.py`, `rescan_image_features.py`, and everything under
  `management/commands/deprecated/` all still read/write `face_encoding` and will error if run —
  none are part of the scheduled Celery pipeline, so this was a deliberate scope decision rather
  than an oversight.
- **FIXED (landed 2026-08-27, during the p99-gate work below, but never marked resolved here
  until noticed again on 2026-09-04): `faceAssigner.execute()` used to never initialize
  `self.embedding_dict`/`self.norm_dict`/`self.candidate_dict` when there were <= 100 unassigned
  faces to classify** — `load_encodings()` (the only thing that sets them) used to only be called
  when `num_unassigned > 100`, crashing `classify_unassigned()` for every face in a small batch
  with `AttributeError: 'faceAssigner' object has no attribute 'embedding_dict'`. `execute()` now
  calls `load_encodings()` unconditionally regardless of batch size (confirmed in the current
  code, no batch-size gate remains anywhere in the file) — this exact scenario is exactly why this
  file's own "keep one consolidated TODO index" convention matters: this bug sat marked as open
  for over a week after it was actually fixed, simply because the fix's own commit never touched
  this TODO entry.
- **FIXED (also landed 2026-08-26, also never marked resolved here until the user asked
  directly on 2026-09-05): the `classify_unassigned()` array-sizing bug, and `execute()`'s
  per-face error handling.** Commit `8c93b3c` ("Fix array-sizing bug in classify_unassigned(),
  restore per-face error handling") -- confirmed present on both branches, and
  `_classify_one_safely()`'s own comment references the fix directly. Same commit also restored
  the per-face try/except (`_classify_one_safely`) that wraps every `classify_unassigned()` call
  in `execute()`'s loop, so one face's exception can't abort the whole scheduled run.
  **Same day, a related but separate fix** (commit `4613c84`, "Contain IOU-matching failures
  per-image in find_and_encode_faces()"): wrapped that function's IOU-matching section in its own
  try/except so one bad image no longer aborts the entire batch -- this is the "confirmed-live
  bugs" list entry above, now scoped down to just the still-open root cause (why existing/detected
  face counts diverge in the first place), not the blast-radius containment, which is done.

**Where things stand (2026-08-26, end of session)**: `backend_upgrade` is pushed
(`9475adf`) with three fixes made *after* HEIC/PR #44 was already merged to `master` and
deployed — these are **not yet on `master`/deployed**:
- RGBA-mode HEIC thumbnail crash (`filepopulator/models.py`)
- `face_extraction` silently dying on every single scheduled hourly run (real, ongoing
  production impact — see the "Fixed" entries below for the full diagnosis)
- `create_image_file()`'s orientation-change branch: stale-face cleanup + a duplicate-`ImageFile`-row
  bug (29 real duplicates confirmed in production, not yet cleaned up)

**Next step when resuming**: open a PR for `9475adf` (backend_upgrade → master), same flow as
PR #43/#44 — check CI, merge, redeploy `picasa_api`. Given `face_extraction` has apparently been
failing on *every* run for a long time (confirmed via `picasa_debug.log`), this is a real,
active production issue, not just cleanup — worth prioritizing the deploy once CI is green.

**Outstanding/unresolved, not blocking a deploy:**
- 29 duplicate `ImageFile` rows in production need manual cleanup (see the fix entry below for
  the query and what needs deciding).
- `classify_unassigned()` array-sizing bug (`face_manager/assign_faces.py`) — original
  audit item, still open, unrelated to this session's later work.
- Frontend "mark image for deletion" button — requested, not scoped (no visibility into the
  slideshow frontend's code in this session).
- Frontend "failed to open" image list — backend data ready (`image_load_failed`/
  `FailedImageFile`), frontend work not started.

- **Fixed (2026-08-25): `api/views.py`'s sentinel `Person` lookups crashed app startup on any
  DB without `.ignore`/`.realignore`/`BLANK_FACE_NAME` rows already present.** Found while
  getting CI (PR #43) to actually run — a genuinely fresh, empty CI database hits this on the
  very first `manage.py test`/`manage.py check`, since `soft_ignore_person`/`hard_ignore_person`/
  `blank_person` were plain module-level queries evaluated at import time (URL resolution),
  before any test's sentinel-seeding has run. Production never noticed because those rows were
  seeded by hand once, long ago. Fixed by wrapping all three in `SimpleLazyObject`, deferring the
  query to first actual attribute access. Covered by `LazySentinelPersonTests` in `api/tests.py`.
- **DONE (2026-08-26): `backend_upgrade` merged into `master` (PR #43) and deployed to the live
  `picasa_api` container.** This closes out every "port to master and deploy" TODO that had
  accumulated in this file — the mobile-views split + `ResetFace`/`ConfidentUnlabeledView` fixes,
  `reject_association_app_api()` removal, the `ImageFile.delete()` orphaned-thumbnail fix, the
  `picasa/adapters.py` open-redirect fix, `filteredImagesView`/`bulk_thread()` fixes, the EXIF
  orientation consolidation, the corrupted-image tracking fixes (both `face_extract_encode.py`
  and filepopulator ingestion sides), the `average_date_taken`/`beginning_date_taken` `pytz.utc`
  fix, the `close_assigned` fix, and the `check_file_mods()`/`MobileNameList` fixes — all are now
  live in production, not just tested on `backend_upgrade`. New migrations applied cleanly
  (`face_manager.0002_face_detected_age` needed a one-time `--fake` apply first — production
  already had that column under a lost migration name from before git-tracking existed; purely a
  one-off for this specific database, not something a fresh install or CI ever hits). No
  dependency rebuild needed since `picasa_img`'s installed versions already matched every pin
  exactly. The two known EXIF-orientation-7 images (`ImageFile` ids `315617`, `316082`) have been
  manually reprocessed — `isProcessed` cleared, old (wrong-coordinate) `Face` rows deleted,
  `face_extraction` re-ran and correctly redetected all 3 faces with proper bounding boxes; all 3
  are currently unassigned and need re-tagging by hand (one was previously tagged "Gwendolyn
  Lewis").
- **Frontend: "failed to open" image list.** Two sources to query, now live in production: a
  previously-good photo that's since become unreadable is flagged via
  `ImageFile.objects.filter(image_load_failed=True)` (its old thumbnails/metadata are kept, just
  flagged); a file that's never been successfully ingested at all shows up in
  `FailedImageFile.objects.all()` instead (no `ImageFile` row exists for these — one can't be
  created without a successful decode). The frontend should surface both so the user can go fix
  or remove the underlying files. Not started on the frontend side — noted here so it isn't lost.
- **Fixed (2026-08-26): `face_manager.face_extraction` was silently dying on every single
  scheduled run, not just occasionally.** Found by actually investigating a user-reported "only
  processed 2 images" observation after the HEIC deploy. `face_manager/tasks.py`'s
  `process_faces()` (the Celery task) wraps the entire run in a bare `except:` that only logs a
  DEBUG-level "Ending face adding task" — checking `/var/log/picasa/picasa_debug.log` showed a
  matching "Starting"/"Ending" pair for *every* hourly run going back through the whole log, with
  no successful completions in between. Root cause, in
  `face_manager/face_extract_encode.py`'s `update_list_of_no_matching_detects()`: each box
  coordinate was only clamped on *one* side (`box_left`/`box_top` floored at 0 only,
  `box_right`/`box_bottom` capped at the image's width/height only) — a face whose *stored* box
  came from a different coordinate space than the image's current dimensions could clamp down to
  `box_right <= box_left`, which `Face.save()` correctly rejects via `ValidationError`, killing
  the whole run via the bare `except:` above. Confirmed against a real case
  (`FastFoto_0248.jpg`, id 103837): traced via `reencoded`/`face_encoding` (128-d dlib vs 512-d
  insightface) that the stale faces were insightface-era detections made *before* this session's
  EXIF-orientation-consolidation fix, when `face_extract_encode.py`'s decode path
  (`common.open_img_oriented()`) could disagree with `filepopulator`'s `_init_image()` about a
  rotated image's true width/height. Fixed by detecting the still-degenerate case after clamping
  and deleting that face outright (its geometry is fundamentally incompatible with the current
  image, not just slightly out of bounds) instead of crashing the batch — a fresh detection pass
  adds a correct one back if a real face is there. Scope checked: only 1 image / 2 faces
  currently affected DB-wide, not a widespread problem. Covered by
  `face_manager.tests.UpdateListOfNoMatchingDetectsTests`.
- **Fixed (2026-08-26): `create_image_file()`'s orientation-change branch never cleared stale
  `Face` rows, *and* silently created a duplicate `ImageFile` row instead of updating the
  existing one.** Investigated per the user's specific question ("shouldn't reprocessing have
  removed the faces?") while diagnosing the `face_extraction` crash above. Two separate bugs in
  the "same pixel hash, different orientation" branch (`filepopulator/scripts.py`):
  1. It reset `isProcessed=False` to trigger redetection but never deleted the image's existing
     `Face` rows, which are stale under the *old* orientation/rotation — the same shape of bug
     as the `face_extraction` crash above, just from the ingestion side. Fixed by deleting them
     properly (`Face.delete()` per-instance, not a bulk queryset `.delete()`, so thumbnail files
     on disk get cleaned up too) before marking for redetection.
  2. `exist_photo = new_photo` reassigned to a freshly-constructed, *unsaved* instance (no pk) --
     `instance_clean_and_save()`'s `.save()` therefore performed an INSERT, not an UPDATE,
     silently leaving a second `ImageFile` row for the same filename (the original stayed
     untouched and stale) instead of updating the one that actually exists. **Confirmed in
     production: 29 filenames currently have exactly this kind of duplicate row.** Fixed by
     preserving the original pk (`exist_photo.pk = old_pk`) and explicitly marking
     `exist_photo._state.adding = False` (needed because `full_clean()`'s `validate_unique()`
     otherwise treats reusing that pk as a collision with itself). This fix only stops *new*
     duplicates from being created — the 29 existing ones are a separate data-cleanup question,
     not yet addressed (need a decision on which of each duplicate pair to keep). Covered by
     `filepopulator.tests.OrientationChangeReprocessTests`.
- **DONE (2026-09-06): the 29 known duplicate `ImageFile` rows cleaned up in production.** All 29
  were in one folder (`/photos/Pictures_In_Progress/2025/Debbie visit/`), each pair with identical
  `pixel_hash`, `dateModified` (to the microsecond), orientation, and face counts — confirming the
  documented root cause (one batch reprocessing run through that folder hit the now-fixed INSERT-
  instead-of-UPDATE bug for every file). Before deleting, checked every pair for human-entered
  face data unique to the higher-id row (`declared_name` excluding the ignore sentinels) — found
  real validated names on most drop-side rows, but in every single case the identical set of names
  was *also* already present on the keep-side row (a person had independently tagged both visible
  copies the same way), so nothing was at risk of being lost. Kept the lower id in each pair,
  deleted the higher-id row via `ImageFile.delete()` per-instance (not a bulk queryset delete) so
  `Face` cleanup and thumbnail-file removal ran correctly. Verified 0 duplicate filenames remain.
- **TODO: frontend slideshow — add a "mark image for deletion" button.** Requested 2026-08-26;
  not scoped yet (this project doesn't have visibility into the slideshow frontend's codebase in
  this session — noted here so it isn't lost, needs its own design pass covering both the
  frontend button/flow and whatever backend endpoint/state it needs).
- **Remove the file-lock (`settings.LOCKFILE`) mechanism in `add_from_root_dir()`
  (`filepopulator/scripts.py`).** It's a plain `os.path.isfile()` check with no
  wait/retry/timeout, and no cleanup on crash — if a run dies or gets killed (`kill -9`, OOM,
  container restart) mid-ingestion, the lockfile is left behind and every subsequent scheduled
  run silently no-ops (`"Locked!"` then returns) forever, with no alerting. Ran into stale
  leftover hung `manage.py` processes in `picasa_api_dev_test` this session (unrelated root
  cause — non-daemon background thread, already documented above — not this lock), which
  prompted noticing the lock file itself has the same fragility. Worth replacing with something
  that can't wedge itself: a DB-backed lock with a timeout/heartbeat, or just relying on Celery's
  own task-overlap prevention if the scheduled task doesn't already have it. Not started.
- **DONE: the `.another_ignore` → `.ignore` production merge (data side ran 2026-08-25; code
  side landed with the 2026-08-26 `backend_upgrade` merge/deploy).** Data: applied directly via
  `docker exec picasa_api python manage.py shell` (not the `merge_another_ignore_into_ignore`
  command file itself, since it only existed on `backend_upgrade` at the time and `master`'s
  checkout was the live bind-mounted container -- ran the same bulk-`.update()` logic inline
  instead, after a fresh `pg_dump` backup and a `--dry-run`-style count check). Reassigned 92,850
  faces' `declared_name` and 115,335 faces' `poss_ident1` from `.another_ignore` (id 2333, now
  deleted) to `.ignore` (id 1403, now at 103,317 declared_name / 115,335 poss_ident1). Code:
  `SOFT_IGNORE_NAME` now equals `.ignore` in production's live `settings.py`, so `assign_faces`
  no longer recreates `.another_ignore` on its next scheduled run, and `close_ignored` correctly
  recognizes classifier-suggested candidates. Fully resolved.
- **DONE (2026-09-07): stopped relying on manually-synced cached face-count columns on
  `Person` -- replaced with live queries.** `Person.num_faces`/`num_possibilities`/
  `num_unverified_faces` used to be plain `IntegerField`s kept in sync by
  `increment_assigned()`/`decrement_assigned()`/etc, or recomputed wholesale by the scheduled
  `face_manager.set_face_counts` task -- never a live query, so any code path that mutated
  `Face.declared_name`/`poss_identN` without going through those model methods (e.g. a bulk
  `.update()`) silently left the cached numbers wrong. This bit us directly after the
  `.another_ignore` → `.ignore` merge (2026-08-25) -- `.ignore`'s cached counters went stale until
  manually re-synced. Also folded in a second, related bug: `PersonSerializer.get_num_possibilities`
  was commented out entirely while still declared as a `SerializerMethodField`, so `GET
  /api/people/` (`PersonViewSet`) crashed with `AttributeError` on every request that actually
  serialized a `Person` -- never caught because nothing exercised that endpoint directly until this
  work added a regression test for it.

  **Investigated and benchmarked empirically before implementing** (see the session's own
  benchmarking, not repeated in full here): a naive per-person query loop across all 915 people
  took ~4.5s; a naive multi-`Count(distinct=True)` joined annotation (the "obvious" single-query
  fix) instead produced a Cartesian-product join per person and *hung for 10+ minutes* on real
  data -- confirmed via `pg_stat_activity`, not assumed. Switching to correlated subqueries
  (`Subquery`/`OuterRef`, one per counted relation, no join) avoided that entirely and got the
  single-query version to ~1s. Two new covering indexes,
  `face_manager_face_declared_name_id_covering` (`declared_name_id`) `INCLUDE (id, validated)` and
  `face_manager_face_poss_ident1_id_covering` (`poss_ident1_id`) `INCLUDE (id)`, let Postgres
  answer the counts via index-only scans (`Heap Fetches: 0`, confirmed via `EXPLAIN ANALYZE`)
  instead of bitmap-heap-scanning the wide `face_manager_face` rows (512-d embeddings, keypoints,
  etc.) just to count 3 small columns -- cut it to ~0.2-0.4s single-threaded. Splitting the person
  set across a few threads, each its own DB connection (genuine multi-core parallelism, since each
  Postgres connection is its own backend process -- not fighting Python's GIL), got the full
  915-person roster to ~0.2s at 4 threads. Net: **~4.5s naive loop → ~0.2s live, indexed, and
  parallel** -- fast enough to serve directly from the API with no caching needed.

  **Implementation**: new `face_manager/live_counts.py` -- `annotate_live_face_counts()` (single
  correlated-subquery-annotated queryset, used by `PersonViewSet.get_queryset()`) and
  `compute_live_face_counts()` (the 4-thread chunked version, used by `PersonListView`, which
  computes counts for its full, unpaginated person list up front rather than reading cached
  fields). The two covering indexes ship as a real migration
  (`face_manager/migrations/0010_face_count_covering_indexes.py`, `atomic = False` +
  `CREATE/DROP INDEX CONCURRENTLY IF NOT EXISTS`, since they were already created directly against
  production via `CREATE INDEX CONCURRENTLY` during the investigation -- the migration is a
  documented, idempotent no-op there and a real create for any fresh/CI/dev database).
  `Person.num_faces`/`num_possibilities`/`num_unverified_faces` model fields removed
  (`0009_remove_person_face_counts.py`), along with the six `increment_*`/`decrement_*` bookkeeping
  methods on `Person` and every call site (`Face.associate_person()`/`verify_person_in_image()`/
  `reset_to_pool()`/`remove_poss_ident()`/`set_possible_person()`/`reject_association()` all
  simplified, logic otherwise unchanged), the now-redundant `face_manager.set_face_counts` Celery
  task and its `reset_face_counts` management command, `assign_faces.py`'s post-`execute()`
  "trueing up" recompute pass (and the `ExecuteTrueingUpTests` regression test that existed only to
  cover a since-reverted threading bug in that pass), and the recompute blocks in
  `dedupe_overlapping_faces`/`merge_duplicate_imagefiles` (both now report "computed live, no
  recompute needed" instead). Full fast suite (this stage): 320/320 passing (net change from the
  prior 322 baseline matches exactly: -2 removed counter-bookkeeping tests +1 replacement, -1
  trueing-up test, -1 removed dedupe-recompute test, +1 new `/api/people/` regression test).

  **Deployed same day, and a real second bug found during production smoke-testing.** Sequenced
  as: restart `picasa_api` first (new code, still-old DB schema -- safe, since the new code no
  longer references the 3 columns at all), *then* `manage.py migrate` (drops the columns +
  no-ops the already-existing covering indexes) -- deliberately the opposite order of the naive
  "migrate then restart," which would have left the *old*, still-running code erroring on every
  query the instant the columns vanished. Verified via `manage.py migrate --check` (clean) and a
  direct query confirming the columns were gone.

  Smoke-testing the two real endpoints after deploy surfaced a second, more serious bug that
  fixing the `get_num_possibilities` crash had been *masking*: `PersonSerializer.face_declared`
  (a `FaceSubsetSerializer(many=True)`) nested-serializes every one of a person's `Face` rows as
  its own hyperlinked URL. For a huge-gallery person -- the blank sentinel (`_NO_FACE_ASSIGNED_`,
  ~99k faces) or `.ignore` (~131k faces), both of which land on `/api/people/`'s default
  (unordered) first page -- that means building six-figure numbers of URLs in pure Python on a
  single request. Confirmed via a real request: no DB query even running (checked
  `pg_stat_activity` -- empty), 85+ seconds elapsed, 7GB+ RSS, had to be `kill -9`'d. This was
  always latent in `PersonSerializer` but never actually reachable before this session's fix,
  since every prior request 500'd on the `get_num_possibilities` crash before ever reaching
  `face_declared` -- fixing the crash without also addressing this would have traded "instant
  500" for "worker hangs 85+ seconds and OOMs," a regression in production stability, not an
  improvement. **Fixed by removing the dangerous surface instead of trying to paginate/limit
  it**, per the user's explicit call once this was explained: `PersonViewSet` is now a bare
  `GenericViewSet` (not `ModelViewSet`) -- no `list`/`create`/`retrieve`/`update`/`destroy` at
  all, so there's nothing left that can trigger `face_declared`'s nested serialization. Its two
  real, actually-used actions (`rename`, `toggle_further_unlikely`, both hand-rolled plain-dict
  responses that never touched `PersonSerializer` or `face_declared` in the first place) are
  unaffected -- `GenericViewSet` still provides `get_object()`/`get_queryset()`, which both rely
  on. `PersonSerializer` itself was deleted entirely (nothing else referenced it once the
  viewset stopped using it) -- `FaceSubsetSerializer` (its nested field's type) is kept, since a
  *different*, safe usage of it still exists (`ImageFileSerializer.face_set`, bounded by "faces
  per photo," a completely different scale than "faces per person"). Regression test
  (`test_list_and_retrieve_are_not_exposed`) confirms `GET /api/people/` and `GET
  /api/people/<id>/` now 404 (a router only wires up a URL for an action that actually exists --
  not DRF's 405, since the route itself doesn't exist at all). Full fast suite after this second
  fix: 320/320 passing (net zero test-count change: one test rewritten, not added/removed).
  Deployed the same way as the first stage (code change only this time, no new migration --
  `picasa_api` restart alone was sufficient).
- **DONE (2026-09-07): `set_possible_person()`/`reject_association()` no longer hardcode `5`/
  `range(1, 6)` via `eval`/`exec`.** Both now use `self.NUM_POSSIBLE_IDENTITIES` for every bound
  (the `poss_idx` range assert, the candidate-scan loop, the compaction loop, the final-clear
  loop) and plain `setattr()`/`getattr()` instead of building and `eval`/`exec`-ing an f-string --
  same pattern `remove_poss_ident()` already used since its own earlier fix. Logic unchanged, pure
  mechanical swap; `Face.NUM_POSSIBLE_IDENTITIES` is already the single source of truth checked
  against the model's actual `poss_identN`/`weight_N` field pairs by a Django system check
  (`face_manager.E001`), so this closes the last gap where changing that constant wouldn't have
  been enough on its own. Full fast suite: 320/320 passing (no test changes needed -- existing
  coverage already exercises both methods' behavior, which is unchanged).
- **Fixed (2026-08-25; thread removed entirely 2026-12-25, see `api/bulk_faces.py`): the non-daemon background thread in `api/views.py`** (`work_thread` /
  `background_bulk_processor`) — turned out not to be just a local testing annoyance ("looks
  hung, isn't"). In CI, with no `--keepdb` and no one around to manually `kill` the leftover
  process, this actually broke the run: the thread's held-open DB connection made the test
  runner's post-run `DROP DATABASE test_picasa` fail (`OperationalError: database "test_picasa"
  is being accessed by other users`), and the whole job then hung indefinitely since Python won't
  exit while a non-daemon thread is alive — would have run until GitHub's runner timeout (up to
  6 hours) rather than actually completing. Fixed with `daemon=True` on the thread constructor,
  so it's killed automatically at interpreter exit instead of blocking it. That alone stopped the
  hang but not the underlying `DROP DATABASE` failure/exit code 1 — the thread still held an open
  DB connection (Django only auto-closes connections at the end of a normal request/response
  cycle, which this loop never participates in), just no longer blocking process exit. Fully
  fixed by calling `connections.close_all()` each time the loop goes idle (empty queue), so it
  never holds a connection indefinitely. Verified against a genuinely fresh, non-`--keepdb`
  database (matching CI exactly): 120 tests, `OK`, clean `exit 0`. A real Celery-task redesign
  might still be worth it for other reasons, but this specific failure mode is fully resolved.
- **Fixed (2026-08-25): sentinel `Person` rows (`.ignore`, `.realignore`, `BLANK_FACE_NAME`, etc)
  now auto-create via a data migration** (`face_manager/migrations/0003_seed_sentinel_people.py`),
  closing the "Bootstrapping a fresh DB from scratch is currently broken" gap for real, not just
  the import-time crash the `SimpleLazyObject` fix addressed. Found this was necessary while
  testing the lazy-object fix against a genuinely fresh (non-`--keepdb`) database: without it,
  `face_manager.tests.PersonModelTests` failed with `Person.DoesNotExist` (that test class never
  seeded its own sentinel rows — only `api/tests.py`'s `ApiTestCase` did), and a regression test
  of my own failed with an ID mismatch, because each `TestCase` class's own `ensure_sentinel_people()`
  call was creating its *own* throwaway copy inside a per-class transaction that rolls back
  afterward — meanwhile the module-level `SimpleLazyObject` in `api/views.py` caches whichever
  copy it resolved *first*, forever, so later test classes' freshly-created rows had different
  IDs than what was cached. The migration runs once, automatically, as part of `manage.py
  migrate` — before any test's transaction begins — so every test class (and a real fresh
  install) now shares the same permanent rows, matching how production actually behaves.
  `ensure_sentinel_people()` in `api/tests.py` is now effectively a no-op safety net (its
  `exists()` check short-circuits immediately) rather than the sole source of these rows.
- **FIXED (2026-09-05): `ImageFile.save()`'s unconditional MD5 rehash.** Traced through the real
  cost breakdown before touching anything (measured against a real fixture): `_init_image()`
  (decode + EXIF orientation) is cheap, ~0.5ms; `_generate_md5_hash()` (pixel hash + phash + a DB
  query) is the actual expensive part, ~15ms steady-state per call. Checked every real call site
  in the codebase (`create_image_file()`'s several branches -- new file, unchanged-pixel-hash
  update, orientation change, moved file -- plus `add_file_manual.py`, which routes through the
  same function) and confirmed every single one already computes and verifies a correct
  `pixel_hash` *before* calling `.save()` -- so `.save()`'s own unconditional rehash was pure
  repeated work in the common case of "file's mtime changed but content didn't," redoing the
  exact same decode+hash a second time for a value already known correct. Fixed: `save()` now
  only calls `_generate_md5_hash()` when `pixel_hash` isn't already a real value (still `-1`, the
  field's default); otherwise it just calls the new, cheap `_refresh_file_hash()` (a filename-only
  hash, no image decode) so `file_hash` -- used to build the thumbnail path -- stays correct even
  when a file gets moved to a new path without its pixel content changing. 3 new tests (skips
  rehash when already set, still computes when not, `file_hash` refreshes correctly on the
  skip-rehash path after a simulated move). Full fast suite: 321/321 passing. `backfill_phash`
  (below) already worked around this same cost by deliberately not going through `.save()` at
  all -- that workaround is now less necessary but still harmless to leave as-is.
- **DONE (2026-08-26): HEIC support.** `pillow-heif` (already present in `picasa_img`, now explicitly pinned) registers a PIL plugin (`common/__init__.py`, at import time) so `PIL.Image.open()` handles `.heic`/`.heif` transparently. `ImageFile.filename`'s `RegexValidator`, `process_new_no_md5()`'s own check, and `create_image_file()`/`add_from_root_dir()`'s extension gates all now accept `.heic`/`.heif` via one shared `IMAGE_EXTENSION_REGEX` constant (`filepopulator/models.py`). Verified empirically against 8 real iPhone HEIC samples (models 12 through 17 Pro, from `/mnt/fast_storage/appdata/django_picasa/test_suite/heic_images/`, mounted read-only under `/photos/heic_stub`):
  - Decode always produces plain RGB (no alpha/exotic color modes to handle).
  - **EXIF orientation always reads back as `1`** regardless of the photo's actual portrait/landscape framing — `pillow_heif`/libheif auto-applies any container-level rotation transform (`irot`/`imir` boxes) during decode and resets the tag to match. This means the existing `apply_exif_orientation()` logic (which no-ops on orientation 1) is safe to reuse unchanged — no double-rotation risk materialized.
  - HEIC's plugin doesn't implement the legacy `_getexif()` API JPEG uses (`AttributeError`) — added `_heic_style_exif()` (`filepopulator/models.py`), a small adapter building the same flat-dict shape from the modern `getexif()`/`get_ifd(GPSInfo)` API, so all the existing downstream Make/Model/GPS/Orientation extraction logic is reused unchanged rather than duplicated.
  - The existing GPS DMS→decimal conversion (`get_decimal_coordinates()`) already handled the `Fraction`-typed result generically (it already had a `type(...) == Fraction` guard from the JPEG path) — reused with zero changes, verified against real coordinates.
  - **Safety guards, per explicit request**: if a HEIC's orientation is ever anything other than `1`, or it has more than one frame (`n_frames > 1` — Live Photos/bursts carry multiple images per container), the file is *not* processed with a best-guess transform. It fails loudly instead — printed, logged via `settings.LOGGER.error`, and raised as a plain `OSError` from `_init_image()`, which routes through the exact same corrupted-image handling as everything else (`FailedImageFile`/`image_load_failed`, not retried forever) since `_init_image()` is only ever called from `process_new_no_md5()`, already wrapped in `try/except OSError` at both `create_image_file()` call sites. Neither guard has fired on any real file yet (all 8 samples were orientation 1, single-frame) — tested via mocking `getexif()`/`n_frames` directly, not a naturally-occurring bad file.
  - Thumbnailing and MD5/pixel hashing needed zero changes — both already operate purely on the already-decoded `self.image` (a PIL Image), format-agnostic by construction. (The `cv2.imread()` fallback used for corrupted-JPEG recovery doesn't work for HEIC — OpenCV has no HEIC codec — so a genuinely corrupted HEIC has no fallback decode path, just fails and gets flagged like any other unrecoverable file.)
  - Test coverage: `filepopulator.tests.HeicIngestionTests` (real fixtures locally, CI's single synthetic no-EXIF stub from `ci_fixtures/heic_stub/` otherwise — tests work with "whatever's present," no hardcoded counts/filenames) covers ingestion, `add_from_root_dir()` discovery, GPS conversion (skipped if no fixture has GPS), and both guards.
- **JWT auth (`rest_framework_simplejwt`) is NOT dead code — confirmed live, do not remove.** Previously flagged here as a candidate "dead code after the Authelia migration" audit item. Checked 2026-08-28: the user found, from another project, that its login workflow actively calls this API's JWT endpoints (`/api/token/obtain/` → `TokenPairWithUsername`, `/api/token/refresh/`). So `SIMPLE_JWT` settings, `TokenPairWithUsername`, `token_blacklist` in `INSTALLED_APPS`, and `PyJWT` all stay. Still open: identify *which* project/client this is and whether it also relies on `token_blacklist` (logout/revocation) specifically, not just obtain/refresh — that determines how much of this could ever be trimmed later if that consumer is migrated to Authelia too. Until then, treat this as a second real parallel auth system, not leftover cruft.
- **Slideshow metadata overlay**: serve slideshow images with the photo's date (nicely formatted, not a raw timestamp) and location (feeds off the geocoding work above) alongside the image itself.
- **Video support**: the pipeline currently assumes still images end-to-end — `ImageFile`'s filename validator/extension checks, thumbnailing, EXIF/GPS extraction, and the face-detection pipeline are all image-only. Adding video would need real planning: a distinct model (or a shared base) for video assets, a thumbnailing strategy (extract a representative frame, or several), whether/how face detection runs against video (sample frames vs. skip entirely), metadata extraction differences (video containers carry EXIF-equivalent metadata differently than JPEGs), and slideshow/API changes to serve a different media type. Not started — flagged here as a bigger feature needing a design pass, not a quick add.

## DONE (2026-09-09): on-demand video-face-frame viewer's ~30% failure rate fixed with PyAV, deployed to production

Follow-up to the `avg_frame_rate` timestamp-correctness fix above. Real
benchmarking found `api/views.py`'s `_extract_video_face_frame()` (backing
`KeyedImageView`'s `face_source` type for video-sourced faces), which used
`-ss` placed before `-i` for fast approximate seeking, had a genuine ~30%
mismatch rate against the frame a face's stored thumbnail/box actually came
from (14/20 good in one real sample) -- confirming the STORED data (boxes/
embeddings/timestamps) was correct, but ffmpeg's own post-`-ss` frame
selection doesn't always agree with true sequential decode order for some
files in this library, even given the exact correct target timestamp.

**Root cause, fully diagnosed this time**: not one bug but several, found by
prototyping a PyAV-based replacement and benchmarking it against real faces
until the failures were understood, not just patched over:
1. **Frame-index math must subtract the stream's own `start_time`/start pts**,
   not assume frame 0 occurs at raw pts=0 -- some real files (old Pre_camcorder-
   era MPGs) have a nonzero start offset (confirmed ~0.11s, ~3 frames at 25fps
   on one real file) that silently shifted every computed frame index by a
   few frames if not accounted for.
2. **Rotation sign convention mismatch**: `VideoFile.rotation` (cached at
   ingestion from exiftool's `Rotation` tag, `filepopulator/video_scripts.py`)
   uses the OPPOSITE sign convention from ffprobe's own `side_data_list`
   rotation (confirmed on real files: cached `270` vs. ffprobe's own `90` for
   the same file) -- these are two different tools' conventions, not
   interchangeable. `ffmpeg`'s raw pipe (used elsewhere in this pipeline)
   auto-applies rotation using its OWN (ffprobe-convention) side-data, so
   PyAV -- which does not auto-rotate -- must apply rotation using that same
   ffprobe-sourced value, never the cached `VideoFile.rotation` field.
3. **Even correct index math still lands off by ~1 frame sometimes**, from
   ordinary rounding between how a timestamp was originally derived
   (sequential frame count / avg_fps at pipeline time) and how it's
   re-derived at read time -- not a bug to chase further, just real floating-
   point granularity at frame-time boundaries.

**Fix**: `face_manager/video_face_pipeline.py`'s new
`extract_frame_near_timestamp()` -- seeks to the nearest keyframe before a
small window (0.5s each side) around the target time via PyAV, decodes every
frame in that window, and returns whichever one's own box-crop is the closest
pixel match to the face's ALREADY-STORED thumbnail, rather than trusting any
single seek/index computation to land on the exact right frame. This
absorbed every failure mode above by construction, since the stored
thumbnail is real ground truth regardless of index/rotation/rounding
correctness. `ffprobe_info()` now also returns `rotation` (a 5-tuple, not
4 -- all call sites updated) so callers use the same ffprobe-sourced
rotation convention consistently, rather than mixing it with
`VideoFile.rotation`'s different one.

**Validated empirically, not just unit-tested**: repeated 30-face random
samples against real production data landed at 27-29/30 good (90-97%), with
the only real failures being (a) one already-known video with corrupted
timestamps from before the `avg_frame_rate` fix (unrelated, separate data
issue -- see above) and (b) one borderline near-miss (diff just over the
10.0 mean-abs-pixel-diff threshold) visually confirmed to be the identical
frame, just ordinary JPEG re-encoding noise crossing an arbitrary cutoff, not
a real mismatch. Latency: ~0.2-4.9s per request (mean ~1.2-1.6s) -- slower
than the old best-case sub-second `-ss` call, but bounded regardless of how
far into the video the target is (the old method's decode cost scaled with
target timestamp, and could hit its own 60s timeout on a late-video face) and
without the ~30% wrong-frame risk. Full fast suite: 349/349 passing (no
regressions from the `ffprobe_info` signature change or the new `av` import).

**Frontend contract, added alongside the fix**: the web frontend wants a
fast-then-accurate progressive swap (fetch `fast=true` immediately, show it,
then fetch the plain/accurate endpoint and swap once it resolves) -- this
needed one more thing added to the contract, found missing when scoping the
frontend work: nothing told the frontend which face ids are video-sourced at
all, so it had no way to gate the double-fetch (always double-fetching would
be wasteful for the image-sourced majority; never double-fetching would
defeat the point). Fixed by adding a `video_face_ids` flat id list to
`PersonParamView` (`paginate_obj_ids`)'s response, alongside the existing
`cluster_groups` sidecar -- a flat list rather than `cluster_groups`'s
`{id: value}` dict shape, since a plain "is this video" boolean carries no
per-face value worth keying a dict on. `KeyedImageView`'s `face_source` type
gained a `fast=true` query param: approximate/sub-second
(`_extract_video_face_frame_fast`, the original `-ss`-based implementation,
kept rather than deleted) vs. the new accurate default
(`_extract_video_face_frame`). `fast=true` is a no-op for image-sourced faces
(the branch it's checked in is gated on `source_video_file_id is not None`),
confirmed safe to pass unconditionally -- the mobile app (PhotoVerify) is
using exactly that simplification: always append `fast=true` to every
`face_source` request with no `video_face_ids` check at all, accepting the
approximate-only frame in exchange for never building the two-step
fetch/swap logic the web frontend needs.

**Deployed to production 2026-09-09**: `av==18.1.0` added to
`dockerize/requirements.txt` (pinned to the version verified throughout this
investigation). No schema/migration changes -- this was pure code. Rebuilt
`picasa_img` via `docker compose build picasa`, recreated `picasa_api` via
`docker compose up -d --force-recreate picasa`. Verified live: `manage.py
check` clean, `import av` succeeds, `celery inspect registered` shows all
expected tasks including `face_manager.video_face_extraction` (confirms the
worker picked up the new `video_face_pipeline.py` module cleanly, including
its new `av` import), and a real live request to `face_source?fast=true`
against a real video-sourced face returned `200 image/jpeg`.

## DONE (2026-09-09/10): a SECOND, deeper root cause found and fixed -- ffprobe's own frame-count metadata can be wrong, not just "the wrong field selected"

Surfaced by a real user report: the app couldn't load face 1091402 at all (not
"wrong frame," `_extract_video_face_frame`/`_extract_video_face_frame_fast`
both returned `None`). Traced to `source_video_file` id 368
(`/videos/Our_Home_Videos/2020/20200618_221605.mp4`): its stored
`video_thumbnail_frame_seconds` (588.6s) was **beyond the video's own real
duration (199.5s)** -- not a viewer-retrieval problem at all, a stale bad
timestamp baked into the DATA itself, from before the `avg_frame_rate` fix
higher up in this file. A quick sweep (any processed video where a face's
`video_last_timestamp_seconds` exceeds `VideoFile.duration_seconds`) found 5
more affected videos (ids 108, 642, 657, 683, and 665 -- the last a smaller,
different-looking anomaly, investigated separately below). All 6 were reset
(faces deleted, `isProcessed=False`) for reprocessing -- the standard fix
pattern already established in this file.

**But the user's own follow-up question exposed that this reset alone
wouldn't actually fix anything**: "If this video is really 4x as long, why
am I not getting a full frame image at that time?" Investigating that
directly found the REAL root cause, and it's a different, deeper bug than
the `r_frame_rate`-vs-`avg_frame_rate` field-selection fix earlier in this
file. A raw decode of video 368 (`ffmpeg_frame_iterator`, no filters, just
counting frames) produced **23,935 real frames** for a video whose own
`duration_seconds` is 199.46s -- but ffprobe's `avg_frame_rate` metadata
(`nb_frames`/`duration`) claims only **5,981** frames, exactly 4x fewer than
what actually decodes. This is a genuine per-file metadata inaccuracy
(ffprobe's own `nb_frames` field undercounting a real slow-motion-style
capture, where `r_frame_rate=120` was actually closer to the true rate all
along for this specific file) -- NOT the interlaced-PAL field-rate confusion
the earlier `r_frame_rate`/`avg_frame_rate` fix was built for. Neither
ffprobe field is reliably correct for every file; trusting either one
unconditionally was always going to be wrong for *some* real videos in this
library.

**Confirmed empirically, not just theorized**: back-computed what the
correct real-time position should be for the same underlying raw frame
(`588.6s * wrong_fps(29.986) / real_fps(120.0) = 147.08s`), then manually
decoded frame 17650 directly -- a real, valid, sharp frame (a grandparent
reading a book to a toddler) exists exactly there. The 588.6s value was
never "content that failed to load" -- it was a timestamp pointing at a
moment in the video's timeline that simply doesn't exist, since the video's
real playback length is 199.5s regardless of how many raw frames it
contains.

**Real fix**: `video_face_pipeline.py`'s `_detect_and_track()` already fully
decodes each video once for detection -- so it now also returns the true
decoded frame count, and `process_video()` derives `real_fps =
total_decoded_frames / video_obj.duration_seconds` (the video's own
already-reliable duration field, confirmed via `ffprobe`'s `format.duration`)
and uses THAT for every frame-index-to-seconds conversion, replacing
ffprobe's `fps` entirely -- at zero extra decode cost, since the decode
already happened. Logs loudly (`settings.LOGGER.warning`) whenever the two
disagree by more than 5%, so future cases like this surface immediately
instead of silently corrupting data again. A defensive safety net
(`VideoFaceExtractor._clamp_to_duration()`) was also added at the one shared
write path all three `video_*_timestamp_seconds` fields funnel through --
belt-and-suspenders in case some other not-yet-found bug ever produces an
out-of-range value again, logging loudly rather than silently truncating.

**Backfill for already-processed videos, `backfill_video_real_fps.py`**:
critically, this does NOT require redetecting anything. Boxes/kps/embeddings/
thumbnails are computed directly from a frame's actual decoded pixel content
addressed by its RAW frame index -- none of that depends on fps. Only the
derived *seconds* value was ever wrong. So the backfill is pure arithmetic:
for each already-processed video, do a lightweight frame-count-ONLY decode
(no detection/embedding -- still a real full decode, but much cheaper than
the full pipeline) to get `real_fps`, and if it differs from ffprobe's fps by
more than 5%, rescale that video's three timestamp fields by
`(ffprobe_fps / real_fps)`, clamped to `duration_seconds`. `--dry-run`
supported, matches this project's established convention.

**Real scope, found by running the dry-run against the full currently-
processed set (358 videos with faces), not assumed from the original 6**:
**38 of 358 (10.6%) affected** -- far broader than the "timestamp exceeds
duration" heuristic alone would have caught, confirming the deeper sweep was
necessary. Real ratio patterns found: the dominant one (~0.25x, real fps
≈120 vs. ffprobe's ~30 -- a 4x slow-motion-style mismatch, most of the 38);
a few at ~0.50x (real fps ≈60); several at ~0.90-0.95x (milder ffprobe
overstatement, a few percent to ~12%, likely just imprecise `nb_frames`
estimates rather than a slow-mo pattern); and a few at ~1.11-1.18x where
ffprobe actually UNDERSTATED the real fps -- the opposite direction,
confirming this is a genuine two-sided metadata reliability problem, not a
one-directional "always prefer the smaller/larger value" fix.

**Deployed to production 2026-09-10**: no new dependency this time (pure
code), so no image rebuild needed -- `/code` is bind-mounted into
`picasa_api`, so `docker compose up -d --force-recreate picasa` alone picks
up the new code (confirmed the `docker compose build` step was a full cache
hit, 0.2s, correctly reflecting that nothing dependency-related changed).
Verified live: `manage.py check` clean, a live dry-run against video 368
correctly detected and quantified the exact same 4x mismatch, a live real
run correctly rescaled its 18 faces to land within [0, 199.46s] (thumbnail
timestamp landed at exactly the hand-computed 147.08s), and both
`_extract_video_face_frame`/`_extract_video_face_frame_fast` now
successfully return real images for the previously-`None` face. Full fast
suite: 349/349 passing throughout (clamp-only, then combined with real_fps,
then with the backfill command added -- three separate full runs, all
green). Committed on both `master` (`fc9f99c`) and `backend_upgrade`
(`d610536`).

**Also discovered while investigating**: all 6 originally-reset videos had
already been silently reprocessed by the scheduled task *with the still-
buggy code* in the window between the reset and the fix's deployment --
they were never going to self-heal via "reprocessing" at all (they're back
to `isProcessed=True`, so the scheduler won't touch them again). They were
fixed by the same rescale backfill as the other 32 affected videos, not by
redetection -- confirmed individually afterward (108: 14.83s/22.95s dur,
368: 147.08s/199.46s dur, 642: 56.77s/56.84s dur, 657: 21.64s/22.02s dur,
665: 78.11s/81.81s dur, 683: 80.94s/81.31s dur -- all within bounds).

**Status at session end**: the real (non-dry-run) backfill run against all
358 processed-videos-with-faces was still running in the background when
this session wrapped up (the 6 originally-flagged videos were confirmed
fixed individually before the broader run finished; the remaining ~32 were
mid-sweep). Check `VideoFile.objects.filter(isProcessed=True, face__isnull=
False).count()` vs. how many the log reports "Checked" to see whether it
completed, and re-run `backfill_video_real_fps --dry-run` (cheap relative to
the full sweep only in that it skips writes, not the decode cost) to confirm
zero affected videos remain if picking this up again. The main video face-
detection backfill (unrelated, separate, on its own 3-hour Celery Beat
schedule) was at 497 processed / 6,454 remaining at last check -- continues
unattended; nothing further needed there.

## DONE (2026-09-10): backend upload endpoint (`api/upload_views.py`) -- authenticated users can
upload images/videos/zips, staged for the existing ingestion scan to pick up

Requested this session: a way to get new photos/videos into the library without going through the
filesystem directly (the frontend's own upload UI is out of scope for this repo, but needs this
backend piece to build against). Design discussed with the user before writing anything --
key decisions, and why:

- **A dedicated, narrow bind mount, not a reuse of the existing whole-tree `/photos_rw` mount.**
  `docker-compose.yaml` already had `${PHOTO_ROOT}:/photos_rw` (read-write, the entire photo tree)
  sitting mostly unused -- reusing it for uploads would mean any bug in the new endpoint (a zip-slip
  path-traversal flaw, say) could write anywhere in the whole library. Instead added
  `${PHOTO_ROOT}/aggregated/uploaded:/photos_upload`, its own mount, so the container can only ever
  write inside that one directory at the OS/mount level regardless of what the application code
  does or doesn't check -- real defense in depth, not just an app-level path check. New setting
  `UPLOAD_STAGING_DIR = '/photos_upload'` (Docker branch) /
  `os.path.join(PHOTO_ROOT, 'aggregated', 'uploaded')` (local-dev branch, no separate mount needed
  there). Host directory (`/mnt/data/samba_share/Photos/aggregated/uploaded`) created ahead of the
  deploy, matching its parent's ownership/permissions -- Docker would auto-create a missing bind
  mount source too, but as root:root, which is worth avoiding deliberately rather than relying on.
  Since `UPLOAD_STAGING_DIR` is a subdirectory of `PHOTO_ROOT` (`FILEPOPULATOR_SERVER_IMG_DIR`),
  the existing scheduled ingestion scan picks up anything staged there automatically on its next
  pass -- no new ingestion path needed at all.
- **One file per POST request, not a batch.** Simpler retry/progress semantics for a frontend file
  picker (fire one request per file, each with its own progress/retry) than juggling a multi-file
  batch response.
- **Client-sent SHA-256 checksum, required on every request.** Computed server-side in the same
  single pass as writing the upload to a scratch temp file (no second read), so this costs
  essentially nothing extra (SHA-256 throughput is hundreds of MB/s to over 1GB/s on modern
  hardware -- a 1GB file adds a couple seconds of CPU, dwarfed by the transfer time itself).
  Rejects with a clear error on mismatch rather than silently accepting a corrupted transfer.
- **Real content verification, not just extension/Content-Type trust** -- the actual "don't accept
  a text file masquerading as a JPEG" guard the user asked for. Images: `PIL.Image.open(...).
  verify()` then a fresh `Image.open(...).load()` (verify() alone doesn't catch everything, since
  it deliberately skips fully decoding pixel data). Videos: `av.open(...)` and confirm a real video
  stream exists. A file that fails decode is rejected outright, never staged.
- **Zip handling, deliberately not fully sandboxed** -- per the user's own call that authenticated-
  only uploads don't need to defend against deliberately malicious zip *content* the way a public
  endpoint would, since `zipfile` never executes anything from the archive (it's a data format, not
  code); the real risks are structural. Guards actually built: `ZipFile.testzip()` (built-in
  per-entry CRC32 check) before touching anything; a total-uncompressed-size cap
  (`UPLOAD_MAX_ZIP_UNCOMPRESSED_BYTES`, zip-bomb guard) and an entry-count cap
  (`UPLOAD_MAX_ZIP_ENTRY_COUNT`) checked up front; zip-slip defeated by reducing every entry name to
  its bare `os.path.basename()` before ever joining it to a real path (plus a `realpath`
  containment check as a second layer); a nested zip, or any non-image/video entry, is *skipped and
  reported*, not treated as a hard error, per the user's explicit call; every extracted entry goes
  through the exact same content-verification as a direct upload before being kept, and a filename
  collision between two different zip subfolders (e.g. `folderA/photo.jpg` and
  `folderB/photo.jpg`) is disambiguated with a short random suffix rather than silently overwriting.
- **Defaults for the size caps** (`UPLOAD_MAX_FILE_SIZE_BYTES` 4GiB, `UPLOAD_MAX_ZIP_UNCOMPRESSED_
  BYTES` 8GiB, `UPLOAD_MAX_ZIP_ENTRY_COUNT` 5000) are deliberately generous placeholders -- easy to
  lower later once real usage patterns are known, chosen over a tight guess that could block a
  legitimate large video upload.
- **`IsAuthenticated` only** (`api/upload_views.py`'s `UploadFileView`), explicit even though it's
  also this project's global DRF default -- same reasoning the slideshow-facing views are explicit
  about their own permission class: this endpoint must never be reachable via the slideshow key.
- **Real operational gap found and fixed while scoping this, unrelated to the endpoint's own code**:
  gunicorn was running with its default 30-second worker timeout (`dockerize/startup.sh`) -- a
  multi-GB upload over a modest home connection could easily take several minutes just to transfer
  the request body, well past 30s, which would get the worker killed mid-upload. Raised to
  `--timeout 600` (10 minutes) as a starting point, not yet verified against a real large-file
  upload in production.
- **Not built, deliberately out of scope for this pass**: no persistent DB record of upload
  attempts/history beyond what the chunked flow's own `UploadSession` incidentally provides (see
  below -- a natural follow-up if the frontend wants a "your recent uploads" surface, but not asked
  for); no antivirus/signature scanning (the content-verification + zip-structural guards above are
  what "guard against the most obvious viruses" resolved to, per the user's own authenticated-
  users-only framing -- a real AV integration, e.g. ClamAV, remains a possible future hardening step
  if ever needed).

New tests: `api/tests.py::UploadFileViewTests` (15 cases) covering auth requirement, missing/wrong
checksum, a real text-file-renamed-as-.jpg rejection, valid image and video acceptance (video via
the committed `ci_fixtures/video_stub/synthetic.mp4` fixture), unsupported extensions, file-size-
over-limit, zip mixed valid/invalid/nested-zip entries, zip-slip landing safely inside the staging
dir, filename-collision disambiguation, zip entry-count/uncompressed-size caps, and a corrupted/
non-zip rejection.

## DONE (2026-09-10, same day): chunked/resumable upload flow, added after realizing the
600s gunicorn timeout above still isn't a real fix for genuinely large files

The user's own follow-up question exposed the gap: a 4GiB file (the cap `UPLOAD_MAX_FILE_SIZE_
BYTES` allows) over a modest 10Mbps home upload connection takes ~55 minutes -- past even a
generous fixed timeout, and a dropped connection at any point loses the ENTIRE transfer with no
partial credit (the gunicorn worker gets killed, the client sees a bare connection reset, nothing
staged, checksum never even computed). Presented three options (raise the timeout further, cap
file size down to fit within a short timeout, or real chunking) -- **chunked upload chosen**, since
it's the only one that actually scales rather than just moving the same fixed-timeout problem to a
different number, and it adds real resumability as a side benefit (a dropped connection only costs
the current chunk, not the whole file).

**Design**: four new endpoints (`api/upload_views.py`), additive alongside the existing
single-shot `/api/upload/` (kept unchanged -- still the simpler path for ordinary photos/short
clips; the frontend can just use it directly below some size threshold rather than always
chunking):
- `POST /api/upload/chunked/init/` -- `{filename, total_size, checksum}` (checksum: whole-file
  SHA-256), returns `{upload_id, chunk_size, total_chunks}`. Validates filename extension and
  total_size the same way the single-shot endpoint does.
- `PUT /api/upload/chunked/<upload_id>/chunk/<index>/` -- multipart `chunk` (raw bytes) + its own
  per-chunk `checksum`. Idempotent (resending the same index just overwrites), so a client can
  retry one failed chunk without restarting the whole transfer -- the actual point of chunking
  beyond "smaller requests."
- `GET /api/upload/chunked/<upload_id>/status/` -- which chunk indices have already been received,
  so a frontend can resume after a dropped connection or page reload without re-sending chunks it
  already successfully delivered.
- `POST /api/upload/chunked/<upload_id>/complete/` -- reassembles every chunk in index order into
  a fresh scratch file, re-verifies the WHOLE-FILE checksum declared at init (defense in depth
  beyond the per-chunk checks -- also catches e.g. a chunk written out of order), then runs through
  the exact same `_stage_validated_file()` content-verification/staging logic the single-shot
  endpoint uses (refactored out into a shared function specifically so this security-sensitive
  logic exists in exactly one place, not two copies that could drift).
- **Real state, not in-memory**: two new models, `UploadSession` and `UploadChunk` (new `api`
  app -- its first models/migration ever; `api/models.py`, `api/migrations/0001_initial.py`).
  Necessary because different chunks of the same upload can be (and, for parallel-chunk-upload
  frontends, likely will be) handled by different gunicorn WORKER PROCESSES across separate HTTP
  requests -- state has to live somewhere every worker can see. `UploadChunk` is one row per
  (session, chunk_index) rather than a shared list field on `UploadSession`, specifically to avoid
  a read-modify-write race if two different chunk indices are uploaded concurrently (a naive
  shared-list append would lose one side's update under real concurrency -- exactly the kind of bug
  this project's own history has hit before with shared mutable state).
- **Chunk data lives OUTSIDE the scanned photo tree** (`UPLOAD_CHUNK_SCRATCH_DIR`, a new setting,
  `tempfile.gettempdir()/upload_chunks` -- container-local, not a mounted volume), same reasoning
  as the single-shot endpoint's scratch temp file: the ingestion scanner must never see partial
  data. Acceptable known gap: this is wiped by a container `--force-recreate` mid-upload (a rare
  deploy colliding with an in-progress large upload) -- the user just restarts the upload; not
  worth engineering around for how rarely it'd actually happen.
- **Ownership enforced per-session** (`get_object_or_404(UploadSession, upload_id=..., user=
  request.user)`) -- a different authenticated user gets a plain 404 (not 403) for someone else's
  session, so existence isn't leaked either.
- **Cleanup**: new scheduled task `api.cleanup_stale_uploads` (`api/tasks.py`, `CELERY_BEAT_
  SCHEDULE`, daily at 1:15am -- same off-peak window as this project's other nightly jobs) deletes
  any `UploadSession` (regardless of status) older than `UPLOAD_SESSION_TTL_HOURS` (48h default),
  removing its chunk scratch directory too if somehow still present. Prevents an abandoned upload
  (closed browser tab, permanently dropped connection) from accumulating disk usage forever.
- `UPLOAD_CHUNK_SIZE_BYTES = 25MiB` default -- small enough that even a very slow (~1Mbps)
  connection transfers one chunk in well under any reasonable timeout, big enough that per-chunk
  overhead stays negligible.

New tests: `api/tests.py::ChunkedUploadTests` (13 cases, `UPLOAD_CHUNK_SIZE_BYTES=16` to keep test
data tiny while still exercising real multi-chunk splitting) -- init validation (extension,
missing/invalid checksum, oversized total_size), a full multi-chunk roundtrip confirming the
reassembled bytes exactly match the original and land correctly in the staging dir, incomplete-
upload reporting exactly which indices are missing, a wrong-checksum chunk being rejected and NOT
recorded as received, idempotent chunk resend, out-of-range and oversized chunk rejection, the
whole-file-checksum-mismatch-at-complete-time case (every individual chunk correct, final checksum
still catches a mismatch, session marked `failed`), and cross-user access correctly 404ing on
someone else's session. `api/tests.py::CleanupStaleUploadsTaskTests` (1 case) confirms a backdated
session and its on-disk chunk directory are both removed while a fresh session survives. Full fast
suite: 413/413 passing (400 baseline + 13 new).

## DONE (2026-09-11): fixed a real 404 on the video-face "large image" viewer for interlaced-source
videos -- yadif deinterlace output frames carry a different time_base than the source stream

User-reported: face 1097880's large image 404'd. Root-caused to a real, systemic bug in
`extract_frame_near_timestamp` (`face_manager/video_face_pipeline.py`, the PyAV-based "accurate"
frame retrieval built 2026-09-09 -- see that section above): it applied the source stream's own
`time_base` uniformly to every candidate frame's pts, but a frame that has passed through the
function's own yadif deinterlace filter graph (used for any interlaced-source video -- `.m2ts`/
`.mts`/`.mpg`) carries its OWN, different `time_base`. Confirmed directly against the real file
(`20190522190610.m2ts`, `field_order=tt`): yadif's `mode=0` output frames report `time_base=
1/180000` against the stream's own `1/90000` -- exactly double. Applying the wrong time_base
silently doubled the computed `frame_time` for every deinterlaced frame, so the windowed search
around the target timestamp found nothing whenever the true target wasn't within about a second of
the very start of the file -- this is a *systemic* bug affecting essentially every interlaced-
source video face beyond the first second, not just this one report. Confirmed via a random 15-face
sample across `.mts`/`.m2ts`/`.mpg`-sourced faces after the fix: 15/15 now succeed (was reliably
failing before).

**Fixed** by converting each frame's pts to seconds via that specific frame's own `.time_base`
attribute, never the outer stream's -- extracted into a small, directly-testable `_frame_seconds(
pts, time_base, start_seconds)` helper. No committed interlaced video fixture exists for a full
integration test (the real interlaced samples are host-only, per this project's established real-
fixture convention), so covered with 3 focused unit tests on the pts-to-seconds conversion directly,
each grounded in the exact real pts/time_base values pulled from the real file that reproduced the
bug (`face_manager/tests.py::VideoFaceFrameSecondsTests`) -- including a test that reproduces the
pre-fix bug exactly (stream time_base applied to a 1/180000 pts gives ~2x the correct value) and one
confirming the same real moment is recovered whether computed via the input frame's pts/time_base or
the deinterlaced output frame's differing pts/time_base.

**Separately confirmed, NOT fixed (a different, already-documented issue)**: the *fast* path
(`_extract_video_face_frame_fast`, plain `ffmpeg -ss` seeking) also 404'd for this same face --
traced to a real `ffmpeg` decode error at that seek position (`reference picture missing during
reorder`), which is exactly the already-known ~30% fast-path mismatch/failure rate documented when
the accurate endpoint was originally built (2026-09-09), not a new bug. Worth remembering: the
mobile app (PhotoVerify) is deliberately configured to call `fast=true` exclusively, per its own
earlier design simplification -- so it will still occasionally 404 on a face like this one even
after this fix, since it never falls back to the now-corrected accurate endpoint the way the web
frontend's two-step fetch does. Not changed without being asked, since that fast-only behavior was
a deliberate prior tradeoff, but worth knowing if a mobile-app 404 report comes in that looks like
this same symptom.

Deployed same day: code-only change (no migration), `docker restart picasa_api` picked it up
(`/code` is bind-mounted). Verified live: `manage.py check` clean, face 1097880's accurate endpoint
now returns a real 1920x1080 image (previously `None`), and a random 15-face sample across
interlaced-source videos all succeed post-fix. Full fast suite: 416/416 passing (413 baseline + 3
new).

## DONE (2026-09-11, same day): flattened upload staging output, fixed root-owned uploaded files

Two follow-up requests on the upload feature above, both in `api/upload_views.py`:

1. **Flat staging directory.** Every accepted upload used to land under its own per-request
   `UPLOAD_STAGING_DIR/<uuid>/filename` subdirectory (collision avoidance across separate uploads).
   The user wants a flat layout instead -- every accepted file (direct upload or zip member) now
   lands directly in `UPLOAD_STAGING_DIR` itself. `_unique_destination` (already built for the
   within-zip same-basename-different-subfolder case) now also covers the cross-upload collision
   case the per-request subdirectory used to avoid for free -- a short random suffix on collision,
   same as before, just applied more broadly. Accepted, documented tradeoff: this is a check-then-
   create, not atomic, so two uploads of the identical filename at the exact same instant could
   theoretically both pick the same "free" name -- not hardened further, since this is a private
   multi-user family app, not a high-concurrency public one, and the cost of a real collision is
   just re-uploading the losing file.
2. **File ownership.** `picasa_api` runs as root inside the container (see this file's own earlier
   notes), so anything it writes defaults to root:root ownership -- confirmed on real uploads
   already sitting in the staging directory from actual frontend testing before this was caught.
   Awkward on the host side (Samba browsing, manual cleanup) where the rest of the photo tree is
   owned by the real host user (`benjamin`, uid/gid 1000/1000). New settings
   `UPLOAD_FILE_OWNER_UID`/`UPLOAD_FILE_OWNER_GID` (1000/1000 by default, overridable via env var)
   are applied via a best-effort `os.chown()` right after each file lands -- `None`/no-op outside
   Docker, where the process already runs as the real user already.

No new tests added -- the existing upload test suite already exercises the same collision/chown
code paths (`_unique_destination`, `_stage_validated_file`), just updated one assertion
(`test_valid_image_is_accepted_and_staged`) that had explicitly checked for the now-removed
subdirectory nesting. Full fast suite: 416/416 passing (no count change).

Deployed same day: code-only change (no migration), `docker restart picasa_api`. Verified live via
a real request: a fresh upload landed flat (`/photos_upload/<filename>`, no subdirectory) and
correctly owned `benjamin:benjamin` on the host side (confirmed by inspecting the real host path,
not just the container's view). The two real uploads that had been sitting in the old root-owned/
nested format from earlier frontend testing were gone by the time this was checked (never ingested
into the DB -- no `ImageFile` rows referenced them) -- nothing left to migrate.

## DONE (2026-09-11, same day): a SECOND, distinct video-face "large image" 404 cause found --
`av.Container.seek()` can badly overshoot on some real ASF/WMV files, not just the yadif
time_base bug fixed earlier the same day

User-reported: face 1099842's `fast=false` (accurate) large image also 404'd -- a different face
than the one that surfaced the time_base bug above, and a different root cause once investigated.
`source_video_file` id 1797 (`/videos/Our_Home_Videos/Pre_camcorder/IMG_0104.wmv`, `wmv2`/ASF,
18fps, not interlaced) -- `extract_frame_near_timestamp()`'s own `container.seek()` call, aimed at
`target_seconds - window_seconds` (~23.3s), landed the read position at **27.8s -- more than 4
seconds past the far edge of the ±0.5s search window**. Confirmed directly: the function's very
first decoded frame after the seek already exceeded `target_seconds + window_seconds`, so the
scan returned `None` immediately without ever seeing a single candidate frame, even though the
target frame decodes perfectly well via ordinary sequential playback from the start (confirmed
by decoding from frame 0 with no seek at all: reached the target time after 443 frames, and the
frame there is a near-pixel-exact match to the face's stored thumbnail, `mean_abs_diff=1.44`).
Old ASF/WMV camcorder-era files appear to be the trigger (not reproduced on any mp4/mov/mts/m2ts/
mpg sample this pipeline was validated against when first built 2026-09-09) -- plausibly a sparse
or inaccurate seek index on these older files, not chased further since the fix doesn't need to
know why the seek is wrong, only that it sometimes is.

**Fix**: `extract_frame_near_timestamp()` now retries with one full sequential decode from frame
zero (no seek at all) whenever the seek-based scan comes back with nothing AND the seek wasn't
already starting from the true beginning -- refactored the scan body into a local
`scan_from_current_position()` helper called twice (seek-based first, sequential-from-start only
as a fallback) rather than duplicating the loop. This is strictly a fallback, paid only for the
rare case where the fast seek-based scan already failed -- every other file continues to pay only
the original ~2*window_seconds*avg_fps decode cost.

**Validated broadly, not just against the one reported face**: all 31 WMV-sourced faces in
production now resolve successfully (previously at least one, likely more, silently 404ing) via a
live re-check of `_extract_video_face_frame()`; a separate random 30-face sample across the full
video-sourced population (any container format) also came back 30/30 -- confirms the fallback adds
no regression for files where the seek already worked correctly. Full fast suite: 416/416 passing.

Deployed same day: code-only change (no migration), `docker restart picasa_api` (bind-mounted
`/code`, no rebuild needed). Verified live post-deploy: `manage.py check` clean, face 1099842's
accurate endpoint now returns a real `(240, 320, 3)` frame (previously `None`), and both broader
sweeps (31/31 wmv faces, 30/30 random sample) re-confirmed against the live container.

## DONE (2026-09-12): video stats added to `/api/server_stats/`

`api/serializers.py`'s `ServerStatsSerializer` gained: `num_videos`/`num_videos_processed`/
`percent_video_processed` (mirrors the existing image equivalents), plus `total_video_length`/
`unprocessed_video_length` (formatted via a new `_format_duration_seconds()` helper as
`'Dd HH:MM:SS'`, days omitted when zero) and `percent_video_length_processed` -- deliberately a
*second*, different percentage from `percent_video_processed`: percent of video **count**
processed skews misleadingly optimistic, since the backfill (per its own scheduling) has no
preference for short clips over long ones, but percent of total **duration** processed is the
number that actually reflects how much footage is left to grind through. Both percentages guard
against a `ZeroDivisionError` when `VideoFile.objects.count()` is 0 (a fresh install with no
videos ingested yet). Real production values at deploy time: 6,976 total videos, 2,156 (30.91%)
processed by count, but 69.15% by duration (9d 21h47m total footage, 3d 01h22m unprocessed) --
confirms the count/duration split is a real, meaningfully different number, not a redundant
addition. New tests: `StatsAndParametersTests.test_stats_endpoint_video_fields_with_no_videos`/
`test_stats_endpoint_video_fields_with_data` (`api/tests.py`). Deployed same day: code-only
change (no migration), `docker restart picasa_api`. Full fast `api` suite: 157/157 passing.

## DONE (2026-09-12): eliminated a wasteful second full-video decode in the video face pipeline

Investigated after a user question about the ~27s/video "fixed tax" found in an earlier real
per-video wall-time regression (see the video-face-extraction throughput investigation above).
Confirmed first that model loading was NOT the cause -- `VideoFaceExtractor()` is already
instantiated exactly once per scheduled task invocation (`tasks.py`'s `process_video_faces()`,
outside its per-video loop), never reloaded per video. Profiling a real unprocessed video
end-to-end (16.7s, 24 tracks) instead found the real cost split: `_detect_and_track` ~9s (full
decode + det_500m every Nth frame, necessary), then `_pool_representative_frames` ~20-23s, of
which only ~6s was actually the redetect+dual-encode inference (genuine, unavoidable CPU cost)
-- **the rest was a second, complete sequential re-decode of the entire video, just to retrieve
a small, already-known handful of specific frame indices** (2 per track, picked by
`det_score*area`) that `_detect_and_track`'s own first pass had already decoded and discarded
moments earlier.

**Fix**: `_detect_and_track` now opportunistically retains a copy of every sampled frame that
had >=1 detection (frames without any detection can never become a track member, so this is a
safe superset of every frame `_pool_representative_frames` could ever need) in a `frame_cache`
dict, up to a `MAX_CACHED_FRAME_BYTES` budget (1.5GB -- sized against real measurements: a busy
1080p 24-track clip needed ~50 cached frames, ~310MB). `_pool_representative_frames` uses this
cache directly instead of a second decode whenever it covers every frame the call actually needs;
if the cache was capped (a multi-hour compiled-tape video with near-continuous faces could
otherwise need many GB) or is missing anything, it transparently falls back to the exact original
full-second-decode code path, unchanged -- so correctness never depends on the cap being sized
right, only speed does. This structural approach was chosen over a seek-based retrieval (which
would have reused the general shape of `extract_frame_near_timestamp`'s "seek near, verify,
fall back" pattern) specifically because this project has already hit two separate real
seek-accuracy bugs this same week (WMV/ASF seek overshoot, yadif time_base mismatch) -- reusing
already-decoded, already-correct pixel data sidesteps that whole class of risk entirely rather
than hardening a seek path further.

**Validated empirically before deploying, per the user's explicit request to confirm "basically
the same answer" against the old code** -- extracted the pre-change code from git history into a
sibling module and ran both old and new implementations against 5 diverse real, currently-
unprocessed production videos (a 0-track clip, 2-track, 24-track, 125-track, and 219-track) via
direct method calls (read-only, no `.save()`), comparing every resulting track's embeddings and
boxes: **bit-identical in every case** (`max |emb_if| diff: 0.0`, `max |emb_fn| diff: 0.0`, zero
box mismatches) -- not merely "close," confirming the optimization changes nothing about *what*
gets computed, only *how* the frame data is sourced. Also force-triggered the capacity-cap
fallback path (temporarily set the byte budget to 0) and reconfirmed bit-identical output there
too. Real speedup is highly shape-dependent, exactly as expected given what's actually being
cut: the 0-track clip's pool stage went from 2.03s to 0.00s (skipped entirely -- no frames ever
needed), the 2-track clip's from 9.98s to 1.11s (~9x), while the 219-track and 125-track videos
barely moved (164.82s->151.51s, 117.34s->116.42s) since redetect/encode inference cost dominates
overwhelmingly once track counts get large. This matters most for exactly the population that
makes up most of the remaining backlog (per the earlier duration-vs-count investigation): short
clips with only a couple of visible faces, where the old code was paying for a full redundant
decode just to fetch 1-2 frames. Full fast suite: 418/418 passing (413 baseline + no new tests
needed -- the optimization is internal/behavior-preserving, verified via the ad hoc real-video
comparison above rather than new unit tests, since the correctness claim being tested --
"bit-identical to the previous, already-tested implementation" -- isn't itself expressible as a
synthetic unit test).

Deployed 2026-09-12: code-only change (no migration), `docker restart picasa_api` (interrupts
any in-progress scheduled run, same as any other deploy -- timed deliberately around a manual
`process_video_faces(max_runtime_seconds=9000)` invocation so the 2.5h run naturally finishes a
few minutes before the next scheduled midnight tick, rather than colliding with it).

**Measured real-world effect after 2 days (2026-09-14)**: comparing per-video wall time before vs.
after the deploy (2,661 samples before, 1,850 after, via the same consecutive-log-line-diff
method used earlier): active throughput **40 videos/hour -> 51 videos/hour** (~27% faster), wall-
time-per-second-of-footage ratio **1.76x -> 1.52x**. A real, measurable win, but more modest than
the per-video speedup numbers alone suggested -- expected, since the fix only removes the wasted
second decode, and for videos with many tracks the genuinely unavoidable redetect+dual-encode
inference cost dominates regardless. Backlog: 2,156 -> 4,060 processed over those 2 days (6,988
total, 2,928 remaining) -- at the improved effective rate (~51/hr active x ~83% duty cycle), ETA
dropped from ~7 days to **~2.9 days**.

## DONE (2026-09-14): fixed a real ffmpeg frame-duplication bug causing short clips to "hang" for
the full 30-minute per-video timeout

Investigated a cluster of face-extraction failures found while explaining the backfill's real
throughput to the user -- of 35 total failures since 2026-09-09, only 8 were genuinely long
videos hitting `PER_VIDEO_TIMEOUT_SECONDS` (2.75hr digitized VHS tapes -- see the Open TODOs
entry above about splitting these). The other 27 split into two unrelated causes:
- **14: `KeyError: 'streams'` from `ffprobe_info()`** -- almost entirely `/photos/aggregated/...`
  and `temp_holding/...` paths, i.e. files that came through the new upload feature and apparently
  have no decodable video stream by the time face extraction reaches them, despite passing
  upload-time validation. Not yet investigated further -- a real, separate gap between what the
  upload endpoint verifies (`av.open()` succeeds, a real stream exists) and what `ffprobe` finds
  later; worth a closer look at what's actually landing in that directory.
- **13: genuine 30-minute timeouts on videos as short as 3.2 seconds.** This is the one
  root-caused and fixed this session. `ffprobe` on one such file
  (`/videos/Our_Home_Videos/Phone/2022/20221026_122728_02.mp4`, 3.2s, 290 real frames) reports
  `r_frame_rate=90000/1` -- literally its raw `1/90000` time_base echoed back as a "frame rate"
  (a known ffprobe heuristic failure on content with irregular presentation-timestamp spacing --
  common on phone slow-mo/burst-style clips -- not file corruption; `avg_frame_rate` correctly
  reports the real ~90fps). `ffmpeg_frame_iterator()`'s raw-pipe command never set an explicit
  frame-rate/sync mode, so ffmpeg's default behavior tries to reconcile real decoded-frame
  timestamps against that bogus 90,000fps target by DUPLICATING frames -- confirmed directly by
  reproducing outside the pipeline: `ffmpeg -i <file> -f rawvideo -pix_fmt bgr24 out.raw` produced
  **over 9GB of output (2000+ duplicated frames) and was still growing** when killed after 15s,
  instead of finishing in under a second with the true 290-frame, ~1.35GB output. This is what
  manifested as the timeout -- not a true hang, just an effectively-unbounded stream of duplicate
  frames that would never naturally finish (or would eventually fill disk) well before the 30-
  minute alarm fires.

  **Fix**: added `-fps_mode passthrough` (an *output* option, placed after `-i`) to
  `ffmpeg_frame_iterator()`'s command -- outputs exactly one frame per real decoded frame, no
  duplication or dropping, regardless of any declared/bogus frame rate. Confirmed harmless on
  well-formed constant-frame-rate video: byte-identical raw output with and without the flag on a
  real fixture. **Validated against all 6 real previously-timing-out short clips**: all now decode
  in 3-6 seconds with correct frame counts (290, 316, 304, 447, 449, 417 -- matching each file's
  real `nb_frames`), instead of hanging. Also re-ran the same old-vs-new bit-identical comparison
  harness used for the second-decode fix above against a normal video -- `max_if_diff: 0.0`,
  confirming zero behavior change for files that were never affected by the bug.

**Also added this session, per the user's request: `VideoFile.face_extraction_failed`/
`face_extraction_error`** (migration `filepopulator.0012`) -- set by
`face_manager.tasks.process_video_faces()`'s existing except branch (which already logged and
marked `isProcessed=True` regardless of success/failure, but had no persisted record of *which*
videos failed or why, per this file's own earlier note: "not yet surfaced anywhere an operator
would see it without checking logs"). Distinct from `FailedVideoFile` (ingestion-time failures --
a file that never became a `VideoFile` row at all). Surfaced as `num_videos_failed` on
`/api/server_stats/` (`ServerStatsSerializer`). New tests:
`ProcessVideoFacesFailureTrackingTests` (`face_manager/tests.py`, mocks `VideoFaceExtractor`
entirely to stay fast) and an extra `VideoFile` row in `StatsAndParametersTests.
test_stats_endpoint_video_fields_with_data` (`api/tests.py`). Deliberately not backfilled for the
35 already-known failures found by log-grepping this session -- the counter starts at 0 and
accumulates only from new failures going forward, rather than building a fragile one-off
log-parsing backfill for a fairly small, already-diagnosed set. Full fast suite: 420/420 passing
(418 baseline + 2 new). Deployed same day: `filepopulator.0012` migrated, `docker restart
picasa_api`.

## DONE (2026-09-15): built `delete_removed_videos()`, closing the Phase 1 "no video-side cleanup"
scope cut

Triggered by a real case: the user moved `/videos/Our_Home_Videos/Pre_camcorder/VTS_01_0.avi`
(a one-off DVD rip -- checked, confirmed via both the DB and a real filesystem `find` that this
is the ONLY `VTS_*`-named video in the whole library, so not a pattern worth broader handling)
out of the library, expecting its `VideoFile` row and the 23 `Face` rows extracted from it to
disappear on the next scan. They wouldn't have -- `filepopulator/tasks.py`'s
`load_videos_into_db()` only ever calls `add_videos_from_root_dir()` (add/update), with no
video-side equivalent of `delete_removed_photos()` (a known, deliberate Phase 1 scope cut, see
this file's own "Video support" write-up).

**Built**: `delete_removed_videos()` (`filepopulator/video_scripts.py`), a direct mirror of
`delete_removed_photos()` -- iterates every `VideoFile`, calls `.delete()` on any whose file no
longer exists on disk. Wired into `load_videos_into_db()` right after
`add_videos_from_root_dir()`, matching the existing image-side task's own two-step add/delete
shape. **`VideoFile` also gained its own `.delete()` override** (previously had none -- unlike
`ImageFile`), mirroring `ImageFile.delete()`'s already-fixed pattern: `Face.source_video_file`
is `on_delete=CASCADE`, and Django's bulk-SQL cascade-delete collector does NOT call each `Face`'s
own overridden `delete()` (the one that removes its `face_thumbnail` file from disk) -- so
without this override, every video cleanup would have silently orphaned that video's Face
thumbnail files on disk, the exact same bug already found and fixed for images. Deletes per-Face
(not a bulk queryset `.delete()`) for this reason, plus removes the video's own
`thumbnail_big`/`_medium`/`_small` files.

New tests (`filepopulator/tests.py`, `DeleteRemovedVideosTests`): a basic vanished-vs-still-
present row test, and a real-Face-attached test confirming both the `Face` row and its thumbnail
file are cleaned up, not just the `VideoFile` row. Full fast suite: 422/422 passing (420 baseline
+ 2 new).

**Validated against the real, live case, not just tests**: ran `delete_removed_videos()` directly
against production (no container restart needed for a one-off `manage.py shell` call -- code was
already synced to the bind-mounted checkout). Before: `VideoFile` pk 4892 existed, file confirmed
gone from disk, 23 attached `Face` rows (including 1118222) with all 23 thumbnail files present
on disk. After: `VideoFile` 4892 gone, all 23 `Face` rows gone (`source_video_file_id=4892` count
0), thumbnail files confirmed removed from disk. Deployed to the live checkout the same way
(code-only, no migration) -- `docker restart picasa_api` deliberately deferred to the next
natural break in the currently-running scheduled `video_face_extraction` pass (see the cooldown-
is-intentional note earlier in this file) so this doesn't interrupt in-progress backfill work;
until that restart, the fix is proven correct (ran directly above) but not yet wired into the
hourly scheduled `populate_videos_from_root` task in the live process. **Restart done 2026-09-16**
(bundled with the `MIN_TRACK_LEN_SAMPLES` deploy below), so `delete_removed_videos()` is now live
in the scheduled task too.

## DONE (2026-09-16): root-caused and fixed the remaining "short clip hangs" -- pathological
false-positive track counts on grainy/old footage, not the already-fixed fps-duplication bug

Follow-up to the `-fps_mode passthrough` fix above: of the videos still failing after that fix
shipped, 3 were NOT short slow-mo phone clips with a bogus `r_frame_rate` (the previously-fixed
cause) -- `MOV03400.AVI` (5.6min), `MOV03401.AVI` (4.3min), and `ward_christmas_program (3).mp4`
(1.2min), all from `Our_Home_Videos/Pre_camcorder/Movies from Pictures`. All three had completely
normal, correctly-reported frame rates (confirmed via `ffprobe`), so the earlier fix didn't touch
them, and they kept hitting the full 30-minute `PER_VIDEO_TIMEOUT_SECONDS`.

**Root-caused via direct stage-by-stage instrumentation** (calling `_detect_and_track` and
`_pool_representative_frames` separately with timing, rather than trusting the whole-`process_
video()` black box): `_detect_and_track` itself finished fast (24-99s) in every case, but
produced a wildly pathological number of raw IOU tracks -- `MOV03400.AVI`: 2,400 tracks/9,989
frames; `MOV03401.AVI`: 2,809/7,732; `ward_christmas_program`: 801/2,130. For comparison, the
hardest real video in this pipeline's own original design investigation (`00023.MTS`, a much
busier 112s clip) topped out around 50 tracks. A length histogram confirmed these are almost
entirely noise, not real tracked faces: 78-80% of `MOV03400.AVI`/`MOV03401.AVI`'s tracks were
pure singletons (matched in exactly one sampled frame, never linked into anything), and only
~2% had 5+ matched frames. The two `.AVI` files are old MJPEG camcorder-era footage -- plausibly
compression-block noise triggering spurious `det_500m` detections on grainy content, though not
confirmed further since the fix doesn't depend on knowing the exact visual cause.

**Why this hung**: nothing in the pipeline filtered these out before `_pool_representative_frames`
(redetect with `det_10g` + dual insightface/facenet encode, per track) -- every one of
`MOV03400.AVI`'s 2,400 tracks got up to 2 reps each, so ~4,800 heavy inference calls just to
process mostly single-frame garbage. This is a real gap against the pipeline's own documented
design: CLAUDE.md's Phase 3 write-up already describes "Stage 2: drops short/transient tracklets
by a length floor before ever paying for recognition" as part of the intended design, but it was
never actually implemented in the shipped code until now.

**Fix**: `MIN_TRACK_LEN_SAMPLES = 3` (`face_manager/video_face_pipeline.py`) plus a new pure,
directly-testable `_filter_short_tracks(tracks, min_len)` function, applied in `process_video()`
right after `_detect_and_track` returns and before the expensive pooling stage -- drops any track
matched across fewer than 3 sampled frames. Chosen as a conservative floor (not just `>=2`): at
this value, `MOV03400.AVI`'s 2,400 tracks drop to ~242 (a tractable ~2-3 minutes of pooling work
instead of an unbounded stall), while still keeping anything genuinely tracked across at least 3
sampled frames. 4 new unit tests (`VideoFaceShortTrackFilterTests`, `face_manager/tests.py`) on
the pure function directly (drops-below-floor, keeps-everything-above, empty input, default
matches the module constant). Full fast suite passed after the change (`OK`, run against
`picasa_api_dev_test`).

**Validated against all 3 real previously-hanging videos, end to end (not just the pure-function
unit tests)** -- reset each to `isProcessed=False` and ran the real, saving `process_video()`
directly against production: `MOV03400.AVI` completed in 684.0s (~11.4min, 13 face groups),
`MOV03401.AVI` in 325.7s (~5.4min, 12 groups), `ward_christmas_program` in 346.7s (~5.8min, 48
groups) -- all comfortably inside the 30-minute budget, zero failures, zero duplicate Face rows
(double-checked directly in the DB after each run, and after the container's own restart mid-run
-- see below -- confirmed `MOV03400.AVI`'s 13 faces were never re-created).

**Deployed to production same day**: code-only change (no migration), synced to the bind-mounted
`/code` checkout and to `backend_upgrade`/`django_picasa_dev`. `picasa_api` restarted mid-
investigation (~11:09 EDT) for a reason outside this session's own actions (not a `docker
restart`/`docker compose` command issued here, and `docker events` showed no container-level
stop/start/die event in the window either -- left unexplained, just noted in case it recurs) --
this incidentally interrupted an in-progress manual verification run (killed cleanly mid-
`MOV03401.AVI`, no partial data written since `process_video()` only persists at the very end via
explicit `Face.save()` calls) but also meant the live celery worker picked up the fix without a
deliberate restart being needed. Verified live afterward: `manage.py check` clean, all 3 target
videos correctly `isProcessed=True` with sane face counts and `face_extraction_failed=False`.

**Same day, follow-up per the user's explicit request: gated the length filter instead of
applying it unconditionally.** The initial fix above dropped every short/singleton track on
every video -- correct for the pathological cases, but a real cost on normal videos too: this
pipeline's own Phase 3 design (see the union-merge/gallery-classification section earlier in this
file) explicitly values a genuine single-appearance track, since it's still directly classifiable
against the gallery from that one track alone even though it can never be internally
"consolidated" with anything else in the same clip. Unconditionally dropping singletons would
have quietly cost real matches on every ordinary video, not just the 3 pathological ones this was
built for.

**Fix**: `ABSURD_SINGLETON_TRACK_COUNT = 150` gates `MIN_TRACK_LEN_SAMPLES` -- `_filter_short_
tracks()` now counts a video's raw singleton (`len==1`) tracks first, and only applies the length
floor (dropping everything under 3 sampled frames) once that count reaches 150. Below the gate,
every track is kept unchanged, including genuine singletons, matching pre-fix behavior for normal
videos. 150 sits comfortably below every real pathological video found this session (419-2,242
singletons) and comfortably above anything a normal video has ever produced (the hardest real
video in the original design investigation topped out around 50 tracks TOTAL). 5 tests rewritten/
added in `VideoFaceShortTrackFilterTests` to cover the gate itself (below-gate keeps everything
including singletons, at-gate applies the floor, one-below-gate changes nothing, defaults match
the module constants) -- the prior 4 tests were rewritten since they called the old unconditional
signature directly. Full fast suite: 427/427 passing.

**Deployed same day, code-only, no migration** -- synced to `/code` and `backend_upgrade`. A
`video_face_extraction` run was actively in progress at deploy time, so the container restart was
deliberately deferred to the next natural break (same established practice as elsewhere in this
file) -- until then, the live worker keeps running the prior (unconditional-filter) code, which
is safe, just more aggressive than the new gated behavior for the remainder of that run.

## DONE (2026-09-16/17): lowered `classify_unassigned()`'s bucket thresholds by 0.05, then found
and fixed 3 real false-positive "hot spots" it created -- per-person cohesion/span threshold nudge
added to `assign_faces.py`

**Motivation**: the user noticed several thousand `.ignore`-proposed faces flagged via the mobile
review flow (`mobile_review_hidden=True`, "might actually be someone") sitting with a meaningfully
smaller margin-to-threshold (median weight_1 0.282, i.e. margin ~0.085) than the general `.ignore`
population (median weight_1 0.485, margin ~0.145) -- real evidence some of these were probably-
correct people held back by a threshold with room to spare. `BUCKET_THRESHOLDS` lowered from
`[0.558, 0.551, 0.486, 0.394]` to `[0.558, 0.501, 0.436, 0.344]` (bucket 0, <50 faces, deliberately
left unchanged per the user's explicit call -- small galleries are noisier, no reason to think they
had the same slack).

**Live -0.05 reclassification of the entire ~105,712-face `poss_ident1=.ignore` population**
(proposals only, `declared_name` never touched -- fully reversible; a full pre-run snapshot was
taken and saved both in-container and copied to the host before starting) landed a steady-state
~11-25% flip rate to a real candidate once past the oldest faces (older faces' original galleries
were smaller at classification time, so gallery-growth-driven reclassification -- not just the
threshold cut -- explains some of the flip rate; the two effects aren't separable in this run).

**Real problem found via the user's own spot-checking, not assumed clean:** a small number of
people absorbed a wildly disproportionate share of the new flips. Investigated with real data
throughout, not guessed:
- **Flip concentration**: of ~55,000 faces reclassified at the time of checking, David Redd alone
  received 29.0% of ALL flips (2,693), Emma 10.7% (992), Elder Tim Call 6.6% (618) -- everyone else
  was under 5%, and once normalized to **flips per gallery-face** (a much cleaner signal than raw
  count or percentage), the separation was stark: Emma 52.2x, David Redd 6.25x, Elder Tim Call
  5.57x, vs. under 1x for every other person checked, including huge-gallery Lewis family members
  with high raw flip counts purely from gallery-growth exposure (Nathaniel Lewis 29,102 faces,
  ratio 0.013).
- **Visually confirmed as real false positives**, not just a numeric artifact -- pulled and
  inspected real thumbnail crops for all 3: David Redd's flips included a woman viewed from
  behind, an unrelated small child, a girl with braided blonde hair and sunglasses, and an
  unidentifiable blurry shot; Emma's included a graduation-cap photo and an unrelated boy eating
  outdoors; Elder Tim Call's included a young woman viewed from the side and an unrelated blurry
  shot. None of the checked candidates were actually the named person.

**Two hypotheses tried and BOTH failed to explain it, tested against real data before committing
to anything** (per this project's own established "empirical validation before deploying"
discipline):
1. **Gallery diffuseness/date-span** (raw min/max span) -- immediately confounded by the
   already-known `dateTakenUTC` corruption bug (near-universal ~126.7-year and, for several Lewis
   family galleries, 1,700-1,900+ year artifacts from one bad outlier date per gallery) -- switched
   to percentile-trimmed (IQR) span instead.
2. **"Hub" hypothesis** (a candidate's centroid sitting unusually close to the general population
   of faces, a known effect in high-dimensional nearest-neighbor search) -- tested directly via a
   person-balanced population pool (3 embeddings per distinct likely-person, 1,326 total, so no
   single huge gallery like Nathaniel Lewis's 29k faces could dominate a naive random sample).
   **Result: no separation at all.** Emma had the LOWEST hub-closeness score of everyone tested
   (0.0092); people with zero real flips scored higher (Cutler Kid 0.0443, Matthew Crandall 0.0457)
   than all 3 confirmed hot spots. Hub-closeness does not predict hot-spot-ness in this data.
3. **Gallery cohesion alone** (mean intra-gallery pairwise cosine similarity) also failed once
   tested broadly: Joshua Lewis (13,958 faces) and Daniel Lewis (12,292 faces) have LOWER cohesion
   than David Redd (0.292/0.305 vs 0.285-0.289) but never produce disproportionate flips -- the
   real differentiator turned out to be gallery SIZE interacting with cohesion, not cohesion alone
   (a percentile estimate over 12,000+ faces is statistically trustworthy even at low cohesion; the
   same gap over a few hundred faces is not).

**Root cause, confirmed by combining size + cohesion + span**: all 3 hot spots are small galleries
(19-431 faces, at the low end of their bucket) whose faces are either too spread out in time
(David Redd: cohesion 0.285-0.289, a real, correctly-labeled person visually confirmed tracked from
a 1996 toddler through a 2023 adult across 6 real photos spanning that whole range -- not
contamination, just genuine aging that makes a small gallery's own p99 statistic unreliable) or too
narrowly sampled (Emma: 19 faces, ALL from one ~15-minute session on 2018-08-04, cohesion 0.563 --
the HIGHEST of anyone checked, since near-duplicate photos of one moment aren't real variation;
Elder Tim Call: IQR span ~14 days, similar single-session-dominated pattern). Both failure modes
only matter when the gallery is small enough that a percentile estimate over it is inherently
noisy -- validated directly: an early cohesion-only draft of the fix, run against the full
442-person likely-people population, flagged ~30 additional people as "theoretically risky" by the
same cohesion floor, but a direct ground-truth check against the real reclassification's flip data
found every single one of them had ~0 real flips (max 0.023 flips/gallery-face) -- confirming
gallery-size-scaled interaction, not a standalone cohesion or span check, is what actually
separates real hot spots from harmless small galleries.

**Fix, implemented in `face_manager/assign_faces.py`**: a per-person threshold nudge added on top
of the existing size-only bucket gate --
```
scale = min(1, sqrt(THRESHOLD_NUDGE_REFERENCE_N / gallery_size))
nudge = min(MAX_THRESHOLD_NUDGE,
            max(0, COHESION_FLOOR - cohesion) * scale * COHESION_WEIGHT
          + max(0, 1 - span_iqr_days / MIN_SPAN_DAYS) * scale * SPAN_WEIGHT)
effective_threshold = bucket_threshold + nudge
```
Constants (`THRESHOLD_NUDGE_REFERENCE_N=50`, `COHESION_FLOOR=0.40`, `COHESION_WEIGHT=2.0`,
`MIN_SPAN_DAYS=30`, `SPAN_WEIGHT=0.12`, `MAX_THRESHOLD_NUDGE=0.08`) tuned iteratively against real
data -- `COHESION_FLOOR` raised from an initial 0.35 to 0.40 and `SPAN_WEIGHT` raised from 0.05 to
0.12 specifically at the user's direction, after checking the effect on all 3 known cases each
time. Validated against the real population before shipping: all 3 confirmed hot spots land at or
above their ORIGINAL (pre -0.05 cut) threshold once nudged (David Redd 0.436->0.516 vs original
0.486; Emma 0.558->0.638 vs original 0.558; Elder Tim Call 0.501->0.544 vs original 0.551), while
the known-good huge galleries (Joshua/Daniel/Randy/Nathaniel/Liam Lewis, 11,000-29,000 faces each)
get a nudge under 0.02 -- negligible. At the final tuning, 99/442 likely people hit the
`MAX_THRESHOLD_NUDGE` cap (up from 33 at the initial 0.05 span weight) -- mostly small, genuinely
single-session galleries (e.g. "met once at a family event") that, per the ground-truth check
above, essentially never produce real flips anyway; accepted deliberately per the user's own
stated reasoning ("most of the people that are theoretically risky are not likely to get more
images anyway" -- low cost even where the correction turns out to be unnecessary).

**Implementation detail**: cohesion/span can't be computed per-classification-call (an O(n^2)
pairwise similarity over a 29,000-face gallery would be prohibitively expensive run repeatedly) --
computed once per person inside `load_encodings()` (reusing embeddings/dates already fetched for
`embedding_dict`/`candidate_dict`, zero extra DB queries) and cached in the same
`ENCODINGS_PKL_FILE` pickle as a new `threshold_dict` entry, alongside the existing
`embedding_dict`/`norm_dict`/`candidate_dict`. Cohesion sampled at up to `COHESION_SAMPLE_CAP=300`
faces per gallery (bounds the O(n^2) cost for huge galleries; a 300-face random sample is still a
statistically solid mean-cohesion estimate, checked against full-population computations for the
known cases during investigation). A cache built before this feature shipped (missing
`threshold_dict` entirely) is detected and triggers a full rebuild rather than silently falling
back to the un-nudged bucket threshold for every candidate. `classify_unassigned()` now looks up
`self.threshold_dict.get(db_id, <bucket-only fallback>)` instead of calling
`_p99_threshold_for_gallery_size()` directly -- the fallback matters for unit tests that build a
`faceAssigner` and set `embedding_dict`/`norm_dict` directly without going through
`load_encodings()` (`threshold_dict` is now also initialized empty in `__init__` for exactly this
case). New pure, directly-testable `_cohesion_and_span_nudge()` plus 6 new unit tests
(`CohesionAndSpanNudgeTests`) covering: no-penalty healthy gallery, small-and-diffuse gets
penalized, the SAME cohesion gap on a huge gallery gets almost no penalty (the core size-
interaction property), narrow-single-session gets penalized even at high cohesion, the cap, and
never-negative. Full fast suite: 433/433 passing (427 baseline + 6 new).

**Real-world validation against David Redd's actual contamination, per the user's explicit
request** ("run it against David's gallery to see how it works out"): of the 2,707 faces already
incorrectly flipped to him by the un-nudged -0.05 run, **87.3% (2,363) now correctly revert to
`.ignore`** under his new nudged threshold (0.436 -> 0.508); only 344 (12.7%) still clear it. Spot-
checked 4 of those 344 survivors visually -- not a perfectly clean result: one plausible (a
sleeping toddler, consistent with his real childhood photos), one ambiguous (back of a head), one
that looks like a different person, one too blurry to judge. The fix removes the clear majority of
contamination but doesn't achieve perfect precision on the remainder -- expected and accepted, not
chased further to 100%.

**A real operational mistake made and fixed during this same investigation, worth remembering**:
an ad hoc check script (verifying the fix against David Redd's gallery specifically) set
`fa.likely_people_ids = [p.id]` (just David Redd) before calling the real `faceAssigner()`'s
`load_encodings()` against the REAL production `ENCODINGS_PKL_FILE` path (`/models/
face_assign_preload.pkl`) -- this correctly triggered the new old-cache-format rebuild check, but
since only one person's id was in `likely_people_ids` at rebuild time, it overwrote the entire
442-person production cache down to a single entry. Self-healing in principle (the next real
`faceAssigner()` with the correct full `likely_people_ids` would detect the other 441 as missing
and re-fetch them via the existing per-id top-up loop), but proactively rebuilt immediately anyway
rather than leaving it for whatever scheduled task happened to run next, given the added cohesion
computation makes a full rebuild meaningfully more expensive now (**402s for all 442 people**, up
from the previous sub-second cached-load / ~13.7s cold-load baseline -- a real, expected added cost
of a full rebuild only, not the steady-state cached-load path, which is unaffected since
`threshold_dict` is just pickled/unpickled with everything else). Confirmed restored: 442/442
entries in both `embedding_dict` and `threshold_dict` on disk afterward. **Lesson for next time**:
never mutate `likely_people_ids` on a `faceAssigner` instance that's about to call
`load_encodings()` against the real production cache path -- use a throwaway
`ENCODINGS_PKL_FILE` override (the same pattern `LoadEncodingsCachingTests` and the video-face
real-inference test already establish) for any experiment that needs a narrowed candidate set.

**Deployed to production same day, code-only, no migration** -- synced to `/code` and
`backend_upgrade`, full fast suite green before deploy. The long-running manual -0.05
reclassification backfill (started before this fix existed) is NOT retroactively corrected by this
change -- it's a separate, already-in-memory Python process using the old un-nudged logic in a
long-lived `manage.py shell` invocation, unaffected by the code file being updated underneath it.
Whether/how to re-run reclassification specifically for David Redd/Emma/Elder Tim Call (and
whoever else the nudge would now catch) using the corrected logic, versus leaving the -0.05
backfill's already-flipped candidates as human-review fodder, is still an open decision -- not
resolved in this session.

## DONE (2026-09-17): video face-extraction timeouts caused by resource contention no longer marked
as a permanent failure

Found while investigating "not many videos completing recently" during the same-day threshold-
nudge reclassification backfill (a real, CPU-heavy competing job): 4 of 8 currently
`face_extraction_failed=True` videos were short, completely normal clips (47-105 raw tracks, well
under the `ABSURD_SINGLETON_TRACK_COUNT=150` pathological-track gate) that should never come close
to the 30-minute `PER_VIDEO_TIMEOUT_SECONDS` budget. Root cause confirmed directly: `_detect_and_
track` alone -- a stage that normally takes 10-30s -- took 120-202s for these files, a 5-10x
slowdown entirely explained by the reclassification backfill competing for the same CPU cores. Not
a regression in the pathological-track fix (`MIN_TRACK_LEN_SAMPLES`/`ABSURD_SINGLETON_TRACK_COUNT`,
see above) -- a different, new failure mode: ordinary videos timing out purely from resource
contention, not bad input data.

**Real design gap this exposed**: `process_video_faces()`'s previous unconditional `finally:
video.isProcessed = True` treated a timeout exactly the same as a genuine, permanent failure
(corrupt file, a real bug) -- requiring a manual reset (`isProcessed=False`, `face_extraction_
failed=False`) before the video would ever be retried, even though a contention-driven timeout is
likely to succeed on a later run once the competing job finishes, with zero code change needed.

**Fix, per the user's explicit suggestion** ("if a task fails during a resource-constrained time,
we don't mark it as failed -- we just move on and let it reprocess later"): `_VideoProcessingTimeout`
now gets its own exception branch in `face_manager/tasks.py`'s `process_video_faces()`, separate
from the generic `except Exception` branch -- deliberately does NOT set `isProcessed` or
`face_extraction_failed`/`_error`, just logs a warning and `continue`s to the next video. The video
simply stays in the `isProcessed=False` queryset and gets picked up again by a future scheduled
run, no manual intervention needed. Every other exception type (a real bug, a corrupted file, an
unsupported codec, etc.) keeps the original behavior unchanged -- still marked processed +
`face_extraction_failed=True`, since blindly retrying a truly-broken file forever would be worse
than the manual-reset friction it replaces.

**Known, accepted tradeoff, not chased further**: a video that times out for a REAL reason (too
long, not just contention -- the 3 genuinely multi-hour videos elsewhere in this file) will now
retry on every single scheduled run indefinitely, each consuming a full 30-minute slot, rather than
being marked a permanent failure after one attempt. Accepted because the known genuinely-too-long
videos are already being handled separately (moved out of the scan path for external re-cutting,
see the `Lewis_family_VHS_video_clips` write-up above) -- if a different, not-yet-identified
genuinely-too-long video hits this path in the future, it would need the same manual move-aside
treatment, or a retry-count cap would need to be added; not built preemptively for a case that
hasn't come up yet.

New test (`ProcessVideoFacesFailureTrackingTests.test_timeout_leaves_video_unprocessed_for_a_later_
retry`, `face_manager/tests.py`): mocks `VideoFaceExtractor.process_video` to raise `_VideoProcessingTimeout`
directly (no need to actually wait out a real 1800s alarm), confirms `isProcessed`/`face_extraction_
failed`/`face_extraction_error` all stay at their default (unset) values. Full fast suite: 434/434
passing (433 baseline + 1 new).

**Deployed same day, code-only, no migration** -- synced to `/code` and `backend_upgrade`. The 4
real videos that had been incorrectly marked as permanently failed by contention-driven timeouts
were manually reset (`isProcessed=False`, `face_extraction_failed=False`, `face_extraction_error=
None`) to take advantage of the fix immediately rather than waiting for their `face_extraction_
failed=True` state to be noticed again. The code change itself needs a `picasa_api` restart to
reach the long-lived scheduled-task celery worker (a `video_face_extraction` run was actively in
progress at deploy time) -- deliberately deferred to the next natural break, same established
practice as every other same-day deploy in this file. **Confirmed working the same day**: one of
the 4 reset videos (`MOV03789.MPG`) succeeded on retry once contention eased (13 face groups) --
direct confirmation the timeout really was contention-driven, not a real problem with the file.

**Same day, follow-up per the user's explicit request: capped the "retry forever" risk the fix
above accepted.** The user pushed back on leaving a genuinely-too-long video (not just
contention) retrying indefinitely, each attempt burning a full `PER_VIDEO_TIMEOUT_SECONDS` --
asked for a retry count instead, failing for real after 5 attempts. New field `VideoFile.
face_extraction_timeout_count` (migration `filepopulator.0013`, `IntegerField(default=0)`) --
incremented on each timeout; once it reaches `MAX_VIDEO_TIMEOUT_RETRIES=5`
(`face_manager/tasks.py`), the video is marked a real failure (`face_extraction_failed=True`,
`face_extraction_error` naming the retry count) instead of retried again. Reset to 0 on an
eventual real success, so a video manually reset and reprocessed later doesn't inherit a stale
count toward the cap. 2 new tests (`test_repeated_timeouts_eventually_marked_a_real_failure`,
`test_eventual_success_resets_timeout_count`) plus the existing timeout test updated to check the
counter increments. Full fast suite: 436/436 passing (434 baseline + 2 new).

**Deployed same day**: migration applied cleanly on production (additive column, zero
unapplied-migration risk), code synced to `/code` and `backend_upgrade` -- same deferred-restart
situation as the fix above, `video_face_extraction` still actively running at deploy time.
**Restart done later the same day** (once contention cleared) -- confirmed all expected tasks
registered afterward, including `face_manager.video_face_extraction`. Also confirmed the timeout
fix working for real: 2 more of the 4 reset short videos (`20231213_105144.mp4`,
`20230624_084905.mp4`) succeeded on retry once contention eased.

## DONE (2026-09-18): investigated and root-caused a real false-positive mechanism the cohesion/
span nudge can't reach -- bogus (non-face) detections; added `Face.det_score` and a backfill

Follow-up to the Leslie Williams/Luca Wilson question above (their false positives aren't fixed
by the cohesion/span nudge -- their galleries are large enough that the size-scaling factor
crushes any correction to near zero). Tried 2 more gallery-side signals, both real negative
results, not guessed: **hub-closeness** already failed broadly (see above); **tail cohesion**
(p10/p5, not just mean -- the signal that caught Emma's high-mean-but-low-p10 gallery) also
failed for Leslie/Luca specifically -- their p10/p5 values were actually BETTER than Joshua
Lewis's (a confirmed-fine huge gallery), ruling out a hidden long tail of bad pairs too.

**Root cause found by direct visual investigation instead of guessing a 5th proxy signal** (per
this project's own established discipline: stop guessing after repeated proxy failures, look at
real data): pulled real thumbnails of Leslie's actual flip candidates. Found a genuinely
different failure mode from David Redd/Emma/Elder Tim Call -- one flip candidate was **not a
face at all**, autumn leaves/tree bark misdetected and compared against every gallery anyway.
This is a **query-side** problem (the detection itself is garbage), not a candidate-gallery-side
one -- explains why every gallery-property signal tried so far (hub, mean cohesion, span, tail
cohesion) necessarily missed it, since none of them can ever fix a bad query regardless of how
good any candidate's own gallery is.

**Confirmed with real data, not assumed**: re-ran the exact leaf detection through the same
`PyramidalDetector` the live pipeline uses (`FaceExtractor.app`) -- reproduced EXACTLY (IOU=1.0,
identical box) at `det_score=0.5513`, while the other 3 real detections in that same photo scored
0.85-0.87. Broadened to a real 24-face sample across 3 categories: **validated real faces**
0.787-0.892 (mean ~0.85); **8 already-visually-confirmed-wrong `.ignore` flip candidates**
(pulled from this session's own earlier spot-checks) 0.504-0.639 (mean ~0.575) -- zero overlap
with the validated group in this sample; **random `.ignore` population** 0.512-0.780 (mean
~0.686, a mix of both, as expected). A real, clean, previously-uncaptured signal -- `det_score`
had never been stored anywhere despite being available on every detection since this pipeline's
first day.

**Built, per the user's explicit request** ("may be something to attempt to backfill for at
least the unlabeled ignore faces"): `Face.det_score` (nullable `FloatField`, migration
`face_manager.0013`) plus, added mid-build at the user's follow-up request ("can we backfill the
face key point field while we're at it"), `Face.kps` is now ALSO backfilled from the same
redetection pass -- free, since the image is already being redetected for `det_score` anyway;
lets a future `reencode_missing_faces()` run replay the exact alignment for these faces instead
of falling back to its own crop-based redetect path. `face_extract_encode.py`'s
`add_new_face()`/`update_existing_face_to_insightface()` now persist `det_score` going forward
too, not just the one-time backfill.

New management command `backfill_det_score` -- targets the unlabeled `poss_ident1=.ignore`
population (92,515 faces at the time this was scoped), groups faces by source image first so a
photo with several `.ignore` faces only pays for one decode+detect pass (not one per face),
matches each redetection back to its stored box by IOU (>=0.3), stores the matched det_score/kps.
A face whose box no longer matches any redetection is left NULL and counted separately (not
retried automatically -- a one-time sweep, not a scheduled task). 5 new tests
(`BackfillDetScoreTests`) mocking `FaceExtractor` entirely (real model loading is expensive) --
matched-sets-both-fields (using the real `_flatten_kps` static method, not a MagicMock, since
`Face.kps`'s ArrayField validation would reject a MagicMock on save), no-match-leaves-null,
dry-run-does-not-save, multiple-faces-share-one-detect-call, already-populated-faces-excluded.
Full fast suite: 441/441 passing (436 baseline + 5 new).

**Deployed to production, migration applied cleanly** (additive column). A first backfill launch
was killed almost immediately (before its first progress checkpoint, so minimal lost work -- only
9 faces had already gotten `det_score` set, reset back to NULL) once the kps request came in
mid-run, to avoid a second, fully-redundant redetection pass over the same faces later. Restarted
with the combined det_score+kps version once `picasa_api` was restarted anyway for the video
timeout-retry-cap deploy above -- both landed in the same restart.

**Real throughput measured and found impractical for the full pyramidal detector**: ~0.10 img/s,
ETA ~4.5 days for the ~73k-face population (dropped from 92,515 since the -0.05 reclassification
backfill above kept flipping faces out of the unlabeled `.ignore` pool while this was being
scoped). `PyramidalDetector`'s default `cut_list=[1,3]` runs a whole-image pass PLUS a 3x3 tiled
sub-image pass -- 10 detection calls per image, matching the live pipeline's own accuracy exactly
but far too slow for a one-time sweep this size. Added `--single-pass`
(`extractor.app.cut_list = [1]`, skipping the tiled pass -- ~10x fewer calls/image) as a practical
compromise, per the user's own framing: run the cheap single-pass sweep now, then reconsider the
faces it leaves `unmatched` (small/edge faces only the tiled pass would have caught) separately
later -- a cheap targeted crop-based redetection around each unmatched face's own known box
(the same approach `reencode_missing_faces()`'s fallback path already uses) rather than a second
full multi-tile pass over the whole image again, was discussed as the likely follow-up approach
but not built yet.

**A second real crash found and fixed while running the single-pass version at scale: a genuine
file-descriptor leak in `Face.save()` itself**, unrelated to anything specific to this backfill --
`OSError: [Errno 24] Too many open files` at ~600/38,726 images. Root cause: `Face.save()`'s
thumbnail-existence check accessed `self.face_thumbnail.file.name`, which OPENS the underlying
storage file (via `FieldFile._get_file()`) and Django never closes it automatically -- normally
reclaimed by garbage collection between ordinary, scattered `save()` calls elsewhere in the
codebase, but `backfill_det_score` holds every target `Face` object in memory for its whole run
(`image_list`), so nothing is ever collected and the handles accumulate until the OS fd limit is
hit. **Fixed at the true root, not just closed after opening**: switched the check to
`self.face_thumbnail.path` instead of `.file.name` -- `.path` resolves the filesystem path via the
storage backend's own path computation with NO file I/O at all (confirmed directly:
`FileSystemStorage.path()` is pure string joining), so the check is now both cheaper AND leak-free
for every caller, not just this one backfill command -- no need to special-case `update_fields` or
remember to call `.close()` anywhere. (An initial, narrower fix -- skip the check entirely for an
`update_fields` save that doesn't touch `face_thumbnail` -- was tried first and reverted once the
user asked "shouldn't it still close when you get a brand new image?", correctly pointing out that
fix only avoided the leak for this one narrow call shape, leaving the general `save()` path, and
its file descriptor, exactly as leaky as before. Safe specifically because this project's storage
backend is always local filesystem, never remote/streaming-only, where `.path` would raise
`NotImplementedError`.)

**A real, separate mistake caught and fixed mid-investigation**: while writing a regression test
for this, `patch.object(FieldFile, '_get_file', ...)` was tried first and found to have literally
zero effect -- `property(_get_file, _set_file, _del_file)` (Django's own `FieldFile.file`
definition) captures the `_get_file` FUNCTION OBJECT at class-definition time, so re-patching the
`_get_file` NAME afterward never changes what the already-built property descriptor actually
calls. Switched to patching `django.core.files.storage.Storage.open` directly (confirmed
`FileSystemStorage.open is Storage.open` -- inherited, unoverridden -- so this is the real,
correct interception point matching the original crash's own traceback). `FaceSaveThumbnailCheckTests`
(2 new tests, replacing an earlier, narrower `FaceSaveNarrowUpdateFieldsTests`): confirms no save
shape (no `update_fields`, a narrow one, or one naming `face_thumbnail` itself) ever calls
`Storage.open`, and that a genuinely-missing thumbnail file still correctly raises
`ValidationError`. Full fast suite: 445/445 passing.

**Deployed to production same day, no migration needed** (pure `save()` logic change, no schema
change) -- synced to `/code` and `backend_upgrade`. Backfill relaunched with `--single-pass` and
the fd-leak fix; 1,802 faces had already been safely persisted across the two earlier crashed
attempts (both real bugs, not partial/corrupt data -- the command's own resumable design means
nothing needed to be reset or redone). See the next entry for final results once the run
completes.

## DONE (2026-09-18, same day): a second real production hang during the det_score backfill --
mitigated with a per-image timeout, video ruled out as the cause, and `det_score` extended to the
video face pipeline too

After the fd-leak fix above, `backfill_det_score --single-pass` hit a second, different real hang:
1400%+ CPU with the `det_score`-populated-count in the DB completely frozen (1843, unchanged)
across a 2-minute polling window, after only ~41 faces (~22 images) succeeded in the prior ~10
minutes -- a genuine stall, not just a slow-but-progressing image. The process was killed (PID
16782/16788) without identifying the specific pathological image first, since nothing in the
command logged which file it was working on when it hung.

**Investigated per the user's own question ("figure out where it got stuck. Maybe a video?")**:
confirmed directly via the query that `backfill_det_score` only ever touches
`Face.objects.filter(..., source_image_file__isnull=False)` -- video-sourced faces
(`source_video_file__isnull=False`, 19,426 of them) are entirely out of scope for this command, so
whatever hung was a genuine image, not a video. The specific file itself was never identified
before the process was killed.

**Mitigation, not a root-cause fix**: added `PER_IMAGE_TIMEOUT_SECONDS = 30` (`SIGALRM`-based,
same pattern `face_manager/tasks.py`'s `_VideoProcessingTimeout` already established for video
processing) wrapping each image's decode+detect call in `backfill_det_score.py`. A `_ImageTimeout`
on any image logs `TIMEOUT on <filename> -- skipping` and counts it separately (`timed_out`, a
new 4th bucket alongside `matched`/`unmatched`/`decode_failed`) rather than crashing or hanging the
whole run. A single-pass detection call on a normal photo takes well under a second in practice, so
30s is a generous margin, not a tight budget -- this has not fired even once across any of the
resumed runs so far, consistent with the earlier hang being a genuine one-off pathological input
rather than a systemic slowness. 1 new test (`test_per_image_timeout_skips_and_continues`, mocks
`FaceExtractor.app.get` to sleep past the timeout, confirms the image is skipped and counted rather
than hanging the test itself).

**Video coverage, per the user's direct follow-up ("are we getting these same fields from video
going forward?")**: confirmed `Face.kps` was already persisted by the video pipeline
(`_set_face_box_and_thumbnail`) but `det_score` was not -- `video_face_pipeline.py`'s
`_redetect_in_crop` already computed each candidate's own `det_score` internally (`bboxes[best,
4]`, used via `np.argmax` to pick the best candidate for its 2-tuple `(box, kps)` return) but
discarded the score itself rather than returning it. Extended to a 3-tuple return
(`box, kps, det_score`); `_pool_representative_frames` carries the score into each track's
representative-frame dict, falling back to the track's original (lighter det_500m sampling-pass)
score when the det_10g crop-redetect fails, matching the existing box/kps fallback shape already
there; `_set_face_box_and_thumbnail` gained a `det_score=None` parameter, set at both call sites
(`_classify_and_pick_thumbnail`'s post-classification best-rep pick, and `process_video`'s
provisional largest-box pick). Verified against the real `IMG_0760.MOV` fixture
(`VideoFaceExtractorRealInferenceTests`, real ffmpeg decode + real insightface/facenet inference,
not mocked): every produced `Face` now has a real, valid `det_score` in `(0, 1]`, confirmed via a
new assertion in `test_real_fixture_produces_valid_face_groups`. Full fast suite: 446/446 passing.

**Deployed to production same day**: code-only changes (no migration) on both `master` (`d0c5766`)
and `backend_upgrade` (`1e39800`), `docker restart picasa_api` to pick up the bind-mounted `/code`
changes -- confirmed live afterward (`manage.py check` clean, `face_manager.video_face_extraction`
present in `celery inspect registered`). `backfill_det_score --single-pass` relaunched with the new
timeout guard, resuming correctly from the 1,843 already-backfilled faces (query naturally
re-targets only what's still NULL) -- 38,154 distinct source images / 71,246 faces queued this run
(down from the original ~73k scoping estimate, consistent with the ongoing reclassification
backfill continuing to flip some of this population out of `.ignore` in parallel). Progress/final
results to be recorded once the run completes or is next checked.

## DONE (2026-09-18, same day): `cut_list=[1,2]` benchmarked as a middle ground, then a much
bigger win found -- `backfill_det_score` was running the full multi-module `FaceAnalysis` for no
reason, ~40x slower than necessary on busy photos

Follow-up investigation prompted by the user's own question ("would it be worth doing something
that detects smaller faces, maybe a `[1,2]` instead of `[1,3]`?"). `cut_list` controls
`PyramidalDetector`'s tiling: `[1]` = 1 whole-image detection call, `[1,2]` = 1 + 2x2=4 tiled
calls = 5 total, `[1,3]` (the live-pipeline default) = 1 + 3x3=9 = 10 total.

**Real benchmark against 20 real images / 123 real `.ignore` faces** (read-only, no writes,
run concurrently with the live production backfill so absolute times are contention-inflated but
relative comparison still holds): `[1]` matched 105/123 (85.4%); **`[1,2]` and `[1,3]` both matched
123/123 (100.0%), identically** -- `[1,2]` recovers the SAME recall as the full 10-pass detector at
half the detection calls. Production's live run was switched from `[1,3]` to `--cut-list 1,2`
on this evidence. A `--cut-list` flag (comma-separated ints, overrides `--single-pass` if both are
given) was added to the command rather than hardcoding the choice, so this remains tunable.
`--single-pass` itself is kept for backward compatibility / an even-cheaper-but-lossier option, but
is superseded by `--cut-list=1,2` as the recommended default.

**But the real production run under `--cut-list 1,2` still showed an alarmingly high timeout
rate with no external contention** (0.08 img/s, `matched=50 unmatched=56 decode_failed=0
timed_out=116` at the very first 50-image checkpoint -- over half the faces processed timed out,
despite the benchmark no longer running and celery workers sitting mostly idle). Investigated
directly rather than assumed: only 10 distinct images actually timed out (not 52% of images --
`timed_out` counts FACES, and those 10 images happened to be busy family/group/vacation photos
with ~12 faces each on average), and none were unusually large in resolution
(`DSCN3724.JPG`, one of the 10, is a normal 2288x1712 ~4MP photo).

**Root cause, confirmed empirically**: `backfill_det_score` builds its detector via a plain
`FaceExtractor()` -- the SAME `FaceAnalysis(name='buffalo_l')` the live image pipeline uses, which
loads and unconditionally runs `landmark_3d_68`, `landmark_2d_106`, `genderage`, AND `recognition`
on every single detected face, in every one of `PyramidalDetector`'s tile passes (this exact
mechanism was already documented in this file's own video-pipeline Phase 3 investigation, but
never carried over to this command). **Important distinction, checked directly rather than
assumed**: the 5-point `kps` this command actually needs and stores (`Face.kps`) is NOT produced
by `landmark_3d_68`/`landmark_2d_106` -- those two modules instead produce separate, higher-
resolution landmark sets (68 3D points / 106 2D points respectively) as their own distinct `Face`
attributes, unrelated to `kps`. `kps` is a native SCRFD detector output, jointly regressed with the
bounding box and `det_score` by the detection model itself -- confirmed directly by
`test_detection_only_detector_produces_valid_real_scores` still getting a valid 5-point `kps` on
every detection with `allowed_modules=['detection']` (no landmark modules loaded at all).
`backfill_det_score` only ever reads `det_score` and `kps` from a matched detection -- both
already present with `allowed_modules=['detection']` alone, so none of the four other analysis
modules (including `genderage`, confirmed elsewhere in this file as unused anywhere in the
codebase) are needed. On a busy 70-face real photo (`DSCN3724.JPG`, the same one that had just
timed out), a full detect-only-vs-full-modules comparison (both run with `cut_list=[1,2]`) found
**bit-identical bbox/det_score for all 70 faces between the two**, confirming the extra modules
contribute nothing this command uses -- and the timing gap was stark: **127.9s (full modules) vs.
3.2s (detection-only) -- a 39.69x speedup**, with zero difference in output.

**Fixed**: `backfill_det_score.py` no longer instantiates `FaceExtractor()` for its detector at
all (still imports it solely for the pure static `FaceExtractor._flatten_kps`, which needs no
instantiation and thus no model loading). New `_build_detection_only_detector()` builds its own
`FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'], allowed_modules=['detection'])`
wrapped in the same `PyramidalDetector` (`iou_thresh=0.3`, duplicated as a module constant rather
than instantiating a whole `FaceExtractor` just to read one attribute). Every existing test's mock
target moved from `FaceExtractor` to `_build_detection_only_detector` (11 tests total, `--cut-list`
tests included); the `_flatten_kps` real-vs-mocked juggling the old tests needed is gone entirely,
since the real static method is now always used directly and costs nothing to call. One new
real-inference test (`test_detection_only_detector_produces_valid_real_scores`, tagged slow) --
not a re-proof of the bit-identical-to-full-modules finding above (that was confirmed manually
against real production data, not worth re-deriving in CI), just a sanity check that the
detection-only detector produces valid `det_score`/`kps` output against a known fixture, catching
a regression like a bad `allowed_modules` value breaking detection outright. Full fast suite:
447/447 passing (446 baseline + 1 new).

**Deployed to production same day**: code-only change (no migration, no restart needed --
`backfill_det_score` is a fresh management-command invocation each run, always reading current
code off the bind-mounted `/code`). Live backfill killed and relaunched with the same
`--cut-list 1,2` flag, now backed by the fast detection-only detector -- see the next entry for
real before/after throughput once the new run has a checkpoint or two.

**Follow-up (2026-09-18): `--cut-list 1,2` -> `--cut-list 1,3` after the detection-only fix made
the extra tile passes cheap.** With the full-modules detector gone, the earlier `[1,2]` vs `[1,3]`
benchmark's "identical recall" finding (see above) didn't hold up at real production scale --
a fresh checkpoint comparison at the same 50-image mark: `[1,2]` gave `matched=66 unmatched=81`
(a real, substantial unmatched rate); `[1,3]` gave `matched=161 unmatched=0`, at barely any extra
cost (0.33 img/s vs `[1,2]`'s 0.37 img/s, ~11% slower). Switched the live run to `--cut-list 1,3`
-- essentially the same speed as `[1,2]` now, much better recall. This reinforces the earlier
25-image benchmark's own caveat (a small, recency-skewed sample isn't representative of the full
population's harder tail) -- worth remembering before trusting a small benchmark's exact recall
numbers again, even when the qualitative direction (a middle-ground cut_list helps) was right.

## DONE (2026-09-18, same day): real production incident -- new-video ingestion silently broke
for ~6 hours overnight after a same-day NOT-NULL migration, root-caused, fixed structurally (not
just cleaned up), and a general lesson recorded

Found while checking "have we ingested anything from the Lewis VHS clips folder in the last 24h"
-- answer was no, and further digging found **73 real ingestion failures** overnight (02:45-03:30),
all `/videos/Lewis_family_VHS_video_clips/...` files, all with the identical error:
`null value in column "face_extraction_timeout_count" of relation "filepopulator_videofile"
violates not-null constraint`. **Scope check confirmed this wasn't Lewis-specific** -- it's a
general new-video-ingestion bug that just happened to only manifest against Lewis clips because
that was the only root with genuinely new content landing overnight; any newly-discovered video
from any root would have hit the same failure in that window.

**Root cause, confirmed by direct reproduction, not assumed**: `face_extraction_timeout_count`
(migration `filepopulator.0013`, added earlier the same day as part of the video-timeout-retry-cap
feature above) is a plain `models.IntegerField(default=0)` -- Django's `default=` is a *Python-side*
convenience applied only when the ORM constructs a new model instance; it does **not** add a
database-level `DEFAULT` clause to the column. Postgres itself has no fallback for that column at
all. Meanwhile, Celery's prefork worker pool loads the Django app registry (including the model's
field list) exactly once, in the *parent* process, at its own startup -- forked child workers
(recycled every `--max-tasks-per-child 3` tasks) inherit that already-loaded registry rather than
re-running `django.setup()` per fork. So a parent worker process that had been running since
*before* this migration landed kept generating `INSERT`s that simply omitted the new column
entirely -- something that's normally harmless for an additive column (this project's own
established "additive migrations are safe in either order" deploy practice, used throughout this
file, assumes exactly this) but breaks specifically for a NOT-NULL column with only a Python-level
default. The parent worker process wasn't actually restarted until the *next* container restart --
`picasa_api` was restarted at 08:56 the same morning for an unrelated deploy (the det_score
video-pipeline work above), which is what silently fixed this without anyone noticing at the time.
Confirmed directly: re-running `create_video_file()` against one of the 73 failed files on current
(post-restart) code succeeded immediately, with zero code change -- proving the bug was purely a
stale-process/schema-skew window, not a real logic error in `create_video_file()` itself.

**Cleanup**: the 72 still-stuck `FailedVideoFile` rows (1 of the original 73 had already been
manually re-verified and thus cleared) were deleted outright rather than waited on --
`add_videos_from_root_dir()`'s own mtime-based retry guard means a `FailedVideoFile` row for a file
whose mtime hasn't changed is *never* automatically retried, so these would have sat there forever
otherwise, even though the underlying files are now perfectly ingestable. `add_videos_from_root_dir
(['/videos/Lewis_family_VHS_video_clips'])` re-run directly afterward: all 72 succeeded, 0 remaining
failures, 88 total `VideoFile` rows now under that root (matching the real on-disk file count).

**Real, structural fix (not just a manual playbook reminder)**: per the user's own question ("how
could we have prevented this?") -- clearing `FailedVideoFile` rows is cleanup, not prevention, and
"restart every long-running process immediately after every migration" is real but fragile advice
to rely on alone (this incident happened specifically because a restart was deferred, and this
project has an established, deliberate practice elsewhere in this file of *deferring* restarts to
"the next natural break" around other in-progress work). The actual structural fix:
`face_extraction_timeout_count` changed to `models.IntegerField(default=0, db_default=0)`
(migration `filepopulator.0014`, `AlterField`) -- `db_default` (available since Django 5.0, this
project is on 6.1.1) pushes the default to a real Postgres-level `DEFAULT` clause, so even a stale
worker process's INSERT that omits the column entirely now succeeds safely instead of violating
NOT NULL. **General lesson for this codebase going forward**: any new NOT-NULL field with a
default, added to a model that's written to by a long-running process (Celery workers in
particular, given the prefork-inherits-parent-registry behavior above), should use `db_default`
(alone or alongside `default`) rather than `default` alone -- this closes the schema-skew window
structurally, rather than depending on migration-then-restart timing always being tight. Existing
NOT-NULL-with-Python-default fields elsewhere in this codebase were not audited/retrofitted this
session (scope was this one incident's field) -- worth a broader pass if this class of bug recurs.

## Investigated (2026-09-18): what blocks `manage.py test --parallel`, both root-caused via direct
diagnostic runs, not guessed

Prompted by the user asking about test-suite runtime. `--parallel N` (Django's built-in, forks N
worker processes via `multiprocessing`, each with its own cloned test DB) found two real, distinct
blockers -- confirmed by actually disabling each suspected cause in turn and re-running, not
assumed from reading code alone:

1. **`api/views.py`'s `work_thread.start()`, run as an import-time side effect** (the background
   bulk-processor thread, already documented elsewhere in this file for a different, already-fixed
   testing gotcha). This thread opens/closes real DB connections in its own loop
   (`connections.close_all()` whenever idle). When Django's `--parallel` forks worker processes
   *after* Django/apps have already been set up in the parent, POSIX `fork()` semantics mean only
   the calling thread survives in each child -- the background thread itself vanishes, but any
   connection object it was holding gets duplicated (same underlying OS socket) across parent and
   every forked child. Whichever side then closes or reuses that shared socket breaks all the
   others: `InterfaceError('connection already closed')`, on effectively-random tests depending on
   fork timing. **Confirmed directly**: temporarily disabling `work_thread.start()` (never
   committed -- a throwaway diagnostic edit, reverted immediately after) dropped the failure count
   from several down to 1 across the whole fast suite.
2. **`filepopulator.tests.PhashBackfillTests.test_multiprocess_backfill_matches_single_process_result`**
   -- this test itself calls `backfill_phash --processes 2`, which spins up its own
   `multiprocessing.Pool`. Python's `multiprocessing` hard-blocks a daemonic process from ever
   having children (`AssertionError: daemonic processes are not allowed to have children`) -- and
   Django's own `--parallel` test workers are themselves daemonic processes. This is a structural
   conflict, not a bug in either piece of code: any test that itself uses `multiprocessing.Pool`
   fundamentally cannot run inside a `--parallel` worker, full stop. **Confirmed as the sole
   remaining failure** once blocker #1 was worked around (447/448 passing, only this one test red).
   Also needed `pip install tblib` to even see this real error -- without it, Django's parallel
   runner can't pickle a worker's exception/traceback across the process boundary and reports an
   opaque `TypeError: cannot pickle 'traceback' object` instead, no matter what the real underlying
   failure is.

**Both fixed the same session, per the user's follow-up request to actually work on them.**
(Superseded 2026-12-25: the queue and its thread are gone -- bulk actions run inside the request,
`api/bulk_faces.py`.) Fix #1: `work_thread` is no longer started as an import-time side effect -- `api/views.py` now
lazily starts it (`_ensure_background_worker_started()`, guarded by a lock, checks
`work_thread is None or not work_thread.is_alive()`) at the one real enqueue point
(`bulk_operation`'s `background_queue.put(payload)`), so no DB connection is ever held open across
a fork boundary in the first place -- a general robustness improvement, not just a test-mode
workaround (the thread also doesn't need to exist at all until there's real work for it).
Fix #2: `run_phash_backfill()` (`filepopulator/similarity.py`) now checks
`multiprocessing.current_process().daemon` before attempting `multiprocessing.Pool(processes)` and
falls back to the single-process path if true, logging why -- also a general fix (any daemonic
caller, not just a `--parallel` test worker, would hit the same crash) rather than a test-only
patch.

**Validated together**: full fast suite under `--parallel 4` now passes **450/450** in 299.4s, vs.
~786-850s serial (a real ~2.7x wall-clock speedup on this machine, with only 4 of the 24 available
cores used for the split -- not yet tested at a higher worker count). `tblib` (needed to see real
tracebacks from parallel worker failures, otherwise Django reports an opaque
`TypeError: cannot pickle 'traceback' object`) was installed in `picasa_api_dev_test` for this
investigation but is NOT yet added to `dockerize/requirements.txt` -- worth adding if `--parallel`
becomes the normal way this suite is run, so a real future failure under `--parallel` doesn't
require reinstalling it first just to see what broke.

## DONE (2026-09-18, same day): `backfill_det_score` extended to also backfill non-`.ignore`
faces on an already-triggered image, at no extra detect cost

Per explicit request, after confirming the prior behavior directly: the command's redetect-and-
match loop previously only ever looked at (and saved) faces with `poss_ident1=.ignore` -- a
confirmed, already-labeled face sharing the same image as a triggering `.ignore` face was detected
right alongside it (the detector runs against the whole image regardless) but never matched against
or saved, since it was never in the per-image face list to begin with.

**Change**: `.ignore` faces still exclusively determine WHICH images get processed (unchanged --
this isn't a general "backfill every face everywhere" sweep, just extending what's captured on an
image already being touched). After building the triggering set, a second query pulls every OTHER
`Face` on those same images with `det_score__isnull=True` regardless of `poss_ident1`/
`declared_name`, and adds them to that image's face list too -- so a confirmed person's face gets
its `det_score`/`kps` backfilled for free the next time any `.ignore` face on the same photo needs
processing, with zero additional detect calls. 2 new tests: a non-ignore face on a triggered image
gets backfilled (and its `declared_name` is confirmed untouched -- only `det_score`/`kps` written);
a non-ignore face on an image with no `.ignore` faces at all is confirmed NOT touched (no detect
call even attempted), proving image-selection scope is unchanged.

## DONE (2026-09-18, same day): real production ingestion bug found while profiling the slow HEIC
tests -- `ImageFile.save()` was decoding every image twice, not once

Prompted by "any way to speed up the slowest tests?" -- profiling `HeicIngestionTests.test_ingests_
every_heic_fixture_successfully` (cProfile, sorted by self-time) found `pillow_heif.heif.load()`
(real libheif decode) called 32 times for a test that loops over only 8 real fixtures once. Traced
directly (patched `pillow_heif.heif.BaseImage.load()` to log caller + whether `self._data` was
already cached) rather than guessed: only 2 of those 4 calls per file are genuine decodes (the
other 2 are free, already-cached no-ops per `BaseImage.load()`'s own `if not self._data` guard) --
but 2 real decodes per file is still 2x more than necessary.

**Root cause**: `ImageFile.save()` unconditionally called `self._init_image()` (which does
`PIL.Image.open(self.filename)`, the real decode) even when the caller had already called it once
on the exact same instance moments earlier -- `create_image_file()`'s common new-file path runs
`process_new_no_md5()` (which calls `_init_image()`) and then `instance_clean_and_save()` (which
calls `.save()`, which called `_init_image()` again). The old comment on this line was honest about
not understanding why: *"I also have to redo the _init_image function for some reason, so that the
self.image field is populated appropriately (it somehow loses it...)"* -- grepped the whole file:
`self.image` is only ever assigned inside `_init_image()` itself, nowhere else, so there was no
real reason it should ever be lost on the same instance. For cheap formats (JPEG) the redundant
call cost ~0.5ms and was never worth noticing; for HEIC it's a real libheif decode, measured
**~0.89s each** -- silently doubling real ingestion cost for every HEIC photo in production, not
just in tests.

**Fix**: `save()` now only calls `_init_image()` when `self.image` isn't already populated
(`if getattr(self, 'image', None) is None`). Verified empirically before committing to it (this
project's own established discipline) with a baseline-vs-patched comparison script against all 8
real HEIC fixtures + 5 real JPEGs, read-only against the dev DB: **byte-identical results** (width,
height, orientation, pixel_hash, phash, and exact thumbnail file sizes for all 3 sizes) between the
old always-redecode behavior and the new guarded one, while halving the real decode count (confirmed
via the same `BaseImage.load()` trace). New regression test
(`test_save_does_not_redecode_when_image_already_populated`, `HeicIngestionTests`) asserts
`_init_image()` runs exactly once per real ingestion via a call-counting patch.

**Real, measured speedup**: the 3 `HeicIngestionTests` methods that go through `ImageFile.save()`
roughly halved (43.2s->22.1s, 41.2s->22.2s, 39.3s->27.0s); the 4th
(`test_all_orientation_codes_round_trip_correctly_on_real_photos`, pure PIL transforms, never calls
`.save()`) was unaffected as expected, confirming the fix is scoped correctly. Combined with the
`--parallel 8` adoption above: full fast suite under `--parallel 8` dropped from 252.9s to **144.3s**
after this fix landed (451/451 passing) -- roughly a 43% additional speedup on top of parallelization
alone, and this is a real production ingestion throughput win too (every HEIC photo ingested going
forward pays for one decode instead of two), not just a test-speed one.

**Separate, still-open finding from the same investigation, NOT fixed**: `_generate_thumbnail()`'s
loop (`image = self.image; image.thumbnail(size, LANCZOS)` for big/medium/small in turn) does not
copy `self.image` -- `image` is the same object, and `Image.thumbnail()` mutates in place. So the
"big" thumbnail is generated correctly from the full-resolution image, but "medium" then gets
generated from the already-shrunk "big" output, and "small" from the already-shrunk "medium" --
compounding lossy LANCZOS resizes instead of three independent clean downsamples from the original.
Not a correctness/crash bug (aspect ratio is preserved throughout, thumbnails still look right at a
glance), but a real, measurable quality regression for medium/small thumbnails specifically. Not yet
fixed or asked about -- flagged here for a future session or explicit decision.

**DONE, same day: both the decode-reuse fix and the thumbnail-copy bug above fixed together, per
the user's explicit go-ahead on both.** `_generate_thumbnail()`'s loop now does
`image = self.image.copy()` instead of `image = self.image` -- each of the three thumbnail sizes
is generated independently from the full-resolution image, rather than medium compounding off the
already-shrunk big output and small compounding off medium. Verified against the same real HEIC
fixture: dimensions correctly fit each target box (500x375/250x188/100x75 for a 4032x3024 source),
and medium/small file sizes changed measurably from the pre-fix baseline (11670->11496 bytes,
3000->2952 bytes) -- confirming the fix changes what actually gets generated, not just a no-op.
A side effect, not a goal in itself: `self.image` is no longer left mutated/shrunk after
`_generate_thumbnail()` runs, since the loop only ever mutates its own copy now. Full fast suite
(`--parallel 8`): 451/451 passing.

**Deployed to production same day**: `docker restart picasa_api` (bind-mounted `/code`, no rebuild
needed -- pure code change, no migration). Verified live: `manage.py check` clean. The live
`backfill_det_score` run was interrupted by the restart (as expected -- it's a foreground process,
not a Celery task) and relaunched afterward, resuming correctly (query naturally re-targets
whatever's still missing `det_score`).

## DONE (2026-09-21): does `det_score` help classification? Real investigation, one dead end, one
validated combined signal -- `DET_SCORE_FLOOR`/`CANDIDATE_MARGIN_FLOOR` landed in
`classify_unassigned()`

Prompted by the user, now that the `.ignore`-only `backfill_det_score` run finished (247,381 faces
backfilled, only 12 `.ignore` faces left unmatched) and a broader `--all-faces` run was launched
(140,387 images / 386,059 faces queued, ~0.34 img/s, ~4.3 days ETA at kickoff).

**Dead end #1: det_score does not work as a global signal.** At scale (89,994 confirmed
`.ignore`/`.realignore` faces vs 60,932 validated real-person faces), the separation is real but
weak and heavily overlapping (mean 0.715 vs 0.857) -- nothing like the original 24-face spot-check's
0.58-vs-0.85 gap suggested. A threshold gate at any reasonable value either lets most junk through
or costs too much real recall. Root cause: insightface's own detector already discards anything
below ~0.5 confidence before a `Face` row is ever created (confirmed: **zero faces in the entire
database have `det_score < 0.5`**) -- so there's no clean low tier to filter; the original "leaf"
false positive (0.55) sat right at that floor, not below a separable junk tier.

**Dead end #2: it doesn't correlate with the existing cohesion/span "nudge" bucket either.**
215 of 442 people are currently nudged; aggregated across all of them, proposed-face det_score
(mean 0.724) barely differs from the 227 non-nudged control people (0.738) -- nothing like the
~0.22 gap the specific known-bad people (Leslie Williams, David Redd, Emma, Elder Tim Call) show
individually. Those four are outliers within the nudged bucket, not representative of it.

**Real signal found: proposed/confirmed ratio.** Correlating each person's (proposed-face-count /
confirmed-face-count) ratio against their proposed population's mean det_score across the 42
people with enough data: **r = -0.65**. The top of the ratio ranking is exactly the known false-
positive magnets (Emma 1.47, Elder Tim Call 1.11, Leslie Williams 0.73, Luca Wilson 0.65, David
Redd 0.60). One real counter-example checked deliberately: Meg Lewis has a similarly high ratio
(0.56) but normal det_score (0.845) -- ratio alone isn't sufficient, det_score has to be genuinely
low too.

**But the user correctly flagged a structural problem with using this ratio as the actual gate**:
it's backward-looking, computed from *already-accumulated* proposals. A gallery that's been
manually cleared (like David Redd's earlier correction) would show a low ratio right up until the
same bad pattern re-accumulates -- no protection for a freshly-cleared gallery or a brand-new
person. Pivoted to a **universal, per-candidate gate instead of a per-person/ratio-conditioned
one** -- forward-looking by construction, since it never looks at accumulated history.

**Visual spot-check (this project's own established discipline, before trusting any threshold):**
pulled 6 real low-det_score (<0.6) proposed faces for the known problem people. None were clean
frontal faces -- back of a child's head (no face visible at all), a blurry motion-blurred profile,
partial/angled views. Checking the "survivor" side at floor=0.6 found a genuine miss: **one
survivor (det_score=0.627, above the floor) was not a face at all -- a photo of toy building
blocks**, a real false positive det_score alone doesn't catch. Traced its weight_1=0.359 against
Leslie Williams' effective threshold (0.349, a large 1,389-face gallery so barely nudged): margin
of just 0.010 -- a "double marginal" case, weak on both axes but each barely clearing its own bar
alone.

**The real fix: combine det_score with margin-above-threshold, not det_score alone.** Computed,
per magnet-gallery face, `margin = weight_1 - effective_threshold` for both the currently-proposed
population and a **leave-one-out-recomputed** confirmed-correct baseline (sampling each person's
own gallery embedding, excluding itself, computing fresh sim_99th against the rest -- since
confirmed/declared faces don't retain a usable `weight_1`, it's cleared on confirmation). Real
result, per person -- confirmed-correct low-margin rate vs currently-proposed low-margin rate:
Emma 10.5%/100.0%, Leslie Williams 2.0%/85.1%, Luca Wilson 2.0%/61.6%, Elder Tim Call 24.0%/100.0%,
David Redd 32.0%/97.7%. A huge, consistent gap across all five -- even for David Redd/Elder Tim
Call, whose own correct matches are more often marginal than Leslie/Luca's (their galleries have
more internal variability), the proposed population is still dramatically more marginal than their
own confirmed baseline.

**Swept a full (det_floor x margin_floor) grid against this real leave-one-out ground truth**
(6 det_floors x 9 margin_floors = 54 combos, cut-vs-cost ratio at each). `det_floor=0.6` sits at
the best ratio across the whole grid regardless of margin_floor -- pushing det_floor higher doesn't
help once margin is doing its job. Margin is the real lever, peaking around 0.02-0.03 (ratio ~5.7)
then degrading steadily past 0.05 (ratio ~4.2 by 0.06). Chose **`DET_SCORE_FLOOR=0.6`,
`CANDIDATE_MARGIN_FLOOR=0.03`** -- cuts 78.4% of the known-bad proposed population across the 5
galleries at a real but bounded cost (13.7% of what would-be-correct matches, recomputed fresh,
also fall below this bar -- not lost, just reverted to `.ignore` for a human to re-confirm on
review, same as any other correction this project has made).

**Implementation** (`face_manager/assign_faces.py`): `classify_unassigned()`'s accept gate changed
from `sim_99th > threshold` to `sim_99th - threshold >= CANDIDATE_MARGIN_FLOOR` (a real tightening,
not just an addition), combined with a face-level (not per-candidate) `det_score >=
DET_SCORE_FLOOR` check -- det_score is a property of the query face being classified, not of any
one candidate, so it gates the whole face at once rather than varying per candidate row. A face
with `det_score` still `NULL` (not yet reached by the ongoing `--all-faces` backfill) skips the
det_score half of the gate but the margin requirement still applies unconditionally -- preserves
forward compatibility with the backlog without silently loosening the margin tightening for it.
4 new tests (`DetScoreMarginGateTests`): thin-margin-now-rejected (previously would have passed
under the old `>0` gate), margin-clears-floor-with-good-det_score-accepted, good-margin-but-low-
det_score-rejected (mirrors the real toy-blocks case), and NULL-det_score-skips-that-check-but-
not-margin. All existing `classify_unassigned` tests re-checked by hand for margins that would fall
in the newly-sensitive 0-0.03 zone -- none did (existing fixtures use either comfortably-positive
or clearly-negative margins), confirmed unaffected by re-running them. Full fast suite
(`--parallel 8`): 456/456 passing.

## DONE (2026-09-22): real content-hash-based video duplicate detection built, after tracing 5
near-identical Face rows back to genuinely duplicate video files

Triggered by a real user report: Faces 1093652, 1119799, 1093914, 1109430, and 1115468 all looked
like the same face from the same video frame. Confirmed via real MD5 content hashing (not
assumed from filenames/paths) that 5 differently-named video files at different paths were
byte-for-byte identical (`3b467ed727d1ee00e7899457121bf900`) -- each had been independently
face-extracted, producing near-duplicate `Face` rows for the same real moment. Broader scope
check found this wasn't a one-off: grouping the production video library by file size found 819
same-size groups covering 1,765 `VideoFile` rows.

**Real MD5 throughput benchmarked before committing to anything** (per this project's own
established empirical-validation discipline): ~130-138 MB/s against real production video files
(measured on a 47.8MB and a 3.5GB file). Library-wide size distribution: n=6,995, mean=77.5MB,
median=47.8MB, p99=474.8MB, max=3.53GB, **total 542.1GB** -- at measured throughput, hashing the
entire library end to end is ~70 minutes. Confirmed cheap, same conclusion `VideoFile.file_hash`'s
own pre-existing docstring had already reached for a *decode*-based approach ("not worth the cost
of decoding a whole video just to hash it") -- a plain content-byte MD5 is a completely different,
much cheaper cost profile than that, closer to `ImageFile.pixel_hash`'s own per-file cost.

**`VideoFile.content_hash`** (nullable, indexed `CharField`, migration `filepopulator.0015`) --
real MD5 of the raw file bytes, distinct from the pre-existing `file_hash` (filename-only, used
only to build thumbnail paths, unrelated to content identity). Unlike `ImageFile.pixel_hash` (an
MD5 of *decoded pixel data*, which needed `_pixel_arrays_match()` as a second, real verification
step before trusting a match -- a pixel-hash collision between two genuinely different photos is
at least conceivable), a `content_hash` match on raw file bytes already **is** byte-for-byte file
identity by construction -- no second verification step is needed.

**`DuplicateVideoFile`** mirrors `DuplicateFile` (the image-side equivalent) exactly, including
the same `original` FK with `on_delete=CASCADE` -- if the primary `VideoFile` is later deleted
(e.g. `delete_removed_videos()` runs after its file vanishes), the duplicate record goes with it,
freeing the surviving duplicate path to be genuinely re-ingested rather than permanently blocked
from ever getting its own row.

**Ingestion-time prevention, `create_video_file()`** (`filepopulator/video_scripts.py`): computes
`content_hash` for every newly-discovered path (after the cheap ffprobe/duration-exclusion checks,
before the more expensive exiftool call, so an already-known duplicate skips that cost too), then
mirrors `create_image_file()`'s own three-way branch on the image side -- same *path* already has a
row (normal update-in-place, never a duplicate of itself); same *content* exists at another,
still-present path (record a `DuplicateVideoFile` and return, mirroring `create_image_file()`'s own
historical missing-return bug being deliberately avoided here from day one -- never fall through to
also creating a full row for the duplicate); same content but the other row's path is gone (a
move/rename, not a duplicate -- reuse the existing row, including its `Face` rows/thumbnails,
instead of creating a fresh one, same as the image side's own "moved" handling).

**Two new management commands**, mirroring the existing image-side `merge_duplicate_imagefiles.py`
pattern (`--dry-run`/`--yes`):
- `backfill_video_content_hash` -- one-time backfill of `content_hash` for every row that predates
  the field (time-based progress checkpoints, not row-count-based, since a full run spans videos
  from tiny clips to 3.5GB files). Reports duplicate group counts found at the end; does not merge
  anything itself.
- `merge_duplicate_videofiles` -- resolves `VideoFile` rows already sharing a `content_hash` (the
  pre-existing contamination from before this feature existed). For each duplicate group: if **at
  most one** row has `isProcessed=True` (already face-extracted), it's safe -- pick a primary
  (processed > file still exists on disk > more attached faces > lowest id, in that priority
  order), transfer any `Face` rows from the others onto it, and delete the others (`VideoFile.
  delete()` already cleans up thumbnails and cascades `Face`-thumbnail cleanup). If **more than
  one** row in a group is already processed, merging risks silently duplicating that group's
  `Face` rows onto the primary (two independent extraction runs over identical content won't in
  general land on identical boxes/timestamps the way a same-frame image duplicate does) -- left
  alone entirely and reported as unresolved, same discipline this project already uses for the
  equivalent ambiguous image-duplicate case (`merge_duplicate_imagefiles.py`'s own "unresolved,
  no primary found" handling). This is exactly the real motivating case: the 5 near-identical
  Face rows all trace back to a duplicate-content group where every copy had already been
  independently face-extracted -- this command will correctly flag that specific group as
  unresolved rather than guess at how to reconcile the 5 rows automatically.

**Testing**: 3 new tests in `VideoIngestionTests` (content_hash populated on ingest; a
byte-identical copy at a new path is recorded as a `DuplicateVideoFile`, not re-ingested; a
byte-identical file at a NEW path with the OLD path gone is treated as a move, reusing the
existing row) plus a new `VideoContentHashBackfillAndMergeTests` class (7 tests: backfill
populates/dry-run/skips-vanished-file; merge transfers faces from an unprocessed duplicate onto a
processed primary; merge leaves a both-processed group alone; merge dry-run no-op; merge re-run
finds nothing). Two **pre-existing** tests broke as a direct, correct consequence of this feature
and were fixed, not worked around: `test_multiple_roots_are_all_walked` used to copy the same
fixture into a second root and assert it became its own `VideoFile` row -- now correctly a
`DuplicateVideoFile` instead (rewritten to assert that); `DeleteRemovedVideosTests`'s
`_a_real_fixture_copy()` helper deterministically returned a copy of the *same* fixture file on
every call, so two calls in one test (needing two independently-tracked rows) now collide as
duplicates -- fixed by cycling through the real dev/test fixture directory's 8 distinct real
files on repeated calls, falling back to appending random trailing bytes if fewer distinct
fixtures exist than calls made (verified safe against a real synthetic fixture -- ffprobe reads
a file with junk bytes appended after its own real data identically to the unmodified original,
`probe_score: 100` either way -- though CI's own single 1s synthetic stub never actually exercises
this fallback, since it's already excluded by `MIN_VIDEO_DURATION_SECONDS` before either test
helper's copy logic ever runs). Full `filepopulator` fast suite (`--parallel 4`): 130/130 passing.

**Deployed and run against production the same day.** Migration applied live (`filepopulator.0015`,
additive, no restart needed). `backfill_video_content_hash` run for real against the full library,
detached (`docker exec -d`), running concurrently with the already-in-progress
`backfill_det_score --all-faces` with no contention (confirmed: MD5 hashing is I/O-bound/single-
core, a completely different resource profile than the ONNX-inference jobs that caused real
contention/swap-thrashing earlier this session). **Result: 6,995/6,995 videos hashed, 0 missing
from disk, 6,626s (~110 min) wall time -- found 809 duplicate content_hash groups covering 1,743
VideoFile rows.**

**Real, important finding from the `merge_duplicate_videofiles --dry-run` that followed: 0 of the
809 groups are safe to auto-merge -- ALL 809 landed in the "unresolved" bucket.** Root cause,
not a bug in the command: the video face-extraction backfill (`video_face_extraction`, running
for weeks per this file's own earlier write-ups) has already processed nearly this entire
library, so the "safe" case this command was designed for (at most one copy of a duplicate group
already face-processed) essentially never applies at this point -- almost every duplicate pair
already has BOTH copies independently face-extracted. This confirms the original 5-face report
(1093652/1119799/1093914/1109430/1115468) wasn't a one-off glitch; it's one visible instance of a
systemic pattern across the whole library. Ingestion-time prevention (already deployed in code,
see above) stops this from growing further, but the existing 1,743 contaminated rows / 809 groups
are NOT yet cleaned up -- `merge_duplicate_videofiles` as built cannot safely touch them.

**Open decision for a future session, not yet resolved:** what to do with the 809 already-both-
processed duplicate groups. Options identified but not evaluated in depth: (a) build a real
cross-video Face-dedup step for exactly this case -- match `Face` rows between the two videos by
timestamp-range overlap + embedding similarity (same shape as this project's own image-side
`dedupe_overlapping_faces`/`merge_duplicate_imagefiles`, but keyed on video timestamps instead of
image-frame IOU), then keep one side's matched pairs and transfer/delete the rest; (b) just pick
one video per group as primary, delete the `Face` rows on the others outright (simpler, but loses
any face that was independently tagged/validated on the losing copy -- the same real risk
`merge_duplicate_imagefiles.py`'s own docstring flagged for the analogous image case, where 1,190
of 5,009 transferred faces turned out to be already-validated human work); (c) leave the 809
groups alone -- redundant `Face` rows for the same real moments are not wrong, just wasteful
(duplicate storage, duplicate review-queue entries) -- lower priority than options (a)/(b) unless
the redundancy is causing a real annoyance (e.g. the mobile/frontend review flow surfacing the
same face twice). **No further action taken this session** -- this needs its own scoping pass,
not a decision made in the closing minutes of an already-very-long session.

**Still pending, unrelated to the above**: `picasa_api` restart to arm ingestion-time duplicate
prevention in the live Celery worker (code is deployed and correct, but the long-running
`backfill_det_score --all-faces` process means the restart is still deliberately deferred to the
next natural break, per this file's established practice) -- until that restart, a **newly
ingested** duplicate video would still get its own row rather than being caught (the *existing*
809-group backlog above is unaffected by this either way, since it predates the fix regardless of
when the restart happens).

## DONE (2026-09-22, same day): the 809-group backlog above resolved -- `merge_duplicate_videofiles`
extended to dedupe Face rows across already-both-processed duplicate copies via timestamp +
embedding matching, run for real against production

Follow-up to the write-up above, same day. The 809 "unresolved" groups all had multiple copies
already independently face-extracted, which `merge_duplicate_videofiles` deliberately refused to
touch (real risk: two independent extraction runs over identical content don't in general produce
identical boxes/timestamps the way a same-image duplicate-face pair does). Investigated the real
motivating 5-copy group (`content_hash 3b467ed7...`, video ids 1006/1039/3425/4422/5167) directly
before designing anything: because the video bytes are byte-identical, the extraction pipeline is
fully deterministic over them -- all 5 copies independently produced exactly 7 `Face` rows each,
with `video_first_timestamp_seconds`/`video_last_timestamp_seconds` matching **to 15 decimal
places** across copies. This makes timestamp closeness an extremely reliable (not just
heuristic) signal for "this is the same real face across copies" -- confirmed further by one
copy (video 5167) carrying a real declared name ("Emily Wilson") on a span the other 4 copies had
left as `.ignore`, exactly the "don't lose an assigned face" case that motivated this work.

**Fix, in `merge_duplicate_videofiles.py`**: every duplicate-content group is now resolved
uniformly (the old "safe" vs. "unresolved" split is gone -- it's strictly a special case of the
same general algorithm). For each group: pick a primary the same way as before, then for each
other copy, match its `Face` rows against the primary's CURRENT `Face` rows via optimal bipartite
assignment (`scipy.linear_sum_assignment`) on timestamp closeness (cost = |first_a-first_b| +
|last_a-last_b|, ~0.5s tolerance -- generous given the real gap is ~0), with a cosine-similarity
floor on the embeddings (>=0.5) as a safety veto against two different real people who happen to
overlap in time within tolerance. A face is never force-matched: `linear_sum_assignment` finds the
single best overall pairing, but any pair whose cost exceeds tolerance (or fails the embedding
floor) is rejected afterward -- the same "optimal assignment, then filter" pattern
`face_extract_encode.py` already uses for reconciling existing vs. freshly-detected image faces.

For each matched pair, the **survivor** (kept; the loser is deleted via `Face.delete()`, cleaning
up its thumbnail) is chosen by the same preference this project already uses for the equivalent
same-image duplicate-face case (`dedupe_overlapping_faces.py`): validated > has a real label > has
`kps` > has `det_score` > lowest id -- **refined here**: the existing preference only checked
`declared_name != BLANK_FACE_NAME`, which would have let `.ignore` tie with a real name (`.ignore`
also isn't the blank sentinel); fixed to check `declared_name not in settings.IGNORED_NAMES`
instead, so a genuine person name always outranks a mere `.ignore`/`.realignore` -- confirmed this
mattered directly against the real Emily Wilson case. Any face **not** matched to anything on the
other side -- a detection only one copy's extraction run happened to find -- is never discarded,
only transferred onto the primary.

**Testing**: a new pure-function unit test class (`MatchDuplicateVideoFacesTests`, no DB) covering
close-timestamp matches, too-far-apart rejections, missing-timestamp faces never matching (can't
be confidently matched, so must stay separate), the embedding floor rejecting a close-timestamp
but dissimilar pair, optimal assignment picking the objectively correct pairing across a 2x2
matrix rather than a greedy first-match, and the `_survivor_key` ordering (validated > real label
over `.ignore` > kps > det_score > lowest id) tested individually. The old
`test_merge_leaves_both_processed_duplicates_unresolved` test (no longer true) was replaced with
tests confirming: unmatched faces from a both-processed group both survive (transferred, not
discarded); a matched pair correctly keeps the labeled survivor over the `.ignore` copy; faces at
clearly different timestamps are correctly kept as distinct. Full `filepopulator` (141/141) and
`face_manager` (138/138) fast suites passing.

**Validated against real production data before running for real** -- per this project's own
established empirical-validation discipline. `--dry-run` against the real 809 groups: 4,120
matched pairs, 1,683 faces transferred (kept as distinct), 934 duplicate `VideoFile` rows to
delete. Spot-checked two real groups by pulling actual thumbnail files (via `docker exec ... |
base64`, since `docker cp` writes through a filesystem view this session's sandboxed shell can't
see -- the same workaround this file has already noted elsewhere): the Emily Wilson match, and a
second, previously-unchecked 2-copy group. In every case the matched pair's thumbnail files came
back **byte-identical** (same file size, same visual content) -- about as strong a confirmation as
visual inspection can give, since it proves the two `Face` rows really do trace back to the exact
same decoded frame. One spot-checked pair turned out to be pre-existing detector false positives
(a hand, a doll's face) -- not something this change causes or fixes, but correctly deduped to one
copy rather than doubled, which is still the right outcome.

**Run for real against production 2026-09-22**: exactly matched the dry-run (4,120 duplicate
`Face` rows deleted, 1,683 transferred, 934 duplicate `VideoFile` rows deleted). Verified
afterward: a follow-up `--dry-run` finds 0 remaining groups; `manage.py check` clean; the Emily
Wilson face (1119802) confirmed still attached to its group's primary video (1006) with its real
declared name intact, and the duplicate video (5167) confirmed gone. This closes out the
809-group backlog item above -- the only remaining related open item is the already-noted
`picasa_api` restart to arm ingestion-time prevention for newly-ingested duplicates, still
deferred past the in-progress `backfill_det_score --all-faces` run.

**Process note**: built and tested on `backend_upgrade` per this file's own working-convention
rule, then merged into `master` (a real `git merge`, not an exploratory edit) to let `picasa_api`
pick up the code for the production dry-run/real-run -- confirmed before merging that `master`'s
pre-existing content for both changed files was byte-identical to `backend_upgrade`'s pre-edit
content (the merge conflict `git merge` reported was purely a merge-base bookkeeping artifact from
this project's dual-branch-parity workflow, not a real divergence), and that master's separate,
unrelated uncommitted local changes (`api/views.py`, `scratch_reclassify_magnets.py`) were left
untouched throughout.

## IN PROGRESS (2026-10-29): video-face geometry bug found, fixed going forward, remediation underway

Real investigation, triggered by validating the kps-wipe restore (see the "video-face kps wiped"
incident elsewhere in this session's history -- Monday 10/26 one-off, restored from the 2026-10-25
backup for 52,286 of 52,549 wiped faces). While verifying re-encode consistency, found a small but
real population of video faces whose box/kps don't actually bound a real face at all (confirmed
visually: a correctly-matching stored thumbnail showing mostly blank wall, not a face).

**Root cause, confirmed via direct testing**: `_redetect_in_crop()` (video_face_pipeline.py) always
returned its single best candidate from a padded crop around the track's existing box, even a
low-confidence spurious one on background content, whenever that crop (built around a possibly-
already-wrong upstream box) didn't actually contain the tracked face -- no confidence floor existed
to tell "found the real face" apart from "found nothing real here." Feeding the function a
genuinely correct box for a known-bad face reproduced a clean, confident result, proving the
function itself works -- the bug was having no way to say "I don't actually know."

**Fixed going forward** (commit `499d33b`): `REDETECT_MIN_SCORE=0.5` floor on `_redetect_in_crop()`,
plus a new `_redetect_full_frame_nearest()` fallback that re-searches the WHOLE frame (not the
possibly-wrong crop) and picks whichever confident candidate is nearest the original box -- not
simply the most confident face in frame, since another person may be present.

**Scope quantified via `audit_video_face_geometry`** (commit `286f3b5`, read-only, runs detection
directly on each face's saved thumbnail -- no video decode needed): ~16.6% of video faces flagged
(5000 checked, 816 flagged) -- higher than an early small-sample estimate (~3%) suggested, so the
real scope is meaningfully broader than first thought.

**Remediation**: `remediate_video_face_geometry` (commits `6c3dff4`, `61f1a6b`) combines triage+fix
in one pass -- for a flagged face, `locate_confident_face_near_timestamp()` (new function,
video_face_pipeline.py) searches a window of real frames around the face's own stored timestamp
(closest first, using the lightweight det_model for the broad search -- det10g proved too slow for
the many-frame scan an unresolved case requires) for a confident, correctly-positioned detection.
If found: box/kps/det_score/thumbnail/timestamp updated AND face_encoding_512 recomputed from that
one now-confirmed-good frame directly (per the user's explicit call -- simpler than reconstructing
the original multi-frame trimmed-centroid average, which isn't stored anywhere). If nothing
confident turns up anywhere in the window: left completely untouched and reported, never guessed
at or deleted (per the user's explicit call -- "flag for later"). Has a PER_FACE_TIMEOUT_SECONDS=60
SIGALRM safety net (this project's own established pattern, given its repeated real history of
video/image decode hangs under contention) -- added after an early dry-run attempt sat for 13+
minutes with zero progress and no way to tell slow-from-contention apart from genuinely stuck.

**Status at this note**: validated directly against the two originally-found bad faces (1096339,
1114323) -- both resolve cleanly to confident, correctly-centered crops. A 200-face dry-run is
in progress to confirm real-world throughput before committing to the full ~8,750-face-estimated
population (16.6% x ~52.7k). The user also had me reduce the concurrently-running gallery-targeted
`backfill_verified_kps` from 3 shards to 2 (`--total-shards=2`, re-sharded cleanly, no coverage gap)
to free CPU for this work. **Next step when resuming**: check the dry-run's real throughput/
fixed-unresolved-timeout breakdown, then launch the real (non-dry-run) run against the full
population if throughput is workable.

## Real incident (2026-10-29): this session's own working directory had silently diverged from the
real backend_upgrade branch tip, losing visibility into substantial already-merged work

While attempting to merge a routine test-file-split branch into master, a conflict on `api/tests.py`
revealed that `django_picasa_dev`'s working directory (used as "the" backend_upgrade checkout for
the back half of this very long session) had been checked out to a stale commit (`499d33b`) for an
unknown reason, while the REAL `backend_upgrade` branch tip (same shared git repo -- `django_picasa`
and `django_picasa_dev` are git worktrees, not separate clones) had moved far ahead via substantial
earlier work from this same session (throttle fixes, an LVFace backfill supervisor with memory/
sharding tuning, etc. -- confirmed via matching Claude-Session ids on the master-side commits, not
another concurrent agent). Everything built in the resumed portion of this session (today's
redetect fix, audit/remediation commands, 3 test-file splits) was therefore sitting on a divergent
branch missing that earlier work, not extending it.

**Resolved cleanly, nothing lost**: merged master's current state into `backend_upgrade`
(`d60f9d1`), resolved the one real conflict (`api/tests.py`, both sides had added content -- took
master's full content and redid the test-file split against the correct, complete source), verified
with a full combined test run (892 tests, only the already-known-flaky test failing), then merged
back into master cleanly.

**Lesson for future sessions working in this environment**: when resuming a long-running session
(especially across a context-compaction boundary), don't assume a working directory's current HEAD
is the real, current tip of its branch just because it was correct earlier in the same session --
verify (`git log -1 <branch>` vs the working directory's own HEAD) before building on it,
especially before a merge into master. A merge conflict is the actual safety net here (it's what
caught this) -- the real risk is a conflict that LOOKS clean (auto-resolves with no visible warning)
when one side is simply missing content the other has, which is exactly what almost happened with
`face_manager/tests.py`'s own merge here (it went through silently; only a closer audit confirmed
the content was already identical between both sides, not that it got silently lost).

## IN PROGRESS (2026-10-30): pgvector/halfvec embedding-storage migration -- phases 1-3 done and
deployed, phase 4 (backfill existing rows) running now, nothing reads the new columns yet

**Why**: float32->float16 storage for the 4 embedding fields (`face_encoding_512`/
`face_encoding_lvface_{b,s,l}`), to roughly halve their storage footprint. Empirically validated
BEFORE any implementation (not assumed): real cosine-similarity drift from float16 rounding is
~1e-5 mean, ~7e-5 max even in the classification-relevant 0.3-0.7 similarity band -- three orders
of magnitude below this project's tightest real threshold margin (`CANDIDATE_MARGIN_FLOOR=0.03`).
Full phased plan (additive -> dual-write -> backfill -> verify -> cutover reads one subsystem at a
time -> only THEN, after a bake-in period and a fresh backup, drop the old float32 columns) was
agreed with the user up front specifically so "we don't want to lose data" is true at every single
step, not just the end state.

**Real infra work needed before any schema change, found via a real spike (not assumed)**:
- `pgvector` v0.8.0 built from source into both `dockerize/Dockerfile_postgres` (prod) and a
  disposable `postgres:17.5-alpine`-based image for `db_picasa_dev` (rebuilt onto it 2026-10-29,
  matching prod's real PG version for the first time -- it had drifted to plain `postgres:16-alpine`
  previously, with no committed Dockerfile backing it at all). `with_llvm=no` skips an unrelated
  optional JIT-bytecode build step that fails on an alpine clang version mismatch -- not needed for
  the extension to function.
- Exact-equality ORM lookups (`filter(field=value)`, `~Q(...)`) work correctly against pgvector's
  `HalfVectorField` -- confirmed directly, so all 8 real `NON_DETECTED_FACE_ENCODING` sentinel-
  equality call sites work unmodified. Per-element index lookups (Django's ArrayField `__0`
  transform) do NOT work (`FieldError: Unsupported lookup '0'`, a clean error, not silent
  corruption) -- `cleanup_chronically_unmatched_faces.py`'s `face_encoding_512__0=...` check still
  needs a small rewrite (full-vector equality instead of first-element) before it can ever be cut
  over to the halfvec column; not yet done, not urgent since nothing reads halfvec yet.
- **Backup/restore compatibility, a real and non-obvious gap**: `pg_dump`/`pg_restore` requires the
  TARGET Postgres to have the `vector` extension's shared library present, not just the source --
  confirmed by actually reproducing the failure (restoring into a vanilla `postgres:17.5-alpine`
  cascades through 7 errors, though `pg_restore`'s own exit code IS already nonzero, so this
  project's existing row-count-based backup-verification test (not the exit code, which it
  deliberately ignores for an unrelated reason) would have caught it). Fixed two ways: (1)
  `postgres_bak.sh` now writes a `REQUIRED_EXTENSIONS.txt` manifest into every backup (queried live
  from the DB, not guessed) so a human/script knows what's needed before attempting a restore, and
  (2) `CREATE EXTENSION vector` moved entirely OUT of Django's migration tracking into
  `dockerize/postgres_init_vector.sql`, run automatically as superuser via the official postgres
  image's own `/docker-entrypoint-initdb.d/*.sql` convention on a FRESH data directory init
  (covers a brand-new container AND a disaster-recovery restore, which also starts from a fresh
  data directory, with zero manual steps). **This had to target `template1`, not the app's own
  database** -- found via a second real failure, not assumed: Django's test runner creates a
  brand-new `test_picasa` database on every run, which does NOT go through
  `/docker-entrypoint-initdb.d/` at all (only fires once, on the whole cluster's first-ever init);
  Postgres clones every new database from `template1` by default, so installing the extension
  there once makes it automatically present in every future database in the cluster, test or
  otherwise.
  - **Why it's NOT a Django migration operation at all** (not even a `VectorExtension()` op):
    a REAL first deploy of this hit `permission denied to create extension` under this project's
    own deliberately-non-superuser app DB role (`benjamin`) -- rolled back the WHOLE migration
    (Postgres DDL is transactional) even though every other operation needed no special privilege.
    Not fixable by granting that one migration elevated privilege -- Django always runs a
    migration as whatever role it's configured to connect as, no per-operation override. Had to
    manually run migration 0020's exact SQL (via `sqlmigrate`, not hand-written, so there's no gap
    between "what migrate would have done" and "what was actually done") connected as the real
    `postgres` superuser, then `--fake`-apply the migration in Django's own bookkeeping.
- `git`'s `safe.directory` needed adding to `Dockerfile_picasa` for an UNRELATED reason that
  surfaced mid-session (the backup-script git-checkout-snapshot feature, see below) -- confirmed
  directly ("detected dubious ownership") since the container runs as root over a host-owned bind
  mount.

**Schema (additive, migration `face_manager.0020`)**: 4 new nullable `HalfVectorField(dimensions=
512)` columns -- `face_encoding_512_hv`/`face_encoding_lvface_{b,s,l}_hv`. Deployed to prod,
`db_picasa_dev`, and backend_upgrade.

**Dual-write (commit `f1f2de8`/merged)**: every real write site now goes through one new shared
`Face.set_embedding(field_name, value)` helper (sets both the float32 field and its `_hv` mirror
together, accepts `None`/the sentinel values/a raw numpy array) instead of a bare attribute
assignment -- so the two columns can never silently drift apart by some call site forgetting the
mirror. Updated: `face_extract_encode.py` (the main live image pipeline -- most call sites),
`video_face_pipeline.py` (main live video pipeline), `models.py`'s two encoding-clearing functions
(clearing to None clears both), and 4 management commands (`backfill_verified_kps`,
`backfill_lvface_targeted`, `redetect_sar_affected_videos`, `improve_video_face_thumbnails`,
`remediate_video_face_geometry`). Each site using a restricted `update_fields` save also needed the
matching `_hv` field name added to that list, or the write would silently never persist.
Deliberately NOT touched: `face_manager/scripts.py` (dead code, references the already-removed
legacy 128-d `face_encoding` field) and `management/commands/deprecated/inception_features.py`
(deprecated).

**Confirmed actually live in production, not just merged**: `picasa_api`'s gunicorn+celery were
restarted 2026-10-30 (see below) specifically so the already-running long-lived Celery workers
would pick up the dual-write code -- confirmed via a direct count (237 faces dual-written within
minutes of the restart). The 3 long-running foreground jobs active at the time (2x
`backfill_verified_kps` gallery shards, `remediate_video_face_geometry`) were ALSO killed and
relaunched with identical arguments specifically to pick up dual-write -- they're separate
`docker exec -d` processes holding old in-memory code, unaffected by editing files on disk or by
the gunicorn/celery restart. Per the user's own explicit call: skipping this relaunch would have
meant a SECOND later backfill pass just for whatever these jobs wrote in the gap.

**Backfill (phase 4, commit `dc6768b`/merged, `backfill_halfvec_mirrors` management command) --
IN PROGRESS as of this writing.** Pure copy of the already-stored float32 value into the matching
`_hv` column for every row written before dual-write existed -- no decode, no model inference.
Processes all 4 fields per face in one combined query/update pass (a face can need more than one
backfilled at once), not 4 separate full-table scans. Real scope measured against production right
before launch: 423,601 faces needed `face_encoding_512_hv`, 191,108 needed
`face_encoding_lvface_b_hv`, 30,155 each for `_s_hv`/`_l_hv`. Dry-run timing (20k candidates, 62s)
projected ~22 minutes for the full run; running concurrently with the other 3 heavy jobs is slowing
that down for real (200,000/423,601 processed after ~17 CPU-minutes, slower than the dry-run's
clean-contention rate) -- expected, not a bug, same CPU-contention story as everything else running
concurrently this session. **Check `/tmp/backfill_halfvec_mirrors.log` inside `picasa_api` for
`EXIT:` to see if it's finished; it logs a checkpoint every 50,000 candidates.**

**Explicitly NOT done yet (phases 5-8)**: verification against the real backfilled data (round-trip
+ row-count parity), read-side cutover one subsystem at a time (`assign_faces.py` first, the most
sensitive), a bake-in period, and -- only after a fresh backup -- dropping the old float32 columns
to actually reclaim storage. Nothing currently reads any `_hv` column; this is all still additive
storage, zero behavior change so far.

**Known gap, not yet addressed**: LVFace-S/L (`face_encoding_lvface_s/l`) are stuck at a flat
3.8% of all 800,897 faces -- nothing currently running populates them (only a one-off 2026-10-26
investigation backfill ever touched them; the live pipeline and the gallery-targeted command both
only ever write LVFace-B). Not blocking anything (S/L are investigation-only, not wired into any
live classification gate), but worth remembering if S/L ever becomes load-bearing.

## DONE (2026-10-30): heartbeat-alert "clear it" feature, plus two real incidents found/fixed
while deploying it

**Feature**: `ApplicationErrorViewSet.dismiss()` (`/api/application_errors/{id}/dismiss/`) now
accepts an opt-in `clear_heartbeat` body param (any truthy value). New `ApplicationError.
related_heartbeat_task_name` field (set ONLY by `common.tasks.check_task_heartbeats`, via a new
optional `log_error(..., related_heartbeat_task_name=...)` kwarg) gives dismiss() a structured link
back to the specific `TaskHeartbeat` to clear, instead of parsing the free-text message -- NULL
(and the flag silently a no-op) for every other kind of `ApplicationError`. Plain dismiss NEVER
implicitly clears a heartbeat -- conflating "acknowledged" with "actually finished" would teach the
watchdog to stop watching if a human habitually dismisses without checking first (e.g. via `celery
inspect active`). Meant to be wired into a settings-page toggle, not a default action. Full
contract (list shape, dismiss body/response) was written up directly for the user to build the
frontend against. **Verified working end-to-end for real**: temporarily simulated a stuck heartbeat
to generate a fresh alert row (confirming `related_heartbeat_task_name` populates correctly),
restored the real heartbeat state immediately after, then the user dismissed that test row with the
toggle through the actual app -- confirmed both halves fired (`dismissed=True` and the
`TaskHeartbeat.last_completed_at` updated in the same instant).

**Real incident this surfaced, found when the user asked "did it go through"**: `ApplicationError`
id 17 -- the ORIGINAL stale `assign_faces.weekly_full` alert from 2026-10-26 that motivated this
whole feature -- predates the fix (created hours before the backend change was even committed) and
will NEVER get `related_heartbeat_task_name` populated retroactively. Not a bug; just old. The real
underlying dangling heartbeat (a run that started 2026-10-26 and was killed mid-flight by some
earlier restart, never recording completion -- confirmed via `celery inspect active` showing zero
active tasks at the time) was resolved directly via `record_heartbeat_done()` once nothing was
confirmed running.

**Second real incident, found via an independent review while deploying this**: the gunicorn
graceful-reload (`kill -HUP <master_pid>`) used to deploy the fix left ONE stale worker (PID 105,
running code from the container's original boot the day before) alive alongside the 4 fresh
workers -- a graceful reload didn't fully retire it, and it didn't even respond to a plain
`SIGTERM` (needed `SIGKILL`). **Lesson for future deploys in this environment**: a gunicorn HUP
reload is not guaranteed complete -- always verify with `ps aux` that every surviving worker's
start time is actually after the reload, don't just trust that the signal was sent. A full
`docker compose up -d --force-recreate picasa` is the more certain (but more disruptive -- kills
the 3 long-running foreground jobs too) alternative; the lighter HUP+verify approach was chosen
here specifically to avoid that disruption, and the leftover case just needed one extra manual
`kill -KILL` once spotted.

**Also while here**: celery beat + worker were separately restarted (clean `SIGTERM` warm
shutdown, waited for the one in-flight task to finish, then relaunched with the exact same
commands from `startup.sh`) -- same reasoning, needed to pick up the dual-write code above without
a full container recreate.

## DONE (2026-10-31): video-face-pipeline code consolidation, a real HDR dispatch bug fix, and new
geometry-trust fallback tiers for backfill_verified_kps -- plus a real production-config correction
(host CPU upgrade) made mid-session

**Code audit + consolidation**: the open/read/close/cv2.imdecode sequence for a Face's stored
thumbnail was independently copy-pasted across 7 management commands (`audit_video_face_geometry`,
`backfill_video_det_score`, `backfill_video_thumbnail_timestamps`, `scan_video_thumbnail_mismatches`,
`scan_video_thumbnail_quality`, `reset_bad_video_thumbnails`, `remediate_video_face_geometry`) -- 2
of them (`backfill_video_thumbnail_timestamps`, `reset_bad_video_thumbnails`) never even guarded
the open/read call, so a single face with a missing thumbnail file would have crashed the entire
command (previously had **zero test coverage** -- a real gap closed the same day). Consolidated
into one shared `decode_face_thumbnail()` in `video_face_pipeline.py`; `_mean_abs_pixel_diff`
duplicates removed the same way. New tests: `DecodeFaceThumbnailTests` (the shared helper directly)
plus real regression tests for both previously-unguarded commands.

**Real bug found and fixed in `remediate_video_face_geometry.py`'s "already ok" path**:
`extract_frame_near_timestamp()` dispatches HDR-tagged sources (`color_transfer='arib-std-b67'`/
`smpte2084`) to its ffmpeg-subprocess variant, which needs `width`/`height` explicitly -- this
command called it without them, crashing with `TypeError('NoneType * NoneType')` for every single
HDR-sourced "already ok" face, silently swallowed by a bare `except`. This is why LVFace coverage
for "already ok" video faces was stuck at 0 despite the command appearing to run successfully --
confirmed directly via full traceback, fixed by passing `width=width, height=height` through.
Also found and fixed along the way: this codebase loads `video_face_pipeline` under **two separate
module identities** (bare top-level `video_face_pipeline` vs `face_manager.video_face_pipeline` --
same file, two distinct `sys.modules` entries with independent globals) -- a test patching the
wrong one silently has no effect on the real dispatch path; must patch the bare one, matching
`remediate_video_face_geometry.py`'s own `from video_face_pipeline import ...` style.

**`remediate_video_face_geometry.py` now skips faces already settled by a previous run.** This
command has been killed and relaunched many times across real deploys -- without a skip, every
restart re-walked the ENTIRE population from scratch, silently re-overwriting a previously-FIXED
face's box/kps/thumbnail/embedding on every restart. Fixed with a simple existing-column filter
(`face_encoding_lvface_b__isnull=True` by default, `--recheck-all` to force a full re-walk) --
**deliberately NOT a new DB field/migration** (an earlier attempt at that was presented and
reverted before being built, per the user's own "should be simple to just filter against faces
that already have LVFace" correction -- see this file's own feedback-memory note on presenting a
plan before implementing a schema change). Also simplified the (empirically 0-occurrence --
0/52,806 video faces checked lacked a timestamp) missing-timestamp guard to a single `log_error()`
call instead of tracking it as a first-class outcome, per explicit direction to trim that branch
down.

**New reusable command, `reclassify_candidates.py`, replacing one-off reclassification scratch
scripts going forward.** Re-evaluates a person's currently-proposed candidates under either the
real insightface pipeline (`classify_unassigned()`, unmodified) or a direct LVFace-B cosine-
similarity check -- `--person-ids`/`--encoding`/`--threshold` are all parameters, not hardcoded, so
this replaces `scratch_reclassify_magnets.py`'s shape for any future person set or threshold.

**LVFace-B threshold found empirically: 0.30, and -- unlike insightface -- no gallery-size
bucketing needed at all.** Real validation against 152 galleries (30 to 16,653 faces each, leave-
one-out positive pairs vs. confirmed-`.ignore` negative pairs): TPR ~97%, FPR <0.4%, held
consistent across every size bucket tested from smallest to largest. Applied for real to the 4
people the gallery-targeted `backfill_verified_kps` shards had just finished covering (Gwendolyn
Lewis, Leslie Williams, Nathaniel Lewis, Sterling Bradshaw) -- **2,534 proposed candidates reverted
to `.ignore`, 958 kept.** Leslie Williams alone: 2,073 -> 503 proposed (a ~76% drop, though note
the apparent "99.5% revert" figure from the earlier threshold-sweep investigation was relative to
only the subset that already had LVFace-B at the time -- not a discrepancy, just two different
denominators; see the full investigation below for how this was root-caused).

**Two new geometry-trust fallback tiers added to `backfill_verified_kps.py`, empirically validated
before building.** For a face whose STORED embedding doesn't match a fresh redetection well enough
to clear the existing `GRAY_ZONE_SIM` gate, a confident and UNAMBIGUOUS box match is still real
evidence the box/kps themselves are correct -- identity is explicitly NOT judged by either new
tier, that stays gated separately by whichever classification pass reads the resulting embedding
later (e.g. `reclassify_candidates --encoding=lvface_b`). Both tiers refuse to guess between
competing candidates, per the user's own explicit safety call ("if there's only one high overlap,
yes... if there's a few, look at it again later"):
- `iou_override` (`IOU_OVERRIDE_THRESH=0.5`): the whole-image detection's box clears this against
  the stored box, AND no other detection in the image also clears it against that same box.
- `crop_redetect` (`CROP_REDETECT_PAD_PCT=0.6`, `CROP_REDETECT_MIN_SCORE=0.5`, same shape
  `video_face_pipeline.py`'s own `_redetect_in_crop()` already uses): for a face with NO
  whole-image match at all, a cheap crop-based redetection around the stored box gets a second,
  cheap chance -- and structurally CANNOT match a detection far away in the image the way a
  whole-image search could (a real, confirmed failure mode of the whole-image-only approach: one
  investigated face's "best match" under pure whole-image IOU was a completely different, much
  older person elsewhere in the same photo).
  Real validation against 301 production candidate faces (Leslie Williams' then-remaining gap,
  excluding the already-capped crowd/panorama images): whole-image IOU>=0.5 recovered 254/301 with
  **zero ambiguous cases found**; crop-redetect recovered 15 more of the remainder, flagged 3 as
  genuinely ambiguous (left untouched), and correctly found nothing for the other ~30 -- visually
  confirmed via real image crops: mostly pure background/non-face content (walls, plants, gravel,
  wood grain, fabric, a literal bird), a few genuinely hard partial faces (profile shots, one face
  buried in sand with sunglasses) that are real people but not a match. The investigation that led
  here is worth remembering for its own sake: several rounds of "maybe lower the bar more" /
  "maybe mirror the pyramid detector" / "maybe small faces explain it" were each tested empirically
  and found NOT to hold (size correlation with low-IOU: r=0.134, essentially none; the command
  already uses the full `PyramidalDetector`, nothing to "mirror") before landing on the real
  answer (crop-based redetection, cheap and structurally safer than widening the whole-image
  search).

**A face where BOTH detection attempts come back genuinely empty now gets the same `-999` sentinel
`face_encoding_512` already uses for "no match."** Previously such a face's LVFace fields stayed
NULL forever, meaning every future run re-examined it from scratch at the same real cost (whole-
image pass + crop fallback) indefinitely. `_mark_no_face_found()` sets the sentinel (never kps --
there's no equivalent "no kps" sentinel in this codebase, and NULL already means that correctly)
only for the confirmed-empty case (`crop_redetect_empty`), deliberately NOT for the ambiguous case
(a real face likely IS there, just unclear which candidate -- marking that "confirmed nothing"
would be actively wrong). The resumability "already_done" check was extended to recognize a
sentinel-marked face as done too, via a new `_face_is_done()` helper, closing the loop.

**Real-world result applying all of the above to Leslie Williams specifically**: her image-side
LVFace-B gap went from ~494 missing (at the start of this investigation) down to a small remainder
of genuinely-hard/no-face cases, via (1) loosening `--max-faces-per-image`/`--max-image-pixels`
(NOT `--max-aspect-ratio`, which guards a real, confirmed-unrecoverable `app.get()` hang that no
timeout can interrupt) now that host CPU allows it, (2) the two new fallback tiers, (3) the
sentinel marking for the genuinely-empty remainder. A single real run: 1,732 images, 6,498 new
LVFace embeddings, of which 539 via `iou_override` and 13 via `crop_redetect` -- real recovery the
old logic would have just left blank forever.

**Real operational incident mid-session, not a code bug**: running Leslie's `backfill_verified_kps`
re-run concurrently with the already-restarted `remediate_video_face_geometry` caused SEVERE CPU
starvation for the video job (host load average 56-62, confirmed via a direct before/after CPU-
time delta measurement that it was making near-zero net progress for over an hour despite being
alive and not crashed) -- not a bug, just two genuinely heavy jobs sharing one host. **Resolved by
the user physically adding a CPU to the host mid-session** -- both jobs were gracefully stopped
(`SIGTERM`, fully resumable, no data loss -- both write per-face with immediate commits, nothing
held only in memory) before the shutdown, then restarted after the upgrade. `nproc` still reports
24 immediately post-reboot; worth rechecking once the upgrade is confirmed fully recognized by the
OS if contention reappears.

**Status at session end**: both `remediate_video_face_geometry` (no args) and Leslie's
`backfill_verified_kps --person-ids=1436 --lvface-sizes=B --max-faces-per-image=710
--max-image-pixels=25000000 --max-aspect-ratio=2.5` are running again post-restart, making real
progress (image missing count 60->57, video missing count 93->88 within the first few minutes).
Both commands are fully resumable -- safe to kill/relaunch any time, no special cleanup needed.
**Not yet done**: the same broadened-cap + new-tier approach hasn't been applied to the other
known "magnet" people (David Redd, Emma, Elder Tim Call, Luca Wilson) or to the general/unrestricted
population yet -- only Leslie has been specifically targeted so far. The overall unrestricted
`backfill_verified_kps` population (180,496 trigger images, vs. the ~37k the person-id-restricted
shards covered) and the full video `remediate_video_face_geometry` population (53,176 faces, most
still unprocessed) both remain large, multi-day backlogs regardless of today's targeted work on
Leslie specifically.

## IN PROGRESS (2026-11-03): session status snapshot -- WIP backfill_verified_kps edit, three
concurrent backfills, pgvector phase 4 complete, PhotoVerify 429 investigation, open threads

Written mid-session specifically to survive a context clear -- several things below exist only as
running processes/uncommitted edits right now, not yet captured anywhere durable.

**Host CPU upgrade (2026-10-31) confirmed fully recognized**: `nproc` now reports **28** (up from
24) -- the earlier "worth rechecking" note is resolved.

**`backfill_verified_kps.py` -- a live, uncommitted WIP edit, intentionally left alone this
session (explicitly asked not to touch it).** Currently exists only via an "Automated backup
commit" (`b72fc3d` on `master` -- there's apparently a periodic mechanism that auto-commits
uncommitted working-tree changes; worth knowing this exists next time something shows up that
nobody remembers writing). Not yet reviewed for merge, not synced to `backend_upgrade`, not run
through the test suite.

The edit: `base_trigger_filter` changed from `dict(face_encoding_512__isnull=False,
source_image_file__isnull=False)` to `dict(source_image_file__isnull=False, kps__isnull=True)` --
drops the old requirement that a face already have a real stored insightface embedding before its
image enters the trigger population, switching the trigger to "any face still missing kps."
Verified (read-only, not modified) that this is sound: `.exclude(face_encoding_512=sentinel)`
still runs after it, and Django's ORM compiles that exclude with an automatic `IS NOT NULL` guard
(confirmed via inspecting the real compiled SQL) -- so a NULL-encoded `.ignore` face correctly
survives the exclude (gets included) while a sentinel-marked face still gets correctly filtered
out. A debug print (`"Processing index {idx}"`) was also added -- harmless, just verbose.

Real effect: the trigger population goes from a narrow "faces with a real stored encoding" set to
a much broader "any kps-missing face" set -- **412,414** faces match the new broad filter vs.
**180,745** under the old narrow one (both counted live against production 2026-11-03). This is
very likely the actual explanation for the earlier open question ("why do we keep getting ~1732
instead of ~90") -- the OLD filter's `face_encoding_512__isnull=False` requirement is what was
producing that narrower, oddly-stable-looking number; worth revisiting that question once this
edit is finished/tested, since it may already answer itself.

**Three backfill/remediation jobs are running concurrently right now** (load average ~63 on the
now-28-core host -- real, substantial contention, not nothing):
- Two `backfill_verified_kps --lvface-sizes=B --shard-index {0,1} --total-shards 2` processes
  (PIDs 1477107/1479147, started 2026-11-03 ~07:12/07:13). **Running WITHOUT the
  `--max-faces-per-image`/`--max-image-pixels`/`--max-aspect-ratio` safety caps** that were
  established 2026-10-27 specifically to prevent real, confirmed-unrecoverable `app.get()` hangs
  on crowd photos and extreme-aspect-ratio panoramas (see that date's write-up above --
  `--max-aspect-ratio` in particular guards a hang that `PER_IMAGE_TIMEOUT_SECONDS`/SIGALRM
  cannot interrupt, since it's a single uninterruptible C call). This is a real, live risk on the
  now-unrestricted general population (no `--person-ids`, so it's exposed to the whole library,
  not just a curated gallery subset) -- flagging this plainly rather than silently fixing it,
  since I wasn't asked to change anything running right now.
- One `remediate_video_face_geometry` (PID 1788, restarted 2026-11-02 ~22:30, no args).
- **None of these are running via a detached `docker exec -d ... > logfile` the way I'd been
  launching them** -- all three write directly to an attached pty (`/dev/pts/0`/`/dev/pts/1`,
  confirmed via `/proc/<pid>/fd/1`), meaning they were started from an interactive terminal
  session outside of what I have log-tailing access to. **Progress has to be read via direct DB
  queries from here on, not log tailing**, until/unless they're relaunched the detached-with-log
  way again.
- Live counts as of this writing: **412,414** image faces still need kps (the broad population the
  WIP filter now targets); **24,351** video faces still need `face_encoding_lvface_b` (the
  `remediate_video_face_geometry` target population, down sharply from 37,376 reported earlier the
  same session -- real, fast progress on the video side specifically).
- The exact commands last used to launch the single-shard, capped version (documented for
  reference/resumability, NOT what's currently running):
  ```
  docker exec -d picasa_api bash -c "cd /code && python -u manage.py backfill_verified_kps --lvface-sizes=B --max-faces-per-image=710 --max-image-pixels=25000000 --max-aspect-ratio=2.5 > /tmp/backfill_general1.log 2>&1; echo EXIT:\$? >> /tmp/backfill_general1.log"
  docker exec -d picasa_api bash -c "cd /code && python -u manage.py remediate_video_face_geometry > /tmp/remediate_full_run.log 2>&1; echo EXIT:\$? >> /tmp/remediate_full_run.log"
  ```
  **Open TODO, per the user's own observation**: these ad hoc one-off invocations should be
  generalized into something more durable/discoverable -- e.g. a small wrapper script (or even
  just a documented canonical set of flags + a `tmux`/`screen` session convention) rather than
  relying on remembering exact flags and re-typing a long `docker exec -d` line each time a job
  needs resuming after being killed. Not designed or built yet.

**pgvector/halfvec migration -- Phase 4 (backfill) is DONE.** `backfill_halfvec_mirrors` completed
(confirmed via its own log's `EXIT:0` and final tally): 471,291 candidate faces processed --
`face_encoding_512_hv`: 422,787 backfilled, `face_encoding_lvface_b_hv`: 191,120,
`face_encoding_lvface_s_hv`: 30,155, `face_encoding_lvface_l_hv`: 30,135. Verified live: zero
remaining gap for `face_encoding_512`/`_lvface_s`/`_lvface_l` (every row with a real float32 value
now has its halfvec mirror); **554 faces still show a `face_encoding_lvface_b` gap** (real value
present, `_hv` mirror still NULL) -- almost certainly just faces written by the two backfill jobs
above in the window between the halfvec backfill's query snapshot and its completion, since
dual-write (`Face.set_embedding()`) has been confirmed live since 2026-10-30. Small enough to
clean up with a quick re-run of `backfill_halfvec_mirrors` whenever convenient; not urgent.

**Phases 5-8 (verify against real backfilled data, cut over `assign_faces.py`'s reads one
subsystem at a time, bake-in period, drop the old float32 columns only after a fresh backup) are
still NOT started.** Nothing currently reads any `_hv` column -- this remains purely additive
storage with zero behavior change.

**LVFace-B coverage, broken down live (2026-11-03)**: 306,293 / 823,277 faces overall (37.2%) --
image-sourced 277,096 / 769,653 (36.0%), video-sourced 29,262 / 53,624 (54.6%, boosted by
`remediate_video_face_geometry`'s own dedicated LVFace-B write path). kps coverage: image-sourced
357,081 / 769,653 (46.4%), video-sourced 53,394 / 53,624 (**99.6%, essentially complete** -- the
video-side kps backfill is in its final stretch, it's specifically LVFace-B that's still catching
up on video, not kps).

**LVFace-B threshold (0.30, no gallery-size bucketing needed) is already empirically validated**
against 152 real galleries (30-16,653 faces each, see the 2026-10-31 write-up above for the full
TPR/FPR numbers) and already applied for real to 4 people's proposed candidates (Leslie Williams,
Gwendolyn Lewis, Nathaniel Lewis, Sterling Bradshaw) via `reclassify_candidates --encoding=
lvface_b --threshold=0.30`. **What's still a genuinely open decision, not yet made**: how LVFace-B
actually gets integrated into the LIVE `classify_unassigned()`/`assign_faces.py` pipeline once
broader coverage lands -- options not yet weighed against each other: (a) replace insightface's
`face_encoding_512` entirely as the primary classification embedding, (b) run both and require
agreement (the same agreement-gating idea investigated and set aside for the video pipeline back
in the Phase 3 design work, for a different reason there), or (c) use LVFace-B as a secondary
gate/signal alongside insightface's existing margin/det_score gates (the same shape as the
2026-09-21 `DET_SCORE_FLOOR`/`CANDIDATE_MARGIN_FLOOR` work). The 0.30 threshold itself may also be
worth re-validating once coverage is broad rather than concentrated in the handful of
already-targeted galleries, since the 152-gallery validation sample, while real and large, predates
today's much larger general backfill.

**PhotoVerify 429 investigation -- real progress, still open.** Two TEMP diagnostic commits
(`b61d56f`/`9702d61`, `api/views.py`'s `KeyedImageView.get_throttles()`) log every face_array/
face_source request's auth-header state, explicitly marked for removal once root-caused -- still
live in production, still printing on every request (verbose; don't forget to actually remove it
once this is closed out). Findings so far, from real production log data (not assumed):
- The throttle classes' own `get_cache_key()` logic (return `None` for an authenticated request =
  skip the throttle entirely) is confirmed correct and working -- not the bug.
- PhotoVerify's real mobile traffic (`okhttp/4.9.2` user-agent) mostly DOES send a valid Authelia
  bearer token and resolves to `authed=True`: 1,110 of 1,254 sampled `face_array` requests (88.5%)
  had the header and were correctly never throttled.
- **But 144 of 1,254 (11.5%) arrived from the SAME client with NO `Authorization` header at all**
  -- correctly fell back to anonymous, correctly got throttled by `AccessKeyMediaThrottle`'s
  by-design rate limit. Cross-referenced directly against real 429 responses in the access log
  (e.g. ids 960723/1092768 at 2026-11-01 10:21:23) -- confirmed these specific 429'd requests
  really did arrive with `has_auth_header=False`, so the throttle did exactly what it's supposed
  to given what it received.
- **This is intermittent, not a clean old-app-version-vs-new-app-version split** -- a
  header-present request and a header-absent request were logged 29 seconds apart from what looks
  like the same session (15:20:55 present, 15:21:24 absent). Points at a client-side (PhotoVerify
  mobile app) bug where the Authorization header is sometimes dropped on a per-request basis --
  not something fixable from this backend repo, since PhotoVerify's own code isn't visible here.
  Real next step: report this specific finding (intermittent per-request header loss, not a
  blanket missing-header problem) back to whoever owns the PhotoVerify client, since it reframes
  the investigation away from "is the backend throttle broken" (confirmed: no) toward "why does
  the mobile HTTP client sometimes not attach its own auth header."

**Frontend UI idea -- user recalled "we were considering doing another UI thing" but couldn't
remember what.** Searched this repo's git log, CLAUDE.md, and memory files for anything matching;
found no new commits or memory entries since the 2026-10-30 heartbeat-dismiss work that would be a
better match. **Best guess, not confirmed**: the heartbeat-alert dismiss/clear-heartbeat toggle
(`ApplicationErrorViewSet.dismiss()`'s `clear_heartbeat` param, `related_heartbeat_task_name`
field -- see the 2026-10-30 write-up above) was explicitly built "meant to be wired into a
settings-page toggle" on the frontend, and as far as this repo can tell, that frontend work was
never confirmed done. If this isn't it, the real idea is still unrecovered -- worth asking the
user directly next session rather than guessing further.

**"Making the frontend use cookies to get these images"** -- per the user's own description this
session; not independently verified from this backend repo, since if it's a frontend-side change
(PhotoVerify or `dev_facewire`) it would be invisible here regardless of whether it's done,
in-progress, or just proposed. Recorded as told, not confirmed. Plausibly connects to the 429
investigation above (an alternative to bearer-token auth for image/face-chip requests), but that
connection is this document's own inference, not something the user stated directly -- don't treat
it as confirmed either.

**Investigated, validated, NOT built: a cheap (no new ML model) orientation-detection signal using
already-stored face landmarks.** Prompted by face 1296015 (`/lewis_parents/Pictures/2013
pictures/(3) Mar 2013/DSC01659.JPG`) -- visually confirmed genuinely rotated ~90°, but its EXIF
`Orientation` tag is really `1` (no rotation flagged), confirmed via both `exiftool` and PIL's raw
EXIF read directly against the file -- not an ingestion bug. Root cause: the source camera is a
**Sony DSC-W530** (budget 2011-era compact, no orientation sensor) -- all 37 photos in that same
directory share the identical camera/orientation signature, confirming this is a structural,
per-camera metadata gap (the file genuinely has no orientation info to recover), not a parsing
bug.

**The cheap detection signal**: `Face.kps`'s existing 5-point landmarks (point order: left eye,
right eye, nose, left mouth corner, right mouth corner, already computed by the live detector for
every face with zero extra inference) give a free orientation estimate via the eye-to-eye vector's
`atan2(dy, dx)` angle -- 0° ≈ upright, ±90° ≈ rotated one way or the other, 180° ≈ upside-down, and
being signed, the angle also tells you WHICH way, not just whether.

**Validated against real data, not just theorized**: a random 500-face sample (det_score≥0.85)
found 99.4% within 30° of horizontal (normal head-tilt noise), 99th percentile at ~26°, zero
anywhere near 90° or 180° -- a clean gap. The known-bad face 1296015 landed at a clean -93.3° in
that gap. Two more faces (1301748, 1302819), picked and checked at the user's request, landed at
-92.7°/-98.4° and were BOTH visually confirmed as genuinely rotated photos (real screenshots
pulled and inspected, not just trusted on the angle) -- held up even at lower det_score (0.76,
0.63) than the clean validation sample, a good robustness sign.

**Real limits, not glossed over**: only flags images with at least one detected face (fine for
this library's actual content, silent on faceless shots); a single face's angle can be noisy near
a borderline case (someone genuinely tilting their head ~30-40°) -- aggregating/voting across every
face on the same image would be far more robust than trusting one face alone; and this is
**detection only** -- it tells you which images are likely rotated and which direction, but
actually correcting one means re-rotating the stored pixels, regenerating thumbnails, and
transforming every existing box/kps record on that image (and anything downstream assuming
current coordinates) -- a separate, larger piece of work from the audit itself, not scoped or
started.

**Not built**: this is validated as a real, cheap signal (zero new model inference, pure geometry
on data already in the DB) but no audit script/management command exists yet -- would be a
one-time read-only scan over `Face` rows with `kps` populated, flagging/aggregating per-image, no
image decode needed at all. A real ML orientation classifier (4-way CNN) would be more general
(catches faceless photos too) but isn't obviously worth it given how cheaply the landmark-angle
signal already covers this library's dominant case.

## DONE (2026-11-06): rotation-review backend refined -- isProcessed/kps-complete gating, a plain
cw/ccw/180 direction instead of a signed angle, and a self-maintaining re-scan trigger

Follow-up to the rotation-review feature built across the preceding sessions (human-confirm API,
decode-time virtual rotation, the on-demand+scheduled correction tasks -- see the dated write-ups
immediately above). Three real refinements, all deployed to production the same day:

**Audit eligibility gating.** `face_manager/rotation_audit.py`'s `_candidate_images_queryset()`
previously examined any `NOT_SCANNED`/`FLAGGED` image regardless of whether face detection had
actually finished on it -- real production breakdown (270,470 `NOT_SCANNED` images at the time):
52 `isProcessed=False` (detection hasn't run at all), 33,762 had faces but at least one still
missing `kps` (the in-progress kps backfill, not permanent), 62,354 genuinely faceless, 174,302
fully ready. Without gating on this, an image could be judged from only the SUBSET of its faces
that happened to have `kps` already, silently ignoring the rest -- a real, if subtle, correctness
bug, not just a performance concern. Fixed: the candidate query now requires `isProcessed=True`
AND zero faces missing `kps` (`Count(filter=Q(face__kps__isnull=True))==0`) before an image is
ever examined -- the not-yet-ready images are simply never candidates, with no separate "retry
later" bookkeeping needed, since they were never marked scanned in the first place and fall
through naturally once detection/backfill genuinely finishes.

New `ImageFile.reset_rotation_scan_state_for_reprocessing()` -- called alongside `isProcessed=
False` at the two real external call sites that throw out/redo existing faces/kps outside the
rotation pipeline's own control (`cleanup_chronically_unmatched_faces`; `filepopulator/scripts.py`'s
orientation-change-reprocess branch didn't need it, since its own pre-existing fresh-object-reuse
behavior already resets rotation state for free). Deliberately a no-op for `CONFIRMED`/
`DISMISSED_NOT_ROTATED` -- a human decision must never be invalidated by later face-data churn,
and `rotation_correction.py`'s OWN `isProcessed=False` step (applying a confirmed correction) must
never be undone by this.

**Direction string instead of a signed angle.** The confirm endpoint (`RotationReviewBulkAction
View.patch()`) originally took `degrees` (validated against exactly 90/-90/180 via `common.
is_cardinal_rotation()`/`validated_cardinal_rotation()`) -- per the user's explicit "massively
over designed... we only need clockwise, counter clockwise, and 180" pushback, replaced with
`direction: "cw"|"ccw"|"180"` (plus synonyms -- `clockwise`/`counterclockwise`/`counter_clockwise`/
`flip`/`half_turn`/`upside_down`, case/whitespace-insensitive -- see `common.
ROTATION_DIRECTION_TO_DEGREES`/`rotation_direction_to_degrees()`). A human reviewer doesn't think
in signed angles, and a float just reintroduces a cw-vs-ccw sign-convention ambiguity a direction
word sidesteps entirely. The "Rotation Review API" Claude Docs artifact was updated to match.

**Self-maintaining re-scan trigger.** The gating fix above meant every already-`NOT_SCANNED`/
`FLAGGED` row needed a full re-scan under the corrected logic -- originally done via a hand-bumped
`ROTATION_SCAN_LOGIC_VERSION` int (1->2), but per the user's own suggestion ("do we have something
to automatically bump the version if the code changes? Maybe we hash the function"), replaced
entirely with `ImageFile.rotation_scan_logic_hash` (`CharField`, was `rotation_scanned_at_version`,
an `IntegerField`) -- `face_manager.rotation_audit._rotation_scan_logic_hash()` computes
`sha256(inspect.getsource(rotation_audit) + inspect.getsource(rotation_geometry))[:16]`, mirroring
`face_manager/test_face_cache.py`'s own already-established sha256(source)-keyed cache-
invalidation pattern. A row's stored hash mismatching the current one (or `''`, never scanned) is
what makes it eligible, replacing the `<` comparison against a monotonic version number -- nobody
has to remember to bump anything by hand going forward; any edit to either module's evaluation
math OR its gating conditions (exactly what the isProcessed/kps fix above was) changes the hash
automatically. `ROTATION_SCAN_LOGIC_VERSION` was removed entirely. The migration itself (int
column -> char column, `filepopulator.0034`) gave every existing row a free full re-scan as a side
effect, since no old int value can ever match a sha256 hex digest -- no separate manual reset
needed.

**Known, flagged-but-not-built limitation**: this hash-based auto-invalidation is only correct
because the current scan is cheap pure-geometry math on already-stored `kps` (no decode/
inference) -- re-running the WHOLE backlog on every unrelated code edit costs nothing real. A
future ML classifier (`ImageFile.RotationSignalSource.ML_CLASSIFIER`, already planned as a second
signal source) is genuinely expensive and must NOT share this same hash -- see the Open TODOs
index entry (search "the rotation-review ML classifier") for the design note: it'll need its own,
separately-tracked staleness field once actually built.

**Validated and deployed**: full fast suite 1141/1142 (the one failure the already-documented,
independently-reconfirmed-flaky `BackfillVerifiedKpsTests.
test_resuming_with_lvface_enabled_does_not_skip_a_kps_only_face`, unrelated). Built on
`backend_upgrade`, merged cleanly into `master` (no conflicts), migration applied live
(`filepopulator.0034`), then a careful graceful restart that deliberately avoided disturbing the
two long-running `backfill_verified_kps` shards (50,000+ CPU-minutes each, separate `docker exec`
processes, not inside gunicorn/celery): gunicorn reloaded via `kill -HUP` on its master PID
(verified via `ps aux` start times that all 4 workers actually picked up the new code, not just
the signal being sent -- a HUP reload has left a stale worker alive before, see this file's own
2026-10-30 write-up), celery worker/beat given a warm `SIGTERM` (waited for the one in-flight
`face_manager.face_extraction` task to finish before exiting) then relaunched with the exact
commands from `dockerize/startup.sh`. Confirmed live afterward: `manage.py check` clean,
`celery inspect registered` shows all three rotation tasks, a live dry-run against production
correctly computed the hash and evaluated real candidates, and the two backfill shards' CPU time
counters kept climbing uninterrupted throughout. Real queue state at deploy time: 870 `FLAGGED`,
**0 `CONFIRMED`, 0 `DISMISSED_NOT_ROTATED`** -- no human has actually started reviewing yet, so the
full-backlog re-scan this deploy triggers (via the hash reset) has no in-progress review session
to disrupt.
