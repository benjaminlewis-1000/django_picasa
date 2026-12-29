"""Merging one person into another, in one request (dev_facewire AUDIT.md
H3/M9 and plan step 4, 2026-12-28): POST /api/people/<source>/merge/,
POST /api/people/undo_merge/, GET /api/people/<source>/merge_preview/.

The frontend used to do this itself: one assign_face_to_person PATCH per
face, for the first page (2,000) of the source's faces only, each one
un-verifying the face, leaving the source's suggestions behind and the empty
source person on the server for good.

Now, in one transaction:
- every face declared to the source is declared to the target, and keeps
  whether it was verified (its nightly cluster group, which is per person,
  is cleared);
- every suggestion of the source becomes a suggestion of the target, in the
  same slot and still unconfirmed; where the target is already suggested in
  another slot, the earlier slot keeps it with the higher of the two
  weights and the later suggestions move up;
- every recorded "not this person" for the source becomes one for the target,
  except on a face that ends up declared to the target (the face says who it
  is; production has had faces both declared to and ruled out for the same
  person, and a merge shouldn't add more);
- a face the merge leaves declared to the target, or ruling the target out,
  isn't suggested the target (checked on prod 2026-12-29: a face suggesting
  the target and ruling out the source would otherwise end up suggesting
  someone it rules out);
- faces that don't name the source aren't touched, even ones with the same
  oddities (a person suggested twice - 2,493 such faces on prod - and so on);
- the source person is hidden (Person.remove_after) and deleted a day later
  by api.remove_hidden_people. The target keeps their own details (name,
  birthday, gender, highlight photo, classification settings); the source's
  go with them.

The reply carries an undo bundle (api/bulk_faces.py's format, kind 'merge').
Undo brings the source back and restores each face exactly as it was, if it
hasn't changed since (same rules as every other undo). Redo is a fresh merge.
"""
from django.conf import settings
from django.core.cache import cache
from django.db import connection, transaction
from django.db.models import Count, Q
from django.db.utils import OperationalError
from django.utils import timezone

from api import bulk_faces
from api.bulk_faces import N_POSS, POSS, STATE_FIELDS, WEIGHTS
from face_manager import gallery_changes
from face_manager.models import Face, Person

MERGE_KIND = 'merge'


class MergeRefused(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def merge_change(row, source, target):
    """{column: new value} for the columns merging person `source` into
    `target` changes on one face, given its STATE_FIELDS row. Pure; see the
    module docstring for the rules. A face that doesn't name the source at
    all is left alone, whatever else is odd about it."""
    suggestions = [(row[p], row[w]) for p, w in zip(POSS, WEIGHTS)]
    rejected_before = list(row['rejected_fields'] or [])
    source_suggested = any(pid == source for pid, _ in suggestions)
    if not (row['declared_name_id'] == source or source in rejected_before or source_suggested):
        return {}

    after = {}
    declared = row['declared_name_id']
    if declared == source:
        after['declared_name_id'] = target
        after['verification_cluster_group'] = None
        declared = target

    # "Not the source" becomes "not the target" - except on a face that's
    # the target's now: they're the same person, and the face says who it is.
    rejected = []
    for pid in rejected_before:
        pid = target if pid == source else pid
        if pid not in rejected and not (pid == target and declared == target):
            rejected.append(pid)
    if rejected != rejected_before:
        after['rejected_fields'] = rejected

    # The target isn't suggested on a face that's theirs or rules them out.
    target_ruled_out = declared == target or target in rejected
    if source_suggested or (target_ruled_out and any(pid == target for pid, _ in suggestions)):
        kept = []  # [person, weight], in slot order
        for pid, weight in suggestions:
            if pid is None:
                continue
            if pid == source:
                pid = target
            same = next((k for k in kept if k[0] == pid), None)
            if same is not None:
                same[1] = max(same[1], weight)
            else:
                kept.append([pid, weight])
        if target_ruled_out:
            kept = [k for k in kept if k[0] != target]
        for i in range(N_POSS):
            pid, weight = kept[i] if i < len(kept) else (None, 0.0)
            after[POSS[i]] = pid
            after[WEIGHTS[i]] = weight

    return {c: v for c, v in after.items() if v != row[c]}


def _suggestion_q(person_id):
    q = Q()
    for p in POSS:
        q |= Q(**{p: person_id})
    return q


def _face_ids(person_id):
    """Every face that names this person: declared, suggested, or ruled
    out. Three queries, so the first two use their indexes (an OR across
    all of them would scan the whole table)."""
    ids = set(Face.objects.filter(declared_name_id=person_id).values_list('id', flat=True))
    ids.update(Face.objects.filter(_suggestion_q(person_id)).values_list('id', flat=True))
    ids.update(Face.objects.filter(rejected_fields__contains=[person_id]).values_list('id', flat=True))
    return sorted(ids)


def _check_mergeable(person):
    if person.person_name in settings.IGNORED_NAMES:
        raise MergeRefused(f'"{person.person_name}" is a special bucket, not a person, so it can\'t be merged.')
    if person.remove_after is not None:
        # Merged away, or created by an action that was then undone.
        raise MergeRefused(f'"{person.person_name}" was already merged into someone else or removed. '
                           'Reload the page to see the current list of people.', status=409)


def preview(source_id):
    """What merging this person would move: {faces, verified, suggestions,
    rejections}. (Whichever target is picked, the counts are the same.)"""
    declared = Face.objects.filter(declared_name_id=source_id).aggregate(
        faces=Count('id'), verified=Count('id', filter=Q(validated=True)))
    return {
        'faces': declared['faces'],
        'verified': declared['verified'],
        'suggestions': Face.objects.filter(_suggestion_q(source_id)).count(),
        'rejections': Face.objects.filter(rejected_fields__contains=[source_id]).count(),
    }


def _person_json(person):
    return {'id': person.id, 'person_name': person.person_name}


def clear_person_list_cache():
    """The people list is cached for 25s (PersonListView, keys
    'person_list:...'); dropping it lets the frontend re-read the counts
    straight away."""
    try:
        cache.delete_pattern('person_list:*')
    except AttributeError:
        # LocMemCache (under manage.py test) has no delete_pattern.
        for key in list(getattr(cache, '_cache', {})):
            if ':person_list:' in key:
                cache.delete(key.split(':', 2)[2])
    except Exception:
        pass


def _after_commit(person_ids):
    """Once the change is committed: drop the cached people list, and tell
    the classifier both galleries changed."""
    def run():
        gallery_changes.mark(person_ids)
        clear_person_list_cache()
    transaction.on_commit(run)


def merge_people(source_id, target_id, user_pk):
    """Merge person source_id into target_id. Returns the reply body:
    {source, target, faces, verified, suggestions, rejections,
    remove_after, undo_token}. Raises MergeRefused (nothing written) for a
    merge that isn't allowed, bulk_faces.FacesBusy if a face stayed locked
    past bulk_faces.LOCK_TIMEOUT."""
    if source_id == target_id:
        raise MergeRefused("A person can't be merged into themselves.")
    try:
        with transaction.atomic():
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL lock_timeout = '{bulk_faces.LOCK_TIMEOUT}'")
            people = {p.id: p for p in Person.objects.select_for_update()
                      .filter(id__in=[source_id, target_id]).order_by('id')}
            if source_id not in people:
                raise MergeRefused("The person to merge doesn't exist.", status=404)
            if target_id not in people:
                raise MergeRefused("The person to merge into doesn't exist.", status=404)
            source, target = people[source_id], people[target_id]
            _check_mergeable(source)
            _check_mergeable(target)

            rows = bulk_faces._locked_rows(_face_ids(source_id))
            pending, entries = {}, []
            faces = verified = suggestions = rejections = 0
            for face_id, row in rows.items():
                change = merge_change(row, source_id, target_id)
                if row['declared_name_id'] == source_id:
                    faces += 1
                    verified += bool(row['validated'])
                if any(row[p] == source_id for p in POSS):
                    suggestions += 1
                if source_id in (row['rejected_fields'] or []):
                    rejections += 1
                if change:
                    pending[face_id] = change
                    entries.append([face_id, row, change])
            bulk_faces._write_rows(pending)

            source.remove_after = timezone.now() + bulk_faces.HIDDEN_PERSON_KEPT_FOR
            source.save(update_fields=['remove_after'])
            _after_commit([source_id, target_id])
    except OperationalError as e:
        bulk_faces._busy_as_faces_busy(e)

    token = bulk_faces.make_undo_token(
        user_pk, entries, allow_empty=True,
        extra={'kind': MERGE_KIND, 'source': source_id, 'target': target_id},
    )
    return {
        'source': _person_json(source), 'target': _person_json(target),
        'faces': faces, 'verified': verified, 'suggestions': suggestions, 'rejections': rejections,
        'remove_after': source.remove_after.isoformat(), 'undo_token': token,
    }


def undo_merge(bundle):
    """Undo a merge, given its bundle (bulk_faces.read_undo_bundle): bring
    the source back, then restore each face if it hasn't changed since.
    Returns {source, target, applied (a count), skipped: [{id, reason}]}.
    Raises bulk_faces.UndoRefused (nothing written) if the source is gone or
    someone else has taken their name, FacesBusy as for the merge."""
    if bundle.get('kind') != MERGE_KIND:
        raise bulk_faces.UndoRefused("That isn't a merge.")
    source_id, target_id = bundle['source'], bundle['target']
    with transaction.atomic():
        with connection.cursor() as cursor:
            cursor.execute(f"SET LOCAL lock_timeout = '{bulk_faces.LOCK_TIMEOUT}'")
        try:
            source = Person.objects.select_for_update().filter(id=source_id).first()
        except OperationalError as e:
            bulk_faces._busy_as_faces_busy(e)
        if source is None:
            raise bulk_faces.UndoRefused('The merged person has already been removed, so the merge '
                                         "can't be undone.", status=409)
        bulk_faces.unhide_person(source)
        result = bulk_faces.restore_faces([bundle['faces']], 'undo')
        _after_commit([source_id, target_id])
    target = Person.objects.filter(id=target_id).first()
    return {
        'source': _person_json(source),
        'target': _person_json(target) if target else None,
        'applied': len(result['applied']), 'skipped': result['skipped'],
    }


def _without_person(row, person_id):
    """{column: new value} dropping person_id from a face's suggestions
    (later ones move up). Pure."""
    kept = [(row[p], row[w]) for p, w in zip(POSS, WEIGHTS) if row[p] is not None and row[p] != person_id]
    after = {}
    for i in range(N_POSS):
        pid, weight = kept[i] if i < len(kept) else (None, 0.0)
        after[POSS[i]] = pid
        after[WEIGHTS[i]] = weight
    return {c: v for c, v in after.items() if v != row[c]}


def remove_hidden_people(now=None):
    """Delete the people whose Person.remove_after has passed. A stray
    suggestion for one (a classifier run that started before the merge) is
    dropped first, so the foreign key doesn't turn it into a suggestion of
    Unassigned. One with a face declared to them after all is put back in
    the list instead, and reported. Returns (deleted, put_back) name lists."""
    from common.error_log import log_error

    now = now or timezone.now()
    deleted, put_back = [], []
    for person_id in Person.objects.filter(remove_after__lte=now).values_list('id', flat=True):
        with transaction.atomic():
            person = Person.objects.select_for_update().filter(id=person_id, remove_after__lte=now).first()
            if person is None or person.person_name in settings.IGNORED_NAMES:
                continue
            if Face.objects.filter(declared_name_id=person_id).exists():
                person.remove_after = None
                person.save(update_fields=['remove_after'])
                put_back.append(person.person_name)
                continue
            rows = bulk_faces._locked_rows(Face.objects.filter(_suggestion_q(person_id)).values_list('id', flat=True))
            bulk_faces._write_rows({fid: _without_person(row, person_id) for fid, row in rows.items()})
            deleted.append(person.person_name)
            person.delete()
    if put_back:
        log_error('api.remove_hidden_people',
                  f"{len(put_back)} merged-away person(s) had faces assigned to them after the merge, so "
                  f"they weren't deleted and are back in the people list: {', '.join(put_back)}")
    if deleted or put_back:
        clear_person_list_cache()
    return deleted, put_back
