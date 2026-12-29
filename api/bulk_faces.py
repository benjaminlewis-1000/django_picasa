"""Bulk face actions behind PATCH /api/faces/bulk_operation/.

The work is done inside the request, in one transaction, and the reply says
what happened to every face. (Until 2026-12-25 the view only queued the job
for a background thread in the same worker process and replied "submitted":
errors were swallowed, a worker restart lost queued jobs, and a quick undo
could reach the database before the action it was undoing.)

Speed: the rows are locked and read once, then written with plain UPDATEs
grouped by identical change, instead of one Face.get() + full save() per
face. Face.save() only re-checks the box geometry and that the thumbnail
file exists; none of these actions touch either, and there are no signals
or auto_now fields on Face. Measured on the production data (rolled back):
confirming 500 faces went from ~7s to ~0.06s. Writing only the changed
columns also means a bulk action can't overwrite a background job's write
to a column it didn't change.

Every action keeps the rules the old per-face code (bulk_thread) had. A face
the action doesn't apply to comes back under "skipped" with a reason
instead of being passed over silently. A face already in the state the
action produces (flagged twice, removed twice, a retried request) counts as
applied with no change.

The reply lists, for each applied face, the columns that changed: before and
after values.

Undo and redo (2026-12-26, dev_facewire AUDIT.md H1): the view also returns
an undo bundle - every changed face's full review state before the action
and the columns the action changed, signed by the server so the restore
endpoint only ever writes states this module recorded. The browser tab
keeps the bundle in its undo history and sends it back. Undo writes the
"before" values back only on faces whose review state is still exactly
what the action left; redo is the same the other way round. A face that's
changed since in any review column - not only the ones the action changed
- is left alone and reported as skipped, so undo can't, say, send a face
back to Unassigned that the phone app has verified in the meantime.
"""
from datetime import timedelta

from django.conf import settings
from django.core import signing
from django.db import transaction, connection
from django.db.models import F, Q
from django.db.models.expressions import RawSQL
from django.db.utils import OperationalError
from django.utils import timezone

from face_manager.models import Face, Person

OPERATIONS = (
    'close_unassigned', 'close_ignored', 'close_assigned',
    'confirm_proposed', 'verify_face', 'flag_for_review',
)

N_POSS = Face.NUM_POSSIBLE_IDENTITIES
POSS = [f'poss_ident{i}_id' for i in range(1, N_POSS + 1)]
WEIGHTS = [f'weight_{i}' for i in range(1, N_POSS + 1)]

# Every column any of these actions can change - the snapshot taken under
# lock, and the only columns that can appear in a reply's before/after.
STATE_FIELDS = [
    'declared_name_id', 'validated', 'written_to_photo_metadata',
    'verification_cluster_group', 'rejected_fields', 'mobile_review_hidden',
] + POSS + WEIGHTS

# How long a request waits for a row another process has locked (a
# background job saving that face) before giving up with a 503. Background
# jobs hold a face's lock only for one short save.
LOCK_TIMEOUT = '10s'


class FacesBusy(Exception):
    """Another process held a lock on one of the faces past LOCK_TIMEOUT."""


class UndoRefused(Exception):
    """An undo bundle that's expired, been altered, or belongs to someone
    else. `status` is the HTTP status the view replies with."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def _locked_rows(face_ids):
    """Lock these faces for the rest of the current transaction and return
    {id: {column: value}} for STATE_FIELDS. Locks in id order, so two
    requests over overlapping faces can't deadlock each other. Must be
    called inside transaction.atomic(); a lock held elsewhere past
    LOCK_TIMEOUT raises OperationalError (mapped to FacesBusy by
    _busy_as_faces_busy)."""
    with connection.cursor() as cursor:
        cursor.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    return {
        r.pop('id'): r for r in
        Face.objects.select_for_update()
        .filter(id__in=face_ids).order_by('id')
        .values('id', *STATE_FIELDS)
    }


def _busy_as_faces_busy(e):
    # lock_timeout expiring (SQLSTATE 55P03, lock_not_available) is the one
    # OperationalError expected while locking faces.
    if getattr(e.__cause__, 'pgcode', None) == '55P03':
        raise FacesBusy() from e
    raise e


class Sentinels:
    """Ids of the special people the actions route faces to."""

    def __init__(self):
        names = {settings.BLANK_FACE_NAME, '.ignore', '.realignore'}
        found = {}
        for pid, name in Person.objects.filter(person_name__in=names).order_by('id').values_list('id', 'person_name'):
            # Same rule as the old module-level lookups (filter(...)[0]):
            # the lowest id wins if a name somehow exists twice.
            found.setdefault(name, pid)
        self.blank = found[settings.BLANK_FACE_NAME]
        self.ignore = found['.ignore']
        self.realignore = found['.realignore']


# A planned change is a dict {column: change}, where a change is one of:
#   ('set', value)        - write this value
#   ('copy', column)      - write this face's current value of another column
#                           (moving the remaining suggestions up a slot)
#   ('reject', person_id) - add person_id to rejected_fields if it isn't there
# Faces whose planned change is identical are written with one UPDATE.

def _declare(person_id):
    """What Face.associate_person(person_id) writes."""
    change = {
        'declared_name_id': ('set', person_id),
        'validated': ('set', False),
        'written_to_photo_metadata': ('set', False),
        'verification_cluster_group': ('set', None),
    }
    for p, w in zip(POSS, WEIGHTS):
        change[p] = ('set', None)
        change[w] = ('set', 0.0)
    return change


def _decline(row, person_id):
    """What Face.reject_association(person_id) writes: drop person_id from
    the suggestions, move the rest up to fill the gap(s), and record it as
    rejected. (The old code dropped only the first slot holding person_id;
    this drops every slot, which only differs if a person was somehow
    suggested twice.)"""
    kept = [k for k, p in enumerate(POSS) if row[p] is not None and row[p] != person_id]
    change = {}
    for dest in range(N_POSS):
        if dest < len(kept):
            src = kept[dest]
            if src != dest:
                change[POSS[dest]] = ('copy', POSS[src])
                change[WEIGHTS[dest]] = ('copy', WEIGHTS[src])
        else:
            change[POSS[dest]] = ('set', None)
            change[WEIGHTS[dest]] = ('set', 0.0)
    change['rejected_fields'] = ('reject', person_id)
    return change


def plan_face(operation, row, person_id, s):
    """Decide what `operation` does to one face, given its locked snapshot
    `row` (a dict of STATE_FIELDS). Returns ('apply', change) or
    ('skip', reason). Same rules as the old per-face bulk_thread()."""
    suggestions = [row[p] for p in POSS]

    if operation == 'confirm_proposed':
        # Any face, suggested or not - this is also "send to other person".
        return 'apply', _declare(person_id)

    if operation == 'close_unassigned':
        # "Send to ignore", from any gallery.
        return 'apply', _declare(s.ignore)

    if operation == 'verify_face':
        return 'apply', {
            'validated': ('set', True),
            'verification_cluster_group': ('set', None),
        }

    if operation == 'close_ignored':
        # Hard ignore, only for a face already ignored or suggested for .ignore.
        if row['declared_name_id'] in (s.ignore, s.realignore) or suggestions[0] == s.ignore:
            return 'apply', _declare(s.realignore)
        return 'skip', 'not_ignored'

    if operation == 'flag_for_review':
        # .ignore gallery's X on a still-suggested (undeclared) candidate.
        if suggestions[0] != s.ignore:
            return 'skip', 'not_an_ignore_suggestion'
        if row['mobile_review_hidden']:
            return 'apply', {}
        return 'apply', {'mobile_review_hidden': ('set', True)}

    if operation == 'close_assigned':
        # Declining a suggestion first, then removing a declared face -
        # the old code's order, for the (normally impossible) face that's
        # both declared to and suggested for the same person.
        if person_id in suggestions:
            return 'apply', _decline(row, person_id)
        if row['declared_name_id'] == person_id:
            # "Remove from person": record the rejection too, so the
            # classifier doesn't suggest the same person straight back.
            change = _declare(s.blank)
            change['rejected_fields'] = ('reject', person_id)
            return 'apply', change
        if person_id in (row['rejected_fields'] or []):
            return 'apply', {}  # already removed
        return 'skip', 'not_assigned'

    raise ValueError(f'unknown operation {operation!r}')


def _after_value(row, change):
    kind, arg = change
    if kind == 'set':
        return arg
    if kind == 'copy':
        return row[arg]
    if kind == 'reject':
        current = list(row['rejected_fields'] or [])
        return current if arg in current else current + [arg]
    raise ValueError(kind)


def _sql_value(column, change):
    kind, arg = change
    if kind == 'set':
        return arg
    if kind == 'copy':
        return F(arg)
    if kind == 'reject':
        # Append-if-absent, done in SQL so one UPDATE covers every face.
        return RawSQL(
            "CASE WHEN rejected_fields @> ARRAY[%s]::integer[] THEN rejected_fields "
            "ELSE array_append(COALESCE(rejected_fields, '{}'::integer[]), %s) END",
            (arg, arg),
        )
    raise ValueError(kind)


def _freeze(change):
    """Hashable form of a planned change, for grouping identical ones."""
    return tuple(sorted(change.items()))


def apply_bulk_operation(operation, face_ids, person_id, undo_for_user=None):
    """Run one bulk action and return the reply body (a dict).

    face_ids: ints, in the order the client sent them (duplicates ignored).
    undo_for_user: a user pk - when given, the reply also carries
    'undo_token', that user's undo bundle (None if no face changed).
    Raises FacesBusy if a face stayed locked past LOCK_TIMEOUT; nothing is
    written in that case.
    """
    if operation not in OPERATIONS:
        raise ValueError(f'unknown operation {operation!r}')
    ordered_ids = list(dict.fromkeys(face_ids))
    s = Sentinels()

    applied, skipped, undo_entries = [], [], []
    try:
        with transaction.atomic():
            rows = _locked_rows(ordered_ids)

            groups = {}
            for face_id in ordered_ids:
                row = rows.get(face_id)
                if row is None:
                    skipped.append({'id': face_id, 'reason': 'not_found'})
                    continue
                outcome, detail = plan_face(operation, row, person_id, s)
                if outcome == 'skip':
                    skipped.append({'id': face_id, 'reason': detail})
                    continue
                # Only columns whose value actually changes are written and
                # reported.
                change = {}
                before, after = {}, {}
                for column, ch in detail.items():
                    new = _after_value(row, ch)
                    if new != row[column]:
                        change[column] = ch
                        before[column] = row[column]
                        after[column] = new
                applied.append({'id': face_id, 'before': before, 'after': after})
                if change:
                    groups.setdefault(_freeze(change), []).append(face_id)
                    undo_entries.append([face_id, row, after])

            for frozen, ids in groups.items():
                Face.objects.filter(id__in=ids).update(
                    **{column: _sql_value(column, ch) for column, ch in frozen}
                )
    except OperationalError as e:
        _busy_as_faces_busy(e)

    result = {'operation': operation, 'applied': applied, 'skipped': skipped}
    if undo_for_user is not None:
        result['undo_token'] = make_undo_token(undo_for_user, undo_entries)
    return result


# --- Undo / redo ------------------------------------------------------------

UNDO_SALT = 'api.bulk_faces.undo'
# A backstop: the browser's undo history is in-memory, at most 20 entries,
# and gone on reload, so a bundle is normally used within minutes.
UNDO_MAX_AGE = 24 * 60 * 60  # seconds
UNDO_VERSION = 1
MAX_UNDO_BUNDLES = 10  # per restore request

# A person hidden for removal (Person.remove_after: a merge's source, or a
# new person emptied by an undo) is kept this long, so whatever hid them can
# still be undone: past UNDO_MAX_AGE, plus a margin so the bundle always
# expires before the person is deleted.
HIDDEN_PERSON_KEPT_FOR = timedelta(seconds=UNDO_MAX_AGE) + timedelta(hours=1)

# Columns holding a person id - restoring one needs that person to still
# exist (faces of a deleted person are moved to Unassigned by the foreign
# key, so a bundle can name a person who's gone) and not be hidden for
# removal.
PERSON_COLUMNS = ['declared_name_id'] + POSS


def make_undo_token(user_pk, entries, extra=None, allow_empty=False):
    """Sign an undo bundle for user_pk. entries: [face_id, full_before,
    changed_after] per changed face - full_before is the face's whole
    STATE_FIELDS row before the change, changed_after the columns the change
    wrote. extra: more keys for the bundle - 'kind' ('merge' for
    api/person_merge.py's bundles) and 'new_person' (the id of the person
    face_to_new_person created). Returns None when there's nothing to undo,
    unless allow_empty (a merge of a person with no faces still hides them)."""
    if not entries and not allow_empty:
        return None
    return signing.dumps(
        {'v': UNDO_VERSION, 'user': user_pk, 'faces': entries, **(extra or {})},
        salt=UNDO_SALT, compress=True,
    )


def undo_entry(face_id, before_row, after_row):
    """The bundle entry for one face, from its full STATE_FIELDS rows before
    and after a change - or None if nothing changed."""
    changed = {c: after_row[c] for c in STATE_FIELDS if after_row[c] != before_row[c]}
    if not changed:
        return None
    return [face_id, {c: before_row[c] for c in STATE_FIELDS}, changed]


def read_undo_bundle(token, user_pk):
    """The whole bundle made by make_undo_token for this user: {'faces':
    entries, plus any extra keys}. Raises UndoRefused if it's expired,
    altered, or someone else's."""
    try:
        data = signing.loads(token, salt=UNDO_SALT, max_age=UNDO_MAX_AGE)
    except signing.SignatureExpired:
        raise UndoRefused('That action is more than a day old, so it can no longer be undone.')
    except signing.BadSignature:
        raise UndoRefused("The undo information for that action isn't valid.")
    if not isinstance(data, dict) or data.get('v') != UNDO_VERSION:
        raise UndoRefused("The undo information for that action isn't valid.")
    if data.get('user') != user_pk:
        raise UndoRefused('That action was made by someone else.', status=403)
    return data


def read_undo_token(token, user_pk):
    """The face entries of a bundle made by make_undo_token for this user."""
    return read_undo_bundle(token, user_pk)['faces']


def name_taken(person):
    """Whether someone other than `person`, not hidden, has their name
    (ignoring case) - bringing `person` back would make two of them."""
    return (Person.objects.active().filter(person_name__iexact=person.person_name)
            .exclude(id=person.id).exists())


def unhide_person(person):
    """Bring back a person hidden for removal (call with their row locked).
    Raises UndoRefused if someone else has taken their name meanwhile."""
    if person.remove_after is None:
        return
    if name_taken(person):
        raise UndoRefused(f'Someone else is now named "{person.person_name}". Rename them, then try again.',
                          status=409)
    person.remove_after = None
    person.save(update_fields=['remove_after'])


def person_is_empty(person_id):
    """No face is declared to or suggested for this person."""
    refers = Q(declared_name_id=person_id)
    for p in POSS:
        refers |= Q(**{p: person_id})
    return not Face.objects.filter(refers).exists()


def bundle_face_ids(bundles):
    return list(dict.fromkeys(entry[0] for entry in (e for b in bundles for e in b)))


def restore_faces(bundles, direction, new_people=()):
    """Undo (direction 'undo') or redo ('redo') the changes in these bundles,
    given in the order they were made. Undo walks them newest first.

    A face is restored only if its whole review state (STATE_FIELDS) is
    exactly what the change left (undo) or what it found (redo). Otherwise
    it's skipped: 'changed_since', 'not_found' (deleted), or 'person_gone'
    (the state to restore names a person who's since been deleted, or is
    hidden for removal). A face already in the state being restored counts
    as applied with no change.

    new_people: ids of people the actions created (face_to_new_person).
    Undo hides one for removal if it leaves them with no faces at all; redo
    brings them back first (UndoRefused, nothing written, if someone else
    has taken their name since).

    Returns {'direction', 'applied': [{id, before, after}], 'skipped':
    [{id, reason}], 'hidden_people': [ids]}, before/after holding the
    columns this restore changed. Raises FacesBusy, writing nothing, if a
    face stayed locked past LOCK_TIMEOUT.
    """
    if direction not in ('undo', 'redo'):
        raise ValueError(f'unknown direction {direction!r}')
    ordered = list(reversed(bundles)) if direction == 'undo' else list(bundles)
    state_fields = set(STATE_FIELDS)

    applied, skipped, hidden_people = [], [], []
    try:
        with transaction.atomic():
            rows = _locked_rows(bundle_face_ids(bundles))
            created = list(Person.objects.select_for_update().filter(id__in=new_people).order_by('id'))
            if direction == 'redo':
                for person in created:
                    unhide_person(person)

            # Which people named by the states to restore still exist - one
            # query for the whole request.
            wanted_people = set()
            for bundle in ordered:
                for _, full_before, changed_after in bundle:
                    source = full_before if direction == 'undo' else changed_after
                    wanted_people.update(source[c] for c in PERSON_COLUMNS
                                         if c in changed_after and source[c] is not None)
            existing_people = set(Person.objects.active().filter(id__in=wanted_people).values_list('id', flat=True))

            pending = {}  # face id -> {column: value} to write
            for bundle in ordered:
                for face_id, full_before, changed_after in bundle:
                    if not set(changed_after) <= state_fields:
                        raise ValueError(f'unexpected column in undo bundle for face {face_id}')
                    # Compare on the columns both the bundle and this
                    # version of the code know about.
                    columns = [c for c in STATE_FIELDS if c in full_before]
                    full_after = {**full_before, **changed_after}
                    expect, target = (full_after, full_before) if direction == 'undo' else (full_before, full_after)
                    row = rows.get(face_id)
                    if row is None:
                        skipped.append({'id': face_id, 'reason': 'not_found'})
                        continue
                    if all(row[c] == target[c] for c in columns):
                        applied.append({'id': face_id, 'before': {}, 'after': {}})
                        continue
                    if any(row[c] != expect[c] for c in columns):
                        skipped.append({'id': face_id, 'reason': 'changed_since'})
                        continue
                    if any(target[c] is not None and target[c] not in existing_people
                           for c in PERSON_COLUMNS if c in changed_after):
                        skipped.append({'id': face_id, 'reason': 'person_gone'})
                        continue
                    writes = {c: target[c] for c in changed_after}
                    applied.append({
                        'id': face_id,
                        'before': {c: row[c] for c in writes},
                        'after': writes,
                    })
                    # A later bundle in this request sees the face as
                    # restored by this one.
                    row.update(writes)
                    pending.setdefault(face_id, {}).update(writes)

            _write_rows(pending)

            if direction == 'undo':
                for person in created:
                    if person.remove_after is None and person_is_empty(person.id):
                        person.remove_after = timezone.now() + HIDDEN_PERSON_KEPT_FOR
                        person.save(update_fields=['remove_after'])
                        hidden_people.append(person.id)
    except OperationalError as e:
        _busy_as_faces_busy(e)

    return {'direction': direction, 'applied': applied, 'skipped': skipped, 'hidden_people': hidden_people}


def _write_rows(pending):
    """Write per-face column values ({face_id: {column: value}}) with one
    UPDATE ... FROM (VALUES ...) per set of columns, per chunk - unlike the
    bulk actions, restored values differ face by face (suggestion weights,
    cluster groups), so grouping identical changes wouldn't batch them."""
    by_columns = {}
    for face_id, values in pending.items():
        by_columns.setdefault(tuple(sorted(values)), []).append((face_id, values))

    fields = {f.attname: f for f in Face._meta.concrete_fields}
    qn = connection.ops.quote_name
    table = qn(Face._meta.db_table)
    pk = Face._meta.pk
    id_type = pk.rel_db_type(connection)

    with connection.cursor() as cursor:
        for columns, items in by_columns.items():
            casts = [f'%s::{id_type}'] + [f'%s::{fields[c].db_type(connection)}' for c in columns]
            row_sql = '(' + ', '.join(casts) + ')'
            names = ', '.join(qn(fields[c].column) for c in columns)
            assignments = ', '.join(f'{qn(fields[c].column)} = v.{qn(fields[c].column)}' for c in columns)
            for start in range(0, len(items), 500):
                chunk = items[start:start + 500]
                params = []
                for face_id, values in chunk:
                    params.append(face_id)
                    params.extend(values[c] for c in columns)
                cursor.execute(
                    f'UPDATE {table} AS f SET {assignments} '
                    f'FROM (VALUES {", ".join([row_sql] * len(chunk))}) AS v(id, {names}) '
                    f'WHERE f.{qn(pk.column)} = v.id',
                    params,
                )
