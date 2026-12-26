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
after values. Undo (AUDIT.md H1, a later step) restores "before" only where
the face still holds "after".
"""
from django.conf import settings
from django.db import transaction, connection
from django.db.models import F
from django.db.models.expressions import RawSQL
from django.db.utils import OperationalError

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


def apply_bulk_operation(operation, face_ids, person_id):
    """Run one bulk action and return the reply body (a dict).

    face_ids: ints, in the order the client sent them (duplicates ignored).
    Raises FacesBusy if a face stayed locked past LOCK_TIMEOUT; nothing is
    written in that case.
    """
    if operation not in OPERATIONS:
        raise ValueError(f'unknown operation {operation!r}')
    ordered_ids = list(dict.fromkeys(face_ids))
    s = Sentinels()

    applied, skipped = [], []
    try:
        with transaction.atomic():
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
            # Lock in id order, so two bulk requests over overlapping faces
            # can't deadlock each other.
            rows = {
                r['id']: r for r in
                Face.objects.select_for_update()
                .filter(id__in=ordered_ids).order_by('id')
                .values('id', *STATE_FIELDS)
            }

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

            for frozen, ids in groups.items():
                Face.objects.filter(id__in=ids).update(
                    **{column: _sql_value(column, ch) for column, ch in frozen}
                )
    except OperationalError as e:
        # lock_timeout expiring (SQLSTATE 55P03, lock_not_available) is the
        # one OperationalError expected here.
        if getattr(e.__cause__, 'pgcode', None) == '55P03':
            raise FacesBusy() from e
        raise

    return {'operation': operation, 'applied': applied, 'skipped': skipped}
