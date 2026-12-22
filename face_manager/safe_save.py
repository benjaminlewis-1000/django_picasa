"""Saving a Face from a long-running job without undoing edits made while
the job was running (audit item H2, 2026-12-20).

The problem: a job loads its faces when it starts and works through them
for minutes to days. A plain face.save() writes every column back as it
was when the job loaded the face -- so a name, validation, suggestion or
rejection someone set in the meantime is silently reverted, and a face
deleted in the meantime is re-inserted (Django falls back to an INSERT
when the UPDATE matches no row).

The fix, used by those jobs:

    snapshot = face_snapshot(face, ['declared_name_id', 'kps', ...])
    ... slow work that changes some fields on `face` ...
    saved = save_face_if_unchanged(face, snapshot, update_fields=[...])

save_face_if_unchanged() locks the face's row, re-reads the snapshotted
fields, and skips the save (returns False) if the face is gone or any of
them changed. Otherwise it saves only update_fields, so nothing else on
the row can be overwritten. The lock is held only for the compare and the
save, never during the slow work.

Snapshot only what the job's work actually depends on. Fields other jobs
touch routinely (verification_cluster_group, the suggestions) would make
the job skip faces for no reason.
"""
from django.db import transaction
from django.db.models.fields.files import FieldFile

from django.conf import settings

_MISSING = 'missing'
_PRESENT = 'present'


def _comparable(field, value):
    # Embeddings are compared by whether they're there at all: a job
    # filling in a missing embedding only cares that it's still missing.
    if field.startswith('face_encoding'):
        if value is None or list(value) == list(settings.NON_DETECTED_FACE_ENCODING):
            return _MISSING
        return _PRESENT
    if isinstance(value, FieldFile):
        return value.name or ''
    if value is None and field == 'face_thumbnail':
        return ''
    if isinstance(value, tuple):
        return list(value)
    return value


def face_snapshot(face, fields):
    """The current values of `fields` on an in-memory face, taken before
    the job changes anything. Use attnames for foreign keys
    ('declared_name_id', not 'declared_name')."""
    return {f: _comparable(f, getattr(face, f)) for f in fields}


def bulk_update_faces_if_unchanged(faces, snapshots, update_fields):
    """bulk_update() version of save_face_if_unchanged() for a batch:
    snapshots maps face.id -> face_snapshot(). Faces that were deleted or
    whose snapshotted fields changed are left out. Rows are locked in id
    order, so two batches can't deadlock each other. Returns the number
    skipped."""
    if not faces:
        return 0
    fields = list(next(iter(snapshots.values())))
    model = type(faces[0])
    with transaction.atomic():
        current = {
            row['id']: row
            for row in model.objects.select_for_update().filter(
                pk__in=[f.pk for f in faces]
            ).order_by('pk').values('id', *fields)
        }
        unchanged = [
            f for f in faces
            if f.pk in current
            and all(_comparable(k, current[f.pk][k]) == snapshots[f.pk][k] for k in fields)
        ]
        if unchanged:
            model.objects.bulk_update(unchanged, list(update_fields))
    return len(faces) - len(unchanged)


def save_face_if_unchanged(face, snapshot, update_fields, before_save=None):
    """Save only `update_fields` of `face`, unless the face was deleted or
    any snapshotted field changed since face_snapshot(). Returns True if
    saved, False if skipped.

    before_save, if given, runs after the check passes and before the
    save, inside the same transaction -- for side effects (writing a
    thumbnail file) that must not happen for a face that ends up skipped.
    Use transaction.on_commit() inside it for anything that must only
    happen once the save is durable (deleting the file it replaced).
    """
    fields = list(snapshot)
    with transaction.atomic():
        row = type(face).objects.select_for_update().filter(pk=face.pk).values(*fields).first()
        if row is None:
            return False
        for f in fields:
            if _comparable(f, row[f]) != snapshot[f]:
                return False
        if before_save is not None:
            before_save()
        face.save(update_fields=list(update_fields))
    return True
