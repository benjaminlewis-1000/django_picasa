# pgvector/halfvec cutover (2026-12-03, see CLAUDE.md's pgvector
# investigation). Swaps each of the 4 embedding fields' already-fully-
# backfilled halfvec (`_hv`) mirror column into the field's own live
# name, and renames the OLD float32 column aside to `_f32_legacy`
# (kept, not dropped -- an extra in-database safety net during the
# bake-in period, on top of a fresh backup taken before this runs).
#
# Deliberately NOT a plain AlterField/RemoveField/AddField applied for
# real: Django would otherwise try to actually DROP the `_hv` columns
# and run a real `ALTER COLUMN ... TYPE halfvec` conversion on the
# float32 ones (not a valid direct cast, and would rewrite the whole
# table even if it were). Instead, `database_operations` is just 8
# plain `ALTER TABLE ... RENAME COLUMN` statements -- pure catalog
# metadata, no table rewrite, instant regardless of table size, and no
# index rebuild needed (confirmed no indexes exist on any of these
# columns). `state_operations` tells Django's own migration state the
# same end result a real AlterField/RemoveField/AddField sequence
# would -- it's the renames above, described from Django's point of
# view, not operations actually run against the database.
#
# Per field, forward order matters (free the name before claiming it):
# rename the float32 column aside FIRST, then rename the halfvec
# mirror into the now-vacated plain name. Reverse undoes both steps in
# the opposite order.
#
# Code-side: every call site that reads/writes these fields by their
# plain name (the vast majority of the codebase, including the live
# classification pipeline's gallery/eligibility queries) needed NO
# changes at all, since the column's name never changed, only its
# underlying type. The small number of places that explicitly
# referenced the old `_hv` name (the dual-write/dual-read plumbing
# added during the earlier mirror-column phase) were simplified back
# down to a single field in the same commit as this migration.
import django.contrib.postgres.fields
import face_manager.models
import pgvector.django.halfvec
from django.db import migrations

_FIELD_NAMES = [
    'face_encoding_512',
    'face_encoding_lvface_b',
    'face_encoding_lvface_s',
    'face_encoding_lvface_l',
]

RENAME_SQL = []
REVERSE_RENAME_SQL = []
for _name in _FIELD_NAMES:
    RENAME_SQL.append(
        f'ALTER TABLE face_manager_face RENAME COLUMN {_name} TO {_name}_f32_legacy;'
    )
    RENAME_SQL.append(
        f'ALTER TABLE face_manager_face RENAME COLUMN {_name}_hv TO {_name};'
    )
for _name in reversed(_FIELD_NAMES):
    REVERSE_RENAME_SQL.append(
        f'ALTER TABLE face_manager_face RENAME COLUMN {_name} TO {_name}_hv;'
    )
    REVERSE_RENAME_SQL.append(
        f'ALTER TABLE face_manager_face RENAME COLUMN {_name}_f32_legacy TO {_name};'
    )


class Migration(migrations.Migration):

    dependencies = [
        ('face_manager', '0026_person_birth_date'),
    ]

    operations = [
        migrations.SeparateDatabaseAndState(
            database_operations=[
                migrations.RunSQL(sql=RENAME_SQL, reverse_sql=REVERSE_RENAME_SQL),
            ],
            state_operations=[
                migrations.RemoveField(model_name='face', name='face_encoding_512_hv'),
                migrations.RemoveField(model_name='face', name='face_encoding_lvface_b_hv'),
                migrations.RemoveField(model_name='face', name='face_encoding_lvface_l_hv'),
                migrations.RemoveField(model_name='face', name='face_encoding_lvface_s_hv'),
                migrations.AddField(
                    model_name='face',
                    name='face_encoding_512_f32_legacy',
                    field=django.contrib.postgres.fields.ArrayField(
                        base_field=face_manager.models.SingleFloatField(),
                        blank=True, null=True, size=512,
                    ),
                ),
                migrations.AddField(
                    model_name='face',
                    name='face_encoding_lvface_b_f32_legacy',
                    field=django.contrib.postgres.fields.ArrayField(
                        base_field=face_manager.models.SingleFloatField(),
                        blank=True, null=True, size=512,
                    ),
                ),
                migrations.AddField(
                    model_name='face',
                    name='face_encoding_lvface_l_f32_legacy',
                    field=django.contrib.postgres.fields.ArrayField(
                        base_field=face_manager.models.SingleFloatField(),
                        blank=True, null=True, size=512,
                    ),
                ),
                migrations.AddField(
                    model_name='face',
                    name='face_encoding_lvface_s_f32_legacy',
                    field=django.contrib.postgres.fields.ArrayField(
                        base_field=face_manager.models.SingleFloatField(),
                        blank=True, null=True, size=512,
                    ),
                ),
                migrations.AlterField(
                    model_name='face',
                    name='face_encoding_512',
                    field=pgvector.django.halfvec.HalfVectorField(blank=True, dimensions=512, null=True),
                ),
                migrations.AlterField(
                    model_name='face',
                    name='face_encoding_lvface_b',
                    field=pgvector.django.halfvec.HalfVectorField(blank=True, dimensions=512, null=True),
                ),
                migrations.AlterField(
                    model_name='face',
                    name='face_encoding_lvface_l',
                    field=pgvector.django.halfvec.HalfVectorField(blank=True, dimensions=512, null=True),
                ),
                migrations.AlterField(
                    model_name='face',
                    name='face_encoding_lvface_s',
                    field=pgvector.django.halfvec.HalfVectorField(blank=True, dimensions=512, null=True),
                ),
            ],
        ),
    ]
