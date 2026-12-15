from django.db import migrations


def populate_metro_adjudications(apps, schema_editor):
    # Deliberately calls the live filepopulator.geocode module (not
    # apps.get_model's frozen historical models) - this is a one-time
    # cleanup pass tightly coupled to current review-tool business logic
    # (resolving an already-corrected place's lat/lon via the same
    # gazetteer/Nominatim path GeocodeReviewActionView uses), not a plain
    # field backfill a historical model snapshot could do on its own. See
    # reconcile_metro_adjudications' own docstring for exactly what this
    # does with existing GeocodeCache data - this fixes the "Beavercreek"
    # bug (CLAUDE.md, 2026-12-15) for every locality already reviewed
    # before this migration, not just ones reviewed after it.
    from filepopulator.geocode import reconcile_metro_adjudications

    result = reconcile_metro_adjudications()
    print(f"populate_metro_adjudications: {result}")


def noop_reverse(apps, schema_editor):
    # MetroAdjudication rows are purely a derived cache of GeocodeCache's
    # own metro_validated/metro_override state - nothing else depends on
    # them existing, so there's nothing meaningful to reverse (a real
    # reverse would just delete the table anyway, which the preceding
    # CreateModel's own reversal already does).
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('filepopulator', '0037_metro_adjudication'),
    ]

    operations = [
        migrations.RunPython(populate_metro_adjudications, noop_reverse),
    ]
