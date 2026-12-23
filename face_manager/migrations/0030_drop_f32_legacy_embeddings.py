# Drops the float32 copies of the four embedding columns, renamed aside by
# the 2026-12-03 halfvec cutover (0027) and unused since. Checked before
# dropping (2026-12-23): no code, API, admin, script or client repo reads
# them; no index, view, trigger or constraint depends on them; the only
# values they held that the live columns don't were 2,668 embeddings
# deliberately cleared from confirmed-ignore faces; every other difference
# is a face re-encoded since the cutover. The dated backups from before
# this migration still contain them.
#
# DROP COLUMN only updates the catalog, but it needs a brief exclusive lock
# on face_manager_face. lock_timeout makes it fail fast (and roll back)
# rather than queue every face query behind a long-running transaction,
# such as a video's face extraction; just run migrate again.
#
# Deploy order: processes must already be on code without these fields
# before this runs (they'd otherwise select dropped columns), and the
# Celery worker's schema check (common.tasks.check_schema_freshness)
# shuts a worker down while the table has columns its code doesn't know
# about -- so migrate right after the worker restarts onto this code.

from django.db import migrations


class Migration(migrations.Migration):

    dependencies = [
        ('face_manager', '0029_face_video_geometry_status'),
    ]

    operations = [
        migrations.RunSQL("SET LOCAL lock_timeout = '10s';", reverse_sql=migrations.RunSQL.noop),
        migrations.RemoveField(
            model_name='face',
            name='face_encoding_512_f32_legacy',
        ),
        migrations.RemoveField(
            model_name='face',
            name='face_encoding_lvface_b_f32_legacy',
        ),
        migrations.RemoveField(
            model_name='face',
            name='face_encoding_lvface_l_f32_legacy',
        ),
        migrations.RemoveField(
            model_name='face',
            name='face_encoding_lvface_s_f32_legacy',
        ),
    ]
