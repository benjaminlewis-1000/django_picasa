from django.db import migrations


class Migration(migrations.Migration):

    # CREATE/DROP INDEX CONCURRENTLY cannot run inside a transaction.
    atomic = False

    dependencies = [
        ('face_manager', '0027_pgvector_halfvec_cutover'),
    ]

    operations = [
        # Backs api/views.py's PersonListView sentinel-only queries for
        # Unassigned (below_collection_floor_q()-filtered counts) and
        # .ignore (mobile_review_hidden-filtered counts) - found
        # 2026-12-14 to cost ~7.6s combined on real data, every single
        # time person_list's cache expires, because none of this
        # codebase's existing covering indexes (0010/0014/0025) include
        # the columns these specific queries need: source_image_file_id/
        # source_video_file_id/det_score/relative_size (for the floor
        # exclusion) and mobile_review_hidden (for the flagged-for-
        # review counts). Without them, Postgres can use
        # face_manager_face_declared_name_id_covering to find the
        # candidate declared_name_id=X rows via an index-only scan, but
        # then has to do a real heap fetch per row to evaluate the floor
        # condition or check mobile_review_hidden - on Unassigned's
        # population (tens of thousands of faces), that's tens of
        # thousands of heap fetches.
        #
        # declared_name_id covers every below_collection_floor_q()
        # query (always scoped to declared_name=Unassigned or
        # declared_name=.ignore) plus .ignore's num_flagged_unverified
        # (declared_name=.ignore AND validated=False AND
        # mobile_review_hidden=True) in one index - no 'id' column
        # needed since these are all plain COUNT(*) queries, nothing
        # downstream ever needs the row's own id back out.
        migrations.RunSQL(
            sql=(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS "
                "face_manager_face_declared_name_floor_covering "
                "ON face_manager_face (declared_name_id) "
                "INCLUDE (poss_ident1_id, mobile_review_hidden, validated, "
                "source_image_file_id, source_video_file_id, det_score, relative_size);"
            ),
            reverse_sql=(
                "DROP INDEX CONCURRENTLY IF EXISTS "
                "face_manager_face_declared_name_floor_covering;"
            ),
        ),
        # .ignore's num_flagged/num_flagged_video (poss_ident1=.ignore
        # AND mobile_review_hidden=True[, AND source_video_file_id IS
        # NOT NULL]) - widens the existing poss_ident1_video_covering
        # index (0014) rather than adding a separate one, since it
        # already covers the same (poss_ident1_id) INCLUDE
        # (source_video_file_id) shape this query also needs; just
        # missing mobile_review_hidden. Postgres has no ALTER INDEX to
        # add an INCLUDE column in place, so this drops and recreates
        # under the same name - same CONCURRENTLY/IF NOT EXISTS
        # reasoning as every other index migration in this app.
        migrations.RunSQL(
            sql=(
                "DROP INDEX CONCURRENTLY IF EXISTS "
                "face_manager_face_poss_ident1_video_covering;"
            ),
            reverse_sql=(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS "
                "face_manager_face_poss_ident1_video_covering "
                "ON face_manager_face (poss_ident1_id) INCLUDE (id, source_video_file_id);"
            ),
        ),
        migrations.RunSQL(
            sql=(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS "
                "face_manager_face_poss_ident1_video_covering "
                "ON face_manager_face (poss_ident1_id) "
                "INCLUDE (id, source_video_file_id, mobile_review_hidden);"
            ),
            reverse_sql=(
                "DROP INDEX CONCURRENTLY IF EXISTS "
                "face_manager_face_poss_ident1_video_covering;"
            ),
        ),
    ]
