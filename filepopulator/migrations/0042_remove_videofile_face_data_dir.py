from django.db import migrations


class Migration(migrations.Migration):
    """The saved face-pipeline data is one file per video named after its
    content_hash (2026-12-24), so no path needs storing. The field was
    added in 0041 and never written."""

    dependencies = [
        ('filepopulator', '0041_videofile_face_data'),
    ]

    operations = [
        migrations.RemoveField(
            model_name='videofile',
            name='face_data_dir',
        ),
    ]
