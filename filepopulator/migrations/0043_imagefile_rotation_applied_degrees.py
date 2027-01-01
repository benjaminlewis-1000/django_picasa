"""ImageFile.rotation_applied_degrees: which rotation an image's faces are in
(dev_facewire rotation undo, 2026-12-31). Every image whose correction was
applied so far had it applied at its confirmed angle, so that's where its
faces are."""
from django.db import migrations, models


CANONICAL = (90.0, -90.0, 180.0)


def _snap(degrees):
    def distance(a, b):
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)
    return min(CANONICAL, key=lambda c: distance(degrees, c))


def fill_applied_degrees(apps, schema_editor):
    ImageFile = apps.get_model('filepopulator', 'ImageFile')
    applied = ImageFile.objects.filter(rotation_correction_applied=True, proposed_rotation_degrees__isnull=False)
    applied.filter(proposed_rotation_degrees__in=CANONICAL).update(
        rotation_applied_degrees=models.F('proposed_rotation_degrees'))
    for image_id, degrees in applied.exclude(proposed_rotation_degrees__in=CANONICAL).values_list(
            'id', 'proposed_rotation_degrees'):
        ImageFile.objects.filter(id=image_id).update(rotation_applied_degrees=_snap(degrees))


def clear_applied_degrees(apps, schema_editor):
    pass  # the column goes with the reverse of AddField


class Migration(migrations.Migration):

    dependencies = [
        ('filepopulator', '0042_remove_videofile_face_data_dir'),
    ]

    operations = [
        migrations.AddField(
            model_name='imagefile',
            name='rotation_applied_degrees',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.RunPython(fill_applied_degrees, clear_applied_degrees),
    ]
