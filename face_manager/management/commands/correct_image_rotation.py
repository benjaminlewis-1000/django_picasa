"""Thin wrapper around face_manager.rotation_correction.
run_rotation_correction() -- see that module and CLAUDE.md's
2026-11-03/11-05/11-06 orientation-detection write-up for the design.
"""
from django.core.management.base import BaseCommand

from face_manager.rotation_correction import run_rotation_correction
from filepopulator.models import ImageFile, face_rotation_pending_q


class Command(BaseCommand):
    help = (
        "Move the faces of every ImageFile whose faces aren't in the rotation "
        "it's shown at (confirmed and not yet corrected, or no longer confirmed "
        "after an undo with its faces still corrected) to that rotation."
    )

    def add_arguments(self, parser):
        parser.add_argument('--image-ids', type=str, default=None,
                             help="Comma-separated ImageFile ids to restrict to (still must need "
                                  "their faces moved). Default: every eligible row.")
        parser.add_argument('--dry-run', action='store_true',
                             help="Report what would be corrected without writing anything.")

    def handle(self, *args, **options):
        image_ids = None
        if options['image_ids']:
            image_ids = [int(x) for x in options['image_ids'].split(',') if x.strip()]

        if options['dry_run']:
            queryset = ImageFile.objects.filter(face_rotation_pending_q())
            if image_ids is not None:
                queryset = queryset.filter(id__in=image_ids)
            images = [image for image in queryset.order_by('id') if image.face_rotation_pending]
            for image in images:
                self.stdout.write(f"  Would move ImageFile {image.id}'s faces ({image.filename}) from "
                                   f"{image.rotation_applied_degrees} to {image.face_rotation_target_degrees}")
            self.stdout.write(f"{len(images)} image(s) to process.")
            return

        result = run_rotation_correction(image_ids=image_ids)
        for image_id, error in result['failures']:
            self.stderr.write(self.style.ERROR(f"ImageFile {image_id}: correction failed -- {error}"))
        self.stdout.write(self.style.SUCCESS(
            f"Corrected {result['corrected']}, failed {result['failed']}, "
            f"busy (locked by another process, try again) {len(result['busy'])}."
        ))
