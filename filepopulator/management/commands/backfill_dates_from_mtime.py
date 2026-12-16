#! /usr/bin/env python

# One-time (but safely re-runnable) backfill, mirroring
# backfill_dates_from_filename.py's shape: for every ImageFile/VideoFile
# still stuck with no valid EXIF date (dateTakenValid=False) AND no usable
# guess_date_from_filename() result, dateTaken currently holds whatever
# timezone.now() was at ingestion/reprocessing time -- a meaningless
# placeholder, not a real date. This replaces that placeholder with the
# file's own mtime wherever it's a plausible capture date (see
# date_from_mtime()'s own docstring for the real batch of no-EXIF/
# gibberish-filename photos that motivated this, and why mtime is
# deliberately NOT treated as EXIF-grade -- dateTakenValid is left False
# either way, same as the filename-guess tier).
#
# Tries guess_date_from_filename() first, same priority order as the live
# ingestion code (ImageFile._get_date_taken()/_get_video_date_taken()) --
# this is idempotent/harmless for a row that already has a real filename
# guess (recomputes the identical value), and means this command alone is
# enough to catch up a row that's never been through either backfill
# before, without needing to run backfill_dates_from_filename.py first.
#
# Uses .update() rather than instance.save(), same rationale as
# backfill_dates_from_filename.py: no reason to pay for ImageFile.save()'s
# unconditional pixel-hash/phash re-decode just to fix a date field.
#
# Safe to re-run: only touches rows still missing a valid EXIF date, and
# only overwrites their dateTaken/dateTakenUTC if a filename or mtime
# guess is actually found.

from django.core.management.base import BaseCommand

from filepopulator.models import ImageFile, VideoFile, date_from_mtime, guess_date_from_filename


class Command(BaseCommand):
    help = (
        "For images/videos with no valid EXIF date, replace the now()-placeholder "
        "dateTaken/dateTakenUTC with a filename- or mtime-derived guess where possible."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            '--dry-run', action='store_true',
            help="Only print how many rows would be updated; don't write anything.",
        )
        parser.add_argument(
            '--limit', type=int, default=None,
            help="Only process this many rows per model (useful for a quick test run).",
        )

    def _backfill_model(self, model, dry_run, limit):
        qs = model.objects.filter(dateTakenValid=False).only('id', 'filename', 'dateTaken')
        if limit:
            qs = qs[:limit]

        total = 0
        updated_filename = 0
        updated_mtime = 0
        for obj in qs:
            total += 1
            guess = guess_date_from_filename(obj.filename)
            if guess is not None:
                updated_filename += 1
                if not dry_run:
                    model.objects.filter(pk=obj.pk).update(dateTaken=guess, dateTakenUTC=guess.timestamp())
                continue

            mtime_guess = date_from_mtime(obj.filename)
            if mtime_guess is None:
                continue
            updated_mtime += 1
            if not dry_run:
                model.objects.filter(pk=obj.pk).update(dateTaken=mtime_guess, dateTakenUTC=mtime_guess.timestamp())

        return total, updated_filename, updated_mtime

    def handle(self, *args, **options):
        dry_run = options['dry_run']
        limit = options['limit']

        for model, label in ((ImageFile, 'image'), (VideoFile, 'video')):
            total, updated_filename, updated_mtime = self._backfill_model(model, dry_run, limit)
            self.stdout.write(f"Checked {total} {label}(s) with no valid EXIF date.")
            verb = "would update" if dry_run else "updated"
            self.stdout.write(
                f"{verb.capitalize()} {updated_filename} {label}(s) from filename, "
                f"{updated_mtime} {label}(s) from mtime."
            )
            if dry_run:
                self.stdout.write(self.style.WARNING("Dry run -- wrote nothing."))
            else:
                self.stdout.write(self.style.SUCCESS(f"Done backfilling {label}s."))
