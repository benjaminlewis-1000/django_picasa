#! /usr/bin/env python

# One-time (but safely re-runnable) backfill for ImageFile.date_taken_source/
# VideoFile.date_taken_source (added 2026-12-16, see DateTakenSource's own
# docstring) -- every row written before this field existed defaulted to
# 'unknown' regardless of which fallback tier actually produced its
# dateTaken. This fills in the real label by re-deriving which tier WOULD
# win today, the same priority order _get_date_taken()/
# _get_video_date_taken() already use (EXIF -> filename guess -> mtime ->
# unknown).
#
# Deliberately does NOT touch dateTaken/dateTakenUTC -- those were already
# verified correct (backfill_dates_from_filename/backfill_dates_from_mtime
# already ran, and a direct comparison against a pre-backfill DB backup
# confirmed zero actual value changes for the recently-ingested population,
# see CLAUDE.md). This command only ever writes date_taken_source, plus
# reports (never silently overwrites) any row where the re-derived value
# doesn't match what's already stored -- a real, worth-knowing signal if it
# ever fires, not expected to given the above.
#
# dateTakenValid=True rows need no re-derivation at all -- that flag is
# already the unambiguous "a real EXIF date" signal, so those are labeled
# EXIF directly, no filename/mtime guess attempted.

from django.core.management.base import BaseCommand

from filepopulator.models import (
    DateTakenSource, ImageFile, VideoFile, date_from_mtime, guess_date_from_filename,
)

# A mismatch under this many seconds is just float/timezone rounding noise,
# not a real discrepancy worth reporting.
_MISMATCH_TOLERANCE_SECONDS = 1.0


class Command(BaseCommand):
    help = "Backfill ImageFile/VideoFile.date_taken_source for rows written before this field existed."

    def add_arguments(self, parser):
        parser.add_argument(
            '--dry-run', action='store_true',
            help="Only print what would be set/found; don't write anything.",
        )
        parser.add_argument(
            '--limit', type=int, default=None,
            help="Only process this many rows per model (useful for a quick test run).",
        )
        parser.add_argument(
            '--max-mismatches-shown', type=int, default=20,
            help="How many mismatch examples to print per model (default 20).",
        )

    def _derive_source(self, obj):
        """Returns (source, recomputed_date_or_None). recomputed_date is
        only non-None for the filename_guess/mtime tiers -- used solely to
        check consistency against the already-stored dateTaken, never
        written anywhere."""
        if obj.dateTakenValid:
            return DateTakenSource.EXIF, None

        guess = guess_date_from_filename(obj.filename)
        if guess is not None:
            return DateTakenSource.FILENAME_GUESS, guess

        mtime_date = date_from_mtime(obj.filename)
        if mtime_date is not None:
            return DateTakenSource.MTIME, mtime_date

        return DateTakenSource.UNKNOWN, None

    def _backfill_model(self, model, dry_run, limit, max_mismatches_shown):
        qs = model.objects.all().only('id', 'filename', 'dateTaken', 'dateTakenValid', 'date_taken_source')
        if limit:
            qs = qs[:limit]

        total = 0
        by_source = {choice: 0 for choice in DateTakenSource.values}
        mismatches = []
        for obj in qs.iterator():
            total += 1
            source, recomputed_date = self._derive_source(obj)
            by_source[source.value if hasattr(source, 'value') else source] += 1

            if recomputed_date is not None:
                delta = abs((recomputed_date - obj.dateTaken).total_seconds())
                if delta > _MISMATCH_TOLERANCE_SECONDS:
                    mismatches.append((obj.id, obj.filename, source, obj.dateTaken, recomputed_date))

            if not dry_run:
                model.objects.filter(pk=obj.pk).update(date_taken_source=source)

        return total, by_source, mismatches

    def handle(self, *args, **options):
        dry_run = options['dry_run']
        limit = options['limit']
        max_mismatches_shown = options['max_mismatches_shown']

        for model, label in ((ImageFile, 'image'), (VideoFile, 'video')):
            total, by_source, mismatches = self._backfill_model(model, dry_run, limit, max_mismatches_shown)
            self.stdout.write(f"Checked {total} {label}(s).")
            self.stdout.write(f"  By source: {by_source}")
            if mismatches:
                self.stdout.write(self.style.WARNING(
                    f"  {len(mismatches)} {label}(s) where the re-derived date differs from the "
                    f"stored dateTaken by more than {_MISMATCH_TOLERANCE_SECONDS}s -- NOT overwritten, "
                    f"just reported for review:"
                ))
                for mismatch in mismatches[:max_mismatches_shown]:
                    self.stdout.write(f"    {mismatch}")
            if dry_run:
                self.stdout.write(self.style.WARNING(f"Dry run -- wrote nothing for {label}s."))
            else:
                self.stdout.write(self.style.SUCCESS(f"Done backfilling date_taken_source for {label}s."))
