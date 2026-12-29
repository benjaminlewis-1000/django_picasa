"""The classifier's embedding cache after people are merged (dev_facewire
AUDIT.md H3, 2026-12-28; face_manager/assign_faces.py load_encodings and
face_manager/gallery_changes.py): a cached person who's no longer a likely
candidate is dropped instead of being suggested until the next full
rebuild, and a person marked as changed by a merge is rebuilt.

Run with: manage.py test face_manager.tests.test_merge_classifier_cache
"""
import os

from django.core.cache import cache
from django.test import TestCase, override_settings
from django.utils import timezone

from face_manager import gallery_changes
from face_manager.assign_faces import faceAssigner
from face_manager.models import Person
from face_manager.tests import make_face, make_image, make_person


@override_settings(MEDIA_ROOT="/tmp/face_manager_test_media")
class MergedPeopleCacheTests(TestCase):
    def setUp(self):
        cache.clear()
        self.cache_path = f"/tmp/face_manager_test_media/test_merge_cache_{os.getpid()}.pkl"
        if os.path.exists(self.cache_path):
            os.remove(self.cache_path)
        self.addCleanup(lambda: os.path.exists(self.cache_path) and os.remove(self.cache_path))
        self.robert = make_person("Cache Robert")
        self.bob = make_person("Cache Bob")
        self.face(self.robert, 0.1)
        self.bob_face = self.face(self.bob, 0.2)

    def face(self, person, value):
        f = make_face(make_image(), declared_name=person)
        f.face_encoding_512 = [value] * 512
        f.save()
        return f

    def assigner(self, likely):
        a = faceAssigner()
        a.ENCODINGS_PKL_FILE = self.cache_path
        a.likely_people_ids = likely
        a.load_encodings()
        return a

    def test_a_person_no_longer_likely_is_dropped_from_the_cached_gallery(self):
        self.assigner([self.robert.id, self.bob.id])
        # Bob merged into Robert: Bob isn't a likely candidate any more, but
        # the cache built before the merge (well within CACHE_MAX_AGE_DAYS)
        # still has him.
        a = self.assigner([self.robert.id])
        self.assertNotIn(self.bob.id, a.embedding_dict)
        self.assertNotIn(self.bob.id, a.gallery_offsets)
        self.assertNotIn(self.bob.id, a.person_cache)

    def test_a_marked_person_is_rebuilt(self):
        self.assigner([self.robert.id, self.bob.id])
        self.bob_face.declared_name = self.robert
        self.bob_face.save()
        gallery_changes.mark([self.robert.id, self.bob.id])

        a = self.assigner([self.robert.id])
        self.assertEqual(len(a.candidate_dict[self.robert.id]), 2)
        self.assertEqual(gallery_changes.changed_since_marked(), {})

        # Without the mark, the cached copy (1 face) would have been used:
        Person.objects.filter(id=self.bob.id).update(remove_after=timezone.now())
        self.bob_face.declared_name = self.bob
        self.bob_face.save()
        unmarked = self.assigner([self.robert.id])
        self.assertEqual(len(unmarked.candidate_dict[self.robert.id]), 2)

    def test_hidden_people_arent_likely(self):
        for i in range(11):
            self.face(self.bob, 0.3 + i / 100)
        self.assertIn(self.bob.id, faceAssigner().likely_people_ids)
        Person.objects.filter(id=self.bob.id).update(remove_after=timezone.now())
        self.assertNotIn(self.bob.id, faceAssigner().likely_people_ids)
