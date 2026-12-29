"""Merging one person into another in one request (api/person_merge.py,
dev_facewire AUDIT.md H3/M9, 2026-12-28): POST /api/people/<id>/merge/,
POST /api/people/undo_merge/, GET /api/people/<id>/merge_preview/, the
hourly api.remove_hidden_people, and how a person hidden for removal is
kept out of everything else.

Run with: manage.py test api.tests.test_person_merge
"""
import json
from datetime import timedelta
from unittest import mock

from django.conf import settings
from django.contrib.auth.models import User
from django.core.cache import cache
from django.utils import timezone
from rest_framework.test import APIClient

from api import bulk_faces, person_merge
from api.bulk_faces import STATE_FIELDS
from api.person_merge import merge_change
from api.tests import ApiTestCase
from api.tests.test_bulk_operation import _person
from api.views import LargeJSONParser
from common.models import ApplicationError
from face_manager import gallery_changes
from face_manager.models import Face, Person

S, T, X, Y = 101, 202, 303, 404


def row(declared=None, suggestions=(), rejected=None, validated=False, group=None):
    r = {c: None for c in STATE_FIELDS}
    r.update(declared_name_id=declared, validated=validated, written_to_photo_metadata=False,
             verification_cluster_group=group, rejected_fields=rejected, mobile_review_hidden=False)
    for i in range(1, 6):
        pid, weight = suggestions[i - 1] if i <= len(suggestions) else (None, 0.0)
        r[f'poss_ident{i}_id'] = pid
        r[f'weight_{i}'] = weight
    return r


def _no_counts(ids, n_threads=4):
    zero = {'num_faces': 0, 'num_possibilities': 0, 'num_possibilities_video': 0, 'num_unverified_faces': 0,
            'num_ignore_review': 0, 'num_ignore_review_video': 0}
    return {pid: dict(zero) for pid in ids}


def listed_names(client, **params):
    """Who the sidebar's people list shows. Its live counts run on other DB
    connections, which can't see this test's uncommitted rows, so they're
    stubbed - only who's listed matters here."""
    with mock.patch('api.views.compute_live_face_counts', _no_counts):
        rows = client.get('/api/person_list/', params).json()['results']
    return {r['person_name'] for r in rows}


def slots(change, base):
    """The suggestion slots after a change, as [(person, weight)]."""
    merged = {**base, **change}
    return [(merged[f'poss_ident{i}_id'], merged[f'weight_{i}']) for i in range(1, 6)
            if merged[f'poss_ident{i}_id'] is not None]


class MergeChangeTests(ApiTestCase):
    """merge_change() - what a merge does to one face. Pure."""

    def test_a_declared_face_moves_and_keeps_its_verification(self):
        base = row(declared=S, validated=True, group=3)
        self.assertEqual(merge_change(base, S, T), {'declared_name_id': T, 'verification_cluster_group': None})
        self.assertEqual(merge_change(row(declared=S), S, T), {'declared_name_id': T})

    def test_a_suggestion_moves_in_place(self):
        base = row(declared=X, suggestions=[(Y, 0.9), (S, 0.6), (X, 0.2)])
        change = merge_change({**base, 'declared_name_id': 999}, S, T)
        self.assertEqual(change, {'poss_ident2_id': T})

    def test_target_already_suggested_later_keeps_the_earlier_slot_and_the_higher_weight(self):
        base = row(declared=999, suggestions=[(S, 0.5), (Y, 0.4), (T, 0.8), (X, 0.1)])
        self.assertEqual(slots(merge_change(base, S, T), base), [(T, 0.8), (Y, 0.4), (X, 0.1)])

    def test_target_already_suggested_earlier(self):
        base = row(declared=999, suggestions=[(T, 0.3), (Y, 0.4), (S, 0.7)])
        self.assertEqual(slots(merge_change(base, S, T), base), [(T, 0.7), (Y, 0.4)])

    def test_no_suggestion_of_the_target_on_a_face_declared_to_it(self):
        base = row(declared=S, suggestions=[(S, 0.9), (Y, 0.4)])
        change = merge_change(base, S, T)
        self.assertEqual(change['declared_name_id'], T)
        self.assertEqual(slots(change, base), [(Y, 0.4)])

    def test_no_suggestion_of_a_target_that_was_ruled_out(self):
        base = row(declared=999, suggestions=[(S, 0.9)], rejected=[T])
        self.assertEqual(slots(merge_change(base, S, T), base), [])
        base = row(declared=999, suggestions=[(S, 0.9)], rejected=[S])
        change = merge_change(base, S, T)
        self.assertEqual((change['rejected_fields'], slots(change, base)), ([T], []))

    def test_a_ruled_out_source_becomes_a_ruled_out_target(self):
        self.assertEqual(merge_change(row(declared=X, rejected=[Y, S]), S, T), {'rejected_fields': [Y, T]})
        self.assertEqual(merge_change(row(declared=X, rejected=[T, S]), S, T), {'rejected_fields': [T]})

    def test_a_face_that_doesnt_name_the_source_is_untouched(self):
        self.assertEqual(merge_change(row(declared=X, suggestions=[(T, 0.9)], rejected=[Y]), S, T), {})
        # ...even when it has oddities a merge would otherwise tidy.
        self.assertEqual(merge_change(row(declared=T, suggestions=[(T, 0.9), (Y, 0.5), (Y, 0.4)], rejected=[T]), S, T), {})

    def test_a_face_that_ends_up_the_targets_isnt_ruled_out_for_them(self):
        # The source's face that had the target ruled out (seen on prod).
        self.assertEqual(merge_change(row(declared=S, rejected=[T, Y]), S, T),
                         {'declared_name_id': T, 'rejected_fields': [Y]})
        # The target's face that had the source ruled out.
        self.assertEqual(merge_change(row(declared=T, rejected=[S]), S, T), {'rejected_fields': []})
        # Anyone else's face: "not the source" is "not the target" now.
        self.assertEqual(merge_change(row(declared=X, rejected=[S]), S, T), {'rejected_fields': [T]})

    def test_a_carried_rule_out_drops_the_target_from_the_suggestions(self):
        # Seen on prod: a face suggesting the target (twice) that ruled out
        # the source would otherwise suggest someone it rules out.
        base = row(declared=999, suggestions=[(T, 0.59), (Y, 0.61), (T, 0.59), (X, 0.58)], rejected=[S])
        change = merge_change(base, S, T)
        self.assertEqual(change['rejected_fields'], [T])
        self.assertEqual(slots(change, base), [(Y, 0.61), (X, 0.58)])

    def test_carrying_a_rule_out_doesnt_touch_unrelated_suggestions(self):
        base = row(declared=999, suggestions=[(Y, 0.5), (Y, 0.4)], rejected=[S])
        self.assertEqual(merge_change(base, S, T), {'rejected_fields': [T]})


class PersonMergeApiTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.ignore = Person.objects.get(person_name='.ignore')
        self.bob = _person('Bob')
        self.robert = _person('Robert')
        self.carol = _person('Carol')
        self.bob.birth_date = timezone.now().date().replace(year=1990)
        self.bob.save()

    # --- helpers ---

    def face(self, declared=None, suggestions=(), **extra):
        fields = dict(extra)
        for i, (p, w) in enumerate(suggestions, start=1):
            fields[f'poss_ident{i}'] = p
            fields[f'weight_{i}'] = w
        return self.make_face(self.image, declared_name=declared or self.blank, **fields)

    def merge(self, source, target, expect=200, client=None, **extra):
        resp = (client or self.client).post(f'/api/people/{source.id}/merge/',
                                            {'target_id': target.id, **extra}, format='json')
        self.assertEqual(resp.status_code, expect, resp.content[:300])
        return resp.json()

    def undo(self, token, expect=200, **extra):
        resp = self.client.post('/api/people/undo_merge/', {'undo_token': token, **extra}, format='json')
        self.assertEqual(resp.status_code, expect, resp.content[:300])
        return resp.json()

    def state(self, face):
        return Face.objects.filter(id=face.id).values(*STATE_FIELDS).get()

    def listed_names(self, **params):
        return listed_names(self.client, **params)

    # --- the merge ---

    def test_every_face_moves_and_keeps_its_verification(self):
        verified = [self.face(self.bob, validated=True, verification_cluster_group=2) for _ in range(3)]
        unverified = [self.face(self.bob) for _ in range(2)]
        already = self.face(self.robert, validated=True)

        reply = self.merge(self.bob, self.robert)

        self.assertEqual((reply['faces'], reply['verified']), (5, 3))
        for f in verified + unverified + [already]:
            self.assertEqual(self.state(f)['declared_name_id'], self.robert.id)
        self.assertTrue(all(self.state(f)['validated'] for f in verified))
        self.assertFalse(any(self.state(f)['validated'] for f in unverified))
        self.assertIsNone(self.state(verified[0])['verification_cluster_group'])

    def test_no_2000_face_cap(self):
        # The old frontend merge fetched one page of the source's faces (2,000)
        # and reported success (AUDIT.md H3).
        template = self.face(self.bob)
        Face.objects.bulk_create([
            Face(declared_name=self.bob, source_image_file=self.image, face_thumbnail=template.face_thumbnail.name,
                 box_left=1, box_top=1, box_right=30, box_bottom=30)
            for _ in range(2100)
        ])
        reply = self.merge(self.bob, self.robert)
        self.assertEqual(reply['faces'], 2101)
        self.assertFalse(Face.objects.filter(declared_name=self.bob).exists())

    def test_suggestions_move_as_suggestions(self):
        f = self.face(suggestions=[(self.bob, 0.8), (self.carol, 0.4)])
        both = self.face(suggestions=[(self.robert, 0.5), (self.bob, 0.9)])

        reply = self.merge(self.bob, self.robert)

        self.assertEqual(reply['suggestions'], 2)
        s = self.state(f)
        self.assertEqual((s['declared_name_id'], s['poss_ident1_id'], s['weight_1'], s['poss_ident2_id']),
                         (self.blank.id, self.robert.id, 0.8, self.carol.id))
        s = self.state(both)
        self.assertEqual((s['poss_ident1_id'], s['weight_1'], s['poss_ident2_id']), (self.robert.id, 0.9, None))

    def test_rejections_carry_over(self):
        f = self.face(self.carol, rejected_fields=[self.bob.id])
        self.assertEqual(self.merge(self.bob, self.robert)['rejections'], 1)
        self.assertEqual(self.state(f)['rejected_fields'], [self.robert.id])

    def test_the_source_is_hidden_and_the_target_keeps_its_details(self):
        self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        self.bob.refresh_from_db()
        self.robert.refresh_from_db()
        self.assertIsNotNone(self.bob.remove_after)
        self.assertGreater(self.bob.remove_after, timezone.now() + timedelta(hours=24))
        self.assertEqual(reply['remove_after'], self.bob.remove_after.isoformat())
        self.assertIsNone(self.robert.birth_date)
        self.assertEqual(self.robert.person_name, 'Robert')

    def test_the_source_drops_out_of_every_list(self):
        self.face(self.bob)
        self.face(self.robert)
        self.assertIn('Bob', self.listed_names())
        # No cache.clear() here: the merge drops the cached list itself, once
        # it's committed.
        with self.captureOnCommitCallbacks(execute=True):
            self.merge(self.bob, self.robert)
        self.assertNotIn('Bob', self.listed_names())
        self.assertNotIn('Bob', self.listed_names(names_only='true'))
        self.assertNotIn('Bob', self.listed_names(search='Bo'))
        light = self.client.get('/api/person_list/', {'lightweight': 'true'}).json()['results']
        self.assertNotIn('Bob', {r['person_name'] for r in light})
        self.assertNotIn('Bob', self.client.get('/api/mobile/name_list/').json()['name_list'])

    def test_reply_counts_and_preview(self):
        self.face(self.bob, validated=True)
        self.face(self.bob)
        self.face(suggestions=[(self.bob, 0.7)])
        self.face(self.carol, rejected_fields=[self.bob.id])
        preview = self.client.get(f'/api/people/{self.bob.id}/merge_preview/').json()
        self.assertEqual(preview, {'faces': 2, 'verified': 1, 'suggestions': 1, 'rejections': 1})
        reply = self.merge(self.bob, self.robert)
        self.assertEqual({k: reply[k] for k in preview}, preview)
        self.assertEqual(reply['source'], {'id': self.bob.id, 'person_name': 'Bob'})
        self.assertEqual(reply['target'], {'id': self.robert.id, 'person_name': 'Robert'})

    def test_merges_that_arent_allowed(self):
        self.assertIn('themselves', self.merge(self.bob, self.bob, expect=400)['error'])
        self.assertIn('special', self.merge(self.ignore, self.bob, expect=400)['error'])
        self.assertIn('special', self.merge(self.bob, self.blank, expect=400)['error'])
        resp = self.client.post('/api/people/999999/merge/', {'target_id': self.bob.id}, format='json')
        self.assertEqual(resp.status_code, 404)
        resp = self.client.post(f'/api/people/{self.bob.id}/merge/', {'target_id': 'x'}, format='json')
        self.assertEqual(resp.status_code, 400)
        self.merge(self.carol, self.robert)
        self.assertIn('already merged', self.merge(self.carol, self.bob, expect=409)['error'])
        self.assertIn('already merged', self.merge(self.bob, self.carol, expect=409)['error'])

    def test_admin_only(self):
        user = User.objects.create_user(username='not_admin', password='pw123456')
        client = APIClient()
        client.force_authenticate(user=user)
        f = self.face(self.bob)
        self.merge(self.bob, self.robert, expect=403, client=client)
        self.assertEqual(client.get(f'/api/people/{self.bob.id}/merge_preview/').status_code, 403)
        self.assertEqual(client.post('/api/people/undo_merge/', {'undo_token': 'x'}, format='json').status_code, 403)
        self.assertEqual(self.state(f)['declared_name_id'], self.bob.id)

    def test_a_retry_gets_the_first_reply(self):
        self.face(self.bob)
        first = self.merge(self.bob, self.robert, request_id='abc')
        again = self.merge(self.bob, self.robert, request_id='abc')
        self.assertEqual(first, again)

    def test_tells_the_classifier_both_galleries_changed(self):
        self.face(self.bob)
        with self.captureOnCommitCallbacks(execute=True):
            self.merge(self.bob, self.robert)
        self.assertLessEqual({self.bob.id, self.robert.id}, set(gallery_changes.changed_since_marked()))

    def test_a_face_locked_elsewhere_means_nothing_changes(self):
        f = self.face(self.bob)
        with mock.patch.object(bulk_faces, '_locked_rows', side_effect=bulk_faces.FacesBusy):
            resp = self.client.post(f'/api/people/{self.bob.id}/merge/', {'target_id': self.robert.id},
                                    format='json')
        self.assertEqual(resp.status_code, 503)
        self.bob.refresh_from_db()
        self.assertIsNone(self.bob.remove_after)
        self.assertEqual(self.state(f)['declared_name_id'], self.bob.id)

    # --- a page still showing the merged-away person ---

    def test_faces_cant_be_sent_to_a_merged_away_person(self):
        f = self.face(suggestions=[(self.carol, 0.5)])
        self.merge(self.bob, self.robert)
        resp = self.client.patch('/api/faces/bulk_operation/', {
            'face_id_list': [f.id], 'operation': 'confirm_proposed', 'current_person_id': self.bob.id,
        }, format='json')
        self.assertEqual(resp.status_code, 409)
        resp = self.client.patch(f'/api/faces/{f.id}/assign_face_to_person/', {'declared_name_key': self.bob.id},
                                 format='json')
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(self.state(f)['declared_name_id'], self.blank.id)

    def test_the_name_is_free_again(self):
        self.merge(self.bob, self.robert)
        resp = self.client.put(f'/api/people/{self.carol.id}/rename/', {'person_name': 'Bob'}, format='json')
        self.assertEqual(resp.status_code, 200, resp.content)

    # --- undo and redo ---

    def test_undo_puts_everything_back(self):
        faces = [
            self.face(self.bob, validated=True, verification_cluster_group=1),
            self.face(suggestions=[(self.robert, 0.4), (self.bob, 0.6)]),
            self.face(self.carol, rejected_fields=[self.bob.id, self.robert.id]),
        ]
        before = [self.state(f) for f in faces]
        reply = self.merge(self.bob, self.robert)

        undone = self.undo(reply['undo_token'])

        self.assertEqual((undone['applied'], undone['skipped']), (3, []))
        self.assertEqual([self.state(f) for f in faces], before)
        self.bob.refresh_from_db()
        self.assertIsNone(self.bob.remove_after)
        self.assertIn('Bob', self.listed_names())

    def test_undo_leaves_a_face_changed_since(self):
        moved, changed = self.face(self.bob), self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        Face.objects.filter(id=changed.id).update(validated=True)
        undone = self.undo(reply['undo_token'])
        self.assertEqual(undone['skipped'], [{'id': changed.id, 'reason': 'changed_since'}])
        self.assertEqual(self.state(moved)['declared_name_id'], self.bob.id)
        self.assertEqual(self.state(changed)['declared_name_id'], self.robert.id)

    def test_undo_twice_is_harmless(self):
        f = self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        self.undo(reply['undo_token'])
        again = self.undo(reply['undo_token'])
        self.assertEqual((again['applied'], again['skipped']), (1, []))
        self.assertEqual(self.state(f)['declared_name_id'], self.bob.id)

    def test_redo_is_a_fresh_merge(self):
        f = self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        self.undo(reply['undo_token'])
        newer = self.face(self.bob)  # tagged after the undo
        redo = self.merge(self.bob, self.robert)
        self.assertEqual(redo['faces'], 2)
        self.assertEqual(self.state(newer)['declared_name_id'], self.robert.id)
        self.assertEqual(self.state(f)['declared_name_id'], self.robert.id)

    def test_undo_refused_when_the_name_was_taken(self):
        f = self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        self.client.put(f'/api/people/{self.carol.id}/rename/', {'person_name': 'bob'}, format='json')
        self.assertIn('Someone else is now named', self.undo(reply['undo_token'], expect=409)['error'])
        self.bob.refresh_from_db()
        self.assertIsNotNone(self.bob.remove_after)
        self.assertEqual(self.state(f)['declared_name_id'], self.robert.id)

    def test_undo_refused_once_the_person_is_deleted(self):
        self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        person_merge.remove_hidden_people(now=timezone.now() + timedelta(days=2))
        self.assertIn('already been removed', self.undo(reply['undo_token'], expect=409)['error'])

    def test_a_big_undo_request_reaches_the_view(self):
        # Merging the biggest person on prod (33,120 faces, checked
        # 2026-12-29) makes a 1.7MB undo token. Django refuses a request body
        # over DATA_UPLOAD_MAX_MEMORY_SIZE (2.5MB) when it's read through
        # request.body; this checks nothing on the way to the view does that
        # for a JSON body, so a bigger merge can still be undone.
        big = 'x' * (2 * settings.DATA_UPLOAD_MAX_MEMORY_SIZE)
        self.assertIn("isn't valid", self.undo(big, expect=400)['error'])

    def test_the_undo_request_still_has_a_size_cap(self):
        with mock.patch.object(LargeJSONParser, 'MAX_BYTES', 1000):
            resp = self.client.post('/api/people/undo_merge/', {'undo_token': 'x' * 2000}, format='json')
        self.assertEqual(resp.status_code, 400)
        self.assertIn('too large', resp.json()['detail'])
        resp = self.client.post('/api/people/undo_merge/', b'{not json', content_type='application/json')
        self.assertEqual(resp.status_code, 400)
        self.assertIn('JSON parse error', resp.json()['detail'])

    def test_undo_needs_a_merge_bundle_and_restore_refuses_one(self):
        f = self.face(suggestions=[(self.carol, 0.5)])
        bulk = self.client.patch('/api/faces/bulk_operation/', {
            'face_id_list': [f.id], 'operation': 'confirm_proposed', 'current_person_id': self.carol.id,
        }, format='json').json()
        self.assertIn("isn't a merge", self.undo(bulk['undo_token'], expect=400)['error'])
        self.assertEqual(self.undo('garbage', expect=400)['error'], "The undo information for that action isn't valid.")

        self.face(self.bob)
        reply = self.merge(self.bob, self.robert)
        resp = self.client.patch('/api/faces/restore/', {'undo_tokens': [reply['undo_token']], 'direction': 'undo'},
                                 format='json')
        self.assertEqual(resp.status_code, 400)

    def test_merging_an_empty_person_can_still_be_undone(self):
        reply = self.merge(self.bob, self.robert)
        self.assertEqual(reply['faces'], 0)
        self.undo(reply['undo_token'])
        self.bob.refresh_from_db()
        self.assertIsNone(self.bob.remove_after)

    def test_older_undo_cant_put_faces_on_a_hidden_person(self):
        # Undo of an earlier action whose "before" names the merged-away
        # person is refused per face (person_gone), not written.
        f = self.face(suggestions=[(self.bob, 0.5), (self.carol, 0.3)])
        bulk = self.client.patch('/api/faces/bulk_operation/', {
            'face_id_list': [f.id], 'operation': 'confirm_proposed', 'current_person_id': self.carol.id,
        }, format='json').json()
        self.merge(self.bob, self.robert)
        resp = self.client.patch('/api/faces/restore/', {'undo_tokens': [bulk['undo_token']], 'direction': 'undo'},
                                 format='json').json()
        self.assertEqual(resp['skipped'], [{'id': f.id, 'reason': 'person_gone'}])
        self.assertEqual(self.state(f)['declared_name_id'], self.carol.id)


class NewPersonUndoTests(ApiTestCase):
    """Undoing a send to a new person hides the new person again
    (bulk_faces.restore_faces new_people)."""

    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.face = self.make_face(self.image, declared_name=self.blank)

    def create(self, name, face=None):
        resp = self.client.put(f'/api/faces/{(face or self.face).id}/face_to_new_person/', {'person_name': name},
                               format='json')
        self.assertEqual(resp.status_code, 200, resp.content)
        return resp.json()

    def restore(self, token, direction, expect=200):
        resp = self.client.patch('/api/faces/restore/', {'undo_tokens': [token], 'direction': direction},
                                 format='json')
        self.assertEqual(resp.status_code, expect, resp.content)
        return resp.json()

    def test_undo_hides_and_redo_brings_back(self):
        made = self.create('Dana')
        dana = Person.objects.get(id=made['new_id'])
        undone = self.restore(made['undo_token'], 'undo')
        self.assertEqual(undone['hidden_people'], [dana.id])
        dana.refresh_from_db()
        self.assertIsNotNone(dana.remove_after)
        self.assertNotIn('Dana', listed_names(self.client))
        self.assertNotIn('Dana', listed_names(self.client, search='Dan'))

        redone = self.restore(made['undo_token'], 'redo')
        self.assertEqual((len(redone['applied']), redone['skipped']), (1, []))
        dana.refresh_from_db()
        self.assertIsNone(dana.remove_after)
        self.assertEqual(Face.objects.get(id=self.face.id).declared_name_id, dana.id)

    def test_not_hidden_if_they_have_other_faces(self):
        made = self.create('Dana')
        other = self.make_face(self.image, declared_name=Person.objects.get(id=made['new_id']))
        self.assertEqual(self.restore(made['undo_token'], 'undo')['hidden_people'], [])
        self.assertIsNone(Person.objects.get(id=made['new_id']).remove_after)
        self.assertTrue(Face.objects.filter(id=other.id).exists())

    def test_the_name_can_be_used_again_and_then_redo_is_refused(self):
        made = self.create('Dana')
        self.restore(made['undo_token'], 'undo')
        again = self.create('Dana', face=self.make_face(self.image, declared_name=self.blank))
        self.assertNotEqual(again['new_id'], made['new_id'])
        resp = self.restore(made['undo_token'], 'redo', expect=409)
        self.assertIn('Someone else is now named "Dana"', resp['error'])
        self.assertEqual(Face.objects.get(id=self.face.id).declared_name_id, self.blank.id)


class RemoveHiddenPeopleTests(ApiTestCase):
    def setUp(self):
        super().setUp()
        self.image = self.make_image()
        self.blank = Person.objects.get(person_name=settings.BLANK_FACE_NAME)
        self.bob = _person('Bob')
        self.robert = _person('Robert')
        self.later = timezone.now() + timedelta(days=2)

    def test_deletes_only_people_whose_time_has_come(self):
        Person.objects.filter(id=self.bob.id).update(remove_after=timezone.now() + timedelta(hours=2))
        self.assertEqual(person_merge.remove_hidden_people(), ([], []))
        self.assertTrue(Person.objects.filter(id=self.bob.id).exists())
        self.assertEqual(person_merge.remove_hidden_people(now=self.later), (['Bob'], []))
        self.assertFalse(Person.objects.filter(id=self.bob.id).exists())
        self.assertTrue(Person.objects.filter(id=self.robert.id).exists())

    def test_a_stray_suggestion_is_dropped_not_turned_into_unassigned(self):
        f = self.make_face(self.image, declared_name=self.blank, poss_ident1=self.bob, weight_1=0.7,
                           poss_ident2=self.robert, weight_2=0.4)
        Person.objects.filter(id=self.bob.id).update(remove_after=timezone.now())
        person_merge.remove_hidden_people(now=self.later)
        f.refresh_from_db()
        self.assertEqual((f.poss_ident1_id, f.weight_1, f.poss_ident2_id), (self.robert.id, 0.4, None))

    def test_a_person_with_faces_after_all_is_put_back_and_reported(self):
        f = self.make_face(self.image, declared_name=self.bob)
        Person.objects.filter(id=self.bob.id).update(remove_after=timezone.now())
        self.assertEqual(person_merge.remove_hidden_people(now=self.later), ([], ['Bob']))
        self.bob.refresh_from_db()
        self.assertIsNone(self.bob.remove_after)
        self.assertEqual(Face.objects.get(id=f.id).declared_name_id, self.bob.id)
        self.assertTrue(ApplicationError.objects.filter(source='api.remove_hidden_people',
                                                        message__contains='Bob').exists())

    def test_the_task_is_scheduled_hourly(self):
        entry = settings.CELERY_BEAT_SCHEDULE['remove_hidden_people']
        self.assertEqual(entry['task'], 'api.remove_hidden_people')
        from api.tasks import remove_hidden_people
        self.assertEqual(remove_hidden_people.name, 'api.remove_hidden_people')


class GalleryChangesTests(ApiTestCase):
    def test_a_mark_made_after_the_read_survives_the_clear(self):
        gallery_changes.mark([1, 2])
        read_at = max(gallery_changes.changed_since_marked().values())
        with mock.patch('face_manager.gallery_changes.time.time', return_value=read_at + 5):
            gallery_changes.mark([2])
        gallery_changes.clear([1, 2], read_at)
        self.assertEqual(set(gallery_changes.changed_since_marked()), {2})

    def test_a_broken_cache_is_ignored(self):
        with mock.patch.object(cache, 'get', side_effect=ConnectionError):
            gallery_changes.mark([1])
            self.assertEqual(gallery_changes.changed_since_marked(), {})
            gallery_changes.clear([1], 0)
