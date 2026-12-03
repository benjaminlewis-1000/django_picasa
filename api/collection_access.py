"""Per-user PhotoCollection access control for the API layer.

filepopulator.models.visible_collection_ids_for_user() is the single
source of truth for "which collections can this user see" (None = no
restriction, for an admin or anonymous caller; otherwise a real,
possibly-empty id list). Everything here is just that same answer
expressed as a filter against a specific model's queryset.

Kept here rather than in filepopulator/models.py (where
visible_collection_ids_for_user itself lives) because filtering
Face/Person needs face_manager models, and filepopulator deliberately
never imports face_manager (a longstanding rule elsewhere in this
codebase, to avoid a circular import -- face_manager already imports
*from* filepopulator at module load time).

ImageFile/VideoFile are restricted by their own `collections` M2M (the
"visible from" set -- see PhotoCollection's own docstring); Directory
by its singular `collection` FK (its one "home"); Face by its source
image/video's `collections`; Person (for the sidebar's default view
only -- an explicit `search` always bypasses this, since cross-
collection identity assignment is intentionally still allowed) by
whether it has at least one declared face in a visible collection.
"""
from django.db.models import Q

from filepopulator.models import visible_collection_ids_for_user


def filter_images_by_user_access(queryset, user):
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return queryset
    return queryset.filter(collections__in=ids).distinct()


def filter_videos_by_user_access(queryset, user):
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return queryset
    return queryset.filter(collections__in=ids).distinct()


def filter_directories_by_user_access(queryset, user):
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return queryset
    return queryset.filter(collection__in=ids)


def face_visibility_q(user):
    """A Q() restricting a Face queryset to faces whose source media is
    visible to `user` -- Q() (an unconditional no-op) for an admin or
    anonymous caller, so it's always safe to unconditionally AND this
    into any other Q() a caller is already building, with no separate
    "is this user restricted at all" branch needed at each call site."""
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return Q()
    return Q(source_image_file__collections__in=ids) | Q(source_video_file__collections__in=ids)


def filter_faces_by_user_access(queryset, user):
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return queryset
    return queryset.filter(face_visibility_q(user)).distinct()


def filter_people_by_user_access(queryset, user, search=None):
    """The sidebar's default view: for a non-admin user with no
    explicit search term, only people with at least one DECLARED face
    in a collection they can see. A `search` term bypasses this
    entirely -- a non-admin can still look up and assign a face to
    someone outside their own collection (cross-collection identity is
    useful), it's just not offered by default."""
    if search:
        return queryset
    ids = visible_collection_ids_for_user(user)
    if ids is None:
        return queryset
    return queryset.filter(
        Q(face_declared__source_image_file__collections__in=ids) |
        Q(face_declared__source_video_file__collections__in=ids)
    ).distinct()
