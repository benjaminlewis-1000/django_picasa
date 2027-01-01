
from django.conf.urls import include
from rest_framework import routers
from api import views
from api import mobile_views
from api import geocode_views
from api import upload_views
from api import photos_watch_views
from api import rotation_review_views
from api import media_timeline_views
from django.urls import path
from rest_framework.authtoken.views import obtain_auth_token  # <-- Here

# app_name = 'api'

router = routers.DefaultRouter()
router.register(r'users', views.UserViewSet)
router.register(r'mygroups', views.GroupViewSet)
router.register(r'images', views.ImageViewSet)
router.register(r'videos', views.VideoViewSet)
router.register(r'directories', views.DirectoryViewSet)
router.register(r'faces', views.FaceViewSet)
router.register(r'people', views.PersonViewSet)
router.register(r'parameters', views.ParameterViewSet, basename='params')
router.register(r'server_stats', views.StatsViewSet, basename='stats')
router.register(r'slideshow_configs', views.SlideshowConfigViewSet)
router.register(r'schedule_rules', views.ScheduleRuleViewSet)
router.register(r'camera_gps_backfill_config', views.CameraGpsBackfillConfigViewSet, basename='camera_gps_backfill_config')
router.register(r'application_errors', views.ApplicationErrorViewSet, basename='application_errors')
router.register(r'video_face_extraction', views.VideoFaceExtractionViewSet, basename='video_face_extraction')
router.register(r'windowed_classification_config', views.WindowedClassificationConfigViewSet, basename='windowed_classification_config')
router.register(r'photo_collection_config', views.PhotoCollectionConfigViewSet, basename='photo_collection_config')
# router.register(r'request-token', obtain_auth_token)

# TODO: Add a 'Help' section or something. 


# Requesting a token: https://simpleisbetterthancomplex.com/tutorial/2018/11/22/how-to-implement-token-authentication-using-django-rest-framework.html#user-requesting-a-token
# http post https://picasa.exploretheworld.tech/api/request-token/ username=benjamin password=********
urlpatterns = [
    # path('request-token/', obtain_auth_token, name='api_token_auth'),
    # url(r'^', include(router.urls)),
    path('', include(router.urls)),
    path(r'image_list/', views.filteredImagesView.as_view(), name='image_list'),
    path(r'slideshow/active_config/', views.ActiveSlideshowConfigView.as_view(), name='active_slideshow_config'),
    path(r'csrf/', views.CsrfCookieView.as_view(), name='csrf_cookie'),
    path(r'paginate_obj_ids/<int:id>/<slug:field>', views.PersonParamView.as_view(), name='face_pages'),
    path(r'person_list/', views.PersonListView.as_view(), name='person_list'),
    path(r'folder_list/', views.FolderListView.as_view(), name='folder_list'),
    path(r'keyed_image/<slug:type>/', views.KeyedImageView.as_view(), name='keyed_image'),
    path(r'keyed_video/<int:id>/', views.KeyedVideoView.as_view(), name='keyed_video'),
    path(r'authelia_state/', views.AutheliaStateView.as_view(), name='authelia_state'),
    path(r'clean_logout/', views.CleanLogoutView.as_view(), name='clean_logout'),
    path(r'mobile/confident_unlabeled/', mobile_views.ConfidentUnlabeledView.as_view(), name='unlabeled'),
    path(r'mobile/labeling_groups/', mobile_views.LabelingGroupsView.as_view(), name='labeling_groups'),
    path(r'mobile/unlabeled_instance/<int:id>/', mobile_views.UnlabeledMobileInfo.as_view(), name='unlabeled_instances'),
    path(r'mobile/reset/<int:id>/', mobile_views.ResetFace.as_view(), name='reset'),
    path(r'mobile/reject_proposed/<int:id>/', mobile_views.RejectAllProposed.as_view(), name='reject_proposed'),
    path(r'mobile/name_list/', mobile_views.MobileNameList.as_view(), name='name_list'),
    path(r'mobile/ignore_candidates/', mobile_views.IgnoreCandidatesList.as_view(), name='ignore_candidates'),
    path(r'mobile/bulk_confirm_ignore/', mobile_views.BulkConfirmIgnore.as_view(), name='bulk_confirm_ignore'),
    path(r'mobile/hide/', mobile_views.HideFromMobile.as_view(), name='mobile_hide'),
    path(r'mobile/verify_candidates/', mobile_views.VerifyCandidatesList.as_view(), name='verify_candidates'),
    path(r'mobile/verify_ignore_candidates/', mobile_views.VerifyIgnoreCandidatesList.as_view(), name='verify_ignore_candidates'),
    path(r'mobile/bulk_verify/', mobile_views.BulkVerify.as_view(), name='bulk_verify'),
    path(r'rotation_review/', rotation_review_views.RotationReviewListView.as_view(), name='rotation_review'),
    path(r'rotation_review/bulk_action/', rotation_review_views.RotationReviewBulkActionView.as_view(), name='rotation_review_bulk_action'),
    path(r'rotation_review/restore/', rotation_review_views.RotationReviewRestoreView.as_view(), name='rotation_review_restore'),
    path(r'geocode_review/', geocode_views.GeocodeReviewListView.as_view(), name='geocode_review'),
    path(r'geocode_review/action/', geocode_views.GeocodeReviewActionView.as_view(), name='geocode_review_action'),
    path(r'geocode_review/search_places/', geocode_views.GeocodeReviewSearchPlacesView.as_view(), name='geocode_review_search_places'),
    path(r'upload/', upload_views.UploadFileView.as_view(), name='upload_file'),
    path(r'upload/chunked/init/', upload_views.InitChunkedUploadView.as_view(), name='upload_chunked_init'),
    path(r'upload/chunked/<uuid:upload_id>/chunk/<int:index>/', upload_views.UploadChunkView.as_view(), name='upload_chunk'),
    path(r'upload/chunked/<uuid:upload_id>/status/', upload_views.ChunkedUploadStatusView.as_view(), name='upload_chunk_status'),
    path(r'upload/chunked/<uuid:upload_id>/complete/', upload_views.CompleteChunkedUploadView.as_view(), name='upload_chunk_complete'),
    path(r'google_photos/credentials/', photos_watch_views.GooglePhotosCredentialView.as_view(), name='google_photos_credentials'),
    path(r'google_photos/oauth/start/', photos_watch_views.GooglePhotosOAuthStartView.as_view(), name='google_photos_oauth_start'),
    path(r'google_photos/oauth/callback/', photos_watch_views.GooglePhotosOAuthCallbackView.as_view(), name='google_photos_oauth_callback'),
    path(r'google_photos/watch/', photos_watch_views.WatchedAlbumListView.as_view(), name='google_photos_watch_list'),
    path(r'google_photos/watch/<int:album_id>/', photos_watch_views.WatchedAlbumDetailView.as_view(), name='google_photos_watch_detail'),
    path(r'google_photos/watch/<int:album_id>/session/init/', photos_watch_views.WatchedAlbumSessionInitView.as_view(), name='google_photos_session_init'),
    path(r'google_photos/watch/<int:album_id>/session/<str:session_id>/poll/', photos_watch_views.WatchedAlbumSessionPollView.as_view(), name='google_photos_session_poll'),
    path(r'google_photos/watch/<int:album_id>/session/<str:session_id>/complete/', photos_watch_views.WatchedAlbumSessionCompleteView.as_view(), name='google_photos_session_complete'),
    path(r'media_timeline/people/', media_timeline_views.MediaTimelinePeopleView.as_view(), name='media_timeline_people'),
    path(r'media_timeline/counts/', media_timeline_views.MediaTimelineCountsView.as_view(), name='media_timeline_counts'),
    path(r'frontend_settings/<str:key>/', views.FrontendSettingView.as_view(), name='frontend_setting'),
]
