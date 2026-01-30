from django.urls import path
from . import views

app_name = "detection"

urlpatterns = [
    # Pages
    path("", views.HomeView.as_view(), name="home"),
    path("upload/", views.UploadView.as_view(), name="upload"),
    path("results/<uuid:pk>/", views.ResultsView.as_view(), name="results"),
    path("history/", views.HistoryView.as_view(), name="history"),

    # API endpoints (used by upload.html AJAX)
    path("api/upload/", views.APIUploadView.as_view(), name="api_upload"),
    path("api/status/<uuid:pk>/", views.APIStatusView.as_view(), name="api_status"),
    path("api/results/<uuid:pk>/", views.APIResultsView.as_view(), name="api_results"),
    path("api/detect/<uuid:pk>/", views.APIDetectView.as_view(), name="api_detect"),
    path("api/delete/<uuid:pk>/", views.APIDeleteView.as_view(), name="api_delete"),
]