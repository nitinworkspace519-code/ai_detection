# ai_detector/urls.py
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    # Admin Panel 
    path('admin/', admin.site.urls),

    # Detection App URLs (Our main app)
    path('', include('detection.urls')),

    # Optional: API endpoints (if you want to build REST API later)
    # path('api/', include('detection.api.urls')),
]

# Serve media files (images, videos, thumbnails) during development
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

# Optional: Custom 404 & 500 error pages
handler404 = 'detection.views.custom_404'
handler500 = 'detection.views.custom_500'