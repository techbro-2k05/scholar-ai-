from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path, re_path

from basemodel.frontend_views import FrontendView

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('basemodel.urls')),
    re_path(r'^.*$', FrontendView.as_view(), name='frontend'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
