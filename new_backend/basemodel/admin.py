from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import User

from .models import DocumentAnalysis, GriceWeights, UserProfile


class UserProfileInline(admin.StackedInline):
    model = UserProfile
    can_delete = False
    verbose_name_plural = 'Profile'
    fk_name = 'user'


class UserAdmin(BaseUserAdmin):
    inlines = (UserProfileInline,)
    list_display = ('username', 'email', 'first_name', 'last_name', 'is_staff', 'get_student_name')
    list_select_related = ('profile',)

    def get_student_name(self, instance):
        return instance.profile.student_name if hasattr(instance, 'profile') else '-'
    get_student_name.short_description = 'Student Name'

    def get_inline_instances(self, request, obj=None):
        if not obj:
            return list()
        return super().get_inline_instances(request, obj)


@admin.register(DocumentAnalysis)
class DocumentAnalysisAdmin(admin.ModelAdmin):
    list_display = (
        'id', 'original_filename', 'user', 'uploaded_at',
        'analysis_status', 'bias_score', 'quality_score',
    )
    list_filter = ('analysis_status', 'uploaded_at')
    search_fields = ('original_filename', 'user__username', 'user__email')
    readonly_fields = ('uploaded_at', 'analysis_started_at', 'analysis_completed_at')


@admin.register(GriceWeights)
class GriceWeightsAdmin(admin.ModelAdmin):
    list_display = ('user', 'quantity', 'quality', 'relevance', 'manner', 'updated_at')
    search_fields = ('user__username', 'user__email')


admin.site.unregister(User)
admin.site.register(User, UserAdmin)
