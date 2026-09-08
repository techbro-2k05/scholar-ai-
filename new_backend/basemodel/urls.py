from django.urls import path

from .views import (
    AnalysisHistoryView,
    BiasDetectionsView,
    DocumentAnalysisView,
    DocumentUploadView,
    GriceWeightsView,
    LoginView,
    PaperListView,
    RefreshTokenView,
    RegisterView,
    VivaQuestionsView,
    DatasetEvaluationView,
)

app_name = 'basemodel'

urlpatterns = [
    path('auth/register/', RegisterView.as_view(), name='register'),
    path('auth/login/', LoginView.as_view(), name='login'),
    path('auth/refresh/', RefreshTokenView.as_view(), name='token_refresh'),
    path('papers/upload/', DocumentUploadView.as_view(), name='paper_upload'),
    path('papers/', PaperListView.as_view(), name='paper_list'),
    path('papers/<int:pk>/analysis/', DocumentAnalysisView.as_view(), name='paper_analysis'),
    path('papers/<int:pk>/viva-questions/', VivaQuestionsView.as_view(), name='viva_questions'),
    path('papers/<int:pk>/bias-detections/', BiasDetectionsView.as_view(), name='bias_detections'),
    path('papers/<int:pk>/analysis-history/', AnalysisHistoryView.as_view(), name='analysis_history'),
    path('grice/weights/', GriceWeightsView.as_view(), name='grice_weights'),
    path('dataset/evaluate/', DatasetEvaluationView.as_view(),name='dataset_evaluate'), # New endpoint for benchmarking dataset evaluation

]
