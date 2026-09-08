import logging
import os

from django.db import transaction
from django.contrib.auth.models import User
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import status, views
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from .models import BiasDetection, DocumentAnalysis, GriceWeights, VivaQuestion
from .serializers import (
    DocumentAnalysisSerializer,
    GriceWeightsSerializer,
    UserRegistrationSerializer,
    VivaQuestionSerializer,
    BiasDetectionSerializer,
    AnalysisHistorySerializer,
)
from .tasks import analyze_document, evaluate_viva_answer
from .throttles import (
    AnalysisRateThrottle,
    GriceWeightsThrottle,
    LoginRateThrottle,
    UploadRateThrottle,
)
from .models import AnalysisHistory

logger = logging.getLogger(__name__)


def user_role(request):
    return getattr(request.user, 'profile', None).role if hasattr(request.user, 'profile') else 'student'


class RegisterView(views.APIView):
    permission_classes = [AllowAny]

    def post(self, request):
        serializer = UserRegistrationSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        with transaction.atomic():
            user = serializer.save()
            profile = user.profile

        return Response(
            {
                'user_id': user.id,
                'username': user.username,
                'email': user.email,
                'profile': {
                    'student_name': profile.student_name,
                    'branch': profile.branch,
                    'year': profile.year,
                    'role': profile.role,
                },
            },
            status=status.HTTP_201_CREATED,
        )


class LoginView(TokenObtainPairView):
    permission_classes = [AllowAny]
    throttle_classes = [LoginRateThrottle]

    def post(self, request, *args, **kwargs):
        response = super().post(request, *args, **kwargs)
        if response.status_code != 200:
            return Response(
                {'error': 'Invalid username or password'},
                status=status.HTTP_401_UNAUTHORIZED,
            )
        logged_in_user = User.objects.filter(username=request.data.get('username')).select_related('profile').first()
        profile = getattr(logged_in_user, 'profile', None)
        response.data['role'] = profile.role if profile else 'student'
        response.data['student_name'] = profile.student_name if profile else request.data.get('username')
        return response


class RefreshTokenView(TokenRefreshView):
    permission_classes = [AllowAny]


class DocumentUploadView(views.APIView):
    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser, FormParser]
    throttle_classes = [UploadRateThrottle]

    def post(self, request):
        if 'pdf_file' not in request.FILES:
            return Response({'error': 'No PDF file uploaded'}, status=status.HTTP_400_BAD_REQUEST)

        pdf_file = request.FILES['pdf_file']
        title = pdf_file.name

        if not pdf_file.name.lower().endswith('.pdf'):
            return Response({'error': 'Only PDF files are allowed'}, status=status.HTTP_400_BAD_REQUEST)

        document_analysis = None
        try:
            with transaction.atomic():
                document_analysis = DocumentAnalysis.objects.create(
                    user=request.user,
                    original_filename=pdf_file.name,
                    title=title,
                    document=pdf_file,
                    analysis_status='pending',
                )

            analyze_document(document_analysis.id, document_analysis.document.path)

            return Response(
                {'status': 'success', 'paper_id': document_analysis.id},
                status=status.HTTP_200_OK,
            )
        except Exception as exc:
            logger.exception('Upload/analysis failed')
            if document_analysis and document_analysis.pk:
                document_analysis.delete()
            return Response(
                {'error': f'Failed to process upload: {exc}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class DocumentAnalysisView(views.APIView):
    permission_classes = [IsAuthenticated]
    throttle_classes = [AnalysisRateThrottle]

    def get(self, request, pk):
        if user_role(request) == 'ta':
            document_analysis = get_object_or_404(DocumentAnalysis, id=pk)
        else:
            document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)

        if document_analysis.analysis_status == 'failed':
            return Response(
                {
                    'status': 'failed',
                    'error_message': document_analysis.error_message,
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        if document_analysis.analysis_status != 'completed':
            return Response(
                {
                    'status': document_analysis.analysis_status,
                    'message': 'Analysis in progress',
                },
                status=status.HTTP_202_ACCEPTED,
            )

        serializer = DocumentAnalysisSerializer(document_analysis, context={'request': request})
        return Response(serializer.data, status=status.HTTP_200_OK)


class PaperListView(views.APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        if user_role(request) == 'ta':
            papers = DocumentAnalysis.objects.all().order_by('-uploaded_at')
        else:
            papers = DocumentAnalysis.objects.filter(user=request.user).order_by('-uploaded_at')
        data = [
            {
                'id': p.id,
                'title': p.title or p.original_filename,
                'filename': p.original_filename,
                'uploaded_at': p.uploaded_at,
                'analysis_status': p.analysis_status,
                'bias_score': p.bias_score,
                'quality_score': p.quality_score,
                'student': p.user.username,
            }
            for p in papers
        ]
        return Response(data)


class GriceWeightsView(views.APIView):
    permission_classes = [IsAuthenticated]
    throttle_classes = [GriceWeightsThrottle]

    def post(self, request):
        if user_role(request) != 'ta':
            return Response({'error': 'Only teaching assistants can update global Grice weights.'}, status=status.HTTP_403_FORBIDDEN)

        required = ['quantity', 'quality', 'relevance', 'manner']
        if not all(field in request.data for field in required):
            return Response(
                {'error': 'All four Grice weight fields are required'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            weights = {field: int(request.data[field]) for field in required}
        except (TypeError, ValueError):
            return Response(
                {'error': 'Weights must be integers'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if sum(weights.values()) != 100:
            return Response(
                {'error': f"Weights must sum to 100, got {sum(weights.values())}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        grice_weights, _ = GriceWeights.objects.update_or_create(
            user=None,
            is_global=True,
            defaults=weights,
        )
        return Response(
            {
                'message': 'Global Grice weights updated successfully',
                'weights': GriceWeightsSerializer(grice_weights).data,
            },
            status=status.HTTP_200_OK,
        )

    def get(self, request):
        weights = GriceWeights.objects.filter(user__isnull=True, is_global=True).first()
        if not weights:
            return Response(
                {'quantity': 25, 'quality': 25, 'relevance': 25, 'manner': 25},
            )
        return Response(GriceWeightsSerializer(weights).data)


class VivaQuestionsView(views.APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, pk):
        if user_role(request) == 'ta':
            document_analysis = get_object_or_404(DocumentAnalysis, id=pk)
        else:
            document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)
        questions = VivaQuestion.objects.filter(document_analysis=document_analysis)
        data = []
        for question in questions:
            item = VivaQuestionSerializer(question).data
            if user_role(request) == 'student' and question.status not in {'locked', 'marked', 'overridden'}:
                item['model_answer'] = None
            data.append(item)
        return Response(data)

    def post(self, request, pk):
        document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)
        question_id = request.data.get('question_id')
        user_answer = request.data.get('answer')

        if not question_id or not user_answer:
            return Response(
                {'error': 'Question ID and answer are required'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        viva_question = get_object_or_404(
            VivaQuestion,
            document_analysis=document_analysis,
            id=question_id,
        )
        if viva_question.status in {'locked', 'marked', 'overridden'}:
            return Response(
                {'error': 'Locked answers cannot be edited or resubmitted.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        viva_question.user_answer = user_answer
        viva_question.answered_at = timezone.now()
        viva_question.status = 'submitted'
        viva_question.user_score = request.data.get('score')
        viva_question.feedback = request.data.get('feedback')
        viva_question.save()

        return Response({'message': 'Answer saved successfully'}, status=status.HTTP_200_OK)

    def put(self, request, pk):
        if user_role(request) == 'ta':
            question_id = request.data.get('question_id')
            viva_question = get_object_or_404(
                VivaQuestion,
                document_analysis_id=pk,
                id=question_id,
            )
            if viva_question.status not in {'locked', 'marked', 'overridden'}:
                return Response(
                    {'error': 'TA overrides are available after the student locks the answer.'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if 'ta_override_score' not in request.data:
                return Response(
                    {'error': 'ta_override_score is required'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            try:
                override_score = float(request.data['ta_override_score'])
            except (TypeError, ValueError):
                return Response(
                    {'error': 'TA score must be a number between 0 and 10'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            if not 0 <= override_score <= 10:
                return Response(
                    {'error': 'TA score must be between 0 and 10'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            viva_question.ta_override_score = override_score
            viva_question.status = 'overridden'
            viva_question.save(update_fields=['ta_override_score', 'status'])
            return Response(VivaQuestionSerializer(viva_question).data, status=status.HTTP_200_OK)

        document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)
        question_id = request.data.get('question_id')
        lock = request.data.get('lock', False)
        viva_question = get_object_or_404(
            VivaQuestion,
            document_analysis=document_analysis,
            id=question_id,
        )
        if viva_question.status in {'locked', 'marked', 'overridden'} and not lock:
            return Response(
                {'error': 'Locked answers cannot be edited or resubmitted.'},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if lock:
            if not viva_question.user_answer:
                return Response(
                    {'error': 'Submit an answer before locking it.'},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            viva_question.status = 'locked'
            viva_question.locked_at = timezone.now()
        else:
            viva_question.status = 'submitted'
        viva_question.save()
        if lock:
            try:
                evaluate_viva_answer(viva_question)
                viva_question.refresh_from_db()
            except Exception as exc:
                logger.exception('Viva answer evaluation failed for question %s', viva_question.id)
                viva_question.feedback = 'AI evaluation unavailable. A TA review is required.'
                viva_question.save(update_fields=['feedback'])
        return Response({'message': 'Answer status updated successfully'}, status=status.HTTP_200_OK)


class BiasDetectionsView(views.APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, pk):
        document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)
        biases = BiasDetection.objects.filter(document_analysis=document_analysis)
        return Response(BiasDetectionSerializer(biases, many=True).data)


class AnalysisHistoryView(views.APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, pk):
        document_analysis = get_object_or_404(DocumentAnalysis, id=pk, user=request.user)
        history = AnalysisHistory.objects.filter(document_analysis=document_analysis)
        return Response(AnalysisHistorySerializer(history, many=True).data)


class DatasetEvaluationView(views.APIView):
    """
    Dedicated endpoint for evaluating dataset PDFs.

    This endpoint intentionally does NOT:
    - create a DocumentAnalysis
    - write analysis results to the database
    - create BiasDetection/VivaQuestion records
    - modify any existing API behavior

    It only runs the existing Scholar AI evaluation pipeline
    and returns the complete result as JSON.
    """

    permission_classes = [AllowAny]
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        if 'pdf_file' not in request.FILES:
            return Response(
                {'error': 'No PDF file uploaded'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        pdf_file = request.FILES['pdf_file']

        if not pdf_file.name.lower().endswith('.pdf'):
            return Response(
                {'error': 'Only PDF files are allowed'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        temp_path = None

        try:
            import os
            import tempfile

            from .evaluation import DEFAULT_GRICE_WEIGHTS
            from .llm_providers import get_llm_provider
            from .tasks import detect_sections, extract_pdf_text

            # ---------------------------------------------------------
            # 1. Save uploaded PDF temporarily
            # ---------------------------------------------------------
            with tempfile.NamedTemporaryFile(
                suffix='.pdf',
                delete=False,
            ) as temp_file:

                for chunk in pdf_file.chunks():
                    temp_file.write(chunk)

                temp_path = temp_file.name

            # ---------------------------------------------------------
            # 2. Use YOUR EXISTING PDF extraction
            # ---------------------------------------------------------
            text = extract_pdf_text(temp_path)

            # ---------------------------------------------------------
            # 3. Use YOUR EXISTING section detection
            # ---------------------------------------------------------
            sections = detect_sections(text)

            # ---------------------------------------------------------
            # 4. Use YOUR EXISTING LLM provider
            # ---------------------------------------------------------
            llm_provider = get_llm_provider()

            # Explicitly use the benchmark weights you requested.
            grice_weights = {
                'quantity': 25,
                'quality': 25,
                'relevance': 25,
                'manner': 25,
            }

            # ---------------------------------------------------------
            # 5. Run YOUR ACTUAL Scholar AI evaluation
            # ---------------------------------------------------------
            results = llm_provider.run_full_analysis(
                sections,
                grice_weights,
            )

            # ---------------------------------------------------------
            # 6. Return EVERYTHING
            # ---------------------------------------------------------
            return Response(
                {
                    'status': 'success',
                    'filename': pdf_file.name,
                    'provider': llm_provider.__class__.__name__,
                    'model': llm_provider.model_name,
                    'grice_weights': grice_weights,

                    # The complete output of run_full_analysis()
                    'result': results,
                },
                status=status.HTTP_200_OK,
            )

        except Exception as exc:
            logger.exception(
                'Dataset evaluation failed for %s',
                pdf_file.name,
            )

            return Response(
                {
                    'status': 'failed',
                    'filename': pdf_file.name,
                    'error': str(exc),
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        finally:
            # ---------------------------------------------------------
            # 7. Always delete temporary PDF
            # ---------------------------------------------------------
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)