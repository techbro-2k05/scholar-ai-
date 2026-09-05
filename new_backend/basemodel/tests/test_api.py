import io
from unittest.mock import patch

from django.contrib.auth.models import User
from django.contrib.auth.hashers import make_password
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient

from basemodel.models import (
    AnalysisHistory,
    BiasDetection,
    DocumentAnalysis,
    GriceWeights,
    UserProfile,
    VivaQuestion,
)
from basemodel.serializers import (
    DocumentAnalysisSerializer,
    GriceWeightsSerializer,
    UserRegistrationSerializer,
)


def make_user(username='testuser', password='testpass123'):
    peppered = password + settings.PASSWORD_PEPPER
    user = User.objects.create(
        username=username,
        email=f'{username}@example.com',
        password=make_password(peppered),
    )
    UserProfile.objects.create(
        user=user,
        student_name='Test User',
        branch='Computer Science',
        year='3',
        role='student',
    )
    return user


def make_pdf(name='test.pdf'):
    return SimpleUploadedFile(
        name=name,
        content=b'%PDF-1.4 fake pdf content for testing',
        content_type='application/pdf',
    )


TEST_REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': [
        'rest_framework_simplejwt.authentication.JWTAuthentication',
    ],
    'DEFAULT_PERMISSION_CLASSES': [
        'rest_framework.permissions.IsAuthenticated',
    ],
    'DEFAULT_THROTTLE_CLASSES': [],
    'DEFAULT_THROTTLE_RATES': {},
}


@override_settings(MEDIA_ROOT='/tmp/ai_ta_test_media', REST_FRAMEWORK=TEST_REST_FRAMEWORK)
class ModelTests(TestCase):
    def setUp(self):
        self.user = make_user()
        self.document = DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='test_paper.pdf',
            title='Test Paper',
            document=make_pdf(),
            analysis_status='completed',
            bias_summary='Test bias summary',
            bias_score=0.3,
            quality_score=85.0,
            grice_coverage={'quantity': 80, 'quality': 75, 'relevance': 90, 'manner': 85},
            viva_questions=[{'bloom_level': 'understand', 'question_text': 'Q?', 'model_answer': 'A.'}],
        )

    def test_user_profile_creation(self):
        self.assertEqual(self.user.profile.student_name, 'Test User')

    def test_document_analysis_creation(self):
        self.assertEqual(self.document.bias_score, 0.3)
        self.assertEqual(self.document.user, self.user)

    def test_grice_weights_validation(self):
        valid = GriceWeights(user=self.user, quantity=30, quality=30, relevance=20, manner=20)
        valid.full_clean()

        invalid = GriceWeights(user=self.user, quantity=40, quality=30, relevance=20, manner=5)
        with self.assertRaises(ValidationError):
            invalid.full_clean()

    def test_get_grice_coverage_display(self):
        result = self.document.get_grice_coverage_display()
        self.assertEqual(result['Quantity'], 80)

    def test_get_viva_questions_count(self):
        self.assertEqual(self.document.get_viva_questions_count(), 1)


@override_settings(MEDIA_ROOT='/tmp/ai_ta_test_media', LLM_PROVIDER='mock', REST_FRAMEWORK=TEST_REST_FRAMEWORK)
class APITests(TestCase):
    def setUp(self):
        from basemodel.views import (
            DocumentAnalysisView,
            DocumentUploadView,
            GriceWeightsView,
            LoginView,
        )
        LoginView.throttle_classes = []
        DocumentUploadView.throttle_classes = []
        DocumentAnalysisView.throttle_classes = []
        GriceWeightsView.throttle_classes = []

        self.client = APIClient()
        self.user = make_user()
        self.other_user = make_user('otheruser', 'otherpass123')

    def _auth(self, user=None):
        user = user or self.user
        res = self.client.post('/api/auth/login/', {
            'username': user.username,
            'password': 'testpass123' if user == self.user else 'otherpass123',
        }, format='json')
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {res.data["access"]}')

    def test_register(self):
        res = self.client.post('/api/auth/register/', {
            'username': 'newuser',
            'email': 'new@example.com',
            'password': 'newpass123',
            'student_name': 'New User',
            'branch': 'Physics',
            'year': '2',
            'role': 'student',
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_201_CREATED)
        self.assertIn('user_id', res.data)
        self.assertTrue(UserProfile.objects.filter(user__username='newuser').exists())

    def test_login_valid(self):
        res = self.client.post('/api/auth/login/', {
            'username': 'testuser',
            'password': 'testpass123',
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertIn('access', res.data)

    def test_login_invalid(self):
        res = self.client.post('/api/auth/login/', {
            'username': 'testuser',
            'password': 'wrongpass',
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_401_UNAUTHORIZED)

    @patch('basemodel.views.analyze_document')
    def test_upload_pdf(self, mock_analyze):
        self._auth()
        res = self.client.post('/api/papers/upload/', {
            'pdf_file': make_pdf(),
        }, format='multipart')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertEqual(res.data['status'], 'success')
        mock_analyze.assert_called_once()
        self.assertEqual(DocumentAnalysis.objects.get().title, 'test.pdf')

    def test_upload_missing_file(self):
        self._auth()
        res = self.client.post('/api/papers/upload/', {'title': 'No file'}, format='multipart')
        self.assertEqual(res.status_code, status.HTTP_400_BAD_REQUEST)

    @patch('basemodel.views.analyze_document')
    def test_upload_without_title(self, mock_analyze):
        self._auth()
        res = self.client.post('/api/papers/upload/', {'pdf_file': make_pdf()}, format='multipart')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        mock_analyze.assert_called_once()

    def test_analysis_retrieval(self):
        doc = DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='paper.pdf',
            title='Paper',
            document=make_pdf(),
            analysis_status='completed',
            bias_summary='Summary',
            bias_score=0.2,
            quality_score=90.0,
            grice_coverage={'quantity': 80, 'quality': 80, 'relevance': 80, 'manner': 80},
        )
        VivaQuestion.objects.create(
            document_analysis=doc,
            bloom_level='understand',
            question_text='What?',
            model_answer='This.',
        )
        self._auth()
        res = self.client.get(f'/api/papers/{doc.id}/analysis/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertEqual(res.data['bias_score'], 0.2)

    def test_ta_can_view_all_student_reports(self):
        self.user.profile.role = 'ta'
        self.user.profile.save()
        other_doc = DocumentAnalysis.objects.create(
            user=self.other_user,
            original_filename='other.pdf',
            title='Other Paper',
            document=make_pdf('other.pdf'),
            analysis_status='completed',
            bias_summary='Other summary',
            bias_score=0.5,
            quality_score=80.0,
        )
        self._auth(self.user)
        res = self.client.get('/api/papers/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        paper_ids = [paper['id'] for paper in res.data]
        self.assertIn(other_doc.id, paper_ids)

    def test_student_cannot_update_global_grice_weights(self):
        self._auth()
        res = self.client.post('/api/grice/weights/', {
            'quantity': 30, 'quality': 30, 'relevance': 20, 'manner': 20,
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_403_FORBIDDEN)

    def test_student_viva_questions_hide_model_answer_until_locked(self):
        doc = DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='locked-paper.pdf',
            title='Locked Paper',
            document=make_pdf('locked-paper.pdf'),
            analysis_status='completed',
        )
        VivaQuestion.objects.create(
            document_analysis=doc,
            bloom_level='understand',
            question_text='Explain the main result.',
            model_answer='The result is significant.',
            status='draft',
        )
        self._auth()
        res = self.client.get(f'/api/papers/{doc.id}/viva-questions/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertIsNone(res.data[0]['model_answer'])

    def test_student_can_submit_and_lock_viva_answer(self):
        doc = DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='submit-paper.pdf',
            title='Submit Paper',
            document=make_pdf('submit-paper.pdf'),
            analysis_status='completed',
        )
        question = VivaQuestion.objects.create(
            document_analysis=doc,
            question_text='Explain the result.',
            model_answer='The result follows from the experiment.',
        )
        self._auth()
        save_res = self.client.post(
            f'/api/papers/{doc.id}/viva-questions/',
            {'question_id': question.id, 'answer': 'My answer'},
            format='json',
        )
        self.assertEqual(save_res.status_code, status.HTTP_200_OK)
        lock_res = self.client.put(
            f'/api/papers/{doc.id}/viva-questions/',
            {'question_id': question.id, 'lock': True},
            format='json',
        )
        self.assertEqual(lock_res.status_code, status.HTTP_200_OK)
        question.refresh_from_db()
        self.assertEqual(question.status, 'locked')
        self.assertIsNotNone(question.ai_score)
        self.assertTrue(question.feedback)
        locked_res = self.client.post(
            f'/api/papers/{doc.id}/viva-questions/',
            {'question_id': question.id, 'answer': 'Changed answer'},
            format='json',
        )
        self.assertEqual(locked_res.status_code, status.HTTP_400_BAD_REQUEST)

    def test_ta_can_override_viva_score(self):
        self.user.profile.role = 'ta'
        self.user.profile.save()
        doc = DocumentAnalysis.objects.create(
            user=self.other_user,
            original_filename='mark-paper.pdf',
            title='Mark Paper',
            document=make_pdf('mark-paper.pdf'),
            analysis_status='completed',
        )
        question = VivaQuestion.objects.create(
            document_analysis=doc,
            question_text='Explain the result.',
            model_answer='The result follows from the experiment.',
            status='locked',
            ai_score=6.0,
        )
        self._auth(self.user)
        res = self.client.put(
            f'/api/papers/{doc.id}/viva-questions/',
            {'question_id': question.id, 'ta_override_score': 8.5},
            format='json',
        )
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        question.refresh_from_db()
        self.assertEqual(question.ta_override_score, 8.5)
        self.assertEqual(question.status, 'overridden')

    def test_analysis_retrieval_includes_detailed_report(self):
        doc = DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='detailed-paper.pdf',
            title='Detailed Paper',
            document=make_pdf(),
            analysis_status='completed',
            bias_summary='Detailed summary',
            bias_score=0.3,
            quality_score=88.5,
            grice_coverage={'quantity': 80, 'quality': 70, 'relevance': 90, 'manner': 85},
            analysis_report={
                'ta_weighting_config': {'quantity_pct': 30, 'quality_pct': 40, 'relevance_pct': 15, 'manner_pct': 15},
                'overall_quality_score': 88.5,
                'grice_evaluation': {'quantity': {'score': 80.0, 'weighted_contribution': 24.0}},
                'statistical_score_justification': {'z_score': 1.54},
                'claim_bias_audit': [{'claim': 'Claim A', 'alignment_status': 'OVERCLAIMED', 'delta_score': 0.7}],
                'quality_feedback': 'The report needs better claim calibration.',
            },
        )
        self._auth()
        res = self.client.get(f'/api/papers/{doc.id}/analysis/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertIn('analysis_report', res.data)
        self.assertEqual(res.data['analysis_report']['overall_quality_score'], 88.5)
        self.assertEqual(res.data['analysis_report']['claim_bias_audit'][0]['alignment_status'], 'OVERCLAIMED')

    def test_analysis_ownership(self):
        doc = DocumentAnalysis.objects.create(
            user=self.other_user,
            original_filename='secret.pdf',
            title='Secret',
            document=make_pdf(),
            analysis_status='completed',
        )
        self._auth()
        res = self.client.get(f'/api/papers/{doc.id}/analysis/')
        self.assertEqual(res.status_code, status.HTTP_404_NOT_FOUND)

    def test_grice_weights_valid(self):
        self.user.profile.role = 'ta'
        self.user.profile.save()
        self._auth()
        res = self.client.post('/api/grice/weights/', {
            'quantity': 30, 'quality': 30, 'relevance': 20, 'manner': 20,
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_200_OK)

    def test_grice_weights_invalid_sum(self):
        self.user.profile.role = 'ta'
        self.user.profile.save()
        self._auth()
        res = self.client.post('/api/grice/weights/', {
            'quantity': 30, 'quality': 30, 'relevance': 20, 'manner': 10,
        }, format='json')
        self.assertEqual(res.status_code, status.HTTP_400_BAD_REQUEST)

    def test_paper_list(self):
        DocumentAnalysis.objects.create(
            user=self.user,
            original_filename='a.pdf',
            title='A',
            document=make_pdf('a.pdf'),
            analysis_status='completed',
        )
        self._auth()
        res = self.client.get('/api/papers/')
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.assertEqual(len(res.data), 1)


class SerializerTests(TestCase):
    def test_registration_serializer(self):
        data = {
            'username': 'seruser',
            'email': 'ser@example.com',
            'password': 'password123',
            'student_name': 'Ser User',
            'branch': 'CS',
            'year': '1',
            'role': 'student',
        }
        serializer = UserRegistrationSerializer(data=data)
        self.assertTrue(serializer.is_valid(), serializer.errors)
        user = serializer.save()
        self.assertTrue(user.profile.student_name, 'Ser User')

    def test_grice_weights_serializer_validation(self):
        serializer = GriceWeightsSerializer(data={
            'quantity': 25, 'quality': 25, 'relevance': 25, 'manner': 20,
        })
        self.assertFalse(serializer.is_valid())

    def test_document_analysis_serializer(self):
        user = make_user('ser2', 'pass123456')
        doc = DocumentAnalysis.objects.create(
            user=user,
            original_filename='x.pdf',
            title='X',
            document=make_pdf('x.pdf'),
            analysis_status='completed',
            grice_coverage={'quantity': 70, 'quality': 70, 'relevance': 70, 'manner': 70},
        )
        data = DocumentAnalysisSerializer(doc).data
        self.assertIn('grice_coverage', data)
        self.assertEqual(data['grice_coverage']['Quantity'], 70)


@override_settings(MEDIA_ROOT='/tmp/ai_ta_test_media', LLM_PROVIDER='mock')
class TaskTests(TestCase):
    @patch('basemodel.tasks.extract_pdf_text')
    def test_analyze_document(self, mock_extract):
        mock_extract.return_value = (
            'Abstract\nOur novel method significantly outperforms baselines by 38%.\n'
            'Introduction\nWe prove definitive causal improvements.\n'
            'Methodology\nn = 24 participants.\n'
            'Results\np = 0.09, r = 0.28.\n'
            'Discussion\nEffects were completely negligible.\n'
            'Conclusion\nThis groundbreaking work cures the problem.'
        )
        user = make_user('taskuser', 'pass123456')
        doc = DocumentAnalysis.objects.create(
            user=user,
            original_filename='task.pdf',
            title='Task Paper',
            document=make_pdf('task.pdf'),
        )
        from basemodel.tasks import analyze_document
        analyze_document(doc.id, doc.document.path)

        doc.refresh_from_db()
        self.assertEqual(doc.analysis_status, 'completed')
        self.assertIsNotNone(doc.bias_score)
        self.assertGreaterEqual(doc.get_viva_questions_count(), 1)
        self.assertTrue(VivaQuestion.objects.filter(document_analysis=doc).exists())
        self.assertTrue(BiasDetection.objects.filter(document_analysis=doc).exists())
        self.assertTrue(AnalysisHistory.objects.filter(document_analysis=doc).exists())
        self.assertTrue(doc.analysis_report)
        self.assertIn('statistical_score_justification', doc.analysis_report)
