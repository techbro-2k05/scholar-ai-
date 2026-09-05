from django.contrib.auth.models import User
from django.contrib.auth.hashers import make_password
from django.conf import settings
from rest_framework import serializers

from .models import (
    AnalysisHistory,
    BiasDetection,
    DocumentAnalysis,
    GriceWeights,
    UserProfile,
    VivaQuestion,
)


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ['id', 'username', 'email']


class UserProfileSerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)

    class Meta:
        model = UserProfile
        fields = ['user', 'student_name', 'branch', 'year', 'role']


class UserRegistrationSerializer(serializers.ModelSerializer):
    password = serializers.CharField(write_only=True, required=True, min_length=8)
    student_name = serializers.CharField(required=True)
    branch = serializers.CharField(required=True)
    year = serializers.CharField(required=True)
    role = serializers.CharField(required=False, default='student')

    class Meta:
        model = User
        fields = ['username', 'email', 'password', 'student_name', 'branch', 'year', 'role']

    def validate_username(self, value):
        if User.objects.filter(username=value).exists():
            raise serializers.ValidationError('Username already exists.')
        return value

    def validate_email(self, value):
        if User.objects.filter(email=value).exists():
            raise serializers.ValidationError('Email already registered.')
        return value

    def create(self, validated_data):
        student_name = validated_data.pop('student_name')
        branch = validated_data.pop('branch')
        year = validated_data.pop('year')
        role = validated_data.pop('role', 'student')
        password = validated_data.pop('password')

        peppered = password + settings.PASSWORD_PEPPER
        user = User.objects.create(
            username=validated_data['username'],
            email=validated_data['email'],
            password=make_password(peppered),
        )
        UserProfile.objects.create(
            user=user,
            student_name=student_name,
            branch=branch,
            year=year,
            role=role,
        )
        return user


class VivaQuestionSerializer(serializers.ModelSerializer):
    effective_score = serializers.ReadOnlyField()

    class Meta:
        model = VivaQuestion
        fields = [
            'id', 'bloom_level', 'question_text', 'model_answer',
            'user_answer', 'user_score', 'ai_score', 'ta_override_score',
            'effective_score', 'feedback', 'status', 'created_at', 'answered_at', 'locked_at',
        ]


class BiasDetectionSerializer(serializers.ModelSerializer):
    class Meta:
        model = BiasDetection
        fields = [
            'id', 'bias_type', 'severity', 'evidence', 'explanation',
            'recommendation', 'confidence_score', 'created_at',
        ]


class AnalysisHistorySerializer(serializers.ModelSerializer):
    class Meta:
        model = AnalysisHistory
        fields = [
            'id', 'analysis_version', 'bias_score_snapshot',
            'quality_score_snapshot', 'grice_coverage_snapshot',
            'llm_provider', 'llm_model', 'processing_time_seconds', 'created_at',
        ]


class DocumentAnalysisSerializer(serializers.ModelSerializer):
    viva_questions = serializers.SerializerMethodField()
    grice_coverage = serializers.SerializerMethodField()
    bias_detections = serializers.SerializerMethodField()
    analysis_status_display = serializers.SerializerMethodField()
    filename = serializers.CharField(source='original_filename', read_only=True)

    class Meta:
        model = DocumentAnalysis
        fields = [
            'id', 'filename', 'original_filename', 'title', 'uploaded_at',
            'analysis_status', 'analysis_status_display', 'bias_summary',
            'bias_score', 'quality_score', 'grice_coverage', 'viva_questions',
            'analysis_report', 'bias_detections', 'analysis_started_at',
            'analysis_completed_at', 'error_message', 'vector_store_path',
        ]
        read_only_fields = fields

    def get_viva_questions(self, obj):
        questions = VivaQuestion.objects.filter(document_analysis=obj)
        if questions.exists():
            serialized = VivaQuestionSerializer(questions, many=True).data
            request = self.context.get('request')
            profile = getattr(getattr(request, 'user', None), 'profile', None)
            if getattr(profile, 'role', 'student') == 'student':
                for item, question in zip(serialized, questions):
                    if question.status not in {'locked', 'marked', 'overridden'}:
                        item['model_answer'] = None
            return serialized
        return obj.viva_questions or []

    def get_grice_coverage(self, obj):
        return obj.get_grice_coverage_display()

    def get_bias_detections(self, obj):
        biases = BiasDetection.objects.filter(document_analysis=obj)
        return BiasDetectionSerializer(biases, many=True).data

    def get_analysis_status_display(self, obj):
        return obj.get_analysis_status_display()


class GriceWeightsSerializer(serializers.ModelSerializer):
    class Meta:
        model = GriceWeights
        fields = ['id', 'quantity', 'quality', 'relevance', 'manner', 'is_global', 'note', 'created_at', 'updated_at']
        read_only_fields = ['id', 'created_at', 'updated_at']

    def validate(self, data):
        total = (
            data.get('quantity', 0)
            + data.get('quality', 0)
            + data.get('relevance', 0)
            + data.get('manner', 0)
        )
        if total != 100:
            raise serializers.ValidationError(
                f"Grice weights must sum to 100. Current sum: {total}"
            )
        return data

    def create(self, validated_data):
        user = self.context['request'].user
        weights, _created = GriceWeights.objects.update_or_create(
            user=user,
            defaults=validated_data,
        )
        return weights
