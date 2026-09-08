from django.db import models
from django.contrib.auth.models import User
from django.core.validators import MinValueValidator, MaxValueValidator
from django.core.exceptions import ValidationError


class UserProfile(models.Model):
    ROLE_CHOICES = [
        ('student', 'Student'),
        ('ta', 'Teaching Assistant'),
        ('admin', 'Admin'),
    ]

    user = models.OneToOneField(
        User,
        on_delete=models.CASCADE,
        related_name='profile',
    )
    student_name = models.CharField(max_length=200)
    branch = models.CharField(max_length=100)
    year = models.CharField(max_length=20)
    role = models.CharField(
        max_length=64,
        choices=ROLE_CHOICES,
        default='student',
        blank=True,
        null=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'basemodel_userprofile'
        verbose_name = 'User Profile'
        verbose_name_plural = 'User Profiles'

    def __str__(self):
        return f"{self.student_name} ({self.user.username})"


class DocumentAnalysis(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='document_analyses',
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    original_filename = models.CharField(max_length=255)
    title = models.CharField(max_length=255, blank=True, default='')
    document = models.FileField(upload_to='documents/')
    bias_summary = models.TextField(blank=True, null=True)
    bias_score = models.FloatField(
        blank=True,
        null=True,
        validators=[MinValueValidator(0.0), MaxValueValidator(1.0)],
    )
    quality_score = models.FloatField(
        blank=True,
        null=True,
        validators=[MinValueValidator(0.0), MaxValueValidator(100.0)],
    )
    grice_coverage = models.JSONField(default=dict, blank=True)
    diagnostic_evaluation = models.JSONField(default=dict, blank=True)
    viva_questions = models.JSONField(default=list, blank=True)
    analysis_report = models.JSONField(default=dict, blank=True)
    analysis_status = models.CharField(
        max_length=50,
        default='pending',
        choices=STATUS_CHOICES,
    )
    analysis_started_at = models.DateTimeField(blank=True, null=True)
    analysis_completed_at = models.DateTimeField(blank=True, null=True)
    error_message = models.TextField(blank=True, null=True)
    vector_store_path = models.CharField(max_length=500, blank=True, null=True)

    class Meta:
        db_table = 'basemodel_documentanalysis'
        verbose_name = 'Document Analysis'
        verbose_name_plural = 'Document Analyses'
        ordering = ['-uploaded_at']
        indexes = [
            models.Index(fields=['user', '-uploaded_at']),
            models.Index(fields=['analysis_status']),
        ]

    def __str__(self):
        return f"{self.original_filename} - {self.user.username}"

    def get_grice_coverage_display(self):
        if not self.grice_coverage:
            return {}
        return {
            'Quantity': self.grice_coverage.get('quantity', 0),
            'Quality': self.grice_coverage.get('quality', 0),
            'Relevance': self.grice_coverage.get('relevance', 0),
            'Manner': self.grice_coverage.get('manner', 0),
        }

    def get_viva_questions_count(self):
        return len(self.viva_questions) if self.viva_questions else 0


class GriceWeights(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='grice_weights',
        null=True,
        blank=True,
    )
    quantity = models.IntegerField(
        default=25,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    quality = models.IntegerField(
        default=25,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    relevance = models.IntegerField(
        default=25,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    manner = models.IntegerField(
        default=25,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_global = models.BooleanField(default=True)
    note = models.TextField(blank=True, default='')

    class Meta:
        db_table = 'basemodel_griceweights'
        verbose_name = 'Grice Weight'
        verbose_name_plural = 'Grice Weights'
        ordering = ['-updated_at']

    def __str__(self):
        if self.user:
            return f"Grice Weights - {self.user.username}"
        return 'Global Grice Weights'

    def clean(self):
        total = self.quantity + self.quality + self.relevance + self.manner
        if total != 100:
            raise ValidationError(
                f"Grice weights must sum to 100. Current sum: {total}"
            )

    def save(self, *args, **kwargs):
        self.full_clean()
        super().save(*args, **kwargs)


class VivaQuestion(models.Model):
    BLOOM_LEVELS = [
        ('remember', 'Remember'),
        ('understand', 'Understand'),
        ('apply', 'Apply'),
        ('analyze', 'Analyze'),
        ('evaluate', 'Evaluate'),
        ('create', 'Create'),
    ]
    STATUS_CHOICES = [
        ('draft', 'Draft'),
        ('submitted', 'Submitted'),
        ('locked', 'Locked'),
        ('marked', 'Marked'),
        ('overridden', 'Overridden'),
    ]

    document_analysis = models.ForeignKey(
        DocumentAnalysis,
        on_delete=models.CASCADE,
        related_name='viva_question_objects',
    )
    bloom_level = models.CharField(
        max_length=20,
        choices=BLOOM_LEVELS,
        default='understand',
    )
    question_text = models.TextField()
    model_answer = models.TextField()
    user_answer = models.TextField(blank=True, null=True)
    user_score = models.FloatField(
        blank=True,
        null=True,
        validators=[MinValueValidator(0.0), MaxValueValidator(10.0)],
    )
    feedback = models.TextField(blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='draft')
    ai_score = models.FloatField(blank=True, null=True, validators=[MinValueValidator(0.0), MaxValueValidator(10.0)])
    ta_override_score = models.FloatField(blank=True, null=True, validators=[MinValueValidator(0.0), MaxValueValidator(10.0)])
    created_at = models.DateTimeField(auto_now_add=True)
    answered_at = models.DateTimeField(blank=True, null=True)
    locked_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        db_table = 'basemodel_vivaquestion'
        verbose_name = 'Viva Question'
        verbose_name_plural = 'Viva Questions'
        ordering = ['bloom_level', 'created_at']

    def __str__(self):
        return f"{self.get_bloom_level_display()} - {self.question_text[:50]}..."

    @property
    def effective_score(self):
        if self.ta_override_score is not None:
            return self.ta_override_score
        if self.ai_score is not None:
            return self.ai_score
        return self.user_score


class BiasDetection(models.Model):
    BIAS_TYPES = [
        ('selection', 'Selection Bias'),
        ('confirmation', 'Confirmation Bias'),
        ('publication', 'Publication Bias'),
        ('reporting', 'Reporting Bias'),
        ('citation', 'Citation Bias'),
        ('language', 'Language Bias'),
        ('funding', 'Funding Bias'),
        ('other', 'Other'),
    ]

    document_analysis = models.ForeignKey(
        DocumentAnalysis,
        on_delete=models.CASCADE,
        related_name='bias_detections',
    )
    bias_type = models.CharField(max_length=50, choices=BIAS_TYPES)
    severity = models.CharField(
        max_length=20,
        choices=[
            ('low', 'Low'),
            ('medium', 'Medium'),
            ('high', 'High'),
            ('critical', 'Critical'),
        ],
        default='medium',
    )
    evidence = models.TextField()
    explanation = models.TextField()
    recommendation = models.TextField(blank=True, null=True)
    confidence_score = models.FloatField(
        validators=[MinValueValidator(0.0), MaxValueValidator(1.0)],
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'basemodel_biasdetection'
        verbose_name = 'Bias Detection'
        verbose_name_plural = 'Bias Detections'
        ordering = ['-severity', '-confidence_score']

    def __str__(self):
        return f"{self.get_bias_type_display()} - {self.get_severity_display()}"


class AnalysisHistory(models.Model):
    document_analysis = models.ForeignKey(
        DocumentAnalysis,
        on_delete=models.CASCADE,
        related_name='history',
    )
    analysis_version = models.IntegerField(default=1)
    bias_score_snapshot = models.FloatField(blank=True, null=True)
    quality_score_snapshot = models.FloatField(blank=True, null=True)
    grice_coverage_snapshot = models.JSONField(default=dict, blank=True)
    diagnostic_evaluation_snapshot = models.JSONField(default=dict, blank=True)
    llm_provider = models.CharField(max_length=50, blank=True, null=True)
    llm_model = models.CharField(max_length=100, blank=True, null=True)
    processing_time_seconds = models.FloatField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'basemodel_analysishistory'
        verbose_name = 'Analysis History'
        verbose_name_plural = 'Analysis Histories'
        ordering = ['-created_at']
        unique_together = ['document_analysis', 'analysis_version']

    def __str__(self):
        return f"v{self.analysis_version} - {self.document_analysis.original_filename}"
