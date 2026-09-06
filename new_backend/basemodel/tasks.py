import json
import logging
import re
import time
from pathlib import Path

from django.conf import settings
from django.utils import timezone
from PyPDF2 import PdfReader

from .evaluation import DEFAULT_GRICE_WEIGHTS
from .llm_providers import get_llm_provider
from .models import AnalysisHistory, BiasDetection, DocumentAnalysis, GriceWeights, VivaQuestion

logger = logging.getLogger(__name__)

SECTION_PATTERNS = {
    'abstract': re.compile(r'\babstract\b', re.IGNORECASE),
    'introduction': re.compile(r'\bintroduction\b', re.IGNORECASE),
    'methodology': re.compile(r'\b(methodology|methods|materials and methods)\b', re.IGNORECASE),
    'results': re.compile(r'\bresults\b', re.IGNORECASE),
    'discussion': re.compile(r'\bdiscussion\b', re.IGNORECASE),
    'conclusion': re.compile(r'\b(conclusion|conclusions)\b', re.IGNORECASE),
    'references': re.compile(r'\breferences\b', re.IGNORECASE),
}


def extract_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ''
        pages.append(text)
    return '\n'.join(pages)


def detect_sections(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current_section = 'body'
    buffer: list[str] = []

    for line in text.splitlines():
        matched = None
        for name, pattern in SECTION_PATTERNS.items():
            if pattern.search(line.strip()):
                if buffer:
                    sections[current_section] = '\n'.join(buffer).strip()
                    buffer = []
                current_section = name
                matched = name
                break
        if not matched:
            buffer.append(line)

    if buffer:
        sections[current_section] = '\n'.join(buffer).strip()
    return sections


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[dict[str, str]]:
    sections = detect_sections(text)
    if not sections:
        sections = {'body': text}

    chunks: list[dict[str, str]] = []
    for section_name, section_text in sections.items():
        if not section_text:
            continue
        start = 0
        while start < len(section_text):
            end = start + chunk_size
            chunk = section_text[start:end]
            chunks.append({'section': section_name, 'text': chunk})
            start = end - overlap
            if start < 0:
                start = 0
            if end >= len(section_text):
                break
    return chunks or [{'section': 'body', 'text': text[:chunk_size]}]


def ingest_document(file_path: str, analysis_id: int) -> tuple[str, dict[str, str], str]:
    text = extract_pdf_text(file_path)
    sections = detect_sections(text)
    chunks = chunk_text(
        text,
        chunk_size=getattr(settings, 'CHUNK_SIZE', 1000),
        overlap=getattr(settings, 'CHUNK_OVERLAP', 150),
    )

    vector_dir = Path(settings.MEDIA_ROOT) / 'analysis' / str(analysis_id) / 'chroma_db'
    vector_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = vector_dir / 'chunks.json'
    metadata_path.write_text(json.dumps(chunks), encoding='utf-8')

    sections_path = vector_dir / 'sections.json'
    sections_path.write_text(json.dumps(sections), encoding='utf-8')

    return text, sections, str(vector_dir)


def get_user_grice_weights(user) -> dict[str, int]:
    weights = GriceWeights.objects.filter(user__isnull=True, is_global=True).order_by('-updated_at').first()
    if not weights and user is not None:
        weights = GriceWeights.objects.filter(user=user).order_by('-updated_at').first()
    if not weights:
        return dict(DEFAULT_GRICE_WEIGHTS)
    return {
        'quantity': weights.quantity,
        'quality': weights.quality,
        'relevance': weights.relevance,
        'manner': weights.manner,
    }


def evaluate_viva_answer(viva_question: VivaQuestion) -> dict:
    if not viva_question.user_answer:
        raise ValueError('Cannot evaluate an empty viva answer')

    provider = get_llm_provider()
    result = provider.grade_viva_answer(
        question=viva_question.question_text,
        model_answer=viva_question.model_answer,
        student_answer=viva_question.user_answer,
    )
    score = float(result.get('score', 0))
    feedback = str(result.get('feedback') or 'No detailed feedback provided.')
    strengths = result.get('strengths') or []
    missing_points = result.get('missing_points') or []

    feedback_parts = [feedback]
    if strengths:
        feedback_parts.append(f"Strengths: {'; '.join(map(str, strengths))}")
    if missing_points:
        feedback_parts.append(f"Missing points: {'; '.join(map(str, missing_points))}")

    viva_question.ai_score = max(0.0, min(10.0, score))
    viva_question.feedback = ' '.join(feedback_parts)
    viva_question.save(update_fields=['ai_score', 'feedback'])
    return {
        'score': viva_question.ai_score,
        'feedback': viva_question.feedback,
    }


def analyze_document(document_analysis_id: int, file_path: str | None = None) -> None:
    start_time = time.time()
    document_analysis = DocumentAnalysis.objects.select_related('user').get(id=document_analysis_id)

    if file_path is None and document_analysis.document:
        file_path = document_analysis.document.path

    document_analysis.analysis_status = 'processing'
    document_analysis.analysis_started_at = timezone.now()
    document_analysis.save(update_fields=['analysis_status', 'analysis_started_at'])

    try:
        _text, sections, vector_path = ingest_document(file_path, document_analysis_id)
        llm_provider = get_llm_provider()
        grice_weights = get_user_grice_weights(document_analysis.user)

        results = llm_provider.run_full_analysis(sections, grice_weights)

        summary = results.get('bias_summary', '')
        feedback = results.get('quality_feedback', '')
        if feedback:
            summary = f'{summary} {feedback}'.strip()

        document_analysis.bias_summary = summary
        document_analysis.bias_score = results.get('bias_score')
        document_analysis.quality_score = results.get('quality_score')
        document_analysis.grice_coverage = results.get('grice_coverage', {})
        document_analysis.diagnostic_evaluation = results.get('diagnostic_evaluation', {})
        document_analysis.viva_questions = results.get('viva_questions', [])
        document_analysis.analysis_report = results.get('analysis_report') or {
            'overall_quality_score': results.get('quality_score'),
            'quality_feedback': results.get('quality_feedback', ''),
            'bias_summary': summary,
            'bias_score': results.get('bias_score'),
        }
        document_analysis.vector_store_path = vector_path
        document_analysis.analysis_status = 'completed'
        document_analysis.analysis_completed_at = timezone.now()
        document_analysis.save()

        for bias_data in results.get('bias_detections', []):
            BiasDetection.objects.create(
                document_analysis=document_analysis,
                **bias_data,
            )

        for question_data in results.get('viva_questions', []):
            VivaQuestion.objects.create(
                document_analysis=document_analysis,
                bloom_level=question_data.get('bloom_level', 'understand'),
                question_text=question_data.get('question_text', ''),
                model_answer=question_data.get('model_answer', ''),
            )

        AnalysisHistory.objects.create(
            document_analysis=document_analysis,
            analysis_version=1,
            bias_score_snapshot=document_analysis.bias_score,
            quality_score_snapshot=document_analysis.quality_score,
            grice_coverage_snapshot=document_analysis.grice_coverage,
            diagnostic_evaluation_snapshot=document_analysis.diagnostic_evaluation,
            llm_provider=getattr(settings, 'LLM_PROVIDER', 'mock'),
            llm_model=llm_provider.model_name,
            processing_time_seconds=round(time.time() - start_time, 2),
        )
    except Exception as exc:
        logger.exception('Analysis failed for document %s', document_analysis_id)
        document_analysis.analysis_status = 'failed'
        document_analysis.error_message = str(exc)
        document_analysis.save(update_fields=['analysis_status', 'error_message'])
        raise
