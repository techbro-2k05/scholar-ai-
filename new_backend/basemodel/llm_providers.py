from abc import ABC, abstractmethod
from typing import Any
import logging

from django.conf import settings

from .bias_aggregation import aggregate_claim_audits, summarize_claim_audits_for_prompt
from .evaluation import (
    DEFAULT_GRICE_WEIGHTS,
    EvaluatorLLMInput,
    FALLBACK_VIVA,
    FinalVerifiedReport,
    VivaAnswerEvaluation,
    maxim_scores_from_report,
)
from .heuristics import build_claim_metric_pairs
from .json_extraction import parse_json
from .prompts import (
    build_full_analysis_prompt,
    build_viva_prompt,
    build_batch_claim_audit_prompt,
    build_viva_answer_grading_prompt,
)
logger = logging.getLogger(__name__)


def _as_audit_list(payload: Any, claim_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get('audits') or payload.get('results') or payload.get('claim_audits') or [payload]
    if not isinstance(payload, list):
        return []

    audits = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        claim = item.get('claim')
        if not claim and idx < len(claim_pairs):
            claim = claim_pairs[idx].get('claim', '')
        justification = item.get('justification') or item.get('reasoning') or ''
        status = str(item.get('alignment_status', 'SUPPORTED')).upper()
        audits.append({
            **item,
            'claim': claim or '',
            'justification': justification,
            'reasoning': justification,
            'alignment_status': status,
            'is_false': item.get('is_false', status == 'FALSE_OR_UNANCHORED'),
        })
    return audits


class LLMProvider(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    def audit_claims(self, claim_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def analyze_paper(
        self,
        sections: dict[str, str],
        weights: dict[str, int] | None = None,
        claim_audit_summary: str | None = None,
    ) -> dict[str, Any]:
        pass

    @abstractmethod
    def grade_viva_answer(self, question: str, model_answer: str, student_answer: str) -> dict[str, Any]:
        pass

    def run_full_analysis(
        self,
        sections: dict[str, str],
        weights: dict[str, int] | None = None,
    ) -> dict[str, Any]:

        weights = weights or dict(DEFAULT_GRICE_WEIGHTS)

        claim_pairs = build_claim_metric_pairs(sections)
        claim_audits = self.audit_claims(claim_pairs)
        bias_block = aggregate_claim_audits(claim_audits)
        audit_summary = summarize_claim_audits_for_prompt(claim_audits)

        raw_llm_output = self.analyze_paper(
            sections,
            weights,
            audit_summary,
        )

        if not isinstance(raw_llm_output, dict):
            raw_llm_output = {}

        # Generate viva questions separately.
        raw_llm_output['viva_questions'] = self.generate_viva_questions(sections)

        # Claim audits come exclusively from the dedicated claim-auditing stage.
        raw_llm_output['claim_audits'] = claim_audits

        if not raw_llm_output.get('viva_questions'):
            raw_llm_output['viva_questions'] = FALLBACK_VIVA

        # print("\n" + "=" * 80)
        # print("RAW LLM OUTPUT")
        # print("=" * 80)
        # print("TYPE:", type(raw_llm_output))
        # print("LENGTH:", len(str(raw_llm_output)))
        # print(
        #     "KEYS:",
        #     list(raw_llm_output.keys())
        #     if isinstance(raw_llm_output, dict)
        #     else "NOT A DICT"
        # )
        # print(
        #     "HAS DIAGNOSTIC:",
        #     isinstance(raw_llm_output, dict)
        #     and "diagnostic_evaluation" in raw_llm_output,
        # )
        # print(
        #     "HAS CLAIM AUDITS:",
        #     isinstance(raw_llm_output, dict)
        #     and "claim_audits" in raw_llm_output,
        # )
        # print("-" * 80)
        # print(raw_llm_output)
        # print("=" * 80)
        # print("RAW LLM OUTPUT END")
        # print("=" * 80 + "\n")

        llm_input = EvaluatorLLMInput.model_validate(raw_llm_output)

        verified_report = FinalVerifiedReport.from_llm_evaluation(
            llm_data=llm_input,
            ta_weights=weights,
            cohort_mu=70.0,
            cohort_sigma=12.0,
            cohort_n=30,
        )

        report_dump = verified_report.model_dump(mode='json')
        quality_score = verified_report.overall_quality_score
        maxim_scores = maxim_scores_from_report(verified_report)
        quality_block = verified_report.grice_evaluation.get('quality', {})
        quality_feedback = ' '.join(
            part for part in (
                quality_block.get('strengths', ''),
                quality_block.get('deficiencies', ''),
                quality_block.get('actionable_remediation', ''),
            ) if part
        ).strip()

        claim_audits = bias_block.get('claim_audits', [])
        analysis_report = {
            **report_dump,
            'ta_weighting_config': {
                'quantity_pct': weights.get('quantity', 25),
                'quality_pct': weights.get('quality', 25),
                'relevance_pct': weights.get('relevance', 25),
                'manner_pct': weights.get('manner', 25),
            },
            'overall_quality_score': quality_score,
            'quality_feedback': quality_feedback,
            'bias_summary': bias_block.get('bias_summary', ''),
            'bias_score': bias_block.get('bias_score', 0.0),
            'claim_audits': claim_audits,
            'claim_bias_audit': claim_audits,
            'grice_evaluation': report_dump.get('grice_evaluation', {}),
            'statistical_score_justification': report_dump.get(
                'statistical_score_justification',
                {},
            ),
        }

        return {
            'bias_summary': bias_block['bias_summary'],
            'bias_score': bias_block['bias_score'],
            'quality_score': quality_score,
            'quality_feedback': quality_feedback,
            'grice_coverage': maxim_scores,
            'diagnostic_evaluation': verified_report.diagnostic_evaluation.model_dump(),
            'viva_questions': [q.model_dump() for q in verified_report.viva_questions],
            'bias_detections': bias_block['bias_detections'],
            'claim_audits': claim_audits,
            'analysis_report': analysis_report,
        }


class MockLLMProvider(LLMProvider):
    @property
    def model_name(self) -> str:
        return 'mock-llm'

    def audit_claims(self, claim_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not claim_pairs:
            claim_pairs = [{
                'claim': 'Our novel method significantly outperforms baselines by 38%.',
                'empirical_data': [],
            }]

        templates = [
            {
                'alignment_status': 'FALSE_OR_UNANCHORED',
                'delta_score': 0.92,
                'is_false': True,
                'bias_indicators': ['ghost_metric', 'unsubstantiated_performance_gain'],
                'justification': 'Quantitative performance claim lacks supporting benchmark tables.',
            },
            {
                'alignment_status': 'SUPPORTED',
                'delta_score': 0.08,
                'is_false': False,
                'bias_indicators': [],
                'justification': 'Associative language aligns with reported correlation and sample size.',
            },
            {
                'alignment_status': 'OVERCLAIMED',
                'delta_score': 0.72,
                'is_false': False,
                'bias_indicators': ['unsupported_causal_statement'],
                'justification': 'Definitive causal wording exceeds the strength of reported statistics.',
            },
        ]

        audits = []
        for idx, pair in enumerate(claim_pairs[:3]):
            template = templates[idx % len(templates)]
            audits.append({
                'claim': pair['claim'],
                **template,
                'reasoning': template['justification'],
            })
        return audits

    def analyze_paper(
        self,
        sections: dict[str, str],
        weights: dict[str, int] | None = None,
        claim_audit_summary: str | None = None,
    ) -> dict[str, Any]:
        return {
            'quantity': {
                'score': 78.0,
                'strengths': 'Hyperparameter configurations and dataset splits are thoroughly documented.',
                'deficiencies': 'Lacks runtime latency ablation on varying sequence lengths.',
                'actionable_remediation': 'Provide profiling tables comparing FP16 and INT8 runtime inference.',
            },
            'quality': {
                'score': 72.0,
                'strengths': 'Theoretical loss bounds are mathematically formulated correctly.',
                'deficiencies': 'Performance claims over baseline lack p-value significance testing.',
                'actionable_remediation': 'Run paired t-tests across seeds to confirm reported improvement delta.',
            },
            'relevance': {
                'score': 88.0,
                'strengths': 'Maintains tight focus on the stated research problem.',
                'deficiencies': 'Literature review briefly digresses into unapplied architectures.',
                'actionable_remediation': 'Prune tangential comparisons and focus on the core method.',
            },
            'manner': {
                'score': 82.0,
                'strengths': 'Equations use clear notation and diagrams are legible.',
                'deficiencies': 'Dense text structure in the experimental setup impedes quick scanning.',
                'actionable_remediation': 'Tabulate all benchmark hyperparameter sweeps.',
            },
            'claim_audits': [],
            'viva_questions': [
                {
                    'question_text': 'Explain the main methodology used in the study.',
                    'bloom_level': 'understand',
                    'model_answer': 'The study combines document ingestion, section detection, and claim-vs-data auditing.',
                },
                {
                    'question_text': 'What are the key contributions claimed by the authors?',
                    'bloom_level': 'understand',
                    'model_answer': 'The authors claim automated bias auditing and Bloom-level viva generation.',
                },
                {
                    'question_text': 'How would you apply these findings to a different domain?',
                    'bloom_level': 'apply',
                    'model_answer': 'Adapt the claim-vs-data audit pipeline to domain-specific metrics and reporting norms.',
                },
                {
                    'question_text': 'How would you design a follow-up experiment for the main limitation?',
                    'bloom_level': 'apply',
                    'model_answer': 'Use a larger sample, pre-register the analysis plan, and add blinded human review of claim alignment.',
                },
                {
                    'question_text': 'How can you check whether the conclusions match the reported results?',
                    'bloom_level': 'understand',
                    'model_answer': 'Compare each conclusion against audited delta scores, sample size, and significance tests.',
                },
            ],
        }

    def grade_viva_answer(self, question: str, model_answer: str, student_answer: str) -> dict[str, Any]:
        model_terms = {term.lower() for term in model_answer.split() if len(term) > 4}
        answer_terms = {term.lower() for term in student_answer.split() if len(term) > 4}
        coverage = len(model_terms & answer_terms) / max(len(model_terms), 1)
        score = round(min(10.0, max(0.0, coverage * 10.0)), 1)
        return {
            'score': score,
            'feedback': 'The answer was compared with the examiner answer key using concept coverage.',
            'strengths': ['Some key concepts from the model answer were included.'] if score else [],
            'missing_points': ['Add the key concepts from the examiner answer.'] if score < 7 else [],
        }


class GeminiLLMProvider(LLMProvider):
    @property
    def model_name(self) -> str:
        return getattr(settings, 'GEMINI_MODEL', 'gemini-2.5-flash')

    def _client(self):
        from google import genai
        api_key = getattr(settings, 'GOOGLE_API_KEY', '') or ''
        if not api_key:
            raise RuntimeError('GOOGLE_API_KEY not set in environment')
        return genai.Client(api_key=api_key)

    def _generate(self, prompt: str) -> str:
        client = self._client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text or ''

    def audit_claims(self, claim_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not claim_pairs:
            return []
        payload = parse_json(self._generate(build_batch_claim_audit_prompt(claim_pairs)))
        return _as_audit_list(payload, claim_pairs)

    def analyze_paper(
        self,
        sections: dict[str, str],
        weights: dict[str, int] | None = None,
        claim_audit_summary: str | None = None,
    ) -> dict[str, Any]:
        prompt = build_full_analysis_prompt(sections, weights, claim_audit_summary)
        payload = parse_json(self._generate(prompt))
        return payload if isinstance(payload, dict) else {}

    def grade_viva_answer(self, question: str, model_answer: str, student_answer: str) -> dict[str, Any]:
        payload = parse_json(self._generate(build_viva_answer_grading_prompt(question, model_answer, student_answer)))
        return VivaAnswerEvaluation.model_validate(payload).model_dump()


class OllamaLLMProvider(LLMProvider):
    def __init__(self):
        self._model = getattr(
            settings,
            'OLLAMA_ANALYSIS_MODEL',
            getattr(settings, 'OLLAMA_MODEL', 'qwen2.5:3b'),
        )
        self._num_ctx = getattr(settings, 'OLLAMA_NUM_CTX', 4096)

    @property
    def model_name(self) -> str:
        return self._model

    def _call(self, prompt: str) -> str:
        import ollama
        response = ollama.chat(
            model=self._model,
            messages=[{'role': 'user', 'content': prompt}],
            format='json',
            options={
                'temperature': 0.1,
                'num_ctx': self._num_ctx,
            },
        )
        return response['message']['content']

    def audit_claims(self, claim_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not claim_pairs:
            return []
        payload = parse_json(self._call(build_batch_claim_audit_prompt(claim_pairs)))
        return _as_audit_list(payload, claim_pairs)

    def analyze_paper(
        self,
        sections: dict[str, str],
        weights: dict[str, int] | None = None,
        claim_audit_summary: str | None = None,
    ) -> dict[str, Any]:
        prompt = build_full_analysis_prompt(
            sections,
            weights,
            claim_audit_summary,
        )
        payload = parse_json(self._call(prompt))
        return payload if isinstance(payload, dict) else {}

    def generate_viva_questions(
        self,
        sections: dict[str, str],
    ) -> list[dict[str, Any]]:
        prompt = build_viva_prompt(sections)
        payload = parse_json(self._call(prompt))

        if not isinstance(payload, dict):
            return []

        viva_questions = payload.get('viva_questions', [])

        if not isinstance(viva_questions, list):
            return []

        for question in viva_questions:
            if isinstance(question, dict):
                if 'bloom_level' not in question and 'bloom_level: ' in question:
                    question['bloom_level'] = question.pop('bloom_level: ')

        return viva_questions

    def grade_viva_answer(
        self,
        question: str,
        model_answer: str,
        student_answer: str,
    ) -> dict[str, Any]:
        payload = parse_json(
            self._call(
                build_viva_answer_grading_prompt(
                    question,
                    model_answer,
                    student_answer,
                )
            )
        )
        return VivaAnswerEvaluation.model_validate(payload).model_dump()

def get_llm_provider() -> LLMProvider:
    provider = getattr(settings, 'LLM_PROVIDER', 'mock').lower()

    if provider == 'gemini':
        try:
            from google import genai  # noqa: F401
            return GeminiLLMProvider()
        except ImportError:
            logger.warning('google-genai not installed, falling back to mock LLM')

    if provider == 'ollama':
        try:
            import ollama  # noqa: F401
            return OllamaLLMProvider()
        except ImportError:
            logger.warning('Ollama not available, falling back to mock LLM')

    return MockLLMProvider()
