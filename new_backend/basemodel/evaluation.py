import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


DEFAULT_GRICE_WEIGHTS: dict[str, int] = {
    'quantity': 25,
    'quality': 25,
    'relevance': 25,
    'manner': 25,
}

FALLBACK_VIVA = [
    {
        'question_text': 'What is the main problem addressed by this report?',
        'bloom_level': 'understand',
        'model_answer': 'The report should state a clear research question and the evidence used to investigate it.',
    },
    {
        'question_text': 'How would you apply the proposed method to a new dataset?',
        'bloom_level': 'apply',
        'model_answer': 'Prepare the new data under the same preprocessing, keep the evaluation protocol, and check whether the original assumptions still hold.',
    },
]


class MaximEvaluation(BaseModel):
    score: float = Field(..., ge=0.0, le=100.0)
    strengths: str = Field(..., min_length=1)
    deficiencies: str = Field(..., min_length=1)
    actionable_remediation: str = Field(..., min_length=1)

    @model_validator(mode='before')
    @classmethod
    def unwrap_critique(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        critique = data.get('critique') if isinstance(data.get('critique'), dict) else {}
        return {
            'score': data.get('score', 70.0),
            'strengths': data.get('strengths') or critique.get('strengths') or 'Not specified.',
            'deficiencies': data.get('deficiencies') or critique.get('deficiencies') or 'Not specified.',
            'actionable_remediation': (
                data.get('actionable_remediation')
                or critique.get('actionable_remediation')
                or 'Review this maxim against the TA rubric.'
            ),
        }


class DiagnosticCriterion(BaseModel):
    score: float = Field(ge=0, le=100)
    reason: str
    evidence: str


class DiagnosticEvaluation(BaseModel):
    technical_correctness: DiagnosticCriterion
    methodology: DiagnosticCriterion
    experimental_evaluation: DiagnosticCriterion
    novelty: DiagnosticCriterion
    clarity: DiagnosticCriterion
    reproducibility: DiagnosticCriterion

class EvaluationVivaQuestion(BaseModel):
    question_text: str = Field(..., min_length=5)
    bloom_level: Literal['understand', 'apply']
    model_answer: str = Field(..., min_length=5)

    @field_validator('bloom_level', mode='before')
    @classmethod
    def clamp_bloom_level(cls, v: Any) -> str:
        val = str(v).lower().strip()
        if val not in {'understand', 'apply'}:
            return 'apply' if val in {'analyze', 'evaluate', 'create'} else 'understand'
        return val

    @model_validator(mode='before')
    @classmethod
    def map_question_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get('question_text'):
            data = {**data, 'question_text': data.get('question', '')}
        return data


class VivaAnswerEvaluation(BaseModel):
    score: float = Field(..., ge=0.0, le=10.0)
    feedback: str = Field(..., min_length=1)
    strengths: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)

    @model_validator(mode='before')
    @classmethod
    def normalize_response(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        score = data.get('score', data.get('marks', 0))
        feedback = data.get('feedback') or data.get('reasoning') or 'No detailed feedback provided.'
        return {
            **data,
            'score': score,
            'feedback': feedback,
            'strengths': data.get('strengths') or [],
            'missing_points': data.get('missing_points') or data.get('omissions') or [],
        }


class ClaimAuditItem(BaseModel):
    claim: str
    alignment_status: Literal['UNDERSTATED', 'SUPPORTED', 'OVERCLAIMED', 'FALSE_OR_UNANCHORED']
    bias_indicators: list[str] = Field(default_factory=list)
    delta_score: float = Field(..., ge=-1.0, le=1.0)
    justification: str = ''

    @field_validator('alignment_status', mode='before')
    @classmethod
    def normalize_status(cls, v: Any) -> str:
        return str(v or 'SUPPORTED').upper().strip()

    @model_validator(mode='before')
    @classmethod
    def map_reasoning_alias(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        justification = data.get('justification') or data.get('reasoning') or ''
        return {**data, 'justification': justification}


class EvaluatorLLMInput(BaseModel):
    """Raw payload returned by the LLM. No Gaussian statistics requested from the model."""

    quantity: MaximEvaluation
    quality: MaximEvaluation
    relevance: MaximEvaluation
    manner: MaximEvaluation
    diagnostic_evaluation: DiagnosticEvaluation | None = None
    claim_audits: list[ClaimAuditItem] = Field(default_factory=list)
    viva_questions: list[EvaluationVivaQuestion] = Field(..., min_length=1)

    @model_validator(mode='before')
    @classmethod
    def coerce_legacy_schema(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        ge = data.get('grice_evaluation') if isinstance(data.get('grice_evaluation'), dict) else {}
        viva = data.get('viva_questions') or FALLBACK_VIVA
        if not viva:
            viva = FALLBACK_VIVA

        def maxim(key: str) -> dict[str, Any]:
            raw = data.get(key)
            if isinstance(raw, dict) and ('score' in raw or 'critique' in raw):
                return raw
            nested = ge.get(key)
            if isinstance(nested, dict):
                return nested
            return {
                'score': 70.0,
                'strengths': 'Not specified.',
                'deficiencies': 'Not specified.',
                'actionable_remediation': 'Review this maxim against the TA rubric.',
            }

        audits = data.get('claim_audits') or data.get('claim_bias_audit') or []
        return {
            'quantity': maxim('quantity'),
            'quality': maxim('quality'),
            'relevance': maxim('relevance'),
            'manner': maxim('manner'),
            'diagnostic_evaluation': data.get('diagnostic_evaluation'),
            'claim_audits': audits,
            'viva_questions': viva,
        }


class FinalVerifiedReport(BaseModel):
    """Deterministically calculated report ensuring mathematical precision."""

    ta_weights: dict[str, int]
    overall_quality_score: float
    grice_evaluation: dict[str, Any]
    diagnostic_evaluation: DiagnosticEvaluation
    statistical_score_justification: dict[str, Any]
    claim_bias_audit: list[ClaimAuditItem]
    viva_questions: list[EvaluationVivaQuestion]

    @classmethod
    def from_llm_evaluation(
        cls,
        llm_data: EvaluatorLLMInput,
        ta_weights: dict[str, int],
        cohort_mu: float = 70.0,
        cohort_sigma: float = 12.0,
        cohort_n: int = 30,
    ) -> 'FinalVerifiedReport':
        w_qty = ta_weights.get('quantity', 25)
        w_qual = ta_weights.get('quality', 25)
        w_rel = ta_weights.get('relevance', 25)
        w_man = ta_weights.get('manner', 25)
        total_weight = w_qty + w_qual + w_rel + w_man or 100

        weighted_score = (
            (llm_data.quantity.score * w_qty)
            + (llm_data.quality.score * w_qual)
            + (llm_data.relevance.score * w_rel)
            + (llm_data.manner.score * w_man)
        ) / total_weight

        se = cohort_sigma / math.sqrt(cohort_n)
        z = (weighted_score - cohort_mu) / cohort_sigma
        percentile = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
        ci_lower = max(0.0, weighted_score - (1.96 * se))
        ci_upper = min(100.0, weighted_score + (1.96 * se))

        def maxim_block(maxim: MaximEvaluation, weight: int) -> dict[str, Any]:
            dumped = maxim.model_dump()
            return {
                **dumped,
                'score': maxim.score,
                'weight': weight,
                'ta_weight': weight,
                'contribution': round(maxim.score * (weight / total_weight), 2),
                'weighted_contribution': round(maxim.score * (weight / total_weight), 2),
                'critique': {
                    'strengths': maxim.strengths,
                    'deficiencies': maxim.deficiencies,
                    'actionable_remediation': maxim.actionable_remediation,
                },
            }

        grice_dict = {
            'quantity': maxim_block(llm_data.quantity, w_qty),
            'quality': maxim_block(llm_data.quality, w_qual),
            'relevance': maxim_block(llm_data.relevance, w_rel),
            'manner': maxim_block(llm_data.manner, w_man),
        }

        stats_dict = {
            'cohort_baseline': {
                'mean': cohort_mu,
                'std_dev': cohort_sigma,
                'sample_size': cohort_n,
            },
            'assumed_distribution': {
                'cohort_mean': cohort_mu,
                'cohort_std_dev': cohort_sigma,
                'sample_n': cohort_n,
            },
            'standard_error': round(se, 2),
            'z_score': round(z, 2),
            'percentile_rank': round(percentile, 2),
            'confidence_interval_95': {
                'lower_bound': round(ci_lower, 2),
                'upper_bound': round(ci_upper, 2),
            },
            'mathematical_rationale': (
                f'Overall quality score {weighted_score:.2f} computed via TA weights '
                f'({w_qty}%, {w_qual}%, {w_rel}%, {w_man}%). Evaluated against cohort '
                f'N({cohort_mu}, {cohort_sigma}), yielding standardized score z = {z:+.2f} '
                f'({percentile:.1f}th percentile). Standard Error SE = {cohort_sigma} / sqrt({cohort_n}) '
                f'= {se:.2f}. The 95% Confidence Interval is [{ci_lower:.2f}, {ci_upper:.2f}].'
            ),
        }

        return cls(
            ta_weights=ta_weights,
            overall_quality_score=round(weighted_score, 2),
            grice_evaluation=grice_dict,
            diagnostic_evaluation=llm_data.diagnostic_evaluation,
            statistical_score_justification=stats_dict,
            claim_bias_audit=llm_data.claim_audits,
            viva_questions=llm_data.viva_questions[:5],
        )


def maxim_scores_from_report(report: FinalVerifiedReport) -> dict[str, float]:
    return {
        key: float(block.get('score', 0))
        for key, block in report.grice_evaluation.items()
    }

