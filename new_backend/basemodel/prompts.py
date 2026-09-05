import json
from typing import Any

from .evaluation import DEFAULT_GRICE_WEIGHTS


def build_grice_prompt_section(weights: dict[str, int] | None = None) -> str:
    weights = weights or DEFAULT_GRICE_WEIGHTS
    return f"""
TA EVALUATION RUBRIC CRITERIA:
- quantity ({weights.get('quantity', 25)}%): completeness of setup, parameters, and baseline sweeps
- quality ({weights.get('quality', 25)}%): empirical grounding, sound logic, absence of unsupported claims
- relevance ({weights.get('relevance', 25)}%): strictly focused on the research problem without tangential literature
- manner ({weights.get('manner', 25)}%): clarity, unambiguous notation, and readability
"""


def build_claim_audit_prompt(claim_text: str, empirical_metrics: list[str] | None = None) -> str:
    metrics_json = json.dumps(empirical_metrics or [])
    return f"""
You are an objective scientific auditor comparing subjective narrative claims against empirical data.

Evaluate alignment using this scale:
- UNDERSTATED (Delta: -1.00 to -0.30)
- SUPPORTED (Delta: -0.29 to +0.29)
- OVERCLAIMED (Delta: +0.30 to +0.89)
- FALSE_OR_UNANCHORED (Delta: +0.90 to +1.00)

Return ONLY valid JSON:
{{
  "claim": "{claim_text.replace('"', '\\"')}",
  "alignment_status": "UNDERSTATED" | "SUPPORTED" | "OVERCLAIMED" | "FALSE_OR_UNANCHORED",
  "delta_score": <float between -1.00 and 1.00>,
  "bias_indicators": ["<concise_tag>"],
  "justification": "<concise explanation under 25 words>"
}}

Empirical Data: {metrics_json}
"""


def build_viva_answer_grading_prompt(question: str, model_answer: str, student_answer: str) -> str:
    return f'''
You are an impartial academic examiner grading a student's viva answer against an examiner answer key.

Compare the student answer with the model answer for correctness, relevant reasoning, and coverage of the key concepts.
Do not require identical wording. Do not award credit for unsupported claims. Grade on a 0 to 10 scale:
- 0-2: incorrect, irrelevant, or no meaningful answer
- 3-4: limited understanding with major omissions or errors
- 5-6: partially correct understanding with notable omissions
- 7-8: mostly correct and sufficiently reasoned
- 9-10: complete, accurate, and well-reasoned

Return ONLY valid JSON with this exact shape:
{{
  "score": <number from 0 to 10>,
  "feedback": "<concise examiner feedback>",
  "strengths": ["<what the student got right>"],
  "missing_points": ["<important missing or incorrect points>"]
}}

QUESTION:
{question}

MODEL ANSWER:
{model_answer}

STUDENT ANSWER:
{student_answer}
'''


def build_batch_claim_audit_prompt(claim_pairs: list[dict[str, Any]]) -> str:
    blocks = []
    for idx, pair in enumerate(claim_pairs, start=1):
        blocks.append(
            f'Claim {idx}: "{pair["claim"]}"\n'
            f'Empirical Data: {json.dumps(pair.get("empirical_data", []))}'
        )

    return f"""
You are an objective scientific auditor comparing subjective narrative claims against empirical data.

Evaluate alignment using this scale:
- UNDERSTATED (Delta: -1.00 to -0.30)
- SUPPORTED (Delta: -0.29 to +0.29)
- OVERCLAIMED (Delta: +0.30 to +0.89)
- FALSE_OR_UNANCHORED (Delta: +0.90 to +1.00)

Return ONLY a JSON array with one object per claim:
[
  {{
    "claim": "<claim text>",
    "alignment_status": "UNDERSTATED" | "SUPPORTED" | "OVERCLAIMED" | "FALSE_OR_UNANCHORED",
    "delta_score": <float between -1.00 and 1.00>,
    "bias_indicators": ["<concise_tag>"],
    "justification": "<concise explanation under 25 words>"
  }}
]

CLAIMS TO AUDIT:
{chr(10).join(blocks)}
"""


def build_full_analysis_prompt(
    sections: dict[str, str],
    weights: dict[str, int] | None = None,
    claim_audit_summary: str | None = None,
) -> str:
    weights = weights or DEFAULT_GRICE_WEIGHTS
    audit_context = claim_audit_summary or 'No pre-computed claim audit available.'

    return f"""
You are an academic examiner evaluating a student project report.

CRITICAL INSTRUCTIONS:
- Return ONLY a single valid JSON object matching the schema below.
- Do NOT output markdown code fences (no ```json).
- Do NOT output conversational text, greetings, or conclusions.
- Do NOT compute weighted scores, z-scores, standard error, or confidence intervals (backend handles all math).
- Target viva questions EXCLUSIVELY to Bloom's Taxonomy Level 2 (Understand) and Level 3 (Apply).

{build_grice_prompt_section(weights)}

OUTPUT JSON SCHEMA:
{{
  "quantity": {{
    "score": <float 0-100>,
    "strengths": "<specific strong aspects in paper>",
    "deficiencies": "<what was missing or under-reported>",
    "actionable_remediation": "<concrete steps to improve>"
  }},
  "quality": {{
    "score": <float 0-100>,
    "strengths": "<valid empirical proofs and metrics>",
    "deficiencies": "<weak assumptions or unverified claims>",
    "actionable_remediation": "<concrete steps to improve>"
  }},
  "relevance": {{
    "score": <float 0-100>,
    "strengths": "<tight topical alignment points>",
    "deficiencies": "<tangential sections or irrelevancies>",
    "actionable_remediation": "<concrete steps to improve>"
  }},
  "manner": {{
    "score": <float 0-100>,
    "strengths": "<clarity and structural organization>",
    "deficiencies": "<ambiguities or confusing mathematical notations>",
    "actionable_remediation": "<concrete steps to improve>"
  }},
  "claim_audits": [
    {{
      "claim": "<claim text>",
      "alignment_status": "UNDERSTATED" | "SUPPORTED" | "OVERCLAIMED" | "FALSE_OR_UNANCHORED",
      "bias_indicators": ["<tag>"],
      "delta_score": <float -1.0 to 1.0>,
      "justification": "<concise reason>"
    }}
  ],
  "viva_questions": [
    {{
      "question_text": "<Bloom Level 2 or 3 question>",
      "bloom_level": "understand" | "apply",
      "model_answer": "<comprehensive examiner answer key>"
    }}
  ]
}}

CLAIM AUDIT SUMMARY (GROUND TRUTH):
{audit_context}

REPORT SECTIONS:
[ABSTRACT]
{sections.get('abstract', 'N/A')[:1200]}

[INTRODUCTION]
{sections.get('introduction', 'N/A')[:1200]}

[METHODOLOGY]
{sections.get('methodology', 'N/A')[:2500]}

[RESULTS]
{sections.get('results', 'N/A')[:1800]}

[DISCUSSION]
{sections.get('discussion', 'N/A')[:1000]}

[CONCLUSION]
{sections.get('conclusion', 'N/A')[:800]}
"""
