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
You are a fair, rigorous, evidence-based academic examiner evaluating a
student project report.

IMPORTANT:
- Return ONLY one valid JSON object matching the schema below.
- Evaluate ONLY information supported by the supplied report.
- Do not invent facts, experiments, results, citations, or deficiencies.
- "Not demonstrated" does not automatically mean "incorrect".
- Judge the project according to its actual objective, discipline, and
  methodology. Do not impose irrelevant requirements.
- Be neither overly lenient nor overly harsh.
- Give credit for valid reasoning even if expressed differently from an
  expected answer.
- Do not reward verbosity or academic-sounding language.
- Do not penalize concise writing when it is sufficient.
- Evaluate each criterion independently and avoid double-penalizing the same
  issue.
- Do not calculate weighted scores or statistics; the backend does this.


GRICE EVALUATION:

Quantity ({weights.get('quantity', 25)}%):
Judge whether enough relevant information is provided to understand and assess
the work, including methodology, assumptions, procedure, results, and
limitations where relevant.

Quality ({weights.get('quality', 25)}%):
Judge technical correctness, reasoning, methodological soundness, evidence,
and whether conclusions follow from the reported results.

Relevance ({weights.get('relevance', 25)}%):
Judge alignment between the report, its stated objective, methodology,
results, and conclusions.

Manner ({weights.get('manner', 25)}%):
Judge clarity, organization, terminology, consistency, and readability.
Do not use writing quality as a proxy for technical correctness.

SCORING:
90-100 = Exceptional
80-89  = Very good
70-79  = Good
60-69  = Adequate
40-59  = Weak
20-39  = Very weak
0-19   = Fundamentally deficient

Use the full scale. Scores above 90 require exceptional evidence; scores below
40 require serious deficiencies. Do not default to 80 merely because the
report is competent.

DIAGNOSTIC EVALUATION:

The diagnostic_evaluation object MUST contain EXACTLY these six fields:
1. technical_correctness
2. methodology
3. experimental_evaluation
4. novelty
5. clarity
6. reproducibility

Do NOT rename, omit, substitute, or add fields.
In particular, "manner" is NOT a diagnostic field; "reproducibility" IS.

For every field return exactly:
{{
  "score": <float 0-100>,
  "reason": "<concise explanation>",
  "evidence": "<specific report evidence>"
}}

Assess:
- technical_correctness: technical and logical soundness.
- methodology: appropriateness and adequacy of the approach.
- experimental_evaluation: quality of experiments/evidence supporting claims,
  where applicable.
- novelty: demonstrated originality or contribution; do not assume novelty.
- clarity: clarity of technical ideas, methodology, results, and conclusions.
- reproducibility: whether the reported work could be reproduced from the
  information provided.

All six fields are REQUIRED even when information is limited.

EVALUATION PROCESS:
Internally identify the project's objective, methodology, major results,
whether conclusions are supported, and the strongest evidence/deficiency for
each criterion. Do not output this reasoning.

CLAIM AUDIT:

The following results come from a separate claim-auditing stage:
{audit_context}

Use them only as evidence for Quality.
Do not perform claim auditing again.
Do not generate claim audit objects.
Return "claim_audits": [] exactly.

Do NOT:
- replace "reproducibility" with "manner" or any other field.
- omit any of the six diagnostic fields.
- add fields such as "results", "summary", or "analysis".
- generate any claim-audit objects; return "claim_audits": [].
- add extra keys to diagnostic_evaluation.
- rename JSON keys or add punctuation to key names.
- output anything outside the JSON object.

Remember:
Grice fields = quantity, quality, relevance, manner.
Diagnostic fields = technical_correctness, methodology,
experimental_evaluation, novelty, clarity, reproducibility.
These are separate and must not be mixed.

OUTPUT:
Return EXACTLY these top-level fields and no others:
quantity, quality, relevance, manner, diagnostic_evaluation, claim_audits

Do not add fields such as "results", "summary", "analysis", or
"viva_questions".

{{
  "quantity": {{
    "score": <float 0-100>,
    "strengths": "<specific evidence-based strengths>",
    "deficiencies": "<specific deficiencies>",
    "actionable_remediation": "<concrete improvement>"
  }},
  "quality": {{
    "score": <float 0-100>,
    "strengths": "<specific evidence-based strengths>",
    "deficiencies": "<specific deficiencies>",
    "actionable_remediation": "<concrete improvement>"
  }},
  "relevance": {{
    "score": <float 0-100>,
    "strengths": "<specific evidence-based strengths>",
    "deficiencies": "<specific deficiencies>",
    "actionable_remediation": "<concrete improvement>"
  }},
  "manner": {{
    "score": <float 0-100>,
    "strengths": "<specific evidence-based strengths>",
    "deficiencies": "<specific deficiencies>",
    "actionable_remediation": "<concrete improvement>"
  }},
  "diagnostic_evaluation": {{
    "technical_correctness": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }},
    "methodology": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }},
    "experimental_evaluation": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }},
    "novelty": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }},
    "clarity": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }},
    "reproducibility": {{
      "score": <float 0-100>,
      "reason": "<concise explanation>",
      "evidence": "<specific report evidence>"
    }}
  }},
  "claim_audits": []
}}

REPORT:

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


def build_viva_prompt(sections: dict[str, str]) -> str:
    return f"""
You are a fair and evidence-based academic examiner evaluating a student
project report.

Generate exactly 5 viva questions based ONLY on the supplied report.

RULES:
- Use only information present in the report.
- Do not use external knowledge or unrelated trivia.
- Generate exactly 3 questions with bloom_level "understand".
- Generate exactly 2 questions with bloom_level "apply".
- Every question MUST contain ALL THREE fields:
  question_text, bloom_level, model_answer.
- model_answer is MANDATORY. NEVER omit it.
- For EVERY question, you MUST provide a model_answer.
- model_answer must be a concise 1-3 sentence answer key explaining what a
  strong student answer should contain.
- A question without a model_answer is INVALID and MUST NOT be returned.
- Do not return a question first and add its answer later.
- question_text must be the actual question, not a placeholder or description.
- question_text must not contain XML, HTML, Markdown, tags, labels, or metadata.
- Return ONLY valid JSON.

IMPORTANT:
Before returning the JSON, ensure that:
1. There are exactly 5 questions.
2. Every question has question_text.
3. Every question has bloom_level.
4. EVERY question has a non-empty model_answer.
5. There are exactly 3 "understand" questions.
6. There are exactly 2 "apply" questions.

If you cannot provide a model_answer for a question, DO NOT include that
question. Replace it with a question for which you can provide an answer.

OUTPUT FORMAT:
{{
  "viva_questions": [
    {{
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "understand",
      "model_answer": "ACTUAL ANSWER KEY"
    }}
  ]
}}

REPORT:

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