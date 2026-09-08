
# ============================================
# BTP DATASET RELABELING PIPELINE
# GEMINI + PDF -> STRICT RUBRIC JSON -> CSV
# ============================================

import os
import json
import time
import re
import threading
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types


# ============================================================
# CONFIG
# ============================================================

# ------------------------------------------------------------
# API KEY
# ------------------------------------------------------------
#
# DO NOT hardcode your Gemini API key here.
#
# Linux / macOS:
#
#     export GEMINI_API_KEY="YOUR_API_KEY"
#
# Windows PowerShell:
#
#     $env:GEMINI_API_KEY="YOUR_API_KEY"
#
# ------------------------------------------------------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is not set."
    )


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

MODEL_NAME = "gemini-3.5-flash-lite"


# ------------------------------------------------------------
# PARALLELISM
# ------------------------------------------------------------

MAX_WORKERS = 7


# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------

DATASET_DIR = "./../dataset"

# IMPORTANT:
# Use a new output file for the new labeling scheme.
OUTPUT_FILE = "./dataset_result_gemini.csv"


# ------------------------------------------------------------
# RETRIES
# ------------------------------------------------------------

MAX_RETRIES = 5
RETRY_DELAY = 40


# ============================================================
# GLOBAL STATE
# ============================================================

success_count = 0
failure_count = 0

lock = threading.Lock()
success_lock = threading.Lock()


# ============================================================
# GEMINI CLIENT
# ============================================================

genai_client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ============================================================
# RUBRIC DEFINITIONS
# ============================================================

RUBRICS = [
    "quantity",
    "quality",
    "relevance",
    "manner",
    "technical_correctness",
    "methodology",
    "experimental_evaluation",
    "novelty",
    "clarity",
    "reproducibility",
]


# ============================================================
# PROMPT
# ============================================================

BASE_PROMPT = r"""
You are an expert academic research evaluator.

ROLE
====

You are a strict, neutral, evidence-driven reviewer.

Evaluate the given research paper as if you were assessing it for
a serious academic research setting.

Your task is to produce a structured rubric-based evaluation.

DO NOT be lenient.

DO NOT be too harsh.

DO NOT inflate scores.

DO NOT assume missing information.

DO NOT reward information that is not explicitly present.

DO NOT fabricate evidence.

If something is missing from the paper, treat it as missing.

If evidence is insufficient to make a confident judgment, lower the
confidence score rather than inventing information.

Read the ENTIRE paper carefully before evaluating it.


============================================================
IMPORTANT: EVIDENCE-BASED EVALUATION
============================================================

Base every judgment ONLY on information present in the paper.

Pay particular attention to:

- Abstract
- Introduction
- Related Work / Literature Review
- Methodology
- Experimental Setup
- Results
- Tables
- Figures
- Figure captions
- Discussion
- Limitations
- Conclusion

Tables and numerical results are especially important.

When evaluating claims:

- Compare textual conclusions against numerical results.
- Check whether reported improvements are actually supported.
- Identify unsupported claims.
- Identify missing comparisons.
- Identify weak or incomplete experiments.
- Identify missing statistical validation.
- Identify inconsistencies between methodology and results.
- Identify missing implementation details.
- Identify limitations that materially affect the conclusions.

Never reward a paper simply because information would normally
be expected in a research paper.

Only reward what is actually present.


============================================================
SCORING SYSTEM
============================================================

Every rubric score MUST be a FLOAT from 0 to 100.

Use the following general interpretation:

90-100:
Exceptional. Strong evidence of excellent performance with very few
meaningful weaknesses.

80-89:
Very strong. Clear strengths with only relatively minor weaknesses.

70-79:
Good. Solid overall quality but with noticeable limitations.

60-69:
Moderate. Some useful/competent aspects but important deficiencies.

40-59:
Weak. Significant deficiencies substantially reduce quality.

20-39:
Very weak. Major problems or substantial missing evidence.

0-19:
Severely deficient or essentially unsupported.

Do NOT mechanically assign scores.

Evaluate each rubric independently.


============================================================
CONFIDENCE
============================================================

Every rubric MUST have a confidence score from 0 to 1.

Confidence represents how certain you are that the evaluation is
supported by evidence available in the paper.

High confidence:
The paper provides substantial and clear evidence.

Medium confidence:
The paper provides some evidence, but important information is
ambiguous or incomplete.

Low confidence:
The paper does not provide enough information to confidently judge
the criterion.

IMPORTANT:

Confidence is NOT the same as score.

A paper can have:

score = 30
confidence = 0.95

if the paper clearly demonstrates serious weaknesses.

A paper can also have:

score = 70
confidence = 0.45

if the evidence is incomplete.


============================================================
RUBRIC 1: QUANTITY
============================================================

Evaluate the quantity and completeness of the research work.

Consider:

- Breadth of experiments
- Number of datasets or evaluation settings
- Number of baselines
- Number of experiments
- Coverage of important research questions
- Completeness of empirical evaluation
- Whether enough evidence is presented to support the claims

High score:
The research provides broad and sufficiently comprehensive evidence.

Low score:
The evaluation is narrow, incomplete, or lacks sufficient experiments.

IMPORTANT:
Do not reward page count or verbosity.

Evaluate substantive research and evaluation coverage.


============================================================
RUBRIC 2: QUALITY
============================================================

Evaluate the overall quality and rigor of the research.

Consider:

- Scientific rigor
- Strength of methodology
- Reliability of experiments
- Quality of analysis
- Soundness of conclusions
- Quality of evidence
- Carefulness of research design

High score:
Strong scientific rigor and reliable evidence.

Low score:
Major methodological, analytical, or scientific weaknesses.


============================================================
RUBRIC 3: RELEVANCE
============================================================

Evaluate how relevant and well-aligned the research is with its
stated research problem and objectives.

Consider:

- Alignment between problem and proposed method
- Alignment between research questions and experiments
- Whether experiments actually test the stated claims
- Whether reported results address the research objectives
- Practical or scientific relevance of the contribution

High score:
The methodology and evaluation directly address the stated problem.

Low score:
Experiments or methods are poorly aligned with the stated objectives.


============================================================
RUBRIC 4: MANNER
============================================================

Evaluate how effectively the research is communicated.

Consider:

- Organization
- Logical flow
- Writing quality
- Precision
- Readability
- Explanation quality
- Appropriate presentation of evidence
- Clear connection between claims, methods, and results

High score:
Clear, precise, logically organized presentation.

Low score:
Confusing, poorly organized, ambiguous, or difficult-to-follow
presentation.

IMPORTANT:
Evaluate communication quality, not scientific correctness.


============================================================
RUBRIC 5: TECHNICAL CORRECTNESS
============================================================

Evaluate whether the technical content is correct and logically sound.

Consider:

- Mathematical correctness
- Algorithmic correctness
- Logical consistency
- Technical assumptions
- Implementation validity
- Internal consistency
- Correct interpretation of technical concepts

Do NOT assume correctness merely because the method sounds plausible.

High score:
The technical approach is well-supported and internally consistent.

Low score:
There are technical errors, contradictions, unsupported assumptions,
or serious correctness concerns.


============================================================
RUBRIC 6: METHODOLOGY
============================================================

Evaluate the quality of the research methodology.

Consider:

- Research design
- Experimental design
- Dataset selection
- Baseline selection
- Implementation choices
- Evaluation methodology
- Fairness of comparisons
- Appropriateness of metrics
- Experimental controls

High score:
Methodology is rigorous, appropriate, and well-justified.

Low score:
Important methodological choices are weak, unjustified, incomplete,
or potentially biased.


============================================================
RUBRIC 7: EXPERIMENTAL EVALUATION
============================================================

Evaluate the strength of the empirical evaluation.

Consider:

- Adequacy of datasets
- Number and quality of experiments
- Baseline comparisons
- Ablation studies
- Statistical validation
- Quantitative evidence
- Error analysis
- Robustness analysis
- Whether experiments support the claims

High score:
Experiments provide convincing and comprehensive evidence.

Low score:
Experiments are insufficient, poorly designed, or do not adequately
support the conclusions.


============================================================
RUBRIC 8: NOVELTY
============================================================

Evaluate the originality of the research contribution.

Consider:

- Originality of the idea
- Novelty of the methodology
- Uniqueness of the contribution
- Difference from existing approaches
- Whether the contribution meaningfully advances prior work

High score:
Clear and meaningful original contribution.

Low score:
Minor modification, straightforward combination, or insufficiently
distinct contribution.

IMPORTANT:
Only judge novelty using evidence established in the paper.

Do not invent external literature comparisons.


============================================================
RUBRIC 9: CLARITY
============================================================

Evaluate clarity of the research content.

Consider:

- Whether the research problem is clearly stated
- Whether methodology is understandable
- Whether experiments are clearly described
- Whether tables and figures are understandable
- Whether results are clearly interpreted
- Whether conclusions follow clearly from results

High score:
The research can be understood without unnecessary ambiguity.

Low score:
Important concepts, methods, experiments, or conclusions are unclear.


============================================================
RUBRIC 10: REPRODUCIBILITY
============================================================

Evaluate whether another researcher could reproduce the work using
the information provided in the paper.

Consider:

- Algorithm details
- Implementation details
- Hyperparameters
- Dataset details
- Data preprocessing
- Experimental settings
- Evaluation metrics
- Training details
- Hardware/software details
- Code availability
- Random seeds
- Other reproducibility information

IMPORTANT:

Do not assume omitted details exist elsewhere.

If important details are missing, penalize reproducibility.

High score:
Another researcher could realistically reproduce the experiments.

Low score:
Important implementation or experimental details are missing.


============================================================
RUBRIC OUTPUT FORMAT
============================================================

EVERY rubric MUST contain EXACTLY these five fields:

- score
- strengths
- deficiencies
- actionable_remediation
- confidence

The structure MUST be:

{
  "score": <float 0-100>,
  "strengths": "<specific evidence-based strengths>",
  "deficiencies": "<specific deficiencies>",
  "actionable_remediation": "<concrete improvement>",
  "confidence": <float 0-1>
}

IMPORTANT:

"strengths" must contain specific evidence from the paper.

"deficiencies" must contain concrete weaknesses.

"actionable_remediation" must explain exactly how the authors could
improve the identified deficiency.

Avoid generic statements.

BAD:
"More experiments are needed."

GOOD:
"Evaluate the proposed method on additional datasets and compare it
against the strongest baseline using the same evaluation protocol,
because the current evaluation uses only one dataset and therefore
provides limited evidence of generalization."


============================================================
BIAS ANALYSIS
============================================================

After evaluating the research rubrics, independently evaluate whether
the paper exhibits scientific or research bias.

Bias is NOT the same as poor research quality.

A technically weak paper can still be unbiased.

A technically strong paper can still contain bias.

Look specifically for:

- Cherry-picked results
- Selective reporting
- Selective omission of unfavorable results
- Confirmation bias
- Unfair baseline selection
- Unfair comparison conditions
- Favorable experimental settings without justification
- Misleading presentation of results
- Unsupported superiority claims
- Reporting only successful experiments
- Inconsistent treatment of competing methods
- Conclusions that selectively emphasize favorable evidence
- Failure to acknowledge contradictory evidence when it is present
- Evaluation choices that systematically favor the proposed method

The bias score MUST be from 0 to 100.

IMPORTANT DIRECTION:

HIGH bias score = LOW OR NO DETECTED BIAS.

LOW bias score = HIGH OR SEVERE BIAS.

Interpretation:

90-100:
No meaningful bias detected or extremely little evidence of bias.

80-89:
Very low bias.

70-79:
Some possible/minor bias.

60-69:
Moderate bias.

40-59:
Substantial bias.

20-39:
Strong bias.

0-19:
Severe and pervasive bias.

If NO meaningful bias is found:

- Explicitly state that no meaningful bias was identified.
- Explain why.
- Cite specific evidence from the paper supporting that judgment.
- Give a high bias score.

Do NOT manufacture bias simply because the paper has weaknesses.

For example:

A paper having only one dataset is primarily a quantity/generalization
problem. It is NOT automatically research bias.

A paper failing to report an ablation is primarily an experimental
evaluation problem. It is NOT automatically bias.

Bias requires evidence suggesting selective, unfair, misleading, or
systematically favorable evaluation/reporting.

Bias output MUST contain EXACTLY:

{
  "score": <float 0-100>,
  "reason": "<concise explanation>",
  "evidence": "<specific evidence from the paper>",
  "confidence": <float 0-1>
}


============================================================
OVERALL ASSESSMENT
============================================================

The overall assessment MUST be performed AFTER all 10 rubrics have
been evaluated.

DO NOT independently guess the overall score before evaluating the
rubrics.

The overall score must be a holistic synthesis of:

1. All 10 rubric scores
2. The confidence of every rubric
3. The actual evidence supporting each rubric
4. The identified deficiencies
5. The severity of those deficiencies
6. Whether deficiencies affect fundamental scientific validity
7. Whether strengths are substantial or merely cosmetic
8. Whether the research conclusions are supported by the evidence

IMPORTANT:

Do NOT simply calculate:

sum(scores) / 10

Do NOT use a simple mathematical average.

Instead, reason as a human academic reviewer would.

Confidence must influence the overall judgment.

A rubric with extremely low confidence should have less influence than
a rubric supported by strong, direct evidence.

However, high confidence does NOT automatically increase a rubric score.

Example:

technical_correctness = 30
confidence = 0.95

This should strongly influence the overall assessment because there is
strong evidence of technical problems.

Example:

novelty = 85
confidence = 0.35

This should have less influence because the paper provides limited
evidence for confidently establishing novelty.

The overall score MUST be consistent with the 10 rubric scores.

Do NOT produce an overall score of 90 if several fundamental rubrics
are in the 40-50 range unless there is an extremely strong,
explicitly explained reason.

Likewise, do NOT produce an overall score of 30 when nearly every
rubric is in the 80-90 range.

The overall score must represent the overall research quality, not
writing quality alone.

Consider fundamental weaknesses more heavily than cosmetic issues.

Examples of potentially fundamental weaknesses:

- Incorrect methodology
- Technically incorrect algorithm
- Invalid experimental design
- Unsupported conclusions
- Serious reproducibility problems
- Major mismatch between claims and results

Examples of potentially minor weaknesses:

- Small organizational problems
- Minor writing issues
- Missing minor implementation details
- Limited stylistic issues

Overall output MUST contain EXACTLY:

{
  "score": <float 0-100>,
  "reason": "<evidence-based holistic explanation>",
  "confidence": <float 0-1>
}

The reason MUST explicitly summarize the major factors from the
10 rubric evaluations that led to the overall score.

Overall confidence should reflect how consistently and strongly the
10 rubric judgments are supported by evidence.


============================================================
VIVA QUESTION GENERATION
============================================================

Generate EXACTLY FIVE viva questions.

The questions must test whether a student actually understands and can
apply the research in the paper.

Do NOT generate trivia.

Do NOT ask simple definitions.

Do NOT ask generic questions unrelated to the paper.

Every question MUST be grounded in the actual paper.

Prefer questions based on:

- methodology
- experimental setup
- tables
- numerical results
- design decisions
- limitations
- conclusions
- comparisons
- observed outcomes


============================================================
BLOOM DISTRIBUTION
============================================================

There MUST be exactly:

3 questions with:

"bloom_level": "understand"

and exactly:

2 questions with:

"bloom_level": "apply"

No other Bloom levels are allowed.

The final ordering MUST be:

Question 1 -> understand
Question 2 -> understand
Question 3 -> understand
Question 4 -> apply
Question 5 -> apply


============================================================
UNDERSTAND QUESTIONS
============================================================

Understand questions should test whether the student understands the
reasoning, methodology, design choices, results, or interpretation
presented in the paper.

Suitable patterns include:

- Explain why the authors chose X instead of Y.
- Explain how the proposed methodology produces the reported result.
- Interpret the difference between two experimental results.
- Explain what a particular experimental finding implies.
- Explain why a particular design choice matters.


============================================================
APPLY QUESTIONS
============================================================

Apply questions must require the student to use the paper's method,
reasoning, or findings in a concrete scenario.

Suitable patterns include:

- Given a changed experimental condition, explain how the method
  should be adapted.
- Given a new dataset/problem, explain how the proposed approach
  would be applied.
- Given a hypothetical result, determine what conclusion should be
  drawn based on the paper's methodology.
- Given one of the paper's limitations, propose how the experiment
  should be modified.
- Apply the methodology to a closely related hypothetical scenario.


============================================================
MODEL ANSWERS
============================================================

EVERY question MUST have a non-empty model_answer.

The model_answer is an ANSWER KEY.

It must contain the key points expected from a strong student answer.

Answers must be grounded strictly in the paper.

Do NOT fabricate details.

Do NOT give vague answers.

The answer should explain the reasoning sufficiently for an evaluator
to judge whether a student's answer is correct.


============================================================
EXACT FINAL JSON STRUCTURE
============================================================

Return ONLY valid JSON.

NO Markdown.

NO code fences.

NO explanation before the JSON.

NO explanation after the JSON.

NO additional fields.

The top-level JSON object MUST contain these keys in EXACTLY this order:

{
  "overall_assessment": {...},
  "bias_analysis": {...},
  "quantity": {...},
  "quality": {...},
  "relevance": {...},
  "manner": {...},
  "technical_correctness": {...},
  "methodology": {...},
  "experimental_evaluation": {...},
  "novelty": {...},
  "clarity": {...},
  "reproducibility": {...},
  "viva_questions": [...]
}


============================================================
EXACT SCHEMA
============================================================

{
  "overall_assessment": {
    "score": 0.0,
    "reason": "...",
    "confidence": 0.0
  },

  "bias_analysis": {
    "score": 0.0,
    "reason": "...",
    "evidence": "...",
    "confidence": 0.0
  },

  "quantity": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "quality": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "relevance": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "manner": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "technical_correctness": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "methodology": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "experimental_evaluation": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "novelty": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "clarity": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "reproducibility": {
    "score": 0.0,
    "strengths": "...",
    "deficiencies": "...",
    "actionable_remediation": "...",
    "confidence": 0.0
  },

  "viva_questions": [
    {
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "understand",
      "model_answer": "ACTUAL ANSWER KEY"
    },
    {
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "understand",
      "model_answer": "ACTUAL ANSWER KEY"
    },
    {
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "understand",
      "model_answer": "ACTUAL ANSWER KEY"
    },
    {
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "apply",
      "model_answer": "ACTUAL ANSWER KEY"
    },
    {
      "question_text": "ACTUAL QUESTION",
      "bloom_level": "apply",
      "model_answer": "ACTUAL ANSWER KEY"
    }
  ]
}


============================================================
FINAL INTERNAL VALIDATION
============================================================

Before returning the JSON, internally verify ALL of the following.

1. Output is valid JSON.

2. There are exactly 12 top-level fields.

3. The first top-level field is:
   "overall_assessment"

4. The second top-level field is:
   "bias_analysis"

5. The remaining 10 rubric fields are:

   quantity
   quality
   relevance
   manner
   technical_correctness
   methodology
   experimental_evaluation
   novelty
   clarity
   reproducibility

6. There is NO:
   "diagnostic_evaluation"

7. There is NO:
   "criteria"

8. There is NO:
   "overclaiming_analysis"

9. There are NO:
   "strengths" or "weaknesses" top-level arrays.

10. overall_assessment contains EXACTLY:
    score
    reason
    confidence

11. bias_analysis contains EXACTLY:
    score
    reason
    evidence
    confidence

12. Every rubric contains EXACTLY:
    score
    strengths
    deficiencies
    actionable_remediation
    confidence

13. Every rubric score is between 0 and 100.

14. Every rubric confidence is between 0 and 1.

15. Every rubric textual field is non-empty.

16. Bias score is between 0 and 100.

17. Bias confidence is between 0 and 1.

18. If no meaningful bias exists, bias score is high and the reason
    explicitly says that no meaningful bias was identified.

19. Overall score is based on the complete rubric evaluation and is
    NOT simply an arithmetic average.

20. Overall assessment is consistent with the pattern of rubric scores.

21. Overall confidence is based on the evidence and consistency of
    the rubric evaluations.

22. There are exactly 5 viva questions.

23. Every question contains exactly:
    question_text
    bloom_level
    model_answer

24. Every question has a non-empty question_text.

25. Every question has a non-empty model_answer.

26. Exactly 3 questions have:
    bloom_level = "understand"

27. Exactly 2 questions have:
    bloom_level = "apply"

28. No other Bloom level exists.

29. Questions are grounded in the actual paper.

30. Model answers are grounded in the actual paper.

31. No evidence is fabricated.

32. No citations or facts are invented.

33. No extra JSON fields exist.

34. Return ONLY the JSON object.

NOW ANALYZE THE GIVEN RESEARCH PAPER.
"""


# ============================================================
# STRICT OUTPUT VALIDATION
# ============================================================

def validate_output(parsed):
    """
    Strictly validate Gemini's output before saving it.

    Returns:
        (True, None)
        or
        (False, error_message)
    """

    if not isinstance(parsed, dict):
        return False, "Output is not a JSON object."

    # --------------------------------------------------------
    # Expected top-level order
    # --------------------------------------------------------

    expected_top_level = [
        "overall_assessment",
        "bias_analysis",
        "quantity",
        "quality",
        "relevance",
        "manner",
        "technical_correctness",
        "methodology",
        "experimental_evaluation",
        "novelty",
        "clarity",
        "reproducibility",
        "viva_questions",
    ]

    actual_top_level = list(parsed.keys())

    if actual_top_level != expected_top_level:

        return False, (
            "Incorrect top-level structure/order.\n"
            f"Expected: {expected_top_level}\n"
            f"Got: {actual_top_level}"
        )

    # --------------------------------------------------------
    # Overall assessment
    # --------------------------------------------------------

    overall = parsed["overall_assessment"]

    if not isinstance(overall, dict):
        return False, (
            "overall_assessment must be an object."
        )

    expected_overall_fields = {
        "score",
        "reason",
        "confidence",
    }

    actual_overall_fields = set(
        overall.keys()
    )

    if actual_overall_fields != expected_overall_fields:

        return False, (
            "Invalid overall_assessment fields."
        )

    overall_score = overall["score"]

    if (
        isinstance(overall_score, bool)
        or not isinstance(overall_score, (int, float))
    ):
        return False, (
            "overall_assessment.score must be numeric."
        )

    if not 0 <= float(overall_score) <= 100:
        return False, (
            "overall_assessment.score must be 0-100."
        )

    overall_confidence = overall["confidence"]

    if (
        isinstance(overall_confidence, bool)
        or not isinstance(
            overall_confidence,
            (int, float)
        )
    ):
        return False, (
            "overall_assessment.confidence "
            "must be numeric."
        )

    if not 0 <= float(overall_confidence) <= 1:
        return False, (
            "overall_assessment.confidence "
            "must be 0-1."
        )

    if (
        not isinstance(overall["reason"], str)
        or not overall["reason"].strip()
    ):
        return False, (
            "overall_assessment.reason is empty."
        )

    # --------------------------------------------------------
    # Bias analysis
    # --------------------------------------------------------

    bias = parsed["bias_analysis"]

    if not isinstance(bias, dict):
        return False, (
            "bias_analysis must be an object."
        )

    expected_bias_fields = {
        "score",
        "reason",
        "evidence",
        "confidence",
    }

    actual_bias_fields = set(
        bias.keys()
    )

    if actual_bias_fields != expected_bias_fields:

        return False, (
            "Invalid bias_analysis fields."
        )

    bias_score = bias["score"]

    if (
        isinstance(bias_score, bool)
        or not isinstance(
            bias_score,
            (int, float)
        )
    ):
        return False, (
            "bias_analysis.score must be numeric."
        )

    if not 0 <= float(bias_score) <= 100:
        return False, (
            "bias_analysis.score must be 0-100."
        )

    bias_confidence = bias["confidence"]

    if (
        isinstance(bias_confidence, bool)
        or not isinstance(
            bias_confidence,
            (int, float)
        )
    ):
        return False, (
            "bias_analysis.confidence "
            "must be numeric."
        )

    if not 0 <= float(bias_confidence) <= 1:
        return False, (
            "bias_analysis.confidence "
            "must be 0-1."
        )

    for field in [
        "reason",
        "evidence",
    ]:

        if (
            not isinstance(bias[field], str)
            or not bias[field].strip()
        ):
            return False, (
                f"bias_analysis.{field} is empty."
            )

    # --------------------------------------------------------
    # Rubrics
    # --------------------------------------------------------

    required_rubric_fields = {
        "score",
        "strengths",
        "deficiencies",
        "actionable_remediation",
        "confidence",
    }

    for rubric_name in RUBRICS:

        rubric = parsed[rubric_name]

        if not isinstance(rubric, dict):

            return False, (
                f"{rubric_name} must be an object."
            )

        actual_fields = set(
            rubric.keys()
        )

        if actual_fields != required_rubric_fields:

            return False, (
                f"Invalid fields in {rubric_name}."
            )

        # ----------------------------------------------------
        # Score
        # ----------------------------------------------------

        score = rubric["score"]

        if (
            isinstance(score, bool)
            or not isinstance(
                score,
                (int, float)
            )
        ):
            return False, (
                f"{rubric_name}.score must be numeric."
            )

        if not 0 <= float(score) <= 100:

            return False, (
                f"{rubric_name}.score "
                f"must be 0-100."
            )

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = rubric["confidence"]

        if (
            isinstance(confidence, bool)
            or not isinstance(
                confidence,
                (int, float)
            )
        ):
            return False, (
                f"{rubric_name}.confidence "
                f"must be numeric."
            )

        if not 0 <= float(confidence) <= 1:

            return False, (
                f"{rubric_name}.confidence "
                f"must be 0-1."
            )

        # ----------------------------------------------------
        # Text fields
        # ----------------------------------------------------

        for field in [
            "strengths",
            "deficiencies",
            "actionable_remediation",
        ]:

            value = rubric[field]

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                return False, (
                    f"{rubric_name}.{field} "
                    f"is empty."
                )

    # --------------------------------------------------------
    # Viva questions
    # --------------------------------------------------------

    questions = parsed["viva_questions"]

    if not isinstance(questions, list):

        return False, (
            "viva_questions must be a list."
        )

    if len(questions) != 5:

        return False, (
            f"Expected exactly 5 questions, "
            f"got {len(questions)}."
        )

    required_question_fields = {
        "question_text",
        "bloom_level",
        "model_answer",
    }

    valid_bloom_levels = {
        "understand",
        "apply",
    }

    understand_count = 0
    apply_count = 0

    for index, question in enumerate(
        questions,
        start=1
    ):

        if not isinstance(question, dict):

            return False, (
                f"Question {index} must be an object."
            )

        actual_fields = set(
            question.keys()
        )

        if actual_fields != required_question_fields:

            return False, (
                f"Invalid fields in question {index}."
            )

        question_text = (
            question["question_text"]
        )

        bloom_level = (
            question["bloom_level"]
        )

        model_answer = (
            question["model_answer"]
        )

        # ----------------------------------------------------
        # Question text
        # ----------------------------------------------------

        if (
            not isinstance(question_text, str)
            or not question_text.strip()
        ):

            return False, (
                f"Question {index} has "
                f"empty question_text."
            )

        # ----------------------------------------------------
        # Bloom
        # ----------------------------------------------------

        if bloom_level not in valid_bloom_levels:

            return False, (
                f"Question {index} has invalid "
                f"bloom_level: {bloom_level}"
            )

        # ----------------------------------------------------
        # Model answer
        # ----------------------------------------------------

        if (
            not isinstance(model_answer, str)
            or not model_answer.strip()
        ):

            return False, (
                f"Question {index} has "
                f"empty model_answer."
            )

        if bloom_level == "understand":
            understand_count += 1

        elif bloom_level == "apply":
            apply_count += 1

    # --------------------------------------------------------
    # Exact Bloom distribution
    # --------------------------------------------------------

    if understand_count != 3:

        return False, (
            "Expected exactly 3 understand questions, "
            f"got {understand_count}."
        )

    if apply_count != 2:

        return False, (
            "Expected exactly 2 apply questions, "
            f"got {apply_count}."
        )

    # --------------------------------------------------------
    # Exact order of Bloom questions
    # --------------------------------------------------------

    expected_bloom_order = [
        "understand",
        "understand",
        "understand",
        "apply",
        "apply",
    ]

    actual_bloom_order = [
        q["bloom_level"]
        for q in questions
    ]

    if actual_bloom_order != expected_bloom_order:

        return False, (
            "Questions are not in the required "
            "3 Understand -> 2 Apply order."
        )

    return True, None


# ============================================================
# EXTRACT JSON FROM GEMINI
# ============================================================

def extract_json(raw):

    if not isinstance(raw, str):

        raise ValueError(
            "Gemini response is not a string."
        )

    raw = raw.strip()

    # --------------------------------------------------------
    # First attempt: direct JSON
    # --------------------------------------------------------

    try:

        return json.loads(raw)

    except json.JSONDecodeError:

        pass

    # --------------------------------------------------------
    # Fallback: locate JSON object
    # --------------------------------------------------------

    match = re.search(
        r"\{.*\}",
        raw,
        re.DOTALL
    )

    if not match:

        raise ValueError(
            "No JSON object found in response."
        )

    json_text = match.group(0)

    try:

        return json.loads(json_text)

    except json.JSONDecodeError as e:

        raise ValueError(
            f"JSON parsing failed: {e}"
        )


# ============================================================
# GEMINI PDF CALL
# ============================================================

def call_gemini_pdf(pdf_path):

    try:

        with open(
            pdf_path,
            "rb"
        ) as f:

            pdf_bytes = f.read()

        response = genai_client.models.generate_content(

            model=MODEL_NAME,

            contents=[
                types.Part.from_bytes(
                    data=pdf_bytes,
                    mime_type="application/pdf",
                ),
                BASE_PROMPT,
            ],

            config={
                "temperature": 0.2,
                "response_mime_type": "application/json",
            },
        )

        return getattr(
            response,
            "text",
            str(response)
        )

    except Exception as e:

        msg = str(e)

        if (
            "429" in msg
            or "rate" in msg.lower()
        ):

            print(
                "[RATE LIMIT] Cooling down...",
                flush=True
            )

            time.sleep(
                RETRY_DELAY
            )

            raise RuntimeError(
                "RATE_LIMIT"
            )

        print(
            f"[PDF API ERROR] {e}",
            flush=True
        )

        return f"ERROR: {e}"


# ============================================================
# FIND ALL PDFs
# ============================================================

def get_pdfs(root):

    pdfs = []

    for current_root, _, files in os.walk(root):

        for filename in files:

            if filename.lower().endswith(".pdf"):

                full_path = os.path.join(
                    current_root,
                    filename
                )

                relative_path = os.path.relpath(
                    full_path,
                    root
                )

                pdfs.append(
                    relative_path
                )

    return sorted(pdfs)


# ============================================================
# LOAD COMPLETED FILES
# ============================================================

def load_done():

    if not os.path.exists(
        OUTPUT_FILE
    ):

        return set()

    try:

        df = pd.read_csv(
            OUTPUT_FILE
        )

        if "file_path" not in df.columns:

            return set()

        return set(
            df["file_path"]
            .dropna()
            .astype(str)
        )

    except Exception as e:

        print(
            f"[WARNING] Could not read existing "
            f"output file: {e}",
            flush=True
        )

        return set()


# ============================================================
# BUILD CSV ROW
# ============================================================

def build_row(
    pdf,
    parsed
):

    row = {}

    # --------------------------------------------------------
    # FIRST COLUMN
    # --------------------------------------------------------

    row["file_path"] = pdf

    # --------------------------------------------------------
    # OVERALL ASSESSMENT
    # --------------------------------------------------------

    overall = parsed[
        "overall_assessment"
    ]

    row["overall_score"] = (
        overall["score"]
    )

    row["overall_reason"] = (
        overall["reason"]
    )

    row["overall_confidence"] = (
        overall["confidence"]
    )

    # --------------------------------------------------------
    # BIAS
    # --------------------------------------------------------

    bias = parsed[
        "bias_analysis"
    ]

    row["bias_score"] = (
        bias["score"]
    )

    row["bias_reason"] = (
        bias["reason"]
    )

    row["bias_evidence"] = (
        bias["evidence"]
    )

    row["bias_confidence"] = (
        bias["confidence"]
    )

    # --------------------------------------------------------
    # TEN RUBRICS
    # --------------------------------------------------------

    for rubric_name in RUBRICS:

        rubric = parsed[
            rubric_name
        ]

        row[
            f"{rubric_name}_score"
        ] = rubric["score"]

        row[
            f"{rubric_name}_strengths"
        ] = rubric["strengths"]

        row[
            f"{rubric_name}_deficiencies"
        ] = rubric["deficiencies"]

        row[
            f"{rubric_name}_actionable_remediation"
        ] = rubric[
            "actionable_remediation"
        ]

        row[
            f"{rubric_name}_confidence"
        ] = rubric["confidence"]

    # --------------------------------------------------------
    # VIVA QUESTIONS
    # --------------------------------------------------------

    questions = parsed[
        "viva_questions"
    ]

    for i, question in enumerate(
        questions,
        start=1
    ):

        row[
            f"q{i}_question_text"
        ] = question[
            "question_text"
        ]

        row[
            f"q{i}_bloom_level"
        ] = question[
            "bloom_level"
        ]

        row[
            f"q{i}_model_answer"
        ] = question[
            "model_answer"
        ]

    return row


# ============================================================
# SAVE ONE ROW
# ============================================================

def save_row(row):

    df_row = pd.DataFrame(
        [row]
    )

    with lock:

        if not os.path.exists(
            OUTPUT_FILE
        ):

            df_row.to_csv(
                OUTPUT_FILE,
                index=False
            )

        else:

            df_row.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=False,
                index=False
            )


# ============================================================
# PROCESS ONE PDF
# ============================================================

def process_pdf(
    pdf,
    done_set,
    pbar
):

    global success_count
    global failure_count

    try:

        # ----------------------------------------------------
        # SKIP ALREADY COMPLETED
        # ----------------------------------------------------

        if pdf in done_set:

            return

        path = os.path.join(
            DATASET_DIR,
            pdf
        )

        print(
            f"[PDF MODE] {pdf}",
            flush=True
        )

        parsed = None

        # ----------------------------------------------------
        # RETRIES
        # ----------------------------------------------------

        for attempt in range(
            1,
            MAX_RETRIES + 1
        ):

            try:

                # ------------------------------------------------
                # GEMINI
                # ------------------------------------------------

                raw = call_gemini_pdf(
                    path
                )

                if (
                    isinstance(raw, str)
                    and raw.startswith("ERROR")
                ):

                    print(
                        f"[API ERROR] {pdf} "
                        f"(attempt {attempt})",
                        flush=True
                    )

                    continue

                # ------------------------------------------------
                # JSON
                # ------------------------------------------------

                parsed_candidate = (
                    extract_json(raw)
                )

                # ------------------------------------------------
                # STRICT VALIDATION
                # ------------------------------------------------

                valid, error = (
                    validate_output(
                        parsed_candidate
                    )
                )

                if not valid:

                    print(
                        f"[VALIDATION FAIL] "
                        f"{pdf} "
                        f"attempt {attempt}: "
                        f"{error}",
                        flush=True
                    )

                    continue

                # ------------------------------------------------
                # SUCCESS
                # ------------------------------------------------

                parsed = parsed_candidate

                break

            except RuntimeError as e:

                if str(e) == "RATE_LIMIT":

                    print(
                        f"[RATE LIMIT] {pdf} "
                        f"attempt {attempt}",
                        flush=True
                    )

                    time.sleep(
                        RETRY_DELAY
                    )

                    continue

                raise

            except Exception as e:

                print(
                    f"[RETRY ERROR] {pdf} "
                    f"attempt {attempt}: {e}",
                    flush=True
                )

                time.sleep(2)

        # ----------------------------------------------------
        # ALL RETRIES FAILED
        # ----------------------------------------------------

        if parsed is None:

            print(
                f"[FAILED AFTER RETRIES] {pdf}",
                flush=True
            )

            with success_lock:

                failure_count += 1

                pbar.set_postfix(
                    saved=success_count,
                    failed=failure_count
                )

            return

        # ----------------------------------------------------
        # BUILD ROW
        # ----------------------------------------------------

        row = build_row(
            pdf,
            parsed
        )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        save_row(row)

        # Only mark as done after successfully saving.
        with lock:

            done_set.add(
                pdf
            )

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        with success_lock:

            success_count += 1

            pbar.update(1)

            pbar.set_postfix(
                saved=success_count,
                failed=failure_count
            )

        print(
            f"[SAVED] {pdf}",
            flush=True
        )

    except Exception as e:

        with success_lock:

            failure_count += 1

            pbar.set_postfix(
                saved=success_count,
                failed=failure_count
            )

        print(
            f"[CRASH] {pdf}: {e}",
            flush=True
        )


# ============================================================
# MAIN
# ============================================================

def main():

    global success_count
    global failure_count

    # --------------------------------------------------------
    # DISCOVER PDFs
    # --------------------------------------------------------

    pdfs = get_pdfs(
        DATASET_DIR
    )

    # --------------------------------------------------------
    # LOAD COMPLETED
    # --------------------------------------------------------

    done = load_done()

    print(
        f"Total PDFs: {len(pdfs)}"
    )

    print(
        f"Already done: {len(done)}"
    )

    # --------------------------------------------------------
    # REMAINING
    # --------------------------------------------------------

    remaining = [
        pdf
        for pdf in pdfs
        if pdf not in done
    ]

    print(
        f"Remaining: {len(remaining)}"
    )

    if not remaining:

        print(
            "Nothing to process."
        )

        return

    # --------------------------------------------------------
    # PROGRESS BAR
    # --------------------------------------------------------

    pbar = tqdm(
        total=len(remaining),
        desc="Successful Saves"
    )

    # --------------------------------------------------------
    # THREAD POOL
    # --------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = []

        for pdf in remaining:

            futures.append(
                executor.submit(
                    process_pdf,
                    pdf,
                    done,
                    pbar
                )
            )

        # ----------------------------------------------------
        # SURFACE WORKER ERRORS
        # ----------------------------------------------------

        for future in futures:

            try:

                future.result()

            except Exception as e:

                print(
                    f"[WORKER ERROR] {e}",
                    flush=True
                )

    # --------------------------------------------------------
    # DONE
    # --------------------------------------------------------

    pbar.close()

    print()
    print(
        "============================================"
    )

    print(
        f"DONE | Total Successful: "
        f"{success_count}"
    )

    print(
        f"DONE | Total Failed: "
        f"{failure_count}"
    )

    print(
        f"OUTPUT: {OUTPUT_FILE}"
    )

    print(
        "============================================"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

