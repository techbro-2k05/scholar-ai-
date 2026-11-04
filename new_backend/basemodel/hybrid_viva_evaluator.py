"""Optional local-signal viva evaluator with LLM fallback and TA-review routing.

The local model scores are diagnostics, not calibrated grades. Only exact
answer matches receive an automatic score until a task-specific calibrator
has been trained and validated.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

Grader = Callable[[str, str, str], dict[str, Any]]


@dataclass(frozen=True)
class HybridVivaConfig:
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    nli_model_name: str = "cross-encoder/nli-deberta-v3-xsmall"
    relevance_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_low_threshold: float = 0.35
    contradiction_threshold: float = 0.85
    exact_match_min_chars: int = 20
    max_answer_sentences: int = 24


class HybridVivaEvaluator:
    """Route viva answers through local checks without treating similarity as a grade."""

    def __init__(
        self,
        config: HybridVivaConfig | None = None,
        *,
        embedding_model: Any = None,
        nli_model: Any = None,
        relevance_model: Any = None,
    ) -> None:
        self.config = config or HybridVivaConfig()
        self._embedding_model = embedding_model
        self._nli_model = nli_model
        self._relevance_model = relevance_model

    def _load_models(self) -> None:
        if all(model is not None for model in (
            self._embedding_model,
            self._nli_model,
            self._relevance_model,
        )):
            return

        try:
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Hybrid viva evaluation requires the optional 'sentence-transformers' "
                "package and its PyTorch backend."
            ) from exc

        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(self.config.embedding_model_name)
        if self._nli_model is None:
            self._nli_model = CrossEncoder(self.config.nli_model_name)
        if self._relevance_model is None:
            self._relevance_model = CrossEncoder(self.config.relevance_model_name)

    @staticmethod
    def _sentences(text: str, limit: int) -> list[str]:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        return sentences[:limit] or [text.strip()]

    @staticmethod
    def _to_vectors(encoded: Any) -> list[list[float]]:
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], (int, float)):
            encoded = [encoded]
        return [[float(value) for value in vector] for vector in encoded]

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 0.0
        return dot / (left_norm * right_norm)

    @staticmethod
    def _softmax(values: list[float]) -> list[float]:
        peak = max(values)
        exponents = [math.exp(value - peak) for value in values]
        total = sum(exponents)
        return [value / total for value in exponents]

    def _nli_probabilities(self, logits: Any) -> tuple[dict[str, float], dict[int, str]]:
        if hasattr(logits, "tolist"):
            logits = logits.tolist()
        if logits and isinstance(logits[0], list):
            logits = logits[0]
        labels = getattr(self._nli_model.config, "id2label", {})
        normalized_labels = {
            int(index): str(label).lower().replace("_", " ")
            for index, label in labels.items()
        }
        if not normalized_labels or len(normalized_labels) != len(logits):
            raise ValueError("NLI model labels do not match its output dimensions.")

        probabilities = self._softmax([float(value) for value in logits])
        named = {
            normalized_labels[index]: probabilities[index]
            for index in range(len(probabilities))
        }
        return named, normalized_labels

    def _check_contradiction(
        self,
        model_answer: str,
        student_answer: str,
    ) -> tuple[float, str | None]:
        reference_sentences = self._sentences(model_answer, self.config.max_answer_sentences)
        answer_sentences = self._sentences(student_answer, self.config.max_answer_sentences)
        reference_vectors = self._to_vectors(self._embedding_model.encode(
            reference_sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ))
        answer_vectors = self._to_vectors(self._embedding_model.encode(
            answer_sentences,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ))

        pairs = []
        for answer_sentence, answer_vector in zip(answer_sentences, answer_vectors):
            closest_reference = max(
                range(len(reference_sentences)),
                key=lambda index: self._cosine(answer_vector, reference_vectors[index]),
            )
            # Treat the reference as premise and the student's sentence as hypothesis.
            pairs.append((reference_sentences[closest_reference], answer_sentence))

        outputs = self._nli_model.predict(pairs)
        if hasattr(outputs, "tolist"):
            outputs = outputs.tolist()
        if outputs and not isinstance(outputs[0], list):
            outputs = [outputs]

        contradiction_labels = [
            index for index, label in self._nli_model.config.id2label.items()
            if "contrad" in str(label).lower()
        ]
        if not contradiction_labels:
            raise ValueError("Configured NLI model has no contradiction label.")

        max_probability = 0.0
        contradicted_sentence = None
        for sentence, logits in zip(answer_sentences, outputs):
            probabilities, normalized_labels = self._nli_probabilities(logits)
            for index in contradiction_labels:
                label = normalized_labels[int(index)]
                probability = probabilities[label]
                if probability > max_probability:
                    max_probability = probability
                    contradicted_sentence = sentence
        return max_probability, contradicted_sentence

    def evaluate(
        self,
        question: str,
        model_answer: str,
        student_answer: str,
        *,
        fallback_grader: Grader | None = None,
    ) -> dict[str, Any]:
        """Return a grader-shaped result plus routing diagnostics.

        Pass the existing provider's ``grade_viva_answer`` method as
        ``fallback_grader`` to preserve the current LLM scoring path for
        non-exact answers. Without a fallback, uncertain cases require TA review.

        Example::

            evaluator = HybridVivaEvaluator()
            result = evaluator.evaluate(
                question, model_answer, student_answer,
                fallback_grader=get_llm_provider().grade_viva_answer,
            )
        """
        question = str(question or "").strip()
        model_answer = str(model_answer or "").strip()
        student_answer = str(student_answer or "").strip()
        if not question or not model_answer or not student_answer:
            raise ValueError("Question, model answer, and student answer are required.")

        if (
            len(student_answer) >= self.config.exact_match_min_chars
            and " ".join(student_answer.casefold().split())
            == " ".join(model_answer.casefold().split())
        ):
            return {
                "score": 10.0,
                "feedback": "Exact match to the model answer.",
                "strengths": ["The response matches the reference answer."],
                "missing_points": [],
                "method": "exact_match",
                "status": "auto_scored",
                "review_required": False,
                "diagnostics": {"embedding_cosine": 1.0, "contradiction_probability": 0.0},
            }

        self._load_models()
        answer_vectors = self._to_vectors(self._embedding_model.encode(
            [model_answer, student_answer],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ))
        embedding_cosine = self._cosine(answer_vectors[0], answer_vectors[1])

        contradiction_probability, contradicted_sentence = self._check_contradiction(
            model_answer,
            student_answer,
        )
        relevance_output = self._relevance_model.predict([(model_answer, student_answer)])
        if hasattr(relevance_output, "tolist"):
            relevance_output = relevance_output.tolist()
        if isinstance(relevance_output, list):
            if relevance_output and isinstance(relevance_output[0], list):
                relevance_output = relevance_output[0]
            cross_encoder_relevance = float(relevance_output[0])
        else:
            cross_encoder_relevance = float(relevance_output)

        contradiction_flag = contradiction_probability >= self.config.contradiction_threshold
        low_similarity = embedding_cosine < self.config.embedding_low_threshold
        diagnostics = {
            "embedding_cosine": round(embedding_cosine, 4),
            "nli_contradiction_probability": round(contradiction_probability, 4),
            "cross_encoder_relevance": round(cross_encoder_relevance, 4),
            "possible_contradiction": contradiction_flag,
            "low_embedding_similarity": low_similarity,
            "possible_contradicted_sentence": contradicted_sentence if contradiction_flag else None,
        }

        llm_result = None
        if fallback_grader is not None:
            llm_result = fallback_grader(question, model_answer, student_answer)
            if not isinstance(llm_result, dict) or "score" not in llm_result:
                raise ValueError("Fallback grader returned an invalid grading result.")

        if contradiction_flag:
            status = "contradiction_review"
        elif llm_result is not None:
            status = "llm_fallback"
        else:
            status = "review_required"

        if llm_result is None:
            result = {
                "score": None,
                "feedback": "Local model signals are not calibrated grades; TA review is required.",
                "strengths": [],
                "missing_points": [],
            }
        else:
            result = dict(llm_result)
            if contradiction_flag:
                result["feedback"] = (
                    f"{result.get('feedback', '')} "
                    "The local NLI model flagged a possible contradiction; review this answer."
                ).strip()

        return {
            **result,
            "method": "hybrid_local_signals",
            "status": status,
            "review_required": contradiction_flag or llm_result is None,
            "diagnostics": diagnostics,
        }
