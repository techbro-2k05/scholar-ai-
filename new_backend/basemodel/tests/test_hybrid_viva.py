from unittest import TestCase
from types import SimpleNamespace

from basemodel.hybrid_viva_evaluator import HybridVivaEvaluator


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        vectors = {
            "the method improves accuracy.": [1.0, 0.0],
            "the method improves accuracy.": [1.0, 0.0],
            "the method does not improve accuracy.": [-1.0, 0.0],
        }
        return [vectors.get(text.lower(), [0.0, 1.0]) for text in texts]


class FakeNLIModel:
    def __init__(self, contradiction_logit=0.0):
        self.config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})
        self.contradiction_logit = contradiction_logit

    def predict(self, pairs):
        return [[self.contradiction_logit, 0.0, 0.0] for _ in pairs]


class FakeRelevanceModel:
    def predict(self, pairs):
        return [2.4 for _ in pairs]


def build_evaluator(contradiction_logit=0.0):
    return HybridVivaEvaluator(
        embedding_model=FakeEmbeddingModel(),
        nli_model=FakeNLIModel(contradiction_logit),
        relevance_model=FakeRelevanceModel(),
    )


class HybridVivaEvaluatorTests(TestCase):
    def test_exact_match_short_circuits_without_loading_models(self):
        evaluator = HybridVivaEvaluator()
        answer = "The method improves accuracy by using a larger training set."

        result = evaluator.evaluate("What does the method do?", answer, answer)

        self.assertEqual(result["score"], 10.0)
        self.assertEqual(result["status"], "auto_scored")
        self.assertFalse(result["review_required"])

    def test_possible_contradiction_is_flagged_for_ta_review(self):
        evaluator = build_evaluator(contradiction_logit=8.0)

        result = evaluator.evaluate(
            "What is the result?",
            "The method improves accuracy.",
            "The method does not improve accuracy.",
        )

        self.assertEqual(result["status"], "contradiction_review")
        self.assertTrue(result["review_required"])
        self.assertGreater(result["diagnostics"]["nli_contradiction_probability"], 0.85)

    def test_non_exact_answer_uses_fallback_grader(self):
        evaluator = build_evaluator()
        calls = []

        def fallback(question, model_answer, student_answer):
            calls.append((question, model_answer, student_answer))
            return {"score": 7.0, "feedback": "Mostly correct.", "strengths": [], "missing_points": []}

        result = evaluator.evaluate(
            "What is the result?",
            "The method improves accuracy.",
            "Accuracy improves with the method.",
            fallback_grader=fallback,
        )

        self.assertEqual(result["score"], 7.0)
        self.assertEqual(result["status"], "llm_fallback")
        self.assertFalse(result["review_required"])
        self.assertEqual(len(calls), 1)

    def test_non_exact_answer_without_fallback_is_not_given_a_grade(self):
        evaluator = build_evaluator()

        result = evaluator.evaluate(
            "What is the result?",
            "The method improves accuracy.",
            "Accuracy improves with the method.",
        )

        self.assertIsNone(result["score"])
        self.assertEqual(result["status"], "review_required")
        self.assertTrue(result["review_required"])

    def test_invalid_fallback_result_raises(self):
        evaluator = build_evaluator()

        with self.assertRaises(ValueError):
            evaluator.evaluate(
                "Question",
                "The method improves accuracy.",
                "A paraphrased answer with a sufficient number of characters.",
                fallback_grader=lambda *_: {"feedback": "Missing score"},
            )
