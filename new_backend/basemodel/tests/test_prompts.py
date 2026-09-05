from django.test import SimpleTestCase

from basemodel.bias_aggregation import aggregate_claim_audits
from basemodel.heuristics import build_claim_metric_pairs, extract_empirical_metrics, extract_narrative_claims
from basemodel.json_extraction import extract_json, parse_json
from basemodel.prompts import build_claim_audit_prompt, build_full_analysis_prompt, build_grice_prompt_section


class JsonExtractionTests(SimpleTestCase):
    def test_extract_json_from_markdown_fence(self):
        raw = '```json\n{"bias_score": 0.5}\n```'
        self.assertEqual(parse_json(raw)['bias_score'], 0.5)

    def test_extract_json_embedded(self):
        raw = 'Here is the result: {"alignment_status": "SUPPORTED"} end.'
        cleaned = extract_json(raw)
        self.assertIn('SUPPORTED', cleaned)

    def test_parse_json_ignores_trailing_model_text(self):
        raw = '[{"alignment_status": "SUPPORTED"}]\nAdditional explanation.'
        self.assertEqual(parse_json(raw)[0]['alignment_status'], 'SUPPORTED')


class HeuristicsTests(SimpleTestCase):
    def test_extract_empirical_metrics(self):
        text = 'Results showed p = 0.03, n = 180, r = 0.31, CI = [0.04, 0.54]'
        metrics = extract_empirical_metrics(text)
        self.assertTrue(any('p' in m.lower() for m in metrics))
        self.assertTrue(any('n' in m.lower() for m in metrics))

    def test_extract_narrative_claims(self):
        sections = {
            'abstract': 'Our novel method significantly outperforms all baselines by 38%.',
            'results': 'p = 0.09, n = 24',
        }
        claims = extract_narrative_claims(sections)
        self.assertTrue(any('38%' in c for c in claims))

    def test_build_claim_metric_pairs(self):
        sections = {
            'abstract': 'We prove our approach is groundbreaking and reduces latency by 38%.',
            'results': 'p = 0.09, n = 24, r = 0.28',
        }
        pairs = build_claim_metric_pairs(sections)
        self.assertGreaterEqual(len(pairs), 1)
        self.assertIn('claim', pairs[0])
        self.assertIn('empirical_data', pairs[0])


class PromptTests(SimpleTestCase):
    def test_grice_prompt_contains_weights(self):
        prompt = build_grice_prompt_section({'quantity': 40, 'quality': 20, 'relevance': 20, 'manner': 20})
        self.assertIn('quantity (40%)', prompt)

    def test_claim_audit_prompt_contains_claim(self):
        prompt = build_claim_audit_prompt('Our method is novel.', ['p = 0.04'])
        self.assertIn('Our method is novel.', prompt)
        self.assertIn('FALSE_OR_UNANCHORED', prompt)

    def test_full_analysis_prompt_contains_sections(self):
        prompt = build_full_analysis_prompt(
            {'abstract': 'Abs', 'introduction': 'Intro'},
            {'quantity': 25, 'quality': 25, 'relevance': 25, 'manner': 25},
            'Audit summary here.',
        )
        self.assertIn('[ABSTRACT]', prompt)
        self.assertIn('Audit summary here.', prompt)
        self.assertIn('backend handles all math', prompt)


class BiasAggregationTests(SimpleTestCase):
    def test_aggregate_claim_audits(self):
        audits = [
            {
                'claim': 'We cure insomnia.',
                'alignment_status': 'OVERCLAIMED',
                'delta_score': 0.78,
                'is_false': False,
                'reasoning': 'Overstated causal claim.',
            },
            {
                'claim': 'Association was modest.',
                'alignment_status': 'SUPPORTED',
                'delta_score': 0.05,
                'is_false': False,
                'reasoning': 'Supported by stats.',
            },
        ]
        result = aggregate_claim_audits(audits)
        self.assertGreater(result['bias_score'], 0)
        self.assertEqual(len(result['bias_detections']), 1)
        self.assertIn('Audited 2 narrative claims', result['bias_summary'])


class MockLLMProviderTests(SimpleTestCase):
    def test_run_full_analysis(self):
        from basemodel.llm_providers import MockLLMProvider

        provider = MockLLMProvider()
        sections = {
            'abstract': 'Our novel system significantly improves accuracy by 40%.',
            'results': 'p = 0.09, n = 24',
        }
        result = provider.run_full_analysis(sections)
        self.assertIn('bias_summary', result)
        self.assertIn('viva_questions', result)
        self.assertEqual(len(result['viva_questions']), 5)
        self.assertGreaterEqual(result['quality_score'], 0)
        self.assertIn('statistical_score_justification', result['analysis_report'])
        expected = (78 * 25 + 72 * 25 + 88 * 25 + 82 * 25) / 100
        self.assertAlmostEqual(result['quality_score'], round(expected, 2))


class DeterministicScoringTests(SimpleTestCase):
    def test_weighted_score_and_gaussian_metrics(self):
        from basemodel.evaluation import EvaluatorLLMInput, FinalVerifiedReport

        llm_data = EvaluatorLLMInput.model_validate({
            'quantity': {'score': 60, 'strengths': 'a', 'deficiencies': 'b', 'actionable_remediation': 'c'},
            'quality': {'score': 40, 'strengths': 'a', 'deficiencies': 'b', 'actionable_remediation': 'c'},
            'relevance': {'score': 80, 'strengths': 'a', 'deficiencies': 'b', 'actionable_remediation': 'c'},
            'manner': {'score': 70, 'strengths': 'a', 'deficiencies': 'b', 'actionable_remediation': 'c'},
            'claim_audits': [{
                'claim': 'We cut latency 42%.',
                'alignment_status': 'FALSE_OR_UNANCHORED',
                'delta_score': 1.0,
                'justification': 'No baseline numbers.',
            }],
            'viva_questions': [{
                'question_text': 'How would you verify the baseline?',
                'bloom_level': 'analyze',
                'model_answer': 'Run both models on the same device and report wall-clock latency.',
            }],
        })
        report = FinalVerifiedReport.from_llm_evaluation(
            llm_data,
            {'quantity': 30, 'quality': 40, 'relevance': 15, 'manner': 15},
        )
        self.assertEqual(report.overall_quality_score, 56.5)
        self.assertEqual(report.viva_questions[0].bloom_level, 'apply')
        self.assertIn('z_score', report.statistical_score_justification)
