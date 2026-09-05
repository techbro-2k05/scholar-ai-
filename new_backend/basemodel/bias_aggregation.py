from typing import Any


ALIGNMENT_TO_BIAS_TYPE = {
    'UNDERSTATED': 'reporting',
    'OVERCLAIMED': 'confirmation',
    'FALSE_OR_UNANCHORED': 'language',
    'SUPPORTED': 'other',
}


def _severity_from_delta(delta: float) -> str:
    magnitude = abs(delta)
    if magnitude >= 0.9:
        return 'critical'
    if magnitude >= 0.6:
        return 'high'
    if magnitude >= 0.3:
        return 'medium'
    return 'low'


def aggregate_claim_audits(audits: list[dict[str, Any]]) -> dict[str, Any]:
    if not audits:
        return {
            'bias_summary': 'No narrative claims were extracted for claim-vs-data auditing.',
            'bias_score': 0.0,
            'bias_detections': [],
            'claim_audits': [],
        }

    deltas = [float(a.get('delta_score', 0.0)) for a in audits]
    bias_score = round(min(max(sum(abs(d) for d in deltas) / len(deltas), 0.0), 1.0), 2)

    overclaimed = sum(
        1 for a in audits
        if a.get('alignment_status') in {'OVERCLAIMED', 'FALSE_OR_UNANCHORED'}
    )
    understated = sum(1 for a in audits if a.get('alignment_status') == 'UNDERSTATED')
    false_count = sum(
        1 for a in audits
        if a.get('is_false') or a.get('alignment_status') == 'FALSE_OR_UNANCHORED'
    )

    bias_summary = (
        f'Audited {len(audits)} narrative claims against empirical data. '
        f'{overclaimed} overclaimed/false, {understated} understated, '
        f'{false_count} flagged as false or unanchored. '
        f'Mean absolute alignment delta: {bias_score:.2f}.'
    )

    detections = []
    for audit in audits:
        alignment = audit.get('alignment_status', 'SUPPORTED')
        delta = float(audit.get('delta_score', 0.0))
        if alignment == 'SUPPORTED' and abs(delta) < 0.15:
            continue

        detections.append({
            'bias_type': ALIGNMENT_TO_BIAS_TYPE.get(alignment, 'other'),
            'severity': _severity_from_delta(delta),
            'evidence': audit.get('claim', '')[:500],
            'explanation': audit.get('justification') or audit.get('reasoning') or '',
            'recommendation': _recommendation_for_alignment(alignment),
            'confidence_score': round(min(abs(delta), 1.0), 2),
        })

    return {
        'bias_summary': bias_summary,
        'bias_score': bias_score,
        'bias_detections': detections,
        'claim_audits': audits,
    }


def _recommendation_for_alignment(alignment: str) -> str:
    recommendations = {
        'OVERCLAIMED': 'Temper causal language and align conclusions with reported statistics.',
        'FALSE_OR_UNANCHORED': 'Remove or substantiate quantitative claims with cited empirical evidence.',
        'UNDERSTATED': 'Report significant findings transparently without spin or suppression.',
        'SUPPORTED': 'Maintain calibrated language consistent with the data.',
    }
    return recommendations.get(alignment, 'Review claim-data alignment.')


def summarize_claim_audits_for_prompt(audits: list[dict[str, Any]]) -> str:
    if not audits:
        return 'No claim audits were produced.'

    lines = []
    for idx, audit in enumerate(audits, start=1):
        lines.append(
            f'{idx}. [{audit.get("alignment_status", "UNKNOWN")}] '
            f'delta={audit.get("delta_score", 0):.2f} — '
            f'{audit.get("justification") or audit.get("reasoning") or ""}'
        )
    return '\n'.join(lines)
