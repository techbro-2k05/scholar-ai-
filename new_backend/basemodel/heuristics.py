import re
from typing import Any

CLAIM_CUE_PATTERN = re.compile(
    r'\b('
    r'prove[ds]?|demonstrate[ds]?|significant(?:ly)?|novel|first|unique|'
    r'unprecedented|always|never|completely|unequivocal|definitive|'
    r'groundbreaking|state-of-the-art|superior|outperform|'
    r'\d+(?:\.\d+)?%|\d+-fold'
    r')\b',
    re.IGNORECASE,
)

METRIC_PATTERNS = [
    re.compile(r'p\s*[<=>=]\s*[\d.]+', re.IGNORECASE),
    re.compile(r'p\s*=\s*[\d.]+', re.IGNORECASE),
    re.compile(r'\bn\s*=\s*\d+', re.IGNORECASE),
    re.compile(r'\br\s*=\s*[-]?[\d.]+', re.IGNORECASE),
    re.compile(r'confidence interval|CI\s*=\s*\[[^\]]+\]', re.IGNORECASE),
    re.compile(r'adverse[_\s]?event[_\s]?rate\s*=\s*[\d.]+%?', re.IGNORECASE),
    re.compile(r'\d+(?:\.\d+)?%', re.IGNORECASE),
    re.compile(r'effect size|cohen\'?s d|odds ratio|hazard ratio', re.IGNORECASE),
]

NARRATIVE_SECTIONS = ('abstract', 'introduction', 'discussion', 'conclusion')
EMPIRICAL_SECTIONS = ('methodology', 'results', 'body')


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def extract_empirical_metrics(text: str, limit: int = 40) -> list[str]:
    metrics: list[str] = []
    seen: set[str] = set()
    for pattern in METRIC_PATTERNS:
        for match in pattern.finditer(text or ''):
            snippet = match.group().strip()
            key = snippet.lower()
            if key not in seen:
                seen.add(key)
                metrics.append(snippet)
            if len(metrics) >= limit:
                return metrics
    return metrics


def extract_narrative_claims(sections: dict[str, str], limit: int = 8) -> list[str]:
    claims: list[str] = []
    for section_name in NARRATIVE_SECTIONS:
        for sentence in _split_sentences(sections.get(section_name, '')):
            if CLAIM_CUE_PATTERN.search(sentence):
                claims.append(sentence)
            if len(claims) >= limit:
                return claims
    return claims or _split_sentences(
        ' '.join(sections.get(s, '') for s in NARRATIVE_SECTIONS)
    )[:3]


def build_claim_metric_pairs(sections: dict[str, str]) -> list[dict[str, Any]]:
    empirical_pool = extract_empirical_metrics(
        '\n'.join(sections.get(s, '') for s in EMPIRICAL_SECTIONS)
    )
    claims = extract_narrative_claims(sections)
    pairs: list[dict[str, Any]] = []

    for claim in claims:
        claim_metrics = extract_empirical_metrics(claim)
        contextual = empirical_pool[:12]
        merged = list(dict.fromkeys(claim_metrics + contextual))
        pairs.append({
            'claim': claim,
            'empirical_data': merged,
        })

    if not pairs and sections:
        fallback_claim = _split_sentences(
            sections.get('abstract') or sections.get('body') or next(iter(sections.values()), '')
        )
        if fallback_claim:
            pairs.append({
                'claim': fallback_claim[0],
                'empirical_data': empirical_pool[:12],
            })

    return pairs[:8]
