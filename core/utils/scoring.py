# scoring.py — corrected, safe, explainable credibility scoring
import logging
from typing import Any, Dict, List, Tuple, Optional
from django.conf import settings

logger = logging.getLogger(__name__)

# --- Defaults (overridable in Django settings) ---
BASE_SCORE = float(getattr(settings, "SC_BASE_SCORE", 7.5))  # RAISED from 7.0
MAX_SCORE = float(getattr(settings, "SC_MAX_SCORE", 10.0))
MIN_SCORE = float(getattr(settings, "SC_MIN_SCORE", 0.0))

# Evidence: reputations are expected in 0..1 (site_reputation should provide normalized 0..1)
EVIDENCE_WEIGHT = float(getattr(settings, "SC_EVIDENCE_WEIGHT", 1.5))
EVIDENCE_CAP = float(getattr(settings, "SC_EVIDENCE_CAP", 4.0))

# Entity coverage: contribution = weight * avg_coverage (avg_coverage in 0..1)
ENTITY_COVERAGE_WEIGHT = float(getattr(settings, "SC_ENTITY_COVERAGE_WEIGHT", 2.0))

# Timeline: small bonus / penalty (in same scale as other components)
TIMELINE_ALIGNED_BONUS = float(getattr(settings, "SC_TIMELINE_ALIGNED_BONUS", 0.8))
TIMELINE_CONFLICT_PENALTY = float(
    getattr(settings, "SC_TIMELINE_CONFLICT_PENALTY", -0.8)
)

# Numbers: per-mismatch penalty (negative), capped at NUMERIC_MISMATCH_CAP
NUMERIC_MISMATCH_PENALTY = float(getattr(settings, "SC_NUMERIC_MISMATCH_PENALTY", -0.5))
NUMERIC_MISMATCH_CAP = float(getattr(settings, "SC_NUMERIC_MISMATCH_CAP", -2.0))

# Propaganda: small penalty per detected charged-word, capped
PROPAGANDA_PENALTY = float(
    getattr(settings, "SC_PROPAGANDA_PENALTY", -0.1)
)  # REDUCED from -0.2
PROPAGANDA_CAP = float(getattr(settings, "SC_PROPAGANDA_CAP", -1.5))

# Sentiment: VADER returns -1..1; threshold around 0.7 is reasonable for "extreme"
EXTREME_SENTIMENT_PENALTY = float(
    getattr(settings, "SC_EXTREME_SENTIMENT_PENALTY", -0.25)
)  # REDUCED from -0.5
EXTREME_SENTIMENT_THRESHOLD = float(
    getattr(settings, "SC_EXTREME_SENTIMENT_THRESHOLD", 0.7)
)

# Evidence reputation bounds (if upstream uses 0..10, it will be normalized)
EVIDENCE_REP_MIN = float(getattr(settings, "SC_EVIDENCE_REP_MIN", 0.0))
EVIDENCE_REP_MAX = float(
    getattr(settings, "SC_EVIDENCE_REP_MAX", 1.0)
)  # expect reputation normalized to 0..1


# --- Helpers ---
def _clamp(x: float, lo: float, hi: float) -> float:
    try:
        xf = float(x)
    except Exception:
        return lo
    return max(lo, min(hi, xf))


def _safe_len(obj: Optional[Any]) -> int:
    try:
        return len(obj)  # type: ignore
    except Exception:
        return 0


# --- Component scorers: return (contribution, reason, raw_value) ---
def _score_evidence(
    evidence: Optional[List[Dict[str, Any]]],
) -> Tuple[float, str, float]:
    """Score based on corroborating evidence list. Each evidence item may include 'reputation' (0..1)."""
    if not evidence:
        return 0.0, "No corroborating evidence was found.", 0.0

    total_norm = 0.0
    for ev in evidence:
        try:
            rep = ev.get("reputation", 0.6)
            repf = float(rep)
        except Exception:
            repf = 0.6
        # If reputations in upstream are 0..10, normalize to 0..1 by dividing by 10
        if EVIDENCE_REP_MAX > 1.0:
            repf = _clamp(repf / EVIDENCE_REP_MAX, 0.0, 1.0)
        else:
            repf = _clamp(repf, 0.0, 1.0)
        total_norm += repf

    raw_bonus = EVIDENCE_WEIGHT * total_norm
    contribution = _clamp(raw_bonus, -abs(EVIDENCE_CAP), EVIDENCE_CAP)
    reason = f"Corroborated by {_safe_len(evidence)} source(s); raw bonus {raw_bonus:.2f} capped to {contribution:.2f}."
    return contribution, reason, raw_bonus


def _score_entities(
    entity_comparison: Optional[Dict[str, Any]],
) -> Tuple[float, str, float]:
    """
    entity_comparison expected shape: {"coverage": {"PERSON":0.8, ...}, "mismatches": {...}}
    coverage values in 0..1.
    """
    coverage = {}
    if isinstance(entity_comparison, dict):
        cov = entity_comparison.get("coverage")
        if isinstance(cov, dict):
            coverage = cov

    if not coverage:
        return 0.0, "Entity analysis not available.", 0.0

    vals = []
    for v in coverage.values():
        try:
            vals.append(_clamp(float(v), 0.0, 1.0))
        except Exception:
            continue

    if not vals:
        return 0.0, "Entity coverage present but no numeric values.", 0.0

    avg_coverage = sum(vals) / len(vals)
    contribution = ENTITY_COVERAGE_WEIGHT * avg_coverage
    reason = (
        f"Entity coverage average {avg_coverage:.2%}; contribution {contribution:.2f}."
    )
    return contribution, reason, avg_coverage


def _score_timeline(
    timeline_comparison: Optional[Dict[str, Any]],
) -> Tuple[float, str, float]:
    if not timeline_comparison:
        return 0.0, "No timeline comparison available.", 0.0
    alignment = timeline_comparison.get("alignment") or timeline_comparison.get(
        "status"
    )
    if not alignment:
        return 0.0, "Timeline not applicable.", 0.0
    if str(alignment).lower() in ("aligned", "match", "consistent", "ok"):
        return (
            TIMELINE_ALIGNED_BONUS,
            "Timeline appears consistent with other sources.",
            1.0,
        )
    return TIMELINE_CONFLICT_PENALTY, "Timeline conflicts with other sources.", -1.0


def _score_numbers(
    numeric_comparison: Optional[Dict[str, Any]],
) -> Tuple[float, str, float]:
    if not numeric_comparison:
        return 0.0, "No numeric comparison available.", 0.0
    mismatches = numeric_comparison.get("mismatches", []) or []
    if not mismatches:
        has_nums = bool(numeric_comparison.get("numbers_in_article"))
        return (
            0.0,
            (
                "Numeric data appears consistent."
                if has_nums
                else "No numeric data to compare."
            ),
            0.0,
        )
    penalty_raw = len(mismatches) * NUMERIC_MISMATCH_PENALTY
    penalty = max(NUMERIC_MISMATCH_CAP, penalty_raw)
    reason = f"Found {len(mismatches)} numeric mismatches; penalty {penalty:.2f}."
    return penalty, reason, float(len(mismatches))


def _score_propaganda(
    propaganda_terms: Optional[List[str]],
) -> Tuple[float, str, float]:
    if not propaganda_terms:
        return 0.0, "No loaded language detected.", 0.0
    count = _safe_len(propaganda_terms)
    penalty_raw = count * PROPAGANDA_PENALTY
    penalty = max(PROPAGANDA_CAP, penalty_raw)
    reason = f"Detected {count} instances of loaded language; penalty {penalty:.2f}."
    return penalty, reason, float(count)


def _score_sentiment(sentiment_compound: Optional[float]) -> Tuple[float, str, float]:
    if sentiment_compound is None:
        return 0.0, "No sentiment score provided.", 0.0
    try:
        sc = float(sentiment_compound)
    except Exception:
        return 0.0, "No sentiment score provided.", 0.0
    if abs(sc) > EXTREME_SENTIMENT_THRESHOLD:
        return EXTREME_SENTIMENT_PENALTY, "Article uses highly polarized sentiment.", sc
    return 0.0, "Sentiment within acceptable range.", sc


# --- Main compute function ---
def compute_confidence(
    evidence: Optional[List[Dict[str, Any]]],
    entity_comparison: Optional[Dict[str, Any]],
    timeline_comparison: Optional[Dict[str, Any]],
    numeric_comparison: Optional[Dict[str, Any]],
    propaganda_terms: Optional[List[str]],
    sentiment_compound: Optional[float],
) -> Dict[str, Any]:
    score = float(BASE_SCORE)
    components: Dict[str, Dict[str, Any]] = {}
    reasons: List[str] = []

    # Evidence
    ev_contrib, ev_reason, ev_raw = _score_evidence(evidence)
    components["evidence"] = {
        "contribution": ev_contrib,
        "raw": ev_raw,
        "reason": ev_reason,
    }
    score += ev_contrib

    # Entities
    ent_contrib, ent_reason, ent_raw = _score_entities(entity_comparison or {})
    components["entities"] = {
        "contribution": ent_contrib,
        "raw": ent_raw,
        "reason": ent_reason,
    }
    score += ent_contrib

    # Timeline
    tl_contrib, tl_reason, tl_raw = _score_timeline(timeline_comparison or {})
    components["timeline"] = {
        "contribution": tl_contrib,
        "raw": tl_raw,
        "reason": tl_reason,
    }
    score += tl_contrib

    # Numbers
    num_contrib, num_reason, num_raw = _score_numbers(numeric_comparison or {})
    components["numbers"] = {
        "contribution": num_contrib,
        "raw": num_raw,
        "reason": num_reason,
    }
    score += num_contrib

    # Propaganda
    prop_contrib, prop_reason, prop_raw = _score_propaganda(propaganda_terms or [])
    components["propaganda"] = {
        "contribution": prop_contrib,
        "raw": prop_raw,
        "reason": prop_reason,
    }
    score += prop_contrib

    # Sentiment
    sent_contrib, sent_reason, sent_raw = _score_sentiment(sentiment_compound)
    components["sentiment"] = {
        "contribution": sent_contrib,
        "raw": sent_raw,
        "reason": sent_reason,
    }
    score += sent_contrib

    raw_score = score
    final_score = _clamp(raw_score, MIN_SCORE, MAX_SCORE)

    for k, v in components.items():
        if v.get("reason"):
            reasons.append(v["reason"])

    # This line is correct, as final_score is already on the 0-10 scale
    display_score = round(final_score, 2)

    result = {
        "confidence": display_score,
        "raw_score": round(raw_score, 3),
        "components": components,
        "reasons": reasons,
    }

    logger.debug("Computed confidence: %s", result)
    return result
