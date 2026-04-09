# core/utils/fact_check.py — improved, defensive fact-check helpers
import logging
import requests
from urllib.parse import urlparse
from collections import defaultdict
from typing import Any, Dict, List, Set, Optional

from django.conf import settings
from core.utils.nlp_tools import NLPResult

logger = logging.getLogger(__name__)


# ---- Utilities --------------------------------------------------------------
def get_domain(url: str) -> str:
    from urllib.parse import urlparse

    try:
        if not url:
            return "unknown"
        return urlparse(str(url)).netloc.replace("www.", "")
    except Exception:
        return "unknown"


def _clamp(x: float, lo: float, hi: float) -> float:
    try:
        xf = float(x)
    except Exception:
        return lo
    return max(lo, min(hi, xf))


def site_reputation(domain: str) -> float:
    """
    Return a reputation score 0 - 10 for the domain.
    Settings: SOURCE_WEIGHTS: { "domain.com": 9, ... }
    Default fallback: 6
    """
    raw = {}
    try:
        raw = getattr(settings, "SOURCE_WEIGHTS", {}) or {}
    except Exception:
        raw = {}
    val = raw.get(domain, raw.get(domain.replace("www.", ""), None))
    if val is None:
        val = float(getattr(settings, "DEFAULT_SOURCE_REPUTATION", 6))
    # clamp to 0..1 for downstream weight usage
    return _clamp(val, 0, 10)


# ---- Search wrapper ---------------------------------------------------------
def search_google(query: str, timeout: int = 8) -> Optional[Dict[str, Any]]:
    """
    Query Google's Custom Search JSON API if configured. Return parsed JSON or None.
    Use settings.GOOGLE_SEARCH_API_KEY and GOOGLE_SEARCH_ENGINE_ID.
    """
    api_key = getattr(settings, "GOOGLE_SEARCH_API_KEY", None)
    cx = getattr(settings, "GOOGLE_SEARCH_ENGINE_ID", None)
    if not api_key or not cx:
        logger.debug(
            "Google Search API keys not configured; search_google returning None."
        )
        return None

    search_url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": api_key, "cx": cx, "q": query}
    try:
        resp = requests.get(search_url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        logger.warning("Google Search API error for query '%s': %s", query, e)
        return None


def cross_check_claim(query: str) -> List[Dict[str, Any]]:
    """
    Search reliable sites for the query and return a list of evidence dicts:
      [{"site": domain, "snippet": str, "link": str}, ...]
    If Google API is not configured, returns [].
    """
    if not query or not isinstance(query, str):
        return []

    # Build site restriction part (safe join)
    sites = getattr(settings, "RELIABLE_NEWS_SITES", []) or []
    if not isinstance(sites, (list, tuple)) or not sites:
        logger.debug(
            "No RELIABLE_NEWS_SITES configured; cross_check_claim will search broadly (may be blocked)."
        )
        sites_query = ""
    else:
        sites_query = " OR ".join(f"site:{s}" for s in sites)

    # Combine safely
    full_query = query if not sites_query else f"{query} ({sites_query})"
    logger.info(
        "Executing aggregated search query (len=%d): %s",
        len(full_query),
        full_query[:200],
    )

    resp = search_google(full_query)
    if not resp:
        return []

    items = resp.get("items") or []
    evidence: List[Dict[str, Any]] = []
    for it in items:
        link = it.get("link") or it.get("formattedUrl") or ""
        snippet = it.get("snippet") or it.get("title") or ""
        domain = get_domain(link)
        evidence.append({"site": domain, "snippet": snippet, "link": link})
    return evidence


# ---- Comparison helpers -----------------------------------------------------
def _normalize_number_str(n: Any) -> str:
    """Normalize numeric-like values to comparable string form (remove commas, whitespace)."""
    try:
        s = str(n)
    except Exception:
        return ""
    return s.replace(",", "").strip()


def _extract_numbers_from_text_or_list(base: Any) -> List[str]:
    """
    Accepts either:
      - a string (raw text) -> returns NLPResult(text).numbers
      - a list/iterable of number-like values -> normalized strings
      - a dict with 'numbers' key -> normalized list
    Always returns normalized list of strings.
    """
    if isinstance(base, str):
        try:
            return [_normalize_number_str(x) for x in NLPResult(base).numbers]
        except Exception:
            # fallback regex
            import re

            nums = re.findall(r"\b\d[\d,\,]*\.?\d*\b", base or "")
            return [_normalize_number_str(x) for x in nums]
    if isinstance(base, dict):
        maybe = base.get("numbers", None)
        if maybe is None:
            return []
        base = maybe
    if isinstance(base, (list, tuple, set)):
        out = []
        for x in base:
            nx = _normalize_number_str(x)
            if nx:
                out.append(nx)
        return out
    return []


def compare_entities(
    base_entities: Dict[str, List[str]], processed_evidence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compare named entities from the base article to entities observed in evidence.
    Returns { "mismatches": {...}, "coverage": {...} } with safe numeric values.
    """
    if not isinstance(base_entities, dict):
        return {"mismatches": {}, "coverage": {}}

    agg: Dict[str, Set[str]] = defaultdict(set)
    for ev in processed_evidence or []:
        if not isinstance(ev, dict):
            continue
        ents = ev.get("entities") or {}
        if not isinstance(ents, dict):
            continue
        for k, v in ents.items():
            if isinstance(v, (list, tuple, set)):
                for name in v:
                    if name:
                        agg[k].add(str(name))

    coverage: Dict[str, float] = {}
    mismatches: Dict[str, List[str]] = {}
    for k, vals in base_entities.items():
        try:
            base_set = set(str(x) for x in vals or [])
        except Exception:
            base_set = set()
        if not base_set:
            coverage[k] = 0.0
            mismatches[k] = []
            continue
        matched = base_set & agg.get(k, set())
        cov = len(matched) / max(1, len(base_set))
        coverage[k] = float(round(cov, 4))
        mismatches[k] = list(sorted(base_set - matched))
    return {"mismatches": mismatches, "coverage": coverage}


def compare_timeline(
    base_entities: Dict[str, List[str]], processed_evidence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Simple timeline alignment: compare 'date' entity overlap.
    Returns alignment: 'Aligned'|'Conflict' and lists of dates.
    """
    base_dates = set()
    if isinstance(base_entities, dict):
        for d in base_entities.get("date", []) or []:
            if d:
                base_dates.add(str(d))
    other_dates = set()
    for ev in processed_evidence or []:
        if not isinstance(ev, dict):
            continue
        ents = ev.get("entities") or {}
        for d in ents.get("date", []) or []:
            if d:
                other_dates.add(str(d))
    overlap = len(base_dates & other_dates)
    alignment = "Aligned" if overlap >= max(1, len(base_dates) // 2) else "Conflict"
    return {
        "base_dates": sorted(base_dates),
        "other_dates": sorted(other_dates),
        "alignment": alignment,
    }


def compare_numbers_across(
    base_text_or_numbers: Any, processed_evidence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compare numbers from base (text or list/dict) to numbers found in processed evidence items.
    processed_evidence is expected to be a list of dicts that MAY contain:
        - 'numbers': list of number-like strings
        - 'snippet': text (to extract numbers from)
    Returns dict with base/evidence numbers, matches and mismatches.
    """
    base_nums = set(
        x for x in _extract_numbers_from_text_or_list(base_text_or_numbers) if x
    )
    evidence_nums: Set[str] = set()

    for ev in processed_evidence or []:
        if not isinstance(ev, dict):
            continue
        nums = ev.get("numbers")
        if nums and isinstance(nums, (list, tuple, set)):
            evidence_nums.update(_normalize_number_str(x) for x in nums if x)
            continue
        # fallback: extract from snippet
        snippet = ev.get("snippet") or ev.get("text") or ""
        if snippet:
            try:
                nums_from_snip = NLPResult(snippet).numbers
            except Exception:
                nums_from_snip = []
            evidence_nums.update(_normalize_number_str(x) for x in nums_from_snip if x)

    matches = sorted(n for n in evidence_nums if n in base_nums)
    mismatches = sorted(n for n in evidence_nums if n and n not in base_nums)

    return {
        "numbers_in_article": sorted(base_nums),
        "numbers_in_other_sources": sorted(evidence_nums),
        "shared_numbers": matches,
        "mismatches": mismatches,
    }
