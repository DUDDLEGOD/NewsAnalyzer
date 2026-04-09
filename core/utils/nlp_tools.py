# nlp_tools.py — improved strict, production-ready NLP utilities
# - Fail-fast if required models/resources are missing.
# - Configurable via Django settings.
# - Deterministic, serializable outputs (only primitives).
# - Better entity normalization, spans, counts; safer claim detection; lightweight keyword/topic extraction.
# - Avoids side-effects; expensive spaCy parse happens once per instance (or can be deferred).

import re
import logging
from collections import defaultdict, Counter
from functools import cached_property
from typing import Dict, List, Tuple, Optional, Any

from django.conf import settings

logger = logging.getLogger(__name__)

# --- Configuration (override in settings.py) ---
NER_MODEL: str = getattr(settings, "NER_MODEL", "en_core_web_sm")
CLAIM_MIN_WORDS: int = int(getattr(settings, "CLAIM_MIN_WORDS", 8))
CLAIM_ENTITY_LABELS = tuple(
    getattr(
        settings, "CLAIM_ENTITY_LABELS", ["PERSON", "ORG", "GPE", "DATE", "CARDINAL"]
    )
)
SENTIMENT_POS_THRESHOLD: float = float(
    getattr(settings, "SENTIMENT_POS_THRESHOLD", 0.2)
)
SENTIMENT_NEG_THRESHOLD: float = float(
    getattr(settings, "SENTIMENT_NEG_THRESHOLD", -0.2)
)
TOPIC_MAX: int = int(getattr(settings, "TOPIC_MAX", 5))
MAX_TEXT_LEN: int = int(
    getattr(settings, "NLP_MAX_TEXT_LEN", 200000)
)  # truncate extremely long inputs


# --- Strict imports, helpful errors ---
try:
    import spacy
except Exception as e:
    raise ImportError(
        "spaCy is required but not importable. Install and then install a model, e.g.:\n"
        "  pip install spacy\n"
        "  python -m spacy download en_core_web_sm\n"
        f"Original error: {e}"
    )

try:
    from nltk.sentiment import SentimentIntensityAnalyzer
except Exception as e:
    raise ImportError(
        "NLTK VADER is required but not importable. Install and fetch resources:\n"
        "  pip install nltk\n"
        "  python -m nltk.downloader vader_lexicon\n"
        f"Original error: {e}"
    )

# Load spaCy model once (fail loudly if missing)
try:
    _SPACY_NLP = spacy.load(NER_MODEL)
except Exception as e:
    raise ImportError(
        f"Failed to load spaCy model '{NER_MODEL}'. Install it:\n"
        f"  python -m spacy download {NER_MODEL}\n"
        f"Original error: {e}"
    )

_SIA = SentimentIntensityAnalyzer()


# -----------------------
# Utility helpers
# -----------------------
def _normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())


from typing import List, Dict
import re
from django.conf import settings

# --- Propaganda detector (simple, explainable) ---
# Expected settings.PROPAGANDA_WORDS: list[str]
DEFAULT_PROPAGANDA_WORDS = [
    "fake",
    "hoax",
    "conspiracy",
    "clickbait",
    "propaganda",
    "scam",
    "exposed",
    "shocking",
    "unbelievable",
    "banned",
]


def detect_propaganda(text: str) -> List[str]:
    """
    Return a list of matched propaganda words found in `text` (lowercased, deduped).
    Deterministic and safe for DB storage.
    """
    if not isinstance(text, str) or not text:
        return []
    words = getattr(settings, "PROPAGANDA_WORDS", DEFAULT_PROPAGANDA_WORDS)
    lowered = text.lower()
    matches = []
    for w in words:
        if not isinstance(w, str) or not w:
            continue
        # match whole words to avoid substring false positives
        pattern = r"\b" + re.escape(w.lower()) + r"\b"
        if re.search(pattern, lowered):
            matches.append(w.lower())
    # dedupe while preserving order
    seen = set()
    result = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            result.append(m)
    return result


def _truncate_text(text: str, max_len: int = MAX_TEXT_LEN) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len]


# -----------------------
# NLPResult class
# -----------------------
class NLPResult:
    """
    Run spaCy + VADER once per text. Use `.to_dict()` to get a JSON-serializable summary.

    Usage:
        r = NLPResult(text)
        r.entities         # dict of entity_type -> [names]
        r.claims           # list[str]
        r.to_dict()        # all outputs as primitives
    """

    def __init__(self, text: str, run_parse: bool = True):
        if not isinstance(text, str):
            raise TypeError("NLPResult requires `text` to be a str.")
        self.text: str = _truncate_text(_normalize_whitespace(text))
        self._nlp = _SPACY_NLP
        # Option: delay expensive parse until property access by setting run_parse=False
        self._doc = None  # type: Optional[Any]
        if run_parse:
            self._doc = self._nlp(self.text)

    # lazy doc creation
    @property
    def doc(self):
        if self._doc is None:
            self._doc = self._nlp(self.text)
        return self._doc

    # ---------------------
    # Sentiment
    # ---------------------
    @cached_property
    def sentiment(self) -> Tuple[str, float]:
        """
        Returns (label, compound_score). Label ∈ {Positive, Neutral, Negative}.
        Thresholds are configurable.
        """
        if not self.text:
            return "Neutral", 0.0
        scores = _SIA.polarity_scores(self.text)
        comp = float(scores.get("compound", 0.0))
        if comp > SENTIMENT_POS_THRESHOLD:
            return "Positive", comp
        if comp < SENTIMENT_NEG_THRESHOLD:
            return "Negative", comp
        return "Neutral", comp

    # ---------------------
    # Entities
    # ---------------------
    @cached_property
    def entities(self) -> Dict[str, List[str]]:
        """
        Returns deduplicated entity names grouped by canonical label (lowercased keys).
        Also normalizes whitespace.
        """
        out: Dict[str, List[str]] = defaultdict(list)
        for ent in getattr(self.doc, "ents", []):
            label = getattr(ent, "label_", None)
            if not label:
                continue
            # restrict to useful labels for analysis
            key = label.upper()
            text = _normalize_whitespace(ent.text)
            if not text:
                continue
            lst = out.setdefault(key.lower(), [])
            if text not in lst:
                lst.append(text)
        return dict(out)

    @cached_property
    def entities_with_spans(self) -> List[Dict[str, Any]]:
        """
        Returns list of entity dicts with text, label, start_char, end_char.
        Useful for UI highlighting and precise comparisons.
        """
        entities: List[Dict[str, Any]] = []
        for ent in getattr(self.doc, "ents", []):
            try:
                entities.append(
                    {
                        "text": _normalize_whitespace(ent.text),
                        "label": ent.label_,
                        "start": int(ent.start_char),
                        "end": int(ent.end_char),
                    }
                )
            except Exception:
                continue
        return entities

    # ---------------------
    # Claims extraction
    # ---------------------
    @cached_property
    def claims(self) -> List[str]:
        """
        Heuristic claim extraction:
        - sentence longer than CLAIM_MIN_WORDS
        - contains a named entity or numeric token
        - contains reporting verbs (said, reported, announced, confirmed) to increase recall
        """
        claims: List[str] = []
        reporting_verbs = {
            "said",
            "reported",
            "announced",
            "claimed",
            "confirmed",
            "stated",
            "declared",
        }
        for sent in getattr(self.doc, "sents", []):
            txt = _normalize_whitespace(sent.text)
            if not txt:
                continue
            words = txt.split()
            if len(words) < CLAIM_MIN_WORDS:
                continue
            has_entity = any(ent.label_ in CLAIM_ENTITY_LABELS for ent in sent.ents)
            has_number = any(tok.like_num for tok in sent)
            has_verb = any(
                tok.lemma_.lower() in reporting_verbs
                for tok in sent
                if hasattr(tok, "lemma_")
            )
            if has_entity or has_number or has_verb:
                claims.append(txt)
        return claims

    # ---------------------
    # Numbers extraction
    # ---------------------
    @cached_property
    def numbers(self) -> List[str]:
        nums = re.findall(r"\b\d[\d,\,]*\.?\d*\b", self.text)
        # normalize commas
        return [n.replace(",", "") for n in nums]

    # ---------------------
    # Topics / keywords (lightweight)
    # ---------------------
    @cached_property
    def topics(self) -> Dict[str, int]:
        """
        Extract topic candidates using noun_chunks and token lemmas.
        Returns top TOPIC_MAX items with frequency counts.
        """
        candidates = []
        for chunk in getattr(self.doc, "noun_chunks", []):
            phrase = chunk.lemma_.lower().strip()
            # discard very short or stopword-only chunks
            if len(phrase) <= 2:
                continue
            if any(tok.is_stop for tok in chunk):
                # allow if chunk has at least one non-stopword token
                if all(tok.is_stop for tok in chunk):
                    continue
            candidates.append(phrase)

        counter = Counter(candidates)
        top = counter.most_common(TOPIC_MAX)
        return {k: int(v) for k, v in top}

    # ---------------------
    # Sentence list (utility)
    # ---------------------
    def sentences(self) -> List[str]:
        return [
            _normalize_whitespace(s.text)
            for s in getattr(self.doc, "sents", [])
            if s.text.strip()
        ]

    # ---------------------
    # Serialisation
    # ---------------------
    def to_dict(self) -> Dict[str, Any]:
        label, score = self.sentiment
        return {
            "sentiment_label": label,
            "sentiment_score": float(score),
            "entities": self.entities,
            "entities_detailed": self.entities_with_spans,
            "claims": self.claims,
            "numbers": self.numbers,
            "topics": self.topics,
            "sentences_count": len(self.sentences()),
        }

    # ---------------------
    # Convenience constructor from article-like dict
    # ---------------------
    @classmethod
    def from_article(cls, article: Dict[str, Any]) -> "NLPResult":
        txt = ""
        if isinstance(article, dict):
            txt = (
                str(article.get("title", "") or "")
                + "\n"
                + str(article.get("body", "") or "")
            )
        return cls(txt)
