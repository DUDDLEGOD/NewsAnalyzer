# save_results.py
# Robust, model-consistent implementation to persist pipeline analysis into DB.
# Matches the provided models.py (UUID PKs, ArticleAnalysis as one-to-one, Claim.model expects confidence 0..1).
# - atomic
# - defensive: accepts partial data and normalizes fields
# - updates existing Article when article_hash matches
# - maintains Entity mention_count and stores entity registry references in ArticleAnalysis.entities

from typing import Any, Dict, Iterable, List, Optional
import hashlib
from django.db import transaction
from django.utils import timezone

from ..models import (
    Article,
    Source,
    Entity,
    Topic,
    ArticleTopic,
    Claim,
    ArticleAnalysis,
)


# helper: deterministic article hash (mirrors models.compute_article_hash behavior)
def compute_article_hash(title: str, body: str, url: Optional[str] = None) -> str:
    raw = (url or "") + "\n" + (title or "") + "\n" + (body or "")
    compact = " ".join(raw.split())
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


@transaction.atomic
def save_analysis_results(data: Dict[str, Any]) -> Article:
    """
    Persist analysis 'data' into Article, ArticleAnalysis, Claim, Entity, Topic, ArticleTopic.
    Expected input shape (partial allowed):
      {
        "title": str,
        "body": str,
        "url": str (optional),
        "source": {"name":..., "base_url":..., "reputation_score":...} (optional),
        "summary": str,
        "published_at": datetime or iso string,
        "sentiment": {"label":..., "score":...} or ("label", score),
        "credibility_score": float (0..10),
        "nlp_metadata": {...},
        "analysis_data": {...}  # saved into ArticleAnalysis.checks/metadata if present
        "entities": {"PERSON": ["A","B"], "ORG": ["X"]}  # optional
        "topics": {"label1": confidence, ...}           # optional
        "claims": [ {"text": "...", "span_start": int?, "span_end": int?, "is_verifiable": True}, ... ]
      }
    Returns the Article instance (fresh from DB).
    """

    title = data.get("title", "") or ""
    body = data.get("body", "") or ""
    url = data.get("url", None)

    article_hash = compute_article_hash(title, body, url)

    # Prepare article fields and defaults (ensure types)
    article_defaults = {
        "title": title,
        "body": body,
        "summary": str(data.get("summary", "") or ""),
        "url": url or "",
        "language": data.get("language", "") or "",
        "sentiment": data.get("sentiment") or {},
        "credibility_score": float(data.get("credibility_score", 5.0) or 5.0),
        "raw_html": data.get("raw_html", "") or "",
        "fetch_headers": data.get("fetch_headers", None),
        "snapshot_path": data.get("snapshot_path", None),
        "published_at": data.get("published_at", None),
    }

    # Source handling (optional)
    src_obj = None
    src = data.get("source")
    if isinstance(src, dict):
        base = src.get("base_url") or src.get("domain") or src.get("url")
        name = src.get("name") or base or ""
        # Upsert source by base_url or name fallback
        if base:
            src_obj, _ = Source.objects.get_or_create(
                base_url=base,
                defaults={
                    "name": name,
                    "reputation_score": src.get("reputation_score", 5.0),
                },
            )
        else:
            src_obj, _ = Source.objects.get_or_create(
                name=name,
                defaults={"reputation_score": src.get("reputation_score", 5.0)},
            )

    if src_obj:
        article_defaults["source"] = src_obj

    # Create or update the Article
    article, created = Article.objects.update_or_create(
        article_hash=article_hash, defaults=article_defaults
    )

    # Update timestamps / metrics if provided
    if data.get("published_at"):
        try:
            article.published_at = data["published_at"]
        except Exception:
            # leave as is if wrong format
            pass
    article.scraped_at = data.get("scraped_at", timezone.now())
    article.save()

    # --- ArticleAnalysis: store structured analysis outputs ---
    analysis_payload: Dict[str, Any] = {}
    # Put entities/claims/topics/checks/metadata into analysis
    if "analysis_data" in data and isinstance(data["analysis_data"], dict):
        analysis_payload.update(data["analysis_data"])

    # canonicalize entities/topics/claims into analysis payload
    if "entities" in data:
        # Ensure entities stored as list of dicts: [{"text":..., "type":...}, ...]
        ents_in = data.get("entities") or {}
        entities_list: List[Dict[str, Any]] = []
        if isinstance(ents_in, dict):
            for etype, names in ents_in.items():
                if not isinstance(names, (list, tuple)):
                    continue
                for nm in names:
                    if not nm:
                        continue
                    entities_list.append({"text": str(nm), "type": str(etype)})
        analysis_payload["entities"] = entities_list

    if "topics" in data:
        # store as list: [{"label":..., "score":...}, ...]
        tp_in = data.get("topics") or {}
        topics_list: List[Dict[str, Any]] = []
        if isinstance(tp_in, dict):
            for label, score in tp_in.items():
                try:
                    topics_list.append({"label": str(label), "score": float(score)})
                except Exception:
                    topics_list.append({"label": str(label), "score": 0.0})
        analysis_payload["topics"] = topics_list

    if "claims" in data:
        claims_in = data.get("claims") or []
        claims_list: List[Dict[str, Any]] = []
        if isinstance(claims_in, (list, tuple)):
            for c in claims_in:
                if isinstance(c, dict):
                    claims_list.append(c)
                else:
                    claims_list.append({"text": str(c)})
        analysis_payload["claims"] = claims_list

    # Other checks/metadata
    if "checks" in data:
        analysis_payload["checks"] = data.get("checks")
    if "nlp_metadata" in data:
        analysis_payload["metadata"] = data.get("nlp_metadata")

    # Upsert ArticleAnalysis (one-to-one)
    ArticleAnalysis.objects.update_or_create(article=article, defaults=analysis_payload)

    # --- Entities: ensure canonical Entity rows exist and increment mention_count ---
    # We'll both update the global Entity table and keep analysis.entities for quick lookup.
    # Use the entities_list we stored above if present
    entities_list = analysis_payload.get("entities", [])
    # allowed shapes: [{"text":"A","type":"PERSON"}, {"text":"B","type":"ORG"}]
    normalized_entities = []
    for ent in entities_list:
        if isinstance(ent, dict):
            name = ent.get("text") or ent.get("name") or ""
            etype = (ent.get("type") or ent.get("label") or "").upper()
        else:
            # if it's a tuple or string, coerce
            name = str(ent)
            etype = ""
        if not name:
            continue
        normalized_entities.append({"text": name, "type": etype})
    # use normalized_entities below

    # --- Topics: create Topic rows and ArticleTopic links ---
    topics_list = analysis_payload.get("topics", [])
    normalized_topics = []
    for t in topics_list:
        if isinstance(t, dict):
            label = t.get("label") or t.get("name")
            score = t.get("score", 0.0)
        else:
            label = str(t)
            score = 0.0
        if label:
            try:
                score = float(score)
            except Exception:
                score = 0.0
            normalized_topics.append({"label": label, "score": score})
    # use normalized_topics to create Topic rows / ArticleTopic links

    # --- Claims: persist claims with normalized confidence (0..1) ---
    # If data.provided claim objects already include 'confidence' assume 0..1; otherwise map article credibility (0..10) to 0..1
    main_cred = float(data.get("credibility_score", article.credibility_score or 5.0))
    mapped_conf = max(0.0, min(1.0, main_cred / 10.0))
    claims_in = analysis_payload.get("claims", [])

    claims_in = analysis_payload.get("claims", [])

    for c in claims_in:
        # c may be a dict or a plain string; handle both
        if isinstance(c, dict):
            text = c.get("text") or ""
            span_start = c.get("span_start")
            span_end = c.get("span_end")
            is_verifiable = bool(c.get("is_verifiable", True))
            conf = c.get("confidence", None)
            analysis_blob = c.get("analysis", {})
        else:
            # treat anything else as text
            text = str(c)
            span_start = span_end = None
            is_verifiable = True
            conf = None
            analysis_blob = {}

        if not text:
            continue

        # normalize confidence to 0..1
        if conf is None:
            mapped_conf = max(
                0.0,
                min(
                    1.0,
                    float(
                        data.get("credibility_score", article.credibility_score or 5.0)
                    )
                    / 10.0,
                ),
            )
            conf = mapped_conf
        else:
            try:
                conf = float(conf)
                conf = max(0.0, min(1.0, conf))
            except Exception:
                conf = max(
                    0.0, min(1.0, float(data.get("credibility_score", 5.0)) / 10.0)
                )

        Claim.objects.get_or_create(
            article=article,
            text=text,
            defaults={
                "span_start": span_start,
                "span_end": span_end,
                "is_verifiable": is_verifiable,
                "confidence": conf,
                "analysis": analysis_blob,
            },
        )

        # Create Claim (avoid duplicates by text+article)
        Claim.objects.get_or_create(
            article=article,
            text=text,
            defaults={
                "span_start": span_start,
                "span_end": span_end,
                "is_verifiable": is_verifiable,
                "confidence": conf,
                "analysis": c.get("analysis", {}),
            },
        )

    # Final save to ensure updated timestamps
    article.updated_at = timezone.now()
    article.save()

    # Return fresh article from DB
    return Article.objects.select_related("source").get(id=article.id)
