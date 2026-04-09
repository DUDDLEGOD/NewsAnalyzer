# models.py
# Rebuilt Django models for the news-analysis minor project.
# - Uses UUID primary keys
# - Keeps stored data JSON-serializable
# - Adds provenance, snapshots, deterministic hashing
# - Adds helper methods and signals for lifecycle consistency

import hashlib
import json
import re
from datetime import datetime
from urllib.parse import urlparse

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models, transaction
from django.db.models.signals import post_save
from django.dispatch import receiver
from django.utils import timezone
from django.utils.text import slugify
import uuid

# Compatibility: use JSONField available in Django 3.1+
try:
    from django.db.models import JSONField
except Exception:
    from django.contrib.postgres.fields import JSONField


LANG_CODE_RE = re.compile(r"^[a-z]{2}(-[A-Z]{2})?$")  # e.g. en or en-US


def compute_sha256_hex(*parts) -> str:
    """Deterministic sha256 hex from concatenated parts (normalized)."""
    joined = "\n".join([(p or "") for p in parts])
    # normalize whitespace
    norm = " ".join(joined.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def validate_language_code(value):
    if value is None:
        return
    if not LANG_CODE_RE.match(value):
        raise ValidationError(
            "language must be ISO 2-letter or 2-letter-region code (e.g. 'en' or 'en-US')"
        )


class Source(models.Model):
    """
    Represents a news source / publisher.
    Keep simple reputation score (0-10) and provenance info.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=255, blank=True)
    base_url = models.CharField(max_length=1024, blank=True, db_index=True)
    domain = models.CharField(max_length=255, blank=True, db_index=True)
    description = models.TextField(blank=True)
    reputation_score = models.FloatField(
        default=5.0, validators=[MinValueValidator(0.0), MaxValueValidator(10.0)]
    )  # 0–10 normalized reputation heuristic
    meta = JSONField(blank=True, null=True)  # arbitrary metadata (owner, notes)
    created_at = models.DateTimeField(default=timezone.now, editable=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-reputation_score", "name"]

    def save(self, *args, **kwargs):
        if not self.domain and self.base_url:
            try:
                self.domain = urlparse(self.base_url).netloc
            except Exception:
                self.domain = self.base_url
        super().save(*args, **kwargs)

    def get_reputation(self) -> float:
        return float(self.reputation_score or 5.0)

    def to_dict(self):
        return {
            "id": str(self.id),
            "name": self.name,
            "base_url": self.base_url,
            "domain": self.domain,
            "reputation_score": self.reputation_score,
            "meta": self.meta or {},
        }

    def __str__(self):
        return f"{self.name or self.domain or self.id}"


class Article(models.Model):
    """
    Canonical article record. Stores raw snapshot info separately from analysis outputs.
    The pipeline should store only primitives (strings, lists, dicts) in JSON fields.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    source = models.ForeignKey(
        Source,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="articles",
    )
    title = models.CharField(max_length=1024, blank=True, db_index=True)
    url = models.CharField(max_length=2000, blank=True, db_index=True)
    article_hash = models.CharField(
        max_length=64, blank=True, db_index=True, unique=True
    )
    body = models.TextField(blank=True)  # cleaned canonical text
    language = models.CharField(
        max_length=10, blank=True, validators=[validate_language_code], db_index=True
    )
    word_count = models.IntegerField(default=0)
    published_at = models.DateTimeField(null=True, blank=True, db_index=True)
    scraped_at = models.DateTimeField(default=timezone.now, db_index=True)

    # provenance / raw artifacts
    raw_html = models.TextField(blank=True)  # optional HTML snapshot
    fetch_headers = JSONField(blank=True, null=True)
    snapshot_path = models.CharField(
        max_length=2000, blank=True, null=True
    )  # S3/local path

    # NLP outputs (all must be JSON-serializable primitives)
    nlp_metadata = JSONField(
        blank=True, null=True
    )  # e.g., {"entities": [...], "keywords": [...], "topics": [...]}
    summary = models.TextField(
        blank=True
    )  # short human-friendly summary (2-4 sentences)
    sentiment = JSONField(
        blank=True, null=True
    )  # e.g., {"label": "neutral", "score": 0.65}
    credibility_score = models.FloatField(
        default=5.0, validators=[MinValueValidator(0.0), MaxValueValidator(10.0)]
    )
    extra = JSONField(
        blank=True, null=True
    )  # future extensibility (store small structured data)

    created_at = models.DateTimeField(default=timezone.now, editable=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-published_at", "-scraped_at"]
        indexes = [
            models.Index(fields=["article_hash"]),
            models.Index(fields=["published_at"]),
            models.Index(fields=["language"]),
        ]

    def compute_article_hash(self) -> str:
        # include url when available to reduce collisions
        return compute_sha256_hex(
            self.url or "", self.title or "", (self.body or "")[:20000]
        )

    def save(self, *args, **kwargs):
        # ensure primitives and metrics
        if self.body:
            self.word_count = len(self.body.split())
        else:
            self.word_count = 0
        if not self.article_hash:
            self.article_hash = self.compute_article_hash()
        # ensure language validation done by field
        super().save(*args, **kwargs)

    def to_dict(self):
        return {
            "id": str(self.id),
            "source": self.source.to_dict() if self.source else None,
            "title": self.title,
            "url": self.url,
            "article_hash": self.article_hash,
            "body": self.body,
            "language": self.language,
            "word_count": self.word_count,
            "published_at": (
                self.published_at.isoformat() if self.published_at else None
            ),
            "scraped_at": self.scraped_at.isoformat() if self.scraped_at else None,
            "nlp_metadata": self.nlp_metadata or {},
            "summary": self.summary,
            "sentiment": self.sentiment or {},
            "credibility_score": float(self.credibility_score or 0.0),
            "snapshot_path": self.snapshot_path,
        }

    def get_snippet(self, n=300):
        text = self.summary or self.body or ""
        if len(text) <= n:
            return text
        return text[:n].rsplit(" ", 1)[0] + "..."

    def __str__(self):
        return f"{(self.title[:80] + '...') if self.title else self.article_hash}"


class ArticleAnalysis(models.Model):
    """
    A lightweight analysis record linked to Article. Created on Article creation.
    Stores structured analysis details produced by the pipeline.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    article = models.OneToOneField(
        Article, on_delete=models.CASCADE, related_name="analysis"
    )
    entities = JSONField(
        blank=True, null=True
    )  # list of {"text","type","start","end","kb_id": optional}
    claims = JSONField(
        blank=True, null=True
    )  # list of claim dicts with standardized schema
    topics = JSONField(blank=True, null=True)  # list of {"label","score"}
    embeddings_ref = models.CharField(
        max_length=255, blank=True, null=True
    )  # optional vector store id
    checks = JSONField(
        blank=True, null=True
    )  # results from fact_check stub: evidence, timelines etc.
    metadata = JSONField(blank=True, null=True)  # any other structured outputs

    created_at = models.DateTimeField(default=timezone.now, editable=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["article"]),
        ]

    def to_dict(self):
        return {
            "id": str(self.id),
            "article_id": str(self.article_id),
            "entities": self.entities or [],
            "claims": self.claims or [],
            "topics": self.topics or [],
            "checks": self.checks or {},
            "metadata": self.metadata or {},
        }

    def __str__(self):
        return f"Analysis({self.article_id})"


class Claim(models.Model):
    """
    Stores detected claims extracted from an article.
    Standardize `analysis` shape:
      {
        "evidence_matches": [{"source": "...", "url":"...", "match_score":0.8}, ...],
        "entity_alignment": {"matched_entities": [...], "coverage": 0.9},
        "numeric_check": {"extracted_numbers":[...], "mismatches":[]},
        "timeline_check": {"aligned": true, "notes": "..."},
        "confidence_breakdown":{"source_reputation": 6.5, "claim_match": 0.8}
      }
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    article = models.ForeignKey(
        Article, on_delete=models.CASCADE, related_name="claims"
    )
    text = models.TextField()  # the claim sentence / snippet
    span_start = models.IntegerField(null=True, blank=True)
    span_end = models.IntegerField(null=True, blank=True)
    is_verifiable = models.BooleanField(default=True)
    # normalized truth label from fact-check (unknown/true/false/misleading)
    verification = models.CharField(max_length=32, default="unknown", db_index=True)
    confidence = models.FloatField(
        default=0.0, validators=[MinValueValidator(0.0), MaxValueValidator(1.0)]
    )
    analysis = JSONField(blank=True, null=True)  # match the schema above
    created_at = models.DateTimeField(default=timezone.now, editable=False)
    reviewed = models.BooleanField(default=False)  # UI/admin marker

    class Meta:
        indexes = [
            models.Index(fields=["verification"]),
            models.Index(fields=["article", "created_at"]),
        ]

    def clean(self):
        # ensure analysis is JSON-like dict when present
        if self.analysis is not None and not isinstance(self.analysis, dict):
            raise ValidationError("Claim.analysis must be a JSON object (dict).")

    def to_dict(self):
        return {
            "id": str(self.id),
            "article_id": str(self.article_id),
            "text": self.text,
            "span": [self.span_start, self.span_end],
            "is_verifiable": self.is_verifiable,
            "verification": self.verification,
            "confidence": float(self.confidence or 0.0),
            "analysis": self.analysis or {},
            "created_at": self.created_at.isoformat(),
            "reviewed": self.reviewed,
        }

    def __str__(self):
        return f"Claim({self.verification}) {self.text[:80]}"


class Entity(models.Model):
    """
    Canonical entity discovered across articles (basic entity registry).
    Optionally link to external KB via kb_id (e.g., Wikidata QID).
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=512, db_index=True)
    entity_type = models.CharField(
        max_length=64, blank=True, db_index=True
    )  # PERSON, ORG, GPE, etc.
    kb_id = models.CharField(
        max_length=128, blank=True, null=True
    )  # external KB pointer
    meta = JSONField(blank=True, null=True)
    first_seen = models.DateTimeField(default=timezone.now, editable=False)
    last_seen = models.DateTimeField(auto_now=True)
    mention_count = models.IntegerField(default=0)

    class Meta:
        unique_together = ("name", "entity_type")
        ordering = ["-mention_count", "name"]

    def to_dict(self):
        return {
            "id": str(self.id),
            "name": self.name,
            "type": self.entity_type,
            "kb_id": self.kb_id,
            "mention_count": self.mention_count,
            "meta": self.meta or {},
        }

    def __str__(self):
        return self.name


class Topic(models.Model):
    """
    High-level topic taxonomy for classification.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    label = models.CharField(max_length=128, unique=True)
    description = models.TextField(blank=True)
    first_seen = models.DateTimeField(default=timezone.now, editable=False)
    last_seen = models.DateTimeField(auto_now=True)
    frequency = models.IntegerField(default=0)

    def to_dict(self):
        return {
            "id": str(self.id),
            "label": self.label,
            "description": self.description,
            "frequency": self.frequency,
        }

    def __str__(self):
        return self.label


class ArticleTopic(models.Model):
    """
    Link table between Article and Topic. Stores classifier confidence.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    article = models.ForeignKey(
        Article, on_delete=models.CASCADE, related_name="article_topics"
    )
    topic = models.ForeignKey(
        Topic, on_delete=models.CASCADE, related_name="article_topics"
    )
    confidence = models.FloatField(
        default=0.0, validators=[MinValueValidator(0.0), MaxValueValidator(1.0)]
    )
    created_at = models.DateTimeField(default=timezone.now, editable=False)

    class Meta:
        unique_together = ("article", "topic")
        indexes = [models.Index(fields=["topic"]), models.Index(fields=["article"])]

    def save(self, *args, **kwargs):
        super().save(*args, **kwargs)
        # update topic frequency atomically
        Topic.objects.filter(id=self.topic_id).update(
            frequency=models.F("frequency") + 1, last_seen=timezone.now()
        )


class ImageResource(models.Model):
    """
    Images associated with an article. Store OCR result and forensic metadata.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    article = models.ForeignKey(
        Article, on_delete=models.CASCADE, related_name="images"
    )
    url = models.CharField(max_length=2000, blank=True)
    storage_path = models.CharField(max_length=2000, blank=True, null=True)
    mime_type = models.CharField(max_length=128, blank=True)
    width = models.IntegerField(null=True, blank=True)
    height = models.IntegerField(null=True, blank=True)
    ocr_text = models.TextField(blank=True)
    ocr_metadata = JSONField(blank=True, null=True)  # e.g., confidence, bbox data
    forensic = JSONField(
        blank=True, null=True
    )  # e.g., {"tamper_score":0.2, "evidence":[]}
    phash = models.CharField(max_length=128, blank=True, db_index=True)
    created_at = models.DateTimeField(default=timezone.now, editable=False)

    class Meta:
        indexes = [
            models.Index(fields=["phash"]),
            models.Index(fields=["article"]),
        ]

    def to_dict(self):
        return {
            "id": str(self.id),
            "url": self.url,
            "storage_path": self.storage_path,
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "ocr_text": self.ocr_text,
            "ocr_metadata": self.ocr_metadata or {},
            "forensic": self.forensic or {},
            "phash": self.phash,
        }

    def __str__(self):
        return f"Image({self.id})"


# --- Signals / lifecycle helpers ------------------------------------------------


@receiver(post_save, sender=Article)
def create_analysis_for_article(sender, instance: Article, created, **kwargs):
    """
    Ensure an ArticleAnalysis record always exists right after Article creation.
    Useful so code can rely on article.analysis without extra checks.
    """
    if created:
        ArticleAnalysis.objects.create(article=instance)


# Utility transaction helper for inserting an article atomically with analysis and claims.
def create_article_with_analysis(
    article_kwargs: dict, analysis_kwargs: dict = None, claims_list: list = None
) -> Article:
    """
    Create Article + ArticleAnalysis + Claim(s) in a single transaction.
    - article_kwargs: fields for Article
    - analysis_kwargs: structured dict for ArticleAnalysis fields
    - claims_list: list of claim dicts: {"text": "...", "span_start": int, ...}
    Returns the saved Article instance.
    """
    analysis_kwargs = analysis_kwargs or {}
    claims_list = claims_list or []

    with transaction.atomic():
        article = Article.objects.create(**article_kwargs)
        ArticleAnalysis.objects.create(article=article, **analysis_kwargs)
        for c in claims_list:
            Claim.objects.create(article=article, **c)
    return article
