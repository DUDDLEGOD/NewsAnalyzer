import logging
from typing import Any, Dict, List, Optional

from core.utils import (
    scraper,
    fact_check,
    scoring,
    storage,
    ocr_engine,
    ai_summary,
    nlp_tools,
)
from core.utils.nlp_tools import NLPResult

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    def __init__(self, input_type: str, content: str):
        self.input_type = input_type
        self.content = content
        self.article_data: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}
        self.article_obj = None

    def run(self) -> Optional[Any]:
        logger.info("Starting analysis for '%s' input.", self.input_type)
        try:
            if not self._extract_initial_data():
                raise ValueError("Initial data extraction failed (no body content).")
            self._extract_nlp_features()
            self._perform_fact_check()
            self._calculate_scores()
            self._save_results()
            if not self.article_obj:
                raise ValueError("Failed to save analysis results to the database.")
            logger.info(
                "Pipeline finished successfully for Article ID: %s",
                getattr(self.article_obj, "id", None),
            )
            return self.article_obj
        except Exception:
            logger.exception("Pipeline failed.")
            return None

    def _generate_search_query(self) -> str:
        """Creates a concise search query from the article's title, claims, or top topics."""
        title = str(self.article_data.get("title") or "").strip()
        logger.debug("Generating search query. Title: '%s'", title)

        if title and title not in ("Text Input", "Image Analysis"):
            # include up to two top topics if available for disambiguation
            topics = []
            tdata = self.results.get("topics") or {}
            if isinstance(tdata, dict):
                topics = list(tdata.keys())[:2]
            topics_part = " ".join(topics)
            query = f'"{title}" {topics_part}'.strip()
            logger.debug("Generated query from title: %s", query)
            return query

        # fallback to first claim if present
        claims = self.results.get("claims") or []
        first_claim_text = ""
        if isinstance(claims, (list, tuple)) and claims:
            first = claims[0]
            if isinstance(first, dict):
                first_claim_text = first.get("text", "") or ""
            else:
                first_claim_text = str(first or "")
        if first_claim_text:
            logger.debug("Generated query from first claim.")
            return first_claim_text[:300]

        # final fallback: slice of full_text
        full_text = str(self.results.get("full_text") or "")
        fallback = full_text[:300].strip()
        logger.debug("Generated fallback query from full_text: %s", fallback)
        return fallback

    def _extract_initial_data(self) -> bool:
        """
        Populate self.article_data with keys:
          - title, body, url, summary, author, tags, published_at, etc.
        Return True if we have a non-empty body to analyze.
        """
        try:
            if self.input_type == "link":
                result = scraper.extract_article(self.content)
                if not result:
                    logger.warning(
                        "Scraper returned no result for URL: %s", self.content
                    )
                    return False
                self.article_data = result
            elif self.input_type == "text":
                self.article_data = {
                    "title": "Text Input",
                    "body": str(self.content or ""),
                    "url": "",
                }
            elif self.input_type == "image":
                text = ocr_engine.extract_text_from_image(self.content)
                if not text:
                    logger.warning("OCR returned no text for image: %s", self.content)
                    return False
                self.article_data = {"title": "Image Analysis", "body": text, "url": ""}
            else:
                logger.error("Unknown input_type: %s", self.input_type)
                return False
            body = self.article_data.get("body") or ""
            return bool(str(body).strip())
        except Exception:
            logger.exception("Error during initial data extraction.")
            return False

    def _extract_nlp_features(self):
        full_text = (
            f"{self.article_data.get('title', '')}\n{self.article_data.get('body', '')}"
        )
        # run spaCy / VADER analysis once
        nlp_obj = NLPResult(full_text)
        self.results["full_text"] = full_text
        # store only serializable outputs
        self.results["base_nlp"] = nlp_obj.to_dict()
        self.results["entities"] = self.results["base_nlp"].get("entities", {})
        self.results["claims"] = self.results["base_nlp"].get("claims", [])
        self.results["topics"] = self.results["base_nlp"].get("topics", {})
        label, comp = self.results["base_nlp"].get(
            "sentiment_label", "Neutral"
        ), self.results["base_nlp"].get("sentiment_score", 0.0)
        self.results["sentiment_label"] = label
        self.results["sentiment_compound"] = comp
        # propaganda detection uses the raw full_text
        self.results["propaganda_terms"] = nlp_tools.detect_propaganda(full_text)

        logger.debug(
            "NLP extraction: entities=%s claims=%d topics=%s",
            list(self.results["entities"].keys())[:5],
            len(self.results["claims"]),
            list(self.results["topics"].keys())[:3],
        )

    def _perform_fact_check(self):
        if not self.results.get("full_text"):
            logger.debug("Skipping fact-check: no full_text present.")
            return

        search_query = self._generate_search_query()
        logger.debug("Fact-check search_query: %s", search_query)

        raw_evidence = []
        try:
            raw_evidence = fact_check.cross_check_claim(search_query) or []
        except Exception:
            logger.exception(
                "Fact-check cross_check_claim call failed; treating as no evidence."
            )
            raw_evidence = []

        logger.debug("Raw evidence items found: %d", len(raw_evidence))

        # Preprocess evidence defensively
        processed = []
        for ev in raw_evidence:
            if not isinstance(ev, dict):
                continue
            snippet = ev.get("snippet", "") or ""
            link = ev.get("link") or ev.get("url") or ""
            nlp_snip = (
                NLPResult(snippet).to_dict()
                if snippet
                else {"entities": {}, "numbers": []}
            )
            domain = fact_check.get_domain(link) if link else ""
            rep = fact_check.site_reputation(domain) if domain else 0.0
            processed.append(
                {
                    "snippet": snippet,
                    "entities": nlp_snip.get("entities", {}),
                    "numbers": nlp_snip.get("numbers", []),
                    "reputation": float(rep or 0.0),
                    "link": link,
                }
            )

        self.results["processed_evidence"] = processed
        # compare functions expect primitives; pass safe defaults if needed
        base_entities = self.results.get("entities", {})
        self.results["entity_comparison"] = (
            fact_check.compare_entities(base_entities, processed)
            if hasattr(fact_check, "compare_entities")
            else {}
        )
        self.results["timeline_comparison"] = (
            fact_check.compare_timeline(base_entities, processed)
            if hasattr(fact_check, "compare_timeline")
            else {}
        )
        self.results["numeric_comparison"] = (
            fact_check.compare_numbers_across(
                self.results.get("base_nlp", {}).get("numbers", []), processed
            )
            if hasattr(fact_check, "compare_numbers_across")
            else {}
        )

    def _calculate_scores(self):
        if not self.results.get("full_text"):
            logger.debug("Skipping scoring: no full_text present.")
            return

        try:
            # --- NEW LOGIC ---
            # Get the negative signal components
            propaganda_terms = self.results.get("propaganda_terms", []) or []
            sentiment_compound = self.results.get("sentiment_compound", 0.0) or 0.0

            # Check if we found *any* positive signals
            evidence_list = self.results.get("processed_evidence", [])
            has_corroboration = bool(evidence_list)

            if not has_corroboration:
                # If we have NO evidence, we cannot be confident in our penalties.
                # Do not penalize for propaganda or sentiment.
                logger.warning(
                    "No corroborating evidence found. Skipping penalties for propaganda and sentiment."
                )
                propaganda_terms = []  # Pass an empty list
                sentiment_compound = 0.0  # Pass a neutral sentiment
            # --- END NEW LOGIC ---

            self.results["scores"] = scoring.compute_confidence(
                evidence=evidence_list,
                entity_comparison=self.results.get("entity_comparison", {}) or {},
                timeline_comparison=self.results.get("timeline_comparison", {}) or {},
                numeric_comparison=self.results.get("numeric_comparison", {}) or {},
                propaganda_terms=propaganda_terms,  # Will be empty if no evidence
                sentiment_compound=sentiment_compound,  # Will be 0.0 if no evidence
            )
            logger.debug("Scoring complete: %s", self.results["scores"])

        except Exception:
            logger.exception("Scoring failed; storing default score.")
            self.results["scores"] = {"confidence": 5.0, "reasons": ["Scoring failed."]}

    def _save_results(self):
        if not self.article_data:
            logger.warning("Attempted to save results with empty article_data.")
            return

        scores = self.results.get("scores", {}) or {}
        summary = self.article_data.get("summary")
        if not summary:
            # generate a short summary via AI (may fallback to extractive inside ai_summary)
            try:
                summary = ai_summary.generate_ai_synthesis(self.results)
            except Exception:
                logger.exception("AI synthesis failed; using extractive fallback.")
                summary = (self.results.get("full_text") or "")[:500]

        # prepare claims for persistence; ensure list of dicts or strings
        claims = []
        raw_claims = self.results.get("claims") or []
        for c in raw_claims:
            if isinstance(c, dict):
                claims.append(c)
            else:
                claims.append({"text": str(c)})

        data_to_save = {
            "title": self.article_data.get("title", "Untitled Analysis"),
            "body": self.article_data.get("body", ""),
            "summary": summary,
            "url": self.article_data.get("url", ""),
            "author": self.article_data.get("author", "") or "",
            "published_at": self.article_data.get("published_at", None),
            "sentiment": {
                "label": self.results.get("sentiment_label"),
                "score": self.results.get("sentiment_compound"),
            },
            "tags": list(self.article_data.get("tags", []) or []),
            "credibility_score": float(scores.get("confidence", 0.0)),
            "entities": self.results.get("entities", {}),
            "topics": self.results.get("topics", {}),
            "claims": claims,
            "analysis_data": {
                "processed_evidence": self.results.get("processed_evidence", []),
                "entity_comparison": self.results.get("entity_comparison", {}),
                "timeline_comparison": self.results.get("timeline_comparison", {}),
                "numeric_comparison": self.results.get("numeric_comparison", {}),
                "summary_explanation": "\n".join(scores.get("reasons", []) or []),
                "sentiment_score": self.results.get("sentiment_compound"),
            },
        }

        try:
            # storage.save_analysis_results is expected to be atomic and accept primitives
            self.article_obj = storage.save_analysis_results(data_to_save)
            logger.info(
                "Saved analysis results to DB for article id: %s",
                getattr(self.article_obj, "id", None),
            )
        except Exception:
            logger.exception("Failed to persist analysis results to DB.")
            self.article_obj = None
