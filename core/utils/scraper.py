import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from newspaper import Article as NewsArticle, Config
from django.conf import settings

logger = logging.getLogger(__name__)

# Configurable defaults in settings.py
REQUEST_TIMEOUT = int(getattr(settings, "SCRAPER_TIMEOUT", 15))
REQUEST_RETRIES = int(getattr(settings, "SCRAPER_RETRIES", 3))
USER_AGENT = getattr(
    settings, "SCRAPER_USER_AGENT", "NewsAnalyzerBot/1.0 (+https://example.com)"
)


def build_requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retries = Retry(
        total=REQUEST_RETRIES,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"HEAD", "GET", "OPTIONS"},
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_session = build_requests_session()


def _safe_detect_language(text: str) -> str | None:
    try:
        # langdetect can throw on very small input; guard it
        if not text or len(text.split()) < 3:
            return None
        from langdetect import detect

        return detect(text)
    except Exception:
        return None


def extract_article(url: str) -> dict | None:
    """
    Robust extraction:
      - fetch page with requests (so we capture response headers & raw_html)
      - hand HTML to newspaper3k for parsing
      - return structured dict with provenance (raw_html, fetch_headers) and extracted fields
      - best-effort: if newspaper fails, return minimal object (url + raw_html)
    """
    try:
        resp = _session.get(url, timeout=REQUEST_TIMEOUT)
        # non-200 => still proceed but warn
        if resp.status_code >= 400:
            logger.warning("Non-2xx response %s for %s", resp.status_code, url)

        html = resp.text or ""
        fetch_headers = dict(resp.headers or {})

        # Configure newspaper to NOT perform its own HTTP fetch (we pass the HTML)
        config = Config()
        config.request_timeout = REQUEST_TIMEOUT
        article = NewsArticle(url, config=config)
        article.download(input_html=html)
        try:
            article.parse()
        except Exception as e:
            logger.warning("newspaper3k parse failed for %s: %s", url, e)
            # give a fallback minimal payload
            return {
                "url": url,
                "title": article.title or "",
                "body": article.text or "",
                "summary": "",
                "author": ", ".join(article.authors or []),
                "language": _safe_detect_language(article.text or ""),
                "tags": article.keywords or [],
                "raw_html": html,
                "fetch_headers": fetch_headers,
                "published_at": None,
                "top_image": getattr(article, "top_image", None),
            }

        # Run newspaper's NLP only if body is large enough (it can be slow)
        try:
            if article.text and len(article.text.split()) > 50:
                article.nlp()
            else:
                logger.debug("Skipping newspaper3k .nlp() for short article.")
        except Exception as e:
            logger.debug("newspaper3k .nlp() failed: %s", e)

        language = _safe_detect_language(article.text or "") or (
            article.meta_lang if hasattr(article, "meta_lang") else None
        )

        result = {
            "url": url,
            "canonical_url": getattr(article, "canonical_link", None) or url,
            "title": article.title or "",
            "body": article.text or "",
            "summary": article.summary or "",
            "author": ", ".join(article.authors or []),
            "language": language,
            "tags": article.keywords or [],
            "raw_html": html,
            "fetch_headers": fetch_headers,
            "published_at": getattr(article, "publish_date", None),
            "top_image": getattr(article, "top_image", None),
        }

        return result

    except requests.RequestException as e:
        logger.error("Network error fetching %s: %s", url, e)
        return None
    except Exception as e:
        logger.exception("Unexpected error extracting article %s: %s", url, e)
        return None


def get_domain(url: str) -> str:
    from urllib.parse import urlparse

    try:
        if not url:
            return "unknown"
        return urlparse(str(url)).netloc.replace("www.", "")
    except Exception:
        return "unknown"
