import logging
import requests
import time
from typing import Dict, Any, Optional, List
from django.conf import settings
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# --- Configuration (keep configurable from Django settings) ---
API_URL = getattr(
    settings, "HF_CHAT_API_URL", "https://router.huggingface.co/v1/chat/completions"
)
MODEL_ID = getattr(settings, "HF_MODEL_ID", "google/gemma-2-2b-it")
HF_TOKEN = getattr(settings, "HUGGING_FACE_API_TOKEN", None)

# Retry strategy for HTTP requests (exponential backoff baked into urllib3 Retry)
RETRY_STRATEGY = Retry(
    total=3,
    backoff_factor=1,  # sleeps: 1s, 2s, 4s
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset(["POST", "GET", "PUT", "DELETE", "HEAD"]),
)


def _build_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(max_retries=RETRY_STRATEGY)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _safe_summary_from_text(text: str, max_sentences: int = 3) -> str:
    """
    Very small, dependency-free extractive fallback:
    returns the first N non-empty sentences from the provided text.
    """
    if not text:
        return "No text available for synthesis."
    # naive sentence split — good enough for fallback
    sentences = [s.strip() for s in text.replace("\r", " ").split(".") if s.strip()]
    chosen = sentences[:max_sentences]
    return ". ".join(chosen) + ("." if chosen else "")


def _parse_hf_response(result: Dict[str, Any]) -> Optional[str]:
    """
    Defensive parsing for possible HF response shapes. Returns None if nothing found.
    Known shapes:
      - {"choices":[{"message":{"content":"..."}}...]}
      - {"choices":[{"text":"..."}]}
      - {"generated_text":"..."}
      - [{"generated_text":"..."}]  (less common)
    """
    try:
        if isinstance(result, list):
            # list of completions
            if result:
                first = result[0]
                if isinstance(first, dict):
                    return first.get("generated_text") or first.get("text")
        # single dict response
        if "choices" in result and isinstance(result["choices"], list):
            if result["choices"]:
                first = result["choices"][0]
                # recommended modern shape
                if isinstance(first, dict):
                    # chat-style
                    msg = first.get("message")
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        if content is not None:
                            return content
                    # older style
                    text = first.get("text")
                    if text is not None:
                        return text
                    # sometimes content is at top-level of choice under "delta" or other keys
                    for key in ("generated_text", "content"):
                        if key in first and first[key] is not None:
                            return first[key]
        # fallback keys
        for key in ("generated_text", "text", "content"):
            if key in result and result[key] is not None:
                return result[key]
    except Exception:
        logger.exception("Error while parsing HF response structure.")
    return None


def generate_ai_synthesis(pipeline_results: Optional[Dict[str, Any]]) -> str:
    """
    Synthesize pipeline results into a concise, objective Markdown note.

    Returns a Markdown string. On HF failure it returns a transparent failure note
    and a local extractive summary fallback.
    """
    if not pipeline_results:
        logger.warning("generate_ai_synthesis called without pipeline_results.")
        return "AI synthesis could not be generated due to missing analysis data."

    full_text = pipeline_results.get("full_text") or pipeline_results.get("body") or ""
    fallback_summary = _safe_summary_from_text(
        full_text, max_sentences=getattr(settings, "AI_FALLBACK_MAX_SENTENCES", 3)
    )

    # HF config from settings
    timeout = getattr(settings, "HF_TIMEOUT", 30)
    max_tokens = getattr(settings, "HF_MAX_TOKENS", 300)
    model_id = getattr(settings, "HF_MODEL_ID", MODEL_ID)
    api_url = getattr(settings, "HF_CHAT_API_URL", API_URL)
    token = getattr(settings, "HUGGING_FACE_API_TOKEN", HF_TOKEN)

    if not token or token.strip() == "" or "YourCopiedTokenHere" in token:
        logger.info(
            "Hugging Face token missing or placeholder; returning local extractive summary."
        )
        return (
            "### Overall Assessment\n"
            f"{fallback_summary}\n\n"
            "### Note\nHugging Face synthesis not configured; returned a local extractive summary."
        )

    # Compose prompt
    scores = pipeline_results.get("scores") or pipeline_results.get("credibility") or {}
    credibility = scores.get("confidence") if isinstance(scores, dict) else scores
    sentiment = pipeline_results.get("sentiment_label") or pipeline_results.get(
        "sentiment", {}
    ).get("label", "N/A")
    evidence = (
        pipeline_results.get("processed_evidence")
        or pipeline_results.get("evidence")
        or []
    )
    corroborating_count = len(evidence) if hasattr(evidence, "__len__") else 0

    system_msg = {
        "role": "system",
        "content": (
            "You are an objective AI analysis assistant. Synthesize the provided analysis data into a short, "
            "neutral Markdown report. Do not add external claims or assume facts beyond the provided data."
        ),
    }
    user_content = (
        "Please synthesize the following analysis data into a structured note.\n\n"
        f"**Provided Data:**\n"
        f"- Credibility Score: {credibility if credibility is not None else 'N/A'} / 10.0\n"
        f"- Detected Sentiment: {sentiment}\n"
        f"- Corroborating Sources Found: {corroborating_count}\n\n"
        "**Output Format:**\n"
        "### Overall Assessment\n"
        "A brief, one-sentence summary of the analysis findings.\n\n"
        "### Analysis Breakdown\n"
        "- **Tone & Sentiment:** State the article's detected sentiment based on the data.\n"
        "- **Factual Corroboration:** State whether external corroborating sources were found.\n"
        "- **Confidence Score:** Explain what the provided credibility score indicates.\n"
    )
    messages: List[Dict[str, str]] = [
        system_msg,
        {"role": "user", "content": user_content},
    ]

    session = _build_session()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }

    try:
        resp = session.post(api_url, headers=headers, json=payload, timeout=timeout)
        # explicit handling for auth and rate limits
        if resp.status_code == 401 or resp.status_code == 403:
            logger.error(
                "Hugging Face API authentication failed (status=%s). Check token.",
                resp.status_code,
            )
            return (
                "## AI Synthesis Failed\n"
                "Authentication to the Hugging Face API failed (invalid or missing token). "
                "Returned local extractive summary.\n\n"
                f"### Local Summary\n{fallback_summary}"
            )
        if resp.status_code == 429:
            logger.warning(
                "Hugging Face rate-limited (429). Returning fallback summary."
            )
            return (
                "## AI Synthesis Unavailable (rate-limited)\n"
                "Hugging Face API rate limit reached. Returned local extractive summary.\n\n"
                f"### Local Summary\n{fallback_summary}"
            )
        # Let Retry/adapter handle transient 5xx; still guard non-200
        if resp.status_code != 200:
            logger.error("Hugging Face API returned status %s", resp.status_code)
            logger.debug("HF response body (debug): %s", resp.text)
            return (
                "## AI Synthesis Failed\n"
                "Hugging Face returned an error. Returning a local extractive summary.\n\n"
                f"### Local Summary\n{fallback_summary}"
            )

        # parse JSON defensively
        try:
            result = resp.json()
        except ValueError:
            logger.exception("Could not decode JSON from HF response.")
            return (
                "## AI Synthesis Failed\n"
                "Hugging Face returned malformed JSON. Returned local extractive summary.\n\n"
                f"### Local Summary\n{fallback_summary}"
            )

        generated = _parse_hf_response(result)
        if not generated:
            logger.warning(
                "HF response parsed but no text found. Returning fallback summary."
            )
            logger.debug("HF response object (debug): %s", result)
            return (
                "## AI Synthesis Failed\n"
                "Could not parse Hugging Face response. Returned local extractive summary.\n\n"
                f"### Local Summary\n{fallback_summary}"
            )

        text = generated.strip()
        # truncate sane length
        if len(text) > 4000:
            logger.info("Truncating HF output to 4000 chars.")
            text = text[:4000].rsplit("\n", 1)[0]

        return text

    except requests.exceptions.RequestException as e:
        logger.error("Hugging Face API request error: %s", e)
        if getattr(e, "response", None) is not None:
            logger.debug("HF error response body (debug): %s", e.response.text)
        return (
            "## AI Synthesis Failed\n"
            "An error occurred while communicating with the Hugging Face API. Returned local extractive summary.\n\n"
            f"### Local Summary\n{fallback_summary}"
        )
    except Exception as e:
        logger.exception("Unexpected error during AI synthesis: %s", e)
        return (
            "## AI Synthesis Failed\n"
            "An unexpected error occurred. Returned local extractive summary.\n\n"
            f"### Local Summary\n{fallback_summary}"
        )
