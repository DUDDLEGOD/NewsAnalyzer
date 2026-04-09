# ocr_engine.py — robust OCR helper (replace or integrate with your existing code)

import base64
import io
import logging
import requests
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Optional local fallback
try:
    import pytesseract

    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

MAX_BYTES = 2_000_000  # target size (2 MB). Tune to your API limits.
MAX_SIDE = 2480  # max image side in pixels to avoid huge payloads


def compress_image_bytes(path_or_fileobj, max_bytes=MAX_BYTES, max_side=MAX_SIDE):
    """Load image, resize and compress to be under max_bytes if possible.
    Returns bytes and mime_type ('image/jpeg' or 'image/png').
    """
    if hasattr(path_or_fileobj, "read"):
        img = Image.open(path_or_fileobj)
    else:
        img = Image.open(path_or_fileobj)

    img = ImageOps.exif_transpose(img)  # correct orientation
    # downscale if very large:
    w, h = img.size
    big_side = max(w, h)
    if big_side > max_side:
        scale = max_side / big_side
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    # Try JPEG first (better compression); fall back to PNG if transparency present
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    fmt = "PNG" if has_alpha else "JPEG"
    mime = "image/png" if fmt == "PNG" else "image/jpeg"

    quality = 92 if fmt == "JPEG" else None

    for q in (quality, 85, 72, 60, 48) if fmt == "JPEG" else (None,):
        buf = io.BytesIO()
        save_kwargs = {}
        if fmt == "JPEG":
            save_kwargs["format"] = "JPEG"
            save_kwargs["quality"] = q
            save_kwargs["optimize"] = True
            save_kwargs["progressive"] = True
        else:
            save_kwargs["format"] = "PNG"
            save_kwargs["optimize"] = True

        img.convert("RGB" if fmt == "JPEG" else img.mode).save(buf, **save_kwargs)
        data = buf.getvalue()
        if len(data) <= max_bytes or q is None:
            return data, mime
        # otherwise loop to reduce quality further (JPEG path)
    return data, mime


def to_base64(data_bytes):
    return base64.b64encode(data_bytes).decode("ascii")


def ocr_with_gemini(image_path_or_fileobj, model):
    """Attempt Gemini OCR using google.generativeai client.
    'model' is an instance from generativeai (your code must supply it).
    """
    try:
        data, mime = compress_image_bytes(image_path_or_fileobj)
        b64 = to_base64(data)

        # Correct content structure: list of content objects with 'parts'
        content = [
            {
                "parts": [
                    {"image": {"mime_type": mime, "data": b64}},
                    {
                        "text": "Extract all text from this image. Preserve paragraphs and line breaks."
                    },
                ]
            }
        ]

        # Depending on your client version the call may expect a dict with `content` key:
        # model.generate_content({"content": content})
        # or model.generate_content(content) — consult your library; this form is defensive:
        resp = None
        try:
            resp = model.generate_content({"content": content})
        except TypeError:
            # fallback if the client expects the raw list
            resp = model.generate_content(content)

        # parse response defensively:
        # The exact structure depends on the client — adapt if needed.
        text_out = None
        if resp is not None:
            # try common places for text
            if hasattr(resp, "candidates"):
                # older client styles
                text_out = " ".join(
                    c.output_text
                    for c in resp.candidates
                    if getattr(c, "output_text", None)
                )
            elif isinstance(resp, dict):
                # generativeai sometimes returns nested dicts
                # try to find text in candidate-like positions
                for v in resp.values():
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict) and "output" in item:
                                text_out = text_out or item.get("output")
            else:
                # last resort: str()
                text_out = str(resp)

        if not text_out:
            raise RuntimeError("Gemini returned no text")

        return text_out

    except Exception as exc:
        logger.exception("Gemini OCR failed.")
        # don't re-raise; return None so caller can try other providers
        return None


def ocr_with_huggingface(
    image_path_or_fileobj, hf_api_key, model_name="openai/ocr"
):  # replace model_name with correct HF OCR model
    """Attempt HuggingFace OCR endpoint. If payload too large, try compressed image.
    Uses huggingface inference or router endpoint (adjust URL to your account endpoint).
    """
    # NOTE: you likely need to use a dedicated image-to-text model or the HF inference API's file upload route.
    headers = {"Authorization": f"Bearer {hf_api_key}"}
    # router URL from log suggests: https://router.huggingface.co/v1/chat/completions — but for big images, prefer inference endpoint
    infer_url = f"https://api-inference.huggingface.co/models/{model_name}"

    # prepare compressed bytes, attempt upload
    try:
        data, mime = compress_image_bytes(image_path_or_fileobj)
        files = {"file": ("image", io.BytesIO(data), mime)}
        resp = requests.post(infer_url, headers=headers, files=files, timeout=60)
        if resp.status_code == 413:
            # last-resort: reduce further and retry
            logger.warning("HF 413; attempting extra compression and retry")
            data_small, mime_small = compress_image_bytes(
                image_path_or_fileobj, max_bytes=int(MAX_BYTES * 0.6)
            )
            files = {"file": ("image", io.BytesIO(data_small), mime_small)}
            resp = requests.post(infer_url, headers=headers, files=files, timeout=60)

        resp.raise_for_status()
        # parse output — HF model responses vary; often they return 'text' or JSON with 'generated_text'
        result = resp.json()
        if isinstance(result, dict):
            # try common keys
            return (
                result.get("generated_text")
                or result.get("text")
                or result.get("ocr_text")
                or str(result)
            )
        return str(result)
    except requests.exceptions.HTTPError as he:
        logger.exception("Hugging Face OCR request failed")
        return None
    except Exception:
        logger.exception("Hugging Face OCR unexpected failure")
        return None


def ocr_with_pytesseract(image_path_or_fileobj):
    """Local fallback OCR using pytesseract."""
    if not TESSERACT_AVAILABLE:
        logger.warning("pytesseract not available")
        return None
    try:
        if hasattr(image_path_or_fileobj, "read"):
            img = Image.open(image_path_or_fileobj)
        else:
            img = Image.open(image_path_or_fileobj)
        img = ImageOps.exif_transpose(img).convert("L")
        # optional: increase contrast/sharpen to help OCR
        text = pytesseract.image_to_string(img)
        return text.strip() or None
    except Exception:
        logger.exception("pytesseract OCR failed")
        return None


def extract_text_from_image(
    image_path_or_fileobj, gemini_model=None, hf_api_key=None, hf_model_name=None
):
    """High-level: try Gemini -> HuggingFace -> local pytesseract fallback.
    Returns text or raises RuntimeError if everything fails.
    """
    # Try Gemini if model provided
    if gemini_model is not None:
        out = ocr_with_gemini(image_path_or_fileobj, gemini_model)
        if out:
            return out
        # ensure the fileobj is rewound if it's a file-like object
        try:
            image_path_or_fileobj.seek(0)
        except Exception:
            pass

    # Try HF if API key provided
    if hf_api_key:
        out = ocr_with_huggingface(
            image_path_or_fileobj,
            hf_api_key,
            model_name=hf_model_name or "microsoft/layoutlmv3",
        )  # example model
        if out:
            return out
        try:
            image_path_or_fileobj.seek(0)
        except Exception:
            pass

    # Local fallback
    out = ocr_with_pytesseract(image_path_or_fileobj)
    if out:
        return out

    raise RuntimeError("All OCR providers failed")
