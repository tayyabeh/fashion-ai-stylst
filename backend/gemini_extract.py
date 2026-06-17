"""
FashionFit — Garment Extraction (reverse flow)
Take a photo of a dressed person and render the worn garment as a clean
flat-lay product photo (straight/unfolded, pure white background, no person).

  part="upper" -> extract the shirt/top
  part="lower" -> extract the pants/trousers
"""
import os, io, logging
from PIL import Image

logger = logging.getLogger(__name__)

# Same model family as the try-on pipeline; override via env if needed.
DEFAULT_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3-pro-image")

PART_LABELS = {
    "upper": "the UPPER-BODY garment (shirt / t-shirt / top / jacket)",
    "lower": "the LOWER-BODY garment (pants / trousers / jeans / skirt)",
}


def _build_prompt(part: str) -> str:
    label = PART_LABELS.get(part, "the garment")
    return f"""You are a product-photography AI.

INPUT: a photo of a person wearing clothes.

TASK: Extract ONLY {label} that the person is wearing and render it as a clean, professional
FLAT-LAY PRODUCT PHOTO.

RULES:
- Show ONLY the garment. Remove the person completely — no body, no face, no skin, no other clothing.
- Lay the garment out STRAIGHT and FLAT, front-facing, fully unfolded, as if photographed for an online store.
- Background must be PURE WHITE (#FFFFFF), evenly lit, with a soft natural product shadow.
- Reproduce the EXACT color, pattern, texture, print, buttons, collar, pockets, seams and shape of the worn garment.
- Do NOT invent details that are hidden; keep the visible design faithful and complete the shape naturally.
- Realistic fabric look — not a flat cartoon.

OUTPUT: Return ONLY the flat-lay garment image on white background. No text, no person, no extra objects."""


def _load_and_resize(image_bytes: bytes, max_dim: int = 1024) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img


def extract_garment(person_bytes: bytes, part: str = "upper") -> bytes:
    """Return a flat-lay product image (JPEG bytes) of the worn garment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in .env")
    if part not in PART_LABELS:
        raise ValueError("part must be 'upper' or 'lower'")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = _build_prompt(part)
    person_img = _load_and_resize(person_bytes, 1024)

    logger.info("Extracting %s garment via %s …", part, DEFAULT_MODEL)
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=[prompt, person_img],
        config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
    )

    for candidate in response.candidates:
        for p in candidate.content.parts:
            if getattr(p, "inline_data", None) and p.inline_data.data:
                img = Image.open(io.BytesIO(p.inline_data.data)).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=95)
                logger.info("Garment extracted ✓")
                return buf.getvalue()

    texts = []
    for candidate in response.candidates:
        for p in candidate.content.parts:
            if getattr(p, "text", None):
                texts.append(p.text[:500])
    if texts:
        logger.warning("Gemini returned text (no image): %s", " | ".join(texts))

    raise ValueError("Gemini did not return a garment image (safety filter, billing/quota, or unsupported).")
