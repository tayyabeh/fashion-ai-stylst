"""FashionFit API — Gemini Nano Banana virtual try-on + garment extraction"""
import os, logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from dotenv import load_dotenv

from qwen_pipeline import run_qwen_tryon, run_qwen_extract

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="FashionFit API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_SIZE_MB = 10


def _validate(f: UploadFile):
    if f.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, f"Invalid file type: {f.content_type}")


async def _read_checked(f: UploadFile, name: str) -> bytes:
    data = await f.read()
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"{name} image exceeds {MAX_SIZE_MB}MB")
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/quota")
def quota():
    return {"gemini": bool(os.getenv("GEMINI_API_KEY"))}


@app.post("/try-on")
async def try_on(
    person: UploadFile = File(...),
    upper_clothing: UploadFile | None = File(None),
    lower_clothing: UploadFile | None = File(None),
    # Backward-compat: old frontend sends a single `clothing` + `category`.
    clothing: UploadFile | None = File(None),
    category: str = Form("upper"),
):
    _validate(person)
    person_bytes = await _read_checked(person, "person")

    upper_bytes = lower_bytes = None

    # New-style separate garments
    if upper_clothing is not None:
        _validate(upper_clothing)
        upper_bytes = await _read_checked(upper_clothing, "upper_clothing")
    if lower_clothing is not None:
        _validate(lower_clothing)
        lower_bytes = await _read_checked(lower_clothing, "lower_clothing")

    # Backward-compat single garment routed by category
    if clothing is not None:
        _validate(clothing)
        c = await _read_checked(clothing, "clothing")
        if category == "lower":
            lower_bytes = lower_bytes or c
        elif category == "overall":
            # treat single image as covering both
            upper_bytes = upper_bytes or c
            lower_bytes = lower_bytes or c
        else:
            upper_bytes = upper_bytes or c

    if not upper_bytes and not lower_bytes:
        raise HTTPException(400, "Provide an upper and/or lower clothing image")

    try:
        result = run_qwen_tryon(person_bytes, upper_bytes, lower_bytes)
        return Response(content=result, media_type="image/jpeg", headers={"X-Pipeline": "qwen"})
    except Exception as e:
        logger.warning("Qwen try-on failed: %s", e)
        raise HTTPException(500, f"Try-on failed: {e}")


@app.post("/extract-garment")
async def extract(
    person: UploadFile = File(...),
    part: str = Form("upper"),
):
    """Extract a worn garment from a person photo as a flat-lay product image."""
    _validate(person)
    if part not in ("upper", "lower"):
        raise HTTPException(400, "part must be 'upper' or 'lower'")
    person_bytes = await _read_checked(person, "person")

    try:
        result = run_qwen_extract(person_bytes, part)
        return Response(content=result, media_type="image/jpeg", headers={"X-Pipeline": "qwen-extract"})
    except Exception as e:
        logger.warning("Garment extraction failed: %s", e)
        raise HTTPException(500, f"Extraction failed: {e}")
