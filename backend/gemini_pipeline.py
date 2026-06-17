"""
FashionFit — Gemini (Nano Banana) Virtual Try-On Pipeline
Flow: white-bg + YOLO person detect -> MediaPipe body landmarks -> Gemini image generation

Supports separate upper (shirt) and lower (pants) garments:
  - upper only  -> swap shirt
  - lower only  -> swap pants
  - both        -> full outfit
"""
import os, io, logging
import numpy as np
import cv2
from PIL import Image

logger = logging.getLogger(__name__)

# Image model — override via GEMINI_IMAGE_MODEL in .env
#   gemini-3-pro-image      -> Nano Banana Pro (highest accuracy, pricier)
#   gemini-2.5-flash-image  -> Nano Banana (fast + cheap, great quality)
#   gemini-3.1-flash-image  -> newer flash image
# NOTE: all of these require a BILLING-ENABLED Gemini API key. Free tier = quota 0.
DEFAULT_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3-pro-image")

# MediaPipe pose landmark indices
NOSE           = 0
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW     = 13
RIGHT_ELBOW    = 14
LEFT_HIP       = 23
RIGHT_HIP      = 24
LEFT_KNEE      = 25
RIGHT_KNEE     = 26
LEFT_ANKLE     = 27
RIGHT_ANKLE    = 28


# ---------------------------------------------------------------------------
# Step 1 — YOLO person detection
# ---------------------------------------------------------------------------

def _detect_person_yolo(img_bgr: np.ndarray):
    """Return (x1,y1,x2,y2) of the most confident person box, or None."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")          # auto-downloads on first run
        results = model(img_bgr, classes=[0], verbose=False)   # class 0 = person
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            best = int(boxes.conf.argmax().item())
            x1, y1, x2, y2 = boxes.xyxy[best].tolist()
            return int(x1), int(y1), int(x2), int(y2)
    except Exception as e:
        logger.warning("YOLO detection failed: %s", e)
    return None


# ---------------------------------------------------------------------------
# Step 2 — MediaPipe body landmarks
# ---------------------------------------------------------------------------

_pose_detector = None

def _get_pose_detector():
    global _pose_detector
    if _pose_detector is None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        model_path = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
        )
        _pose_detector = vision.PoseLandmarker.create_from_options(options)
    return _pose_detector


def _get_landmarks(img_bgr: np.ndarray) -> dict | None:
    """Return {idx: (x_px, y_px, visibility)} or None."""
    try:
        import mediapipe as mp
        detector = _get_pose_detector()
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        if result.pose_landmarks:
            h, w = img_bgr.shape[:2]
            lms = result.pose_landmarks[0]
            return {i: (int(lm.x * w), int(lm.y * h), lm.visibility) for i, lm in enumerate(lms)}
    except Exception as e:
        logger.warning("MediaPipe failed: %s", e)
    return None


# ---------------------------------------------------------------------------
# Step 3 — Body measurements from landmarks
# ---------------------------------------------------------------------------

def _body_measurements(landmarks: dict | None, shape: tuple) -> dict:
    h, w = shape[:2]
    info = {"img_w": w, "img_h": h}
    if not landmarks:
        return info

    def pt(idx):
        lm = landmarks.get(idx)
        return (lm[0], lm[1]) if lm and lm[2] > 0.25 else None

    ls, rs = pt(LEFT_SHOULDER), pt(RIGHT_SHOULDER)
    lh, rh = pt(LEFT_HIP),      pt(RIGHT_HIP)
    lk, rk = pt(LEFT_KNEE),     pt(RIGHT_KNEE)
    la, ra = pt(LEFT_ANKLE),    pt(RIGHT_ANKLE)
    nose   = pt(NOSE)

    if ls and rs:
        info["shoulder_y"]  = (ls[1] + rs[1]) // 2
        info["shoulder_cx"] = (ls[0] + rs[0]) // 2
        info["shoulder_w"]  = abs(rs[0] - ls[0])
    if lh and rh:
        info["hip_y"]  = (lh[1] + rh[1]) // 2
        info["hip_cx"] = (lh[0] + rh[0]) // 2
        info["hip_w"]  = abs(rh[0] - lh[0])
    if lk and rk:
        info["knee_y"] = (lk[1] + rk[1]) // 2
    if la and ra:
        info["ankle_y"] = (la[1] + ra[1]) // 2
    if nose:
        info["nose_y"] = nose[1]
    if "shoulder_y" in info and "hip_y" in info:
        info["torso_h"] = info["hip_y"] - info["shoulder_y"]

    return info


def _body_description(info: dict) -> str:
    lines = [f"Person photo is {info['img_w']}x{info['img_h']} px."]
    if "shoulder_y" in info:
        lines.append(
            f"Shoulders: center ({info['shoulder_cx']}, {info['shoulder_y']}) px, "
            f"width {info['shoulder_w']} px."
        )
    if "hip_y" in info:
        lines.append(f"Hips: center ({info['hip_cx']}, {info['hip_y']}) px, width {info['hip_w']} px.")
    if "torso_h" in info:
        lines.append(f"Torso height (shoulder to hip): {info['torso_h']} px.")
    if "knee_y" in info:
        lines.append(f"Knees at y = {info['knee_y']} px.")
    if "ankle_y" in info:
        lines.append(f"Ankles at y = {info['ankle_y']} px.")
    return " ".join(lines)


# ---------------------------------------------------------------------------
# Step 4 — Master prompt
# ---------------------------------------------------------------------------

def _build_prompt(body_desc: str, yolo_box, has_upper: bool, has_lower: bool) -> str:
    box_note = (
        f"YOLO detected the person at pixel box "
        f"(x1={yolo_box[0]}, y1={yolo_box[1]}, x2={yolo_box[2]}, y2={yolo_box[3]})."
        if yolo_box else
        "Person box was not auto-detected; use the full frame."
    )

    # Describe each garment image and which body zone it goes to
    garment_lines = []
    img_idx = 2  # Image 1 = person
    if has_upper:
        garment_lines.append(
            f"IMAGE {img_idx} is a FLAT-LAY product photo of the UPPER-BODY garment "
            f"(shirt/top) on a plain white background. Put this on the person's torso "
            f"(shoulders down to hips), matching shoulder width and torso length from the measurements."
        )
        img_idx += 1
    if has_lower:
        garment_lines.append(
            f"IMAGE {img_idx} is a FLAT-LAY product photo of the LOWER-BODY garment "
            f"(pants/trousers) on a plain white background. Put this on the person's legs "
            f"(hips down to ankles), matching hip width and leg length from the measurements."
        )
        img_idx += 1
    garment_block = "\n".join(garment_lines)

    if has_upper and has_lower:
        what = "the upper garment AND the lower garment"
    elif has_upper:
        what = "ONLY the upper garment (leave the existing pants/lower clothing unchanged)"
    else:
        what = "ONLY the lower garment (leave the existing shirt/upper clothing unchanged)"

    return f"""You are a state-of-the-art photorealistic virtual try-on system (Nano Banana).

=== INPUTS ===
IMAGE 1 is a full-body photo of a person.
{box_note}
Body landmarks from MediaPipe pose estimation:
{body_desc}

{garment_block}

=== TASK ===
Produce ONE photorealistic full-body photograph of the SAME PERSON from Image 1 now wearing {what}.

=== ABSOLUTE RULES ===
DO NOT CHANGE THE PERSON:
- Keep the face, hairstyle, skin tone, body shape, height, build, pose and expression EXACTLY as in Image 1. Pixel-identical identity.
- Do NOT change age, gender, ethnicity, or any facial/physical feature.
- Keep hands, fingers, neck and any visible skin natural and unchanged.

ONLY CHANGE THE CLOTHING:
- Replace {what} using the garment image(s) provided.
- The garment must drape naturally over the real body using the shoulder/hip/ankle coordinates above — correct fit, correct size, correct length.
- Any clothing NOT being replaced must stay exactly as in Image 1.

GARMENT FIDELITY (critical):
- Reproduce the EXACT color, pattern, texture, print, buttons, collar, pockets and design of each flat-lay garment.
- Do NOT invent or simplify any detail. The flat-lay shows the true garment.

BACKGROUND & REALISM:
- Keep the original background, lighting, shadows and perspective from Image 1.
- Add natural fabric wrinkles, folds and cast shadows consistent with the body pose.
- The result must look like a single real photograph — no collage, no seams, no pasted edges.

OUTPUT:
- Return ONLY the final full-body try-on image. No text, no watermark, no split-screen."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_and_resize(image_bytes: bytes, max_dim: int = 1024) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img


def _extract_image(response) -> bytes | None:
    for candidate in response.candidates:
        for part in candidate.content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=95)
                return buf.getvalue()
    # Log any text (usually a safety block reason)
    texts = []
    for candidate in response.candidates:
        for part in candidate.content.parts:
            if getattr(part, "text", None):
                texts.append(part.text[:500])
    if texts:
        logger.warning("Gemini returned text (no image): %s", " | ".join(texts))
    return None


# ---------------------------------------------------------------------------
# Main entry point — try-on
# ---------------------------------------------------------------------------

def run_gemini_tryon(
    person_bytes: bytes,
    upper_bytes: bytes | None = None,
    lower_bytes: bytes | None = None,
) -> bytes:
    """Generate a try-on image. Provide upper_bytes, lower_bytes, or both."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in .env")
    if not upper_bytes and not lower_bytes:
        raise ValueError("Provide at least an upper or a lower garment")

    from google import genai
    from google.genai import types

    # Decode person image for CV
    person_bgr = cv2.imdecode(np.frombuffer(person_bytes, np.uint8), cv2.IMREAD_COLOR)
    if person_bgr is None:
        raise ValueError("Could not decode person image")

    # Step 1 — YOLO
    yolo_box = _detect_person_yolo(person_bgr)
    logger.info("YOLO box: %s", yolo_box)

    # Step 2 — MediaPipe
    landmarks = _get_landmarks(person_bgr)
    logger.info("MediaPipe landmarks: %s", "found" if landmarks else "none")

    # Step 3 — measurements + prompt
    measurements = _body_measurements(landmarks, person_bgr.shape)
    body_desc = _body_description(measurements)
    prompt = _build_prompt(body_desc, yolo_box, bool(upper_bytes), bool(lower_bytes))

    # Step 4 — assemble contents in the order described by the prompt
    contents = [prompt, _load_and_resize(person_bytes, 1024)]
    if upper_bytes:
        contents.append(_load_and_resize(upper_bytes, 768))
    if lower_bytes:
        contents.append(_load_and_resize(lower_bytes, 768))

    # Step 5 — call Gemini
    client = genai.Client(api_key=api_key)
    logger.info("Calling %s (upper=%s lower=%s) …", DEFAULT_MODEL, bool(upper_bytes), bool(lower_bytes))
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
    )

    result = _extract_image(response)
    if result is None:
        raise ValueError(
            "Gemini did not return an image (safety filter, billing/quota, or unsupported content)."
        )
    logger.info("Gemini try-on image generated ✓")
    return result
