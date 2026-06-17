"""
Face restoration — paste the ORIGINAL person's face back onto the try-on result.

Diffusion try-on regenerates the whole image, so the face identity drifts. Since
the pose is preserved, we detect the face in both the original and the result,
align the original face by translation + scale, and seamlessly blend it back.

Best-effort: any failure returns the result unchanged (never raises).
"""
import io, logging
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_CASCADE_ALT = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)


def _decode(b: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def _encode(bgr: np.ndarray) -> bytes:
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _detect_face(bgr: np.ndarray):
    """Return (x, y, w, h) of the largest detected face, or None.
    Tries the default cascade, then a relaxed alt2 cascade."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    min_side = max(24, int(min(H, W) * 0.04))
    for cascade, mn in ((_CASCADE, 5), (_CASCADE_ALT, 4), (_CASCADE_ALT, 3)):
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=mn, minSize=(min_side, min_side)
        )
        if len(faces) > 0:
            return max(faces, key=lambda f: f[2] * f[3])
    return None


def _expand(box, margin, shape):
    """Expand a face box by `margin` fraction, clamped to image bounds."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = shape[:2]
    x0 = max(0, x - mx)
    y0 = max(0, y - int(my * 1.4))   # extra room upward for forehead/hair
    x1 = min(W, x + w + mx)
    y1 = min(H, y + h + my)
    return x0, y0, x1 - x0, y1 - y0


def restore_face(result_bytes: bytes, person_bytes: bytes) -> bytes:
    try:
        result = _decode(result_bytes)
        person = _decode(person_bytes)
        if result is None or person is None:
            return result_bytes

        rbox = _detect_face(result)
        pbox = _detect_face(person)
        if rbox is None or pbox is None:
            logger.info("Face restore skipped (face not found: result=%s person=%s)",
                        rbox is not None, pbox is not None)
            return result_bytes

        rx, ry, rw, rh = _expand(rbox, 0.35, result.shape)
        px, py, pw, ph = _expand(pbox, 0.35, person.shape)

        if rw < 20 or rh < 20 or pw < 20 or ph < 20:
            return result_bytes

        # Original face crop, resized to the result face box dimensions
        src = person[py:py + ph, px:px + pw]
        src = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_LANCZOS4)

        # Feathered elliptical mask
        mask = np.zeros((rh, rw), np.uint8)
        cv2.ellipse(mask, (rw // 2, rh // 2), (int(rw * 0.42), int(rh * 0.46)),
                    0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=rw * 0.06)

        center = (rx + rw // 2, ry + rh // 2)
        blended = cv2.seamlessClone(src, result, mask, center, cv2.NORMAL_CLONE)

        logger.info("Face restored ✓")
        return _encode(blended)
    except Exception as e:
        logger.warning("Face restore failed (returning original result): %s", e)
        return result_bytes
