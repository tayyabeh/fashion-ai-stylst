"""Local VTON pipeline using MediaPipe pose + rembg + OpenCV"""
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from rembg import remove as remove_bg

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")

_pose_detector = None

def _get_pose_detector():
    global _pose_detector
    if _pose_detector is None:
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
        )
        _pose_detector = vision.PoseLandmarker.create_from_options(options)
    return _pose_detector


def _get_pose_landmarks(img: np.ndarray):
    """Returns dict of {landmark_index: (x, y)} or None."""
    try:
        detector = _get_pose_detector()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        if result.pose_landmarks:
            h, w = img.shape[:2]
            landmarks = result.pose_landmarks[0]
            return {i: (int(lm.x * w), int(lm.y * h)) for i, lm in enumerate(landmarks)}
    except Exception as e:
        print(f"Pose detection error: {e}")
    return None


LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
NOSE = 0


def _get_silhouette_mask(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    _, enc = cv2.imencode(".png", img)
    try:
        out = remove_bg(enc.tobytes())
        out_img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
        if len(out_img.shape) == 3 and out_img.shape[2] == 4:
            return out_img[:, :, 3]
    except Exception:
        pass
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _color_transfer(source: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    src_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask_f = mask.astype(bool)
    for c in range(3):
        src_ch = src_lab[:, :, c][mask_f]
        tgt_ch = tgt_lab[:, :, c][mask_f]
        if len(src_ch) == 0:
            continue
        src_mean, src_std = src_ch.mean(), src_ch.std() + 1e-6
        tgt_mean, tgt_std = tgt_ch.mean(), tgt_ch.std() + 1e-6
        tgt_lab[:, :, c] = ((tgt_lab[:, :, c] - tgt_mean) * (src_std / tgt_std) + src_mean)
    tgt_lab = np.clip(tgt_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(tgt_lab, cv2.COLOR_LAB2BGR)


def run_tryon(person_bytes: bytes, clothing_bytes: bytes, category: str = "upper") -> bytes:
    person = cv2.imdecode(np.frombuffer(person_bytes, np.uint8), cv2.IMREAD_COLOR)
    clothing = cv2.imdecode(np.frombuffer(clothing_bytes, np.uint8), cv2.IMREAD_COLOR)
    
    if person is None or clothing is None:
        raise ValueError("Could not decode input images")
    
    orig_h, orig_w = person.shape[:2]
    landmarks = _get_pose_landmarks(person)
    person_mask = _get_silhouette_mask(person)
    
    # Determine body region based on landmarks or fallback
    ls = rs = lh = rh = lk = rk = la = ra = None
    if landmarks:
        ls = landmarks.get(LEFT_SHOULDER)
        rs = landmarks.get(RIGHT_SHOULDER)
        lh = landmarks.get(LEFT_HIP)
        rh = landmarks.get(RIGHT_HIP)
        lk = landmarks.get(LEFT_KNEE)
        rk = landmarks.get(RIGHT_KNEE)
        la = landmarks.get(LEFT_ANKLE)
        ra = landmarks.get(RIGHT_ANKLE)
        
        if ls and rs:
            shoulder_y = (ls[1] + rs[1]) // 2
            shoulder_w = abs(rs[0] - ls[0])
        else:
            shoulder_y = orig_h // 5
            shoulder_w = orig_w // 3
        
        if lh and rh:
            hip_y = (lh[1] + rh[1]) // 2
            hip_w = abs(rh[0] - lh[0])
        else:
            hip_y = orig_h // 2
            hip_w = shoulder_w
        
        nose = landmarks.get(NOSE)
        head_y = nose[1] if nose else int(orig_h * 0.1)
    else:
        shoulder_y = int(orig_h * 0.15)
        shoulder_w = int(orig_w * 0.5)
        hip_y = int(orig_h * 0.45)
        hip_w = shoulder_w
        head_y = int(orig_h * 0.1)
    
    ch, cw = clothing.shape[:2]
    
    # Determine target size and position based on category
    if category == "lower":
        target_w = max(int(hip_w * 1.8), orig_w // 2)
        lower_h = 0
        if lk and rk:
            lower_h = (lk[1] + rk[1]) // 2 - hip_y
        lower_h = max(lower_h, int(orig_h * 0.4))
        target_h = int(lower_h * 1.2)
        
        center_x = (lh[0] + rh[0]) // 2 if (lh and rh) else (orig_w // 2)
        center_y = hip_y + target_h // 2
    elif category == "overall":
        target_w = max(int(shoulder_w * 2.2), int(orig_w * 0.7))
        if la and ra:
            body_h = max(la[1], ra[1]) - head_y
        else:
            body_h = int(orig_h * 0.9)
        target_h = max(int(body_h * 1.1), orig_h - head_y)
        center_x = orig_w // 2
        center_y = head_y + target_h // 2
    else:
        target_w = max(int(shoulder_w * 2.5), int(orig_w * 0.7))
        if lh and rh:
            upper_h = ((lh[1] + rh[1]) // 2) - shoulder_y
        else:
            upper_h = int(orig_h * 0.3)
        target_h = int(max(upper_h * 1.5, orig_h * 0.35))
        center_x = orig_w // 2
        center_y = shoulder_y + target_h // 2 - int(target_h * 0.1)
    
    # Scale clothing to fill region
    scale = max(target_w / cw, target_h / ch)
    new_w, new_h = int(cw * scale), int(ch * scale)
    cloth_resized = cv2.resize(clothing, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Position
    start_x = center_x - new_w // 2
    start_y = center_y - new_h // 2
    
    overlay = person.copy()
    
    y1 = max(0, start_y)
    y2 = min(orig_h, start_y + new_h)
    x1 = max(0, start_x)
    x2 = min(orig_w, start_x + new_w)
    
    if y2 - y1 <= 0 or x2 - x1 <= 0:
        y1 = orig_h // 3
        y2 = min(y1 + ch, orig_h)
        x1 = (orig_w - cw) // 2
        x2 = min(x1 + cw, orig_w)
        cloth_cropped = clothing[:y2-y1, :x2-x1]
    else:
        cy1 = y1 - start_y
        cy2 = cy1 + (y2 - y1)
        cx1 = x1 - start_x
        cx2 = cx1 + (x2 - x1)
        cloth_cropped = cloth_resized[cy1:cy2, cx1:cx2]
    
    # Get clothing mask
    _, c_enc = cv2.imencode(".png", cloth_cropped)
    try:
        c_out = remove_bg(c_enc.tobytes())
        c_out_img = cv2.imdecode(np.frombuffer(c_out, np.uint8), cv2.IMREAD_UNCHANGED)
        if len(c_out_img.shape) == 3 and c_out_img.shape[2] == 4:
            cloth_mask_raw = c_out_img[:, :, 3]
        else:
            cloth_mask_raw = np.ones(cloth_cropped.shape[:2], dtype=np.uint8) * 255
    except:
        cloth_mask_raw = np.ones(cloth_cropped.shape[:2], dtype=np.uint8) * 255
    
    cloth_mask = cv2.GaussianBlur(cloth_mask_raw, (11, 11), 0).astype(np.float32) / 255.0
    
    # Color transfer
    body_roi = person[y1:y2, x1:x2]
    overlap_mask = (cloth_mask > 0.1).astype(np.uint8) * 255
    if overlap_mask.sum() > 1000:
        try:
            cloth_cropped = _color_transfer(body_roi, cloth_cropped, overlap_mask)
        except:
            pass
    
    # Blend
    cloth_mask_3 = np.expand_dims(cloth_mask, axis=-1)
    roi = overlay[y1:y2, x1:x2]
    blended = (cloth_cropped * cloth_mask_3 + roi * (1 - cloth_mask_3)).astype(np.uint8)
    overlay[y1:y2, x1:x2] = blended
    
    # Apply body mask
    body_mask_float = cv2.GaussianBlur(person_mask.astype(float), (15, 15), 0) / 255.0
    body_mask_float = np.expand_dims(body_mask_float, axis=-1)
    
    final = (overlay * body_mask_float + person * (1 - body_mask_float))
    final = np.clip(final, 0, 255).astype(np.uint8)
    
    _, enc = cv2.imencode(".jpg", final, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return enc.tobytes()
