"""
FashionFit — Qwen-Image-Edit Virtual Try-On (Hugging Face, free ZeroGPU)

Two modes (set via QWEN_MODE):

  "composite" (default, FREE):
      Uses an 8-step Lightning space (single-image input) such as
      multimodalart/Qwen-Image-Edit-Fast. We paste the person + garment(s)
      onto ONE canvas (person left, garments right) and instruct the model to
      dress the person. Runs within the free ZeroGPU per-call limit.

  "multi" (best quality, needs HF PRO):
      Uses the official Qwen/Qwen-Image-Edit-2511 multi-image gallery API.
      Highest fidelity but requests ~360s GPU -> needs a PRO token.
"""
import os, io, json, base64, time, logging, tempfile
from PIL import Image

logger = logging.getLogger(__name__)

# Default = free multi-image LoRA-Fast space (4-step, runs on free ZeroGPU).
MODE = os.getenv("QWEN_MODE", "lora_fast")

# lora_fast (FREE, multi-image)
LORA_SPACE = os.getenv("QWEN_LORA_SPACE", "prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast")
LORA_ADAPTER = os.getenv("QWEN_LORA_ADAPTER", "Upscaler")  # most neutral option
LORA_STEPS = int(os.getenv("QWEN_LORA_STEPS", "8"))

# composite (fast single-image space; currently the public one is buggy)
FAST_SPACE = os.getenv("QWEN_FAST_SPACE", "multimodalart/Qwen-Image-Edit-Fast")
FAST_STEPS = int(os.getenv("QWEN_FAST_STEPS", "8"))

# multi (best quality, needs HF PRO due to ~360s GPU)
MULTI_SPACE = os.getenv("QWEN_MULTI_SPACE", "Qwen/Qwen-Image-Edit-2511")
MULTI_STEPS = int(os.getenv("QWEN_MULTI_STEPS", "40"))

MAX_SIDE = int(os.getenv("QWEN_MAX_SIDE", "1024"))
FACE_RESTORE = os.getenv("QWEN_FACE_RESTORE", "1") == "1"
# Pad the person with margin so the model keeps the FULL body in frame
# (the free LoRA-Fast space tends to zoom/crop). 0 disables.
PAD_FRAC = float(os.getenv("QWEN_PAD_FRAC", "0.14"))


def _pad_person(img: Image.Image) -> Image.Image:
    """Add headroom/footroom + side margin (edge-replicate) around the person."""
    if PAD_FRAC <= 0:
        return img
    import numpy as np, cv2
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    tb = int(h * PAD_FRAC * 1.3)   # more top/bottom room (head + shoes)
    lr = int(w * PAD_FRAC)
    arr = cv2.copyMakeBorder(arr, tb, tb, lr, lr, cv2.BORDER_REPLICATE)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
# Free ZeroGPU jobs queue; give the read a generous timeout.
CLIENT_TIMEOUT = float(os.getenv("QWEN_TIMEOUT", "300"))
RETRIES = int(os.getenv("QWEN_RETRIES", "3"))


def _client(space: str):
    from gradio_client import Client
    token = os.getenv("HF_TOKEN") or None
    return Client(space, token=token, httpx_kwargs={"timeout": CLIENT_TIMEOUT})


def _is_transient(e: Exception) -> bool:
    msg = str(e).lower()
    return any(s in msg for s in (
        "getaddrinfo", "timed out", "timeout", "connection", "connect",
        "temporarily", "502", "503", "504", "read operation",
    ))


def _with_retry(fn):
    """Run fn(); retry on transient network/DNS errors."""
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            last = e
            if attempt < RETRIES and _is_transient(e):
                logger.warning("Attempt %d/%d failed (%s); retrying in 4s …",
                               attempt, RETRIES, str(e)[:100])
                time.sleep(4)
                continue
            raise
    raise last


def _to_b64_datauri(img: Image.Image, max_dim: int) -> str:
    img = _resize(img, max_dim)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _to_rgb(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def _resize(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if max(w, h) > max_dim:
        s = max_dim / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


def _save_temp(img: Image.Image) -> str:
    fd, path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    img.save(path, format="JPEG", quality=95)
    return path


def _read_result_image(result) -> bytes:
    """Result may be a single image dict/path, or (gallery, seed)."""
    obj = result[0] if isinstance(result, (list, tuple)) else result
    # gallery -> first item
    if isinstance(obj, (list, tuple)):
        obj = obj[0]
    if isinstance(obj, dict):
        info = obj.get("image", obj)
        path = info.get("path") if isinstance(info, dict) else None
        url = info.get("url") if isinstance(info, dict) else None
    elif isinstance(obj, str):
        path, url = obj, None
    else:
        raise ValueError(f"Unexpected result format: {obj!r}")

    if path and os.path.exists(path):
        with open(path, "rb") as f:
            raw = f.read()
    elif url:
        import httpx
        raw = httpx.get(url, timeout=60).content
    else:
        raise ValueError(f"Could not locate result image in: {obj!r}")
    return raw


# ---------------------------------------------------------------------------
# Composite builder (free, single-image fast space)
# ---------------------------------------------------------------------------

def _build_composite(person: Image.Image, garments: list[Image.Image]):
    """Person on the left, garments stacked on the right, on a white canvas.
    Returns (canvas, person_box) where person_box is the person's region."""
    ph = MAX_SIDE
    pw = int(person.width * ph / person.height)
    person = person.resize((pw, ph), Image.LANCZOS)

    gw = int(pw * 0.55)  # garment column width
    n = len(garments)
    gh = ph // n
    pad = 16

    canvas_w = pw + pad + gw
    canvas = Image.new("RGB", (canvas_w, ph), (255, 255, 255))
    canvas.paste(person, (0, 0))

    for i, g in enumerate(garments):
        gg = _resize(g, max(gw, gh))
        # fit inside the (gw x gh) cell, keep aspect
        scale = min(gw / gg.width, gh / gg.height)
        gg = gg.resize((int(gg.width * scale), int(gg.height * scale)), Image.LANCZOS)
        cell_x = pw + pad
        cell_y = i * gh
        off_x = cell_x + (gw - gg.width) // 2
        off_y = cell_y + (gh - gg.height) // 2
        canvas.paste(gg, (off_x, off_y))

    return canvas, (0, 0, pw, ph)


def _composite_prompt(has_upper: bool, has_lower: bool) -> str:
    keep = ("Preserve the person's face, hairstyle, skin tone, body shape, pose, hands "
            "and the original background EXACTLY. Photorealistic, natural fit with realistic "
            "fabric folds and shadows. Output the full-body person on their original "
            "background only — do NOT show the reference garment cut-outs.")
    if has_upper and has_lower:
        return ("This image has a person on the LEFT and two clothing items stacked on the RIGHT "
                "(a shirt/top on top and pants/trousers below). Re-dress the person so they wear "
                "BOTH the shirt and the pants shown on the right, matching their exact colors and "
                "patterns. " + keep)
    if has_upper:
        return ("This image has a person on the LEFT and a shirt/top on the RIGHT. Re-dress the "
                "person so they wear that exact shirt (same color, pattern, design), keeping their "
                "existing pants unchanged. " + keep)
    return ("This image has a person on the LEFT and pants/trousers on the RIGHT. Re-dress the "
            "person so they wear those exact pants (same color, pattern, design), keeping their "
            "existing top unchanged. " + keep)


def _run_composite(person_bytes, upper_bytes, lower_bytes) -> bytes:
    from gradio_client import handle_file

    person = _to_rgb(person_bytes)
    garments = []
    if upper_bytes:
        garments.append(_to_rgb(upper_bytes))
    if lower_bytes:
        garments.append(_to_rgb(lower_bytes))

    canvas, _ = _build_composite(person, garments)
    prompt = _composite_prompt(bool(upper_bytes), bool(lower_bytes))

    path = _save_temp(canvas)
    try:
        logger.info("Connecting to %s (composite) …", FAST_SPACE)
        client = _client(FAST_SPACE)
        t0 = time.time()
        result = client.predict(
            image=handle_file(path),
            prompt=prompt,
            seed=0,
            randomize_seed=True,
            true_guidance_scale=1.0,
            num_inference_steps=FAST_STEPS,
            rewrite_prompt=False,
            api_name="/infer",
        )
        logger.info("Qwen fast finished in %.1fs", time.time() - t0)
        raw = _read_result_image(result)
        return _finalize(raw)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Native multi-image (best quality, needs PRO)
# ---------------------------------------------------------------------------

def _multi_prompt(has_upper: bool, has_lower: bool) -> str:
    keep = ("Keep the person's FACE and identity EXACTLY the same — identical facial features, "
            "same person, do not alter the face at all. Keep the hairstyle, skin tone, body shape, "
            "height, pose, hands and the ENTIRE background identical to the first image. "
            "Keep the EXACT same camera framing, distance and zoom as the first image: the FULL BODY "
            "from head to shoes must remain visible — do NOT zoom in, do NOT crop, do NOT change the "
            "composition. Photorealistic, natural fit with realistic fabric folds and shadows.")
    if has_upper and has_lower:
        return ("The first image is a person (full body). The second is a shirt/top, the third is pants. "
                "Replace the person's top with the shirt and lower garment with the pants, "
                "matching their exact colors and patterns. " + keep)
    if has_upper:
        return ("The first image is a person (full body). The second is a shirt/top. Replace ONLY the "
                "person's upper clothing with that shirt (exact color/pattern); keep the pants unchanged. " + keep)
    return ("The first image is a person (full body). The second is pants. Replace ONLY the person's "
            "lower clothing with those pants (exact color/pattern); keep the top unchanged. " + keep)


def _person_size(img: Image.Image) -> tuple[int, int]:
    w, h = img.size
    s = MAX_SIDE / max(w, h)
    w, h = max(256, int(w * s) // 16 * 16), max(256, int(h * s) // 16 * 16)
    return w, h


def _run_multi(person_bytes, upper_bytes, lower_bytes) -> bytes:
    from gradio_client import handle_file

    paths = []
    try:
        pp = _save_temp(_resize(_to_rgb(person_bytes), 1024)); paths.append(pp)
        images = [{"image": handle_file(pp)}]
        for b in (upper_bytes, lower_bytes):
            if b:
                gp = _save_temp(_resize(_to_rgb(b), 768)); paths.append(gp)
                images.append({"image": handle_file(gp)})

        w, h = _person_size(_to_rgb(person_bytes))
        prompt = _multi_prompt(bool(upper_bytes), bool(lower_bytes))

        logger.info("Connecting to %s (multi) …", MULTI_SPACE)
        client = _client(MULTI_SPACE)
        t0 = time.time()
        result = client.predict(
            images=images, prompt=prompt, seed=0, randomize_seed=True,
            true_guidance_scale=4.0, num_inference_steps=MULTI_STEPS,
            height=h, width=w, rewrite_prompt=False, api_name="/infer",
        )
        logger.info("Qwen multi finished in %.1fs", time.time() - t0)
        return _finalize(_read_result_image(result))
    finally:
        for p in paths:
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _finalize(raw: bytes) -> bytes:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _run_lora_fast(person_bytes, upper_bytes, lower_bytes) -> bytes:
    """Free multi-image path via prithivMLmods LoRA-Fast space (4-8 step)."""
    imgs = [_to_b64_datauri(_pad_person(_to_rgb(person_bytes)), 1024)]
    for b in (upper_bytes, lower_bytes):
        if b:
            imgs.append(_to_b64_datauri(_to_rgb(b), 768))
    images_b64_json = json.dumps(imgs)
    prompt = _multi_prompt(bool(upper_bytes), bool(lower_bytes))

    logger.info("Connecting to %s (lora_fast, adapter=%s) …", LORA_SPACE, LORA_ADAPTER)
    client = _client(LORA_SPACE)
    t0 = time.time()
    result = client.predict(
        images_b64_json=images_b64_json,
        prompt=prompt,
        lora_adapter=LORA_ADAPTER,
        seed=0,
        randomize_seed=True,
        guidance_scale=1.0,
        steps=LORA_STEPS,
        api_name="/infer",
    )
    logger.info("Qwen lora_fast finished in %.1fs", time.time() - t0)
    return _finalize(_read_result_image(result))


def run_qwen_tryon(person_bytes, upper_bytes=None, lower_bytes=None) -> bytes:
    if not upper_bytes and not lower_bytes:
        raise ValueError("Provide at least an upper or a lower garment")
    if MODE == "multi":
        result = _with_retry(lambda: _run_multi(person_bytes, upper_bytes, lower_bytes))
    elif MODE == "composite":
        result = _with_retry(lambda: _run_composite(person_bytes, upper_bytes, lower_bytes))
    else:
        result = _with_retry(lambda: _run_lora_fast(person_bytes, upper_bytes, lower_bytes))

    if FACE_RESTORE:
        from face_restore import restore_face
        result = restore_face(result, person_bytes)
    return result


_EXTRACT_PROMPT = {
    "upper": ("Extract ONLY the upper-body garment (shirt/top) the person is wearing and show it as "
              "a clean flat-lay product photo: laid out straight and flat, front-facing, fully "
              "unfolded, on a PURE WHITE background with a soft shadow. Remove the person completely. "
              "Keep the garment's exact color, pattern, texture, collar, buttons and pockets."),
    "lower": ("Extract ONLY the lower-body garment (pants/trousers) the person is wearing and show it "
              "as a clean flat-lay product photo: laid out straight and flat, front-facing, fully "
              "unfolded, on a PURE WHITE background with a soft shadow. Remove the person completely. "
              "Keep the garment's exact color, pattern, texture and shape."),
}


def run_qwen_extract(person_bytes, part="upper") -> bytes:
    if part not in _EXTRACT_PROMPT:
        raise ValueError("part must be 'upper' or 'lower'")
    images_b64_json = json.dumps([_to_b64_datauri(_to_rgb(person_bytes), 1024)])
    client = _client(LORA_SPACE)
    t0 = time.time()
    result = client.predict(
        images_b64_json=images_b64_json,
        prompt=_EXTRACT_PROMPT[part],
        lora_adapter=LORA_ADAPTER,
        seed=0, randomize_seed=True, guidance_scale=1.0,
        steps=LORA_STEPS, api_name="/infer",
    )
    logger.info("Qwen extract finished in %.1fs", time.time() - t0)
    return _finalize(_read_result_image(result))
