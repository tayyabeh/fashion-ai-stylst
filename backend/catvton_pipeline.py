"""CatVTON integration module - calls the zhengchong/CatVTON Space"""
import os, tempfile, time, json, traceback
import numpy as np
import cv2
from gradio_client import Client, handle_file

SPACE_URL = "https://zhengchong-catvton.hf.space"

def check_quota() -> dict:
    """Check if CatVTON Space has ZeroGPU quota available.
    Returns dict with {'available': bool, 'message': str, 'retry_after_hours': float}
    """
    try:
        client = Client(SPACE_URL, httpx_kwargs={"timeout": 10.0})
        # Try a quick predict with small params - if quota error, catch it
        result = client.predict(
            person_image=handle_file(__file__),  # dummy file, will fail before GPU
            cloth_image=handle_file(__file__),
            cloth_type="upper",
            num_inference_steps=10,
            guidance_scale=2.5,
            seed=42,
            show_type="result only",
            api_name="/submit_function",
        )
        return {"available": True, "message": "Quota available", "retry_after_hours": 0}
    except Exception as e:
        msg = str(e)
        if "ZeroGPU quota" in msg:
            # Parse retry time
            import re
            m = re.search(r"Try again in (\d+):(\d+):(\d+)", msg)
            hours = float(m.group(1)) + float(m.group(2))/60 if m else 24
            return {"available": False, "message": msg[:200], "retry_after_hours": hours}
        if "Value" in msg and "greater than maximum" in msg:
            # Parameter error - quota IS available
            return {"available": True, "message": "Quota available (param issue resolved)", "retry_after_hours": 0}
        return {"available": False, "message": str(e)[:200], "retry_after_hours": 24}


def run_tryon(person_bytes: bytes, cloth_bytes: bytes, cloth_type: str = "upper",
              api_name: str = "/submit_function", **kwargs) -> bytes:
    """Run CatVTON try-on via the HuggingFace Space.
    
    Args:
        person_bytes: JPEG bytes of person image
        cloth_bytes: JPEG bytes of garment image
        cloth_type: 'upper' | 'lower' | 'overall'
        api_name: '/submit_function' (mask) | '/submit_function_flux' (mask-free) | '/submit_function_p2p'
        **kwargs: Additional params (num_inference_steps, guidance_scale, seed, show_type)
    
    Returns:
        JPEG bytes of result image
    
    Raises:
        RuntimeError: If the Space returns an error or quota exceeded
    """
    client = Client(SPACE_URL, httpx_kwargs={"timeout": 600.0})
    
    # Save bytes to temp files
    p_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    p_tmp.write(person_bytes)
    p_tmp.close()
    
    c_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    c_tmp.write(cloth_bytes)
    c_tmp.close()
    
    try:
        params = dict(
            person_image=handle_file(p_tmp.name),
            cloth_image=handle_file(c_tmp.name),
            cloth_type=cloth_type,
            num_inference_steps=kwargs.get("num_inference_steps", 30),
            guidance_scale=kwargs.get("guidance_scale", 2.5),
            seed=kwargs.get("seed", 42),
        )
        
        if api_name in ("/submit_function", "/submit_function_flux"):
            params["show_type"] = kwargs.get("show_type", "result only")
        
        if api_name == "/submit_function_p2p":
            pass  # No show_type, fewer params
        
        result = client.predict(**params, api_name=api_name)
        
        # Result is a dict with 'path' key
        if isinstance(result, dict) and "path" in result:
            with open(result["path"], "rb") as f:
                return f.read()
        elif isinstance(result, (list, tuple)) and len(result) > 0:
            # Some endpoints might return multiple outputs
            for item in result:
                if isinstance(item, dict) and "path" in item:
                    with open(item["path"], "rb") as f:
                        return f.read()
        
        raise RuntimeError(f"Unexpected result format: {type(result)}")
        
    except Exception as e:
        msg = str(e)
        if "ZeroGPU quota" in msg:
            raise RuntimeError(f"CatVTON ZeroGPU quota exceeded: {msg}")
        raise RuntimeError(f"CatVTON error: {msg}")
    finally:
        try:
            os.unlink(p_tmp.name)
            os.unlink(c_tmp.name)
        except:
            pass
