"""Optional local VLM grounding & verification client (e.g. Qwen2.5-VL via Ollama ROCm / LM Studio).

Disabled unless FAST_CU_VLM_URL is set (e.g. http://127.0.0.1:11434/v1).
Uses persistent HTTP keep-alive connections so RX 9070 checks stay ~90-130 ms with 0 cloud tokens.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import threading
import time
import urllib.parse
from typing import Optional

import cv2
import numpy as np

from .vision import compute_frame_diff_ratio, count_changed_pixels, encode_jpeg_base64

_COORD_RE = re.compile(r"\(?\s*(\d{1,4})\s*[,; ]\s*(\d{1,4})\s*\)?")
_YES_RE = re.compile(r"\b(yes|true|ja|wahr)\b", re.IGNORECASE)
_NO_RE = re.compile(r"\b(no|false|nein|falsch)\b", re.IGNORECASE)

_CONN_LOCKS_GUARD = threading.Lock()
_CONN_LOCKS: dict[tuple[str, str, int], threading.Lock] = {}
_CONNS: dict[tuple[str, str, int], http.client.HTTPConnection] = {}
_ENC_LOCK = threading.Lock()
_ENC_CACHE: dict[tuple[int, int, int, int, int, int], tuple[np.ndarray, dict]] = {}
_ENC_CACHE_MAX = 8
_SAME_IMAGE_MAX_PIXELS = 8  # more than this is a new picture: one changed digit is a few dozen pixels


def _snap_dim(val: int, align: int, max_val: int) -> int:
    snapped = max(align, int(round(val / float(align))) * align)
    if max_val >= align:
        snapped = min(snapped, (max_val // align) * align)
    return snapped


def _encode_aligned_cached(
    work: np.ndarray,
    roi: Optional[list[int]],
    max_side: int = 504,
    align: int = 28,
    quality: int = 75,
    use_cache: bool = True,
) -> dict:
    """Resize to 28-px-aligned dimensions and reuse the cached JPEG if at most a few pixels changed."""
    h, w = work.shape[:2]
    roi_key = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])) if roi and len(roi) == 4 else (0, 0, w, h)
    key = (*roi_key, int(max_side), int(align))

    if use_cache:
        with _ENC_LOCK:
            cached = _ENC_CACHE.get(key)
            if cached is not None:
                prev_work, prev_enc = cached
                if prev_work.shape == work.shape and count_changed_pixels(prev_work, work) <= _SAME_IMAGE_MAX_PIXELS:
                    return prev_enc

    scale = 1.0
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / float(max(w, h))
    nw = _snap_dim(max(1, int(round(w * scale))), align, max_side) if align > 1 else max(1, int(round(w * scale)))
    nh = _snap_dim(max(1, int(round(h * scale))), align, max_side) if align > 1 else max(1, int(round(h * scale)))

    if nw != w or nh != h:
        resized = cv2.resize(work, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = work

    enc = encode_jpeg_base64(resized, quality=quality, max_width=nw, max_height=nh)
    enc["coord_width"] = w
    enc["coord_height"] = h
    enc["scale_x"] = round(nw / float(w), 6) if w else 1.0
    enc["scale_y"] = round(nh / float(h), 6) if h else 1.0
    enc["scale"] = round((enc["scale_x"] + enc["scale_y"]) * 0.5, 4)

    if use_cache:
        with _ENC_LOCK:
            if len(_ENC_CACHE) >= _ENC_CACHE_MAX and key not in _ENC_CACHE:
                _ENC_CACHE.pop(next(iter(_ENC_CACHE)))
            _ENC_CACHE[key] = (work.copy(), enc)
    return enc


def vlm_configured() -> bool:
    return bool(os.environ.get("FAST_CU_VLM_URL", "").strip())


def vlm_status() -> dict:
    info = {
        "configured": vlm_configured(),
        "url": os.environ.get("FAST_CU_VLM_URL", ""),
        "model": os.environ.get("FAST_CU_VLM_MODEL", "auto"),
    }
    fast_url = os.environ.get("FAST_CU_VLM_FAST_URL", "").strip()
    if fast_url:
        info["fast_url"] = fast_url
        info["fast_model"] = os.environ.get("FAST_CU_VLM_FAST_MODEL", "auto")
    return info


def _crop_roi(image: np.ndarray, roi: Optional[list[int]]) -> tuple[np.ndarray, int, int]:
    if not roi or len(roi) != 4:
        return image, 0, 0
    rx, ry, rw, rh = [int(v) for v in roi]
    ih, iw = image.shape[:2]
    x0 = max(0, min(iw - 1, rx))
    y0 = max(0, min(ih - 1, ry))
    x1 = max(x0 + 1, min(iw, x0 + max(1, rw)))
    y1 = max(y0 + 1, min(ih, y0 + max(1, rh)))
    return image[y0:y1, x0:x1], x0, y0


def _post_chat(base_url: str, payload: dict, timeout_s: float = 8.0) -> tuple[dict, float]:
    """POST /chat/completions reusing a thread-safe HTTP keep-alive connection."""
    parsed = urllib.parse.urlparse(base_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = f"{parsed.path.rstrip('/')}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    key = (scheme, host, port)

    t0 = time.monotonic()
    with _CONN_LOCKS_GUARD:
        lock = _CONN_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CONN_LOCKS[key] = lock
    with lock:
        last_exc: Optional[Exception] = None
        for _attempt in range(2):
            conn = _CONNS.get(key)
            if conn is None:
                cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
                conn = cls(host, port, timeout=timeout_s)
                _CONNS[key] = conn
            else:
                conn.timeout = timeout_s
                if getattr(conn, "sock", None) is not None:
                    try:
                        conn.sock.settimeout(timeout_s)
                    except OSError:
                        pass
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                if resp.status >= 400:
                    err = RuntimeError(f"VLM HTTP {resp.status}: {raw[:200]}")
                    if 400 <= resp.status < 500:
                        # Client error (bad model/payload): retrying won't help.
                        try:
                            conn.close()
                        except Exception:
                            pass
                        _CONNS.pop(key, None)
                        raise err
                    if resp.status == 503 and _attempt == 0:
                        time.sleep(0.08)
                    raise err
                return json.loads(raw), round((time.monotonic() - t0) * 1000.0, 1)
            except RuntimeError as exc:
                if "VLM HTTP 4" in str(exc):
                    raise
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                _CONNS.pop(key, None)
            except Exception as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                _CONNS.pop(key, None)
                if isinstance(exc, TimeoutError):
                    break  # the caller's time is used up; the retry is for connections the server closed meanwhile
        raise last_exc or RuntimeError("VLM request failed")


def _make_payload(
    model: str,
    prompt: str,
    data_b64: str,
    max_tokens: int,
    logprobs: bool = False,
    top_logprobs: int = 0,
) -> dict:
    payload: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs > 0:
            payload["top_logprobs"] = int(top_logprobs)
    backend = os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower()
    if backend == "llama":
        # Direct llama-server optimization: reuse KV/prefix cache across checks on the same frame.
        payload["cache_prompt"] = True
        if int(max_tokens) <= 4:
            payload["n_predict"] = int(max_tokens)
    elif backend == "ollama" or not backend:
        # Keep the model resident in VRAM on Ollama and avoid re-loading between checks.
        payload["keep_alive"] = -1
    return payload


def _extract_p_yes(choice: dict, temperature: Optional[float] = None) -> Optional[float]:
    """Extract normalized P(YES) in [0, 1] from OpenAI/llama-server top_logprobs with temperature scaling."""
    lp_root = choice.get("logprobs")
    if not isinstance(lp_root, dict):
        return None
    content = lp_root.get("content")
    if not isinstance(content, list) or not content:
        return None
    top = content[0].get("top_logprobs")
    if not isinstance(top, list) or not top:
        return None
    if temperature is None:
        try:
            temperature = float(os.environ.get("FAST_CU_VLM_LOGPROB_TEMP", "1.0"))
        except ValueError:
            temperature = 1.0
    temp = max(0.1, min(10.0, float(temperature)))
    p_yes = 0.0
    p_no = 0.0
    for item in top:
        tok = str(item.get("token", "")).replace("\u2581", " ").strip().lower()
        lp = item.get("logprob")
        if lp is None:
            continue
        try:
            prob = math.exp(float(lp) / temp)
        except (TypeError, ValueError, OverflowError):
            continue
        if tok in ("yes", "y", "true", "ja"):
            p_yes += prob
        elif tok in ("no", "n", "false", "nein"):
            p_no += prob
    total = p_yes + p_no
    if total <= 1e-6:
        return None
    return round(p_yes / total, 4)


def ground_with_local_vlm(
    image: np.ndarray,
    query: str,
    roi: Optional[list[int]] = None,
    normalized_1000: Optional[bool] = None,
    zoom_pass: bool = False,
    timeout_s: float = 8.0,
) -> dict:
    """Ask a local OpenAI-compatible VLM server for (x, y) pixel coords of `query`.

    When `normalized_1000` is None, Qwen3-VL / GUI-Owl models auto-use their native 0..1000 coord space.
    When `zoom_pass=True`, performs a fast 2-pass zoom-in crop around the Pass-1 estimate (<1 ms RAM crop).
    """
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
    if normalized_1000 is None:
        backend = os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower()
        ml = model.lower()
        use_norm1000 = ("qwen3" in ml) or ("gui-owl" in ml) or ("holo" in ml) or (model == "auto" and backend == "llama")
    else:
        use_norm1000 = bool(normalized_1000)

    def _run_pass(sub_img: np.ndarray, sub_roi: Optional[list[int]], ox: int, oy: int) -> dict:
        enc = _encode_aligned_cached(sub_img, sub_roi, max_side=1008, align=28, quality=75)
        w, h = enc["width"], enc["height"]
        scale_x = enc.get("scale_x") or enc["scale"] or 1.0
        scale_y = enc.get("scale_y") or enc["scale"] or 1.0
        if use_norm1000:
            prompt = (
                f"Locate the UI element: '{query}'. "
                "Reply ONLY with the center coordinates normalized to 0-1000 as: x,y"
            )
        else:
            prompt = (
                f"Locate the UI element: '{query}'. Image size is {w}x{h}. "
                "Reply ONLY with the center pixel coordinates as: x,y"
            )
        payload = _make_payload(model, prompt, enc["data_base64"], max_tokens=24)
        data, latency_ms = _post_chat(base_url, payload, timeout_s=timeout_s)
        msg = data["choices"][0]["message"]
        text = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        m = _COORD_RE.search(text)
        if not m:
            return {"ok": False, "error": f"could not parse coords from VLM reply: '{text}'", "latency_ms": latency_ms}
        raw_x, raw_y = int(m.group(1)), int(m.group(2))
        if use_norm1000:
            raw_x = max(0, min(1000, raw_x))
            raw_y = max(0, min(1000, raw_y))
            cx = ox + min(sub_img.shape[1] - 1, max(0, int(round((raw_x / 1000.0) * sub_img.shape[1]))))
            cy = oy + min(sub_img.shape[0] - 1, max(0, int(round((raw_y / 1000.0) * sub_img.shape[0]))))
        else:
            cx = ox + min(sub_img.shape[1] - 1, max(0, int(round(raw_x / scale_x))))
            cy = oy + min(sub_img.shape[0] - 1, max(0, int(round(raw_y / scale_y))))
        return {"ok": True, "cx": cx, "cy": cy, "raw": text, "latency_ms": latency_ms, "method": "local_vlm", "normalized_1000": use_norm1000}

    work, ox, oy = _crop_roi(image, roi)
    try:
        res1 = _run_pass(work, roi, ox, oy)
        if not res1.get("ok") or not zoom_pass:
            return res1
        # Pass 2: 40% crop centered on Pass-1 hit (clamped to original ROI bounds)
        wh, ww = work.shape[:2]
        if ww < 120 or wh < 120:
            return res1
        zw, zh = max(120, int(round(ww * 0.4))), max(120, int(round(wh * 0.4)))
        zx0 = max(ox, min(ox + ww - zw, int(res1["cx"]) - zw // 2))
        zy0 = max(oy, min(oy + wh - zh, int(res1["cy"]) - zh // 2))
        z_roi = [zx0, zy0, zw, zh]
        z_work, zox, zoy = _crop_roi(image, z_roi)
        res2 = _run_pass(z_work, z_roi, zox, zoy)
        if res2.get("ok"):
            res2["zoom_pass"] = True
            res2["zoom_roi"] = z_roi
            res2["latency_ms"] = round(float(res1.get("latency_ms", 0.0)) + float(res2.get("latency_ms", 0.0)), 1)
            res2["method"] = "local_vlm_2pass"
            return res2
        return res1
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def query_local_vlm(
    image: np.ndarray,
    prompt: str,
    roi: Optional[list[int]] = None,
    max_tokens: int = 96,
    timeout_s: float = 12.0,
) -> dict:
    """Ask a local OpenAI-compatible VLM server a general visual verification question."""
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")

    work, _ox, _oy = _crop_roi(image, roi)
    enc = _encode_aligned_cached(work, roi, max_side=1008, align=28, quality=75)
    payload = _make_payload(model, prompt, enc["data_base64"], max_tokens=max_tokens)
    try:
        data, latency_ms = _post_chat(base_url, payload, timeout_s=timeout_s)
        msg = data["choices"][0]["message"]
        text = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        return {"ok": True, "text": text, "model": model, "latency_ms": latency_ms, "method": "local_vlm"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def check_with_local_vlm(
    image: np.ndarray,
    question: str,
    roi: Optional[list[int]] = None,
    max_side: Optional[int] = None,
    timeout_s: float = 4.0,
) -> dict:
    """Binary YES/NO visual predicate via local VLM using 1-token logprobs when supported.

    Supports optional dual-model routing via FAST_CU_VLM_FAST_URL / FAST_CU_VLM_FAST_MODEL
    so fast 4B reflexes stay ~34 ms while cu_goal/cu_plan use a stronger model.
    """
    base_url = (
        os.environ.get("FAST_CU_VLM_FAST_URL", "").strip()
        or os.environ.get("FAST_CU_VLM_URL", "").strip()
    ).rstrip("/")
    if not base_url:
        return {"ok": False, "passed": False, "error": "FAST_CU_VLM_URL is not set"}
    if os.environ.get("FAST_CU_VLM_FAST_URL", "").strip():
        model = os.environ.get("FAST_CU_VLM_FAST_MODEL", "auto")
    else:
        model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
    work, _ox, _oy = _crop_roi(image, roi)
    wh, ww = work.shape[:2]
    eff_max_side = int(max_side) if max_side is not None else (392 if (roi and max(ww, wh) <= 900) else 672)
    enc = _encode_aligned_cached(work, roi, max_side=eff_max_side, align=28, quality=75)
    prompt = f"Answer ONLY YES or NO: {question}"
    payload = _make_payload(model, prompt, enc["data_base64"], max_tokens=1, logprobs=True, top_logprobs=6)
    try:
        data, latency_ms = _post_chat(base_url, payload, timeout_s=timeout_s)
        choice = data["choices"][0]
        msg = choice["message"]
        raw = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        p_yes = _extract_p_yes(choice)
        if p_yes is not None:
            return {
                "ok": True,
                "passed": p_yes >= 0.5,
                "p_yes": p_yes,
                "uncertain": 0.25 <= p_yes <= 0.75,
                "raw": raw,
                "latency_ms": latency_ms,
                "method": "local_vlm_logprobs",
            }
        yes = bool(_YES_RE.search(raw))
        no = bool(_NO_RE.search(raw))
        if yes == no:
            return {
                "ok": False,
                "passed": False,
                "raw": raw,
                "latency_ms": latency_ms,
                "error": f"ambiguous VLM YES/NO reply: '{raw}'",
                "method": "local_vlm",
            }
        return {"ok": True, "passed": yes, "raw": raw, "latency_ms": latency_ms, "method": "local_vlm"}
    except Exception as exc:
        return {"ok": False, "passed": False, "error": str(exc), "method": "local_vlm"}


def build_filmstrip(
    frames: list[np.ndarray],
    roi: Optional[list[int]] = None,
    max_side: int = 1008,
    gap: int = 6,
) -> np.ndarray:
    """Stitch 2-4 RGB frames into a single comparison grid (1x2 for 2 frames, 2x2 for 3-4).

    Lets a single VLM call inspect motion/before-after changes without video token overhead.
    """
    if not frames:
        raise ValueError("build_filmstrip requires at least 1 frame")
    crops = [_crop_roi(f, roi)[0] for f in frames[:4]]
    if len(crops) == 1:
        return crops[0]
    th = max(c.shape[0] for c in crops)
    tw = max(c.shape[1] for c in crops)
    norm = [
        c if (c.shape[0] == th and c.shape[1] == tw) else cv2.resize(c, (tw, th), interpolation=cv2.INTER_AREA)
        for c in crops
    ]
    divider = (255, 220, 40)  # high-contrast amber divider between frames
    if len(norm) == 2:
        canvas = np.full((th, tw * 2 + gap, 3), divider, dtype=np.uint8)
        canvas[:, :tw] = norm[0]
        canvas[:, tw + gap :] = norm[1]
    else:
        while len(norm) < 4:
            norm.append(np.zeros((th, tw, 3), dtype=np.uint8))
        canvas = np.full((th * 2 + gap, tw * 2 + gap, 3), divider, dtype=np.uint8)
        canvas[:th, :tw] = norm[0]
        canvas[:th, tw + gap :] = norm[1]
        canvas[th + gap :, :tw] = norm[2]
        canvas[th + gap :, tw + gap :] = norm[3]
    ch, cw = canvas.shape[:2]
    if max_side > 0 and max(ch, cw) > max_side:
        scale = max_side / float(max(ch, cw))
        canvas = cv2.resize(canvas, (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), interpolation=cv2.INTER_AREA)
    return canvas


def compare_with_local_vlm(
    before: np.ndarray,
    after: np.ndarray,
    question: str,
    roi: Optional[list[int]] = None,
    timeout_s: float = 6.0,
) -> dict:
    """Compare BEFORE (left) and AFTER (right) frames in a single fast YES/NO VLM call."""
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url:
        return {"ok": False, "passed": False, "error": "FAST_CU_VLM_URL is not set"}
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")

    b_crop, _, _ = _crop_roi(before, roi)
    a_crop, _, _ = _crop_roi(after, roi)
    diff_ratio = round(float(compute_frame_diff_ratio(b_crop, a_crop)), 5) if b_crop.shape == a_crop.shape else 1.0
    strip = build_filmstrip([b_crop, a_crop], roi=None, max_side=1008, gap=6)
    enc = _encode_aligned_cached(strip, None, max_side=1008, align=28, quality=75, use_cache=False)
    prompt = (
        "Left half is BEFORE an action, right half is AFTER the action (separated by a yellow line). "
        f"Answer ONLY YES or NO: {question}"
    )
    payload = _make_payload(model, prompt, enc["data_base64"], max_tokens=4)
    try:
        data, latency_ms = _post_chat(base_url, payload, timeout_s=timeout_s)
        msg = data["choices"][0]["message"]
        raw = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
        yes = bool(_YES_RE.search(raw))
        no = bool(_NO_RE.search(raw))
        if yes == no:
            return {
                "ok": False,
                "passed": False,
                "raw": raw,
                "diff_ratio": diff_ratio,
                "latency_ms": latency_ms,
                "error": f"ambiguous VLM compare reply: '{raw}'",
                "method": "local_vlm_compare",
            }
        return {
            "ok": True,
            "passed": yes,
            "raw": raw,
            "diff_ratio": diff_ratio,
            "latency_ms": latency_ms,
            "method": "local_vlm_compare",
        }
    except Exception as exc:
        return {"ok": False, "passed": False, "diff_ratio": diff_ratio, "error": str(exc), "method": "local_vlm_compare"}
