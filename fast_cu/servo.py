"""Universal Closed-Loop System-0 engine for fast-cu (0 VRAM, ~60-144 Hz).

Implements:
- CausalCorrelator: per-app EMA of visual input->pixel response latency.
- Optical flow estimation using OpenCV DISOpticalFlow (PRESET_ULTRAFAST).
- servo_drag: closed-loop drag with live auto-gain and stuck detection.
- servo_scroll_to: closed-loop scrolling until text/visual change appears or end-of-scroll.
- servo_hold_until: high-rate key/mouse hold that releases immediately on ROI change/stall.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from . import vision
from .quiet import quietly


class CausalCorrelator:
    """Tracks per-app visual response latency (input_ts -> first visible pixel change)."""

    def __init__(self, default_ms: float = 45.0, alpha: float = 0.25) -> None:
        self._lock = threading.Lock()
        self._ema: dict[str, float] = {}
        self._samples: dict[str, int] = {}
        self._default_ms = float(default_ms)
        self._alpha = max(0.05, min(0.95, float(alpha)))

    def record(self, app_id: str, latency_ms: float) -> float:
        key = (app_id or "default").strip().lower()
        val = max(1.0, min(2000.0, float(latency_ms)))
        with self._lock:
            prev = self._ema.get(key)
            if prev is None:
                self._ema[key] = val
            else:
                self._ema[key] = (1.0 - self._alpha) * prev + self._alpha * val
            self._samples[key] = self._samples.get(key, 0) + 1
            return self._ema[key]

    def estimate_ms(self, app_id: str) -> float:
        key = (app_id or "default").strip().lower()
        with self._lock:
            return round(self._ema.get(key, self._default_ms), 1)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: {"ema_ms": round(v, 1), "samples": self._samples.get(k, 0)} for k, v in self._ema.items()}


def _to_gray_proxy(img: np.ndarray, max_dim: int = 240) -> tuple[np.ndarray, float]:
    """Convert an RGB crop to a compact grayscale image for fast DIS optical flow."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    scale = 1.0
    if max(h, w) > max_dim and max_dim > 0:
        scale = max_dim / float(max(h, w))
        gray = cv2.resize(gray, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray, dtype=np.uint8), scale


_FLOW_TLS = threading.local()


def _get_dis_flow() -> Any:
    dis = getattr(_FLOW_TLS, "dis", None)
    if dis is None:
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        _FLOW_TLS.dis = dis
    return dis


def estimate_flow_gray(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    scale: float = 1.0,
    mask_hud: bool = False,
) -> tuple[float, float, float]:
    """Return robust median optical flow (dx, dy, mag) from two grayscale proxies."""
    if prev_gray.shape != curr_gray.shape or prev_gray.size == 0:
        return 0.0, 0.0, 0.0
    gh, gw = prev_gray.shape[:2]
    if gh < 8 or gw < 8:
        return 0.0, 0.0, 0.0
    flow = _get_dis_flow().calc(prev_gray, curr_gray, None)
    inv = (1.0 / scale) if scale > 0 else 1.0
    fx = flow[:, :, 0] * inv
    fy = flow[:, :, 1] * inv
    if mask_hud and gh >= 24 and gw >= 24:
        mask = np.zeros((gh, gw), dtype=bool)
        by, bx = max(1, gh // 10), max(1, gw // 10)
        mask[by : gh - by, bx : gw - bx] = True
        cy, cx = gh // 2, gw // 2
        cr = max(2, min(gh, gw) // 16)
        mask[max(0, cy - cr) : min(gh, cy + cr), max(0, cx - cr) : min(gw, cx + cr)] = False
        if np.any(mask):
            dx = float(np.median(fx[mask]))
            dy = float(np.median(fy[mask]))
            return dx, dy, float(np.hypot(dx, dy))
    dx = float(np.median(fx))
    dy = float(np.median(fy))
    mag = float(np.hypot(dx, dy))
    return dx, dy, mag


def estimate_flow_vector(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    max_dim: int = 240,
    mask_hud: bool = False,
) -> tuple[float, float, float]:
    """Return robust median optical flow (dx, dy, mag) using DIS ultrafast.

    When mask_hud=True, excludes the outer 10% HUD border and center crosshair zone
    so static overlays/crosshairs do not bias the median flow estimator.
    """
    if prev_rgb.shape != curr_rgb.shape or prev_rgb.size == 0:
        return 0.0, 0.0, 0.0
    g0, s = _to_gray_proxy(prev_rgb, max_dim=max_dim)
    g1, _ = _to_gray_proxy(curr_rgb, max_dim=max_dim)
    return estimate_flow_gray(g0, g1, scale=s, mask_hud=mask_hud)


def _grab_roi(capture: Any, roi: list[int] | None = None) -> tuple[np.ndarray | None, int]:
    """Grab either zero-conv ROI crop or full RGB image along with frame seq."""
    fr = capture.get_latest()
    if fr is None:
        return None, -1
    if roi and len(roi) == 4 and hasattr(fr, "crop_rgb"):
        return fr.crop_rgb(roi), int(fr.seq)
    return fr.image, int(fr.seq)


def _grab_flow_gray(
    capture: Any, roi: list[int] | None = None, stride: int = 4, max_dim: int = 320
) -> tuple[np.ndarray | None, int, float]:
    """Grab a zero-conv strided grayscale proxy directly from CachedFrame (no full BGRx->RGB copy)."""
    fr = capture.get_latest()
    if fr is None:
        return None, -1, 1.0
    if hasattr(fr, "proxy_gray"):
        eff_w = int(roi[2]) if (roi and len(roi) == 4) else int(getattr(fr, "width", 0) or 0)
        eff_h = int(roi[3]) if (roi and len(roi) == 4) else int(getattr(fr, "height", 0) or 0)
        eff_max = max(eff_w, eff_h)
        if eff_max > 0 and max_dim > 0:
            eff_stride = max(1, min(16, int(round(eff_max / float(max_dim)))))
        else:
            eff_stride = int(stride)
        return fr.proxy_gray(roi=roi, stride=eff_stride), int(fr.seq), 1.0 / float(eff_stride)
    img, seq = _grab_roi(capture, roi)
    if img is None:
        return None, -1, 1.0
    gray, s = _to_gray_proxy(img, max_dim=max_dim)
    return gray, seq, s


def servo_drag(
    capture: Any,
    uinput: Any,
    *,
    dx: int = 0,
    dy: int = 0,
    button: str = "left",
    roi: list[int] | None = None,
    steps: int = 8,
    min_flow_px: float = 0.75,
    max_stuck: int = 3,
    settle_ms: float = 18.0,
    mask_hud: bool = False,
    target_flow_x: float | None = None,
    target_flow_y: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    correlator: CausalCorrelator | None = None,
    app_id: str = "",
) -> dict[str, Any]:
    """Closed-loop pulse-and-wait drag with dead-time compensation, median flow auto-gain, and stuck detection.

    If target_flow_x/target_flow_y are set, stops once cumulative visual flow reaches target.
    Otherwise executes `steps` chunks of (dx, dy) while monitoring visual progress.
    """
    if dx == 0 and dy == 0:
        return {"ok": False, "error": "servo_drag requires non-zero dx or dy"}
    view = _FlowView(capture, roi, mask_hud, min_flow_px)
    if view.previous is None:
        return {"ok": False, "error": "no PipeWire frame cached"}
    wait_ms = max(8.0, float(settle_ms))
    if correlator is not None:
        # Dead-time compensation: wait at least 0.9x estimated app latency (capped) before sending next delta
        wait_ms = max(wait_ms, min(200.0, correlator.estimate_ms(app_id) * 0.9))

    n_steps, stuck_limit = max(1, min(60, int(steps))), max(1, int(max_stuck))
    stop = cancel_check if callable(cancel_check) else lambda: False
    flow_x = flow_y = 0.0
    gain, stuck, ran = 1.0, 0, 0
    is_measured = target_met = cancelled = False
    t0 = time.monotonic()
    # Press and hold via relative mouse device
    if not uinput._ensure_rel_open():
        return {"ok": False, "error": uinput._error or "relative uinput unavailable"}
    e = uinput._ecodes
    btn_code = getattr(e, {"left": "BTN_LEFT", "right": "BTN_RIGHT", "middle": "BTN_MIDDLE"}.get(button.lower(), "BTN_LEFT"))
    try:
        uinput._rel_ui.write(e.EV_KEY, btn_code, 1)
        uinput._held_rel_btns.add(btn_code)
        uinput._rel_ui.syn()
        time.sleep(0.008)
        while ran < n_steps and stuck < stuck_limit and not target_met:
            if stop():
                cancelled = True
                break
            sent_at = time.monotonic()
            uinput._rel_ui.write(e.EV_REL, e.REL_X, _scaled_step(dx, n_steps, gain))
            uinput._rel_ui.write(e.EV_REL, e.REL_Y, _scaled_step(dy, n_steps, gain))
            uinput._rel_ui.syn()
            ran += 1
            flow = view.wait_for_motion(sent_at + wait_ms / 1000.0, stop)
            if view.is_stopped:
                cancelled = True
                break
            if flow is not None and flow.seen_at and not is_measured and correlator is not None:
                correlator.record(app_id, (flow.seen_at - sent_at) * 1000.0)
                is_measured = True
            has_moved = flow is not None and flow.size >= min_flow_px
            stuck = 0 if has_moved else stuck + 1
            if flow is not None:
                flow_x, flow_y = flow_x + flow.x, flow_y + flow.y
                gain = _next_gain(gain, flow.size, has_moved)
            target_met = _has_reached(flow_x, target_flow_x) or _has_reached(flow_y, target_flow_y)
    finally:
        with quietly("release the mouse button"):
            uinput._rel_ui.write(e.EV_KEY, btn_code, 0)
            uinput._rel_ui.syn()
        uinput._held_rel_btns.discard(btn_code)
        uinput.last_click_ts = time.monotonic()

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if cancelled:
        return {"ok": False, "paused": True, "cancelled": True, "steps": ran, "elapsed_ms": elapsed_ms}
    is_stuck = stuck >= stuck_limit
    has_target = target_flow_x is not None or target_flow_y is not None
    return {
        "ok": not (is_stuck and has_target and not target_met),
        "steps": ran,
        "flow_px": [round(flow_x, 1), round(flow_y, 1)],
        "final_gain": round(gain, 2),
        "stuck": is_stuck,
        "elapsed_ms": elapsed_ms,
        "method": "servo_drag",
    }


@dataclass
class _Flow:
    """How far the picture moved."""

    x: float
    y: float
    size: float
    seen_at: float = 0.0  # when it had moved far enough, 0 if it never did


class _FlowView:
    """The part of the screen that a drag moves."""

    def __init__(self, capture: Any, roi: list[int] | None, mask_hud: bool, min_flow_px: float) -> None:
        self._capture, self._roi, self._mask_hud, self._min_flow_px = capture, roi, mask_hud, min_flow_px
        self.previous, self._seq, _ = _grab_flow_gray(capture, roi)
        self.is_stopped = False

    def wait_for_motion(self, deadline: float, stop: Callable[[], bool]) -> _Flow | None:
        """Look at new pictures until one has moved far enough or the time is over. None without a new picture, or when stopped."""
        assert self.previous is not None
        best, best_view, seq = None, (self.previous, self._seq), self._seq
        while time.monotonic() < deadline:
            if stop():
                self.is_stopped = True
                return None
            now, now_seq, scale = _grab_flow_gray(self._capture, self._roi)
            if now is not None and now_seq != seq:
                seen_at, seq = time.monotonic(), now_seq
                x, y, size = estimate_flow_gray(self.previous, now, scale=scale, mask_hud=self._mask_hud)
                is_enough = size >= self._min_flow_px
                if best is None or size >= best.size:
                    best, best_view = _Flow(x, y, size, seen_at if is_enough else 0.0), (now, now_seq)
                if is_enough:
                    break
            time.sleep(0.004)
        self.previous, self._seq = best_view
        return best


def _scaled_step(total: int, steps: int, gain: float) -> int:
    """One of `steps` parts of a movement, at least one pixel."""
    return int(round(total / steps * gain)) or (total > 0) - (total < 0)


def _next_gain(gain: float, moved: float, has_moved: bool) -> float:
    if not has_moved:
        return min(2.5, gain * 1.15)  # conservative clamp (+15% max) to avoid overshoot on dead-time systems
    if moved < 3.0:
        return min(2.5, gain * 1.12)
    return max(0.35, gain * 0.85) if moved > 40.0 else gain


def _has_reached(flow: float, target: float | None) -> bool:
    return target is not None and (flow >= target if target >= 0 else flow <= target)


def _wait_still(
    capture: Any, roi: list[int] | None, img: np.ndarray, cancelled: Callable[[], bool], still_s: float = 0.08, max_s: float = 0.8
) -> np.ndarray:
    """The picture once smooth scrolling has stopped (or after max_s); `img` itself if nothing moved."""
    last, seq = img, -1
    since = t0 = time.monotonic()
    while (now := time.monotonic()) - since < still_s and now - t0 < max_s and not cancelled():
        curr, cs = _grab_roi(capture, roi)
        if curr is not None and cs != seq:
            seq = cs
            if not vision.same_pixels(last, curr):
                last, since = curr, now
        time.sleep(0.01)
    return last


def servo_scroll_to(
    capture: Any,
    uinput: Any,
    *,
    find_text_fn: Callable[..., list[Any]],
    text: str,
    direction: str = "down",
    step_notches: int = 3,
    max_scrolls: int = 12,
    roi: list[int] | None = None,
    lang: str = "auto",
    min_score: float = 0.65,
    settle_ms: float = 250.0,  # only spent in full at the end of the page
    min_diff_ratio: float = 0.001,
    cancel_check: Callable[[], bool] | None = None,
    correlator: CausalCorrelator | None = None,
    app_id: str = "",
) -> dict[str, Any]:
    """Scroll until `text` appears in ROI (via fast local OCR) or the viewport stops changing."""
    query = str(text or "").strip()
    if not query:
        return {"ok": False, "error": "servo_scroll_to requires 'text'"}
    dy = -abs(max(1, int(step_notches))) if str(direction).lower() == "down" else abs(max(1, int(step_notches)))
    t0 = time.monotonic()
    first_latency_recorded = False

    for i in range(max(1, int(max_scrolls)) + 1):
        if callable(cancel_check) and cancel_check():
            return {"ok": False, "paused": True, "cancelled": True, "scrolls": i}
        img, seq_before = _grab_roi(capture, roi)
        if img is None:
            return {"ok": False, "error": "no PipeWire frame cached"}
        if i > 0:  # search only once smooth scrolling has stopped: text seen on the way may not be there any more
            img = _wait_still(capture, roi, img, cancel_check if callable(cancel_check) else lambda: False)
        hits = find_text_fn(img, query, lang=lang, min_score=min_score, roi=None)
        if hits:
            best = hits[0]
            ox, oy = (max(0, int(roi[0])), max(0, int(roi[1]))) if roi and len(roi) == 4 else (0, 0)
            return {
                "ok": True,
                "found": True,
                "scrolls": i,
                "match": {
                    "text": best.text,
                    "score": round(best.score, 3),
                    "cx": best.center[0] + ox,
                    "cy": best.center[1] + oy,
                },
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "method": "servo_scroll_to",
            }
        if i >= max_scrolls:
            break
        t_in = time.monotonic()
        sres = uinput.scroll(dy=dy, dx=0)
        if isinstance(sres, dict) and not sres.get("ok"):
            return sres
        deadline = t_in + max(0.03, float(settle_ms) / 1000.0)
        changed = False
        while time.monotonic() < deadline:
            if callable(cancel_check) and cancel_check():
                return {"ok": False, "paused": True, "cancelled": True, "scrolls": i + 1}
            ci, cs = _grab_roi(capture, roi)
            if ci is not None and cs != seq_before:
                seq_before = cs
                if vision.compute_frame_diff_ratio(img, ci) >= min_diff_ratio:
                    changed = True
                    if not first_latency_recorded and correlator is not None:
                        correlator.record(app_id, (time.monotonic() - t_in) * 1000.0)
                        first_latency_recorded = True
                    break
            time.sleep(0.01)
        if not changed:
            return {
                "ok": False,
                "found": False,
                "end_reached": True,
                "scrolls": i + 1,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": f"reached end of scroll before finding '{query}'",
                "method": "servo_scroll_to",
            }

    return {
        "ok": False,
        "found": False,
        "scrolls": max_scrolls,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "error": f"'{query}' not found after {max_scrolls} scrolls",
        "method": "servo_scroll_to",
    }


def servo_hold_until(
    capture: Any,
    uinput: Any,
    *,
    combo: str,
    max_ms: int = 1200,
    min_diff_ratio: float = 0.01,
    mode: str = "diff",
    min_flow_px: float = 2.0,
    mask_hud: bool = True,
    roi: list[int] | None = None,
    poll_ms: float = 8.0,
    cancel_check: Callable[[], bool] | None = None,
    correlator: CausalCorrelator | None = None,
    app_id: str = "",
) -> dict[str, Any]:
    """Hold a key chord and release immediately on ROI diff or median optical-flow threshold.

    mode="diff": fast pixel-diff ratio trigger (best for static UIs).
    mode="flow": rain/particle-resistant DIS median optical flow trigger (best for 3D/games).
    """
    use_flow = str(mode or "diff").strip().lower() == "flow"
    if use_flow:
        base_img, base_seq, flow_scale = _grab_flow_gray(capture, roi)
    else:
        base_img, base_seq = _grab_roi(capture, roi)
        flow_scale = 1.0
    if base_img is None:
        return {"ok": False, "error": "no PipeWire frame cached"}
    down = uinput.key_down(combo)
    if not down.get("ok"):
        return down
    t0 = time.monotonic()
    deadline = t0 + max(0.02, min(10.0, float(max_ms) / 1000.0))
    poll_s = max(0.004, min(0.05, float(poll_ms) / 1000.0))
    triggered = False
    cancelled = False
    diff_val = 0.0
    cum_fx, cum_fy = 0.0, 0.0
    prev_img, prev_seq = base_img, base_seq
    try:
        while time.monotonic() < deadline:
            if callable(cancel_check) and cancel_check():
                cancelled = True
                break
            if use_flow:
                curr_img, curr_seq, curr_scale = _grab_flow_gray(capture, roi)
            else:
                curr_img, curr_seq = _grab_roi(capture, roi)
                curr_scale = 1.0
            if curr_img is not None and curr_seq != prev_seq:
                if use_flow:
                    fx, fy, mag = estimate_flow_gray(prev_img, curr_img, scale=curr_scale or flow_scale, mask_hud=mask_hud)
                    prev_seq = curr_seq
                    if mag >= 0.4:  # ignore sub-pixel rain/particle drift bias; keep prev_img so slow real motion accumulates
                        cum_fx += fx
                        cum_fy += fy
                        prev_img = curr_img
                    if float(np.hypot(cum_fx, cum_fy)) >= float(min_flow_px) or mag >= float(min_flow_px):
                        triggered = True
                        break
                else:
                    prev_seq = curr_seq
                    diff_val = vision.compute_frame_diff_ratio(base_img, curr_img)
                    if diff_val >= min_diff_ratio:
                        triggered = True
                        break
            time.sleep(poll_s)
    finally:
        uinput.key_up(combo)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if cancelled:
        return {"ok": False, "paused": True, "cancelled": True, "combo": combo, "elapsed_ms": elapsed_ms}
    out: dict[str, Any] = {
        "ok": True,
        "combo": combo,
        "mode": "flow" if use_flow else "diff",
        "triggered": triggered,
        "elapsed_ms": elapsed_ms,
        "method": "servo_hold_until",
    }
    if use_flow:
        out["flow_px"] = [round(cum_fx, 1), round(cum_fy, 1)]
    else:
        out["diff_ratio"] = round(diff_val, 5)
    return out
