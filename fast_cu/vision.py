"""Vision utilities: wait-until-settled, dirty-rect ROI diffing, Set-of-Mark overlays, JPEG encoding."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass
class Mark:
    id: int
    x: int
    y: int
    w: int
    h: int
    label: str = ""
    role: str = ""

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "cx": self.center[0],
            "cy": self.center[1],
            "box": [self.x, self.y, self.w, self.h],
            "role": self.role,
            "label": self.label[:60],
        }


def count_changed_pixels(a: np.ndarray, b: np.ndarray, pixel_threshold: int = 12) -> int:
    """Pixels where any channel differs by more than pixel_threshold."""
    diff = cv2.absdiff(a, b)
    if diff.ndim != 3 or diff.shape[2] not in (3, 4):
        return int(np.count_nonzero(diff.reshape(*diff.shape[:2], -1).max(axis=2) > pixel_threshold))
    same = cv2.inRange(diff, (0,) * diff.shape[2], (int(pixel_threshold),) * diff.shape[2])
    return int(same.size - cv2.countNonZero(same))


def compute_frame_diff_ratio(a: np.ndarray, b: np.ndarray, pixel_threshold: int = 12) -> float:
    """Return fraction [0, 1] of pixels that changed by more than pixel_threshold.

    Uses a 4x strided fast path for large frames to avoid full-res int16 allocations.
    """
    if a is b:
        return 0.0
    if a.shape != b.shape:
        return 1.0
    h, w = a.shape[:2]
    if h >= 600 and w >= 600:
        a, b = a[::4, ::4], b[::4, ::4]
    if a.size == 0:
        return 0.0
    return count_changed_pixels(a, b, pixel_threshold) / float(a.shape[0] * a.shape[1])


def same_pixels(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact comparison. The two functions around this one skip small changes, such as one digit in thin text."""
    if a is b:
        return True
    if a.shape == b.shape and a.ndim == 3 and a.shape[2] == 4 and a.strides[2] == b.strides[2] == 1:
        a, b = a.view(np.uint32), b.view(np.uint32)  # whole pixels at once
    return np.array_equal(a, b)


def changed_rect(prev: np.ndarray, curr: np.ndarray, pad: int = 18) -> Optional[Rect]:
    """Bounding box of every changed pixel, however small the change; None only if the frames are identical."""
    h, w = curr.shape[:2]
    if prev.shape != curr.shape:
        return Rect(0, 0, w, h)
    diff = cv2.absdiff(prev, curr).reshape(h, -1)
    ys = np.flatnonzero(cv2.reduce(diff, 1, cv2.REDUCE_MAX))
    if ys.size == 0:
        return None
    xs = np.flatnonzero(cv2.reduce(diff, 0, cv2.REDUCE_MAX)) // curr.shape[2]
    x0, y0 = max(0, int(xs[0]) - pad), max(0, int(ys[0]) - pad)
    x1, y1 = min(w, int(xs[-1]) + pad + 1), min(h, int(ys[-1]) + pad + 1)
    return Rect(x0, y0, x1 - x0, y1 - y0)


def compute_dirty_rect(
    prev: np.ndarray,
    curr: np.ndarray,
    pixel_threshold: int = 15,
    pad: int = 24,
    min_area: int = 64,
) -> Optional[Rect]:
    """Compute minimal bounding box of changed region between two RGB frames.

    Returns None if frames are effectively identical.
    """
    if prev is curr:
        return None
    if prev.shape != curr.shape:
        h, w = curr.shape[:2]
        return Rect(0, 0, w, h)

    h, w = curr.shape[:2]
    # Fast path for large frames: strided 4x proxy diff before full-res bbox refinement
    if h >= 600 and w >= 600:
        s = 4
        p_small = prev[::s, ::s]
        c_small = curr[::s, ::s]
        diff_s = cv2.absdiff(p_small, c_small)
        gray_s = cv2.cvtColor(diff_s, cv2.COLOR_RGB2GRAY)
        ys_s, xs_s = np.where(gray_s > pixel_threshold)
        if xs_s.size == 0 or ys_s.size == 0:
            return None
        rx0 = max(0, int(xs_s.min()) * s - s * 2)
        ry0 = max(0, int(ys_s.min()) * s - s * 2)
        rx1 = min(w, (int(xs_s.max()) + 1) * s + s * 2)
        ry1 = min(h, (int(ys_s.max()) + 1) * s + s * 2)
        diff = cv2.absdiff(prev[ry0:ry1, rx0:rx1], curr[ry0:ry1, rx0:rx1])
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, pixel_threshold, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        ys, xs = np.where(mask > 0)
        if xs.size == 0 or ys.size == 0:
            return None
        x0, x1 = rx0 + int(xs.min()), rx0 + int(xs.max())
        y0, y1 = ry0 + int(ys.min()), ry0 + int(ys.max())
    else:
        diff = cv2.absdiff(prev, curr)
        gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, pixel_threshold, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        ys, xs = np.where(mask > 0)
        if xs.size == 0 or ys.size == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())

    if (x1 - x0 + 1) * (y1 - y0 + 1) < min_area:
        return None

    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad + 1)
    y1 = min(h, y1 + pad + 1)
    return Rect(x0, y0, x1 - x0, y1 - y0)


def roi_edges(width: int, height: int, roi: list | tuple) -> tuple[int, int, int, int]:
    """The part of [x, y, w, h] inside the picture as (left, top, right, bottom), at least one pixel."""
    x, y, w, h = (int(v) for v in roi)
    left, top = max(0, min(width - 1, x)), max(0, min(height - 1, y))
    return left, top, max(left + 1, min(width, x + w)), max(top + 1, min(height, y + h))


def clamp_roi(shape: tuple[int, ...], roi: Optional[list | tuple]) -> Optional[Rect]:
    """Clamp an [x, y, w, h] ROI to frame bounds; return None if missing or invalid/empty."""
    if not roi or len(roi) != 4 or len(shape) < 2:
        return None
    fh, fw = int(shape[0]), int(shape[1])
    if fw <= 0 or fh <= 0:
        return None
    rx, ry, rw, rh = [int(v) for v in roi]
    x0 = max(0, min(fw, rx))
    y0 = max(0, min(fh, ry))
    x1 = max(0, min(fw, rx + max(0, rw)))
    y1 = max(0, min(fh, ry + max(0, rh)))
    if x1 <= x0 or y1 <= y0:
        return None
    return Rect(x0, y0, x1 - x0, y1 - y0)


def crop_rect(image: np.ndarray, rect: Rect) -> np.ndarray:
    return np.ascontiguousarray(image[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w])


def wait_until_settled(
    get_frame: Callable[[], Optional[np.ndarray]],
    baseline: Optional[np.ndarray] = None,
    stable_ms: int = 100,
    timeout_ms: int = 1200,
    poll_ms: int = 25,
    diff_threshold: float = 0.002,
    is_busy: Optional[Callable[[], bool]] = None,
) -> dict:
    """Wait until KDE animations / app loading settle without touching desktop settings.

    Returns dict with settled flag, elapsed_ms, frames_seen, changed_from_baseline, and frame.
    """
    start = time.monotonic()
    deadline = start + max(0.05, timeout_ms / 1000.0)
    stable_since: Optional[float] = None
    last_frame = get_frame()
    changed_from_baseline = False
    frames_seen = 1 if last_frame is not None else 0

    while time.monotonic() < deadline:
        time.sleep(max(0.01, poll_ms / 1000.0))
        curr = get_frame()
        if curr is None:
            continue
        frames_seen += 1

        if baseline is not None and not changed_from_baseline:
            if compute_frame_diff_ratio(baseline, curr) > diff_threshold:
                changed_from_baseline = True

        busy_now = bool(is_busy()) if is_busy else False
        if last_frame is not None and not busy_now:
            ratio = compute_frame_diff_ratio(last_frame, curr)
            if ratio <= diff_threshold:
                now = time.monotonic()
                if stable_since is None:
                    stable_since = now
                elif (now - stable_since) * 1000.0 >= stable_ms:
                    return {
                        "settled": True,
                        "elapsed_ms": round((now - start) * 1000.0, 1),
                        "frames_seen": frames_seen,
                        "changed": changed_from_baseline,
                        "frame": curr,
                    }
            else:
                stable_since = None
        else:
            stable_since = None
        last_frame = curr

    return {
        "settled": False,
        "elapsed_ms": round((time.monotonic() - start) * 1000.0, 1),
        "frames_seen": frames_seen,
        "changed": changed_from_baseline,
        "frame": last_frame,
    }


def render_coord_grid(
    image: np.ndarray,
    offset: Tuple[int, int] = (0, 0),
    step: int = 100,
) -> np.ndarray:
    """Draw a subtle coordinate grid labeled in absolute screen pixels for zero-guess ROI clicks."""
    ox, oy = offset
    h, w = image.shape[:2]
    pil = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    step = max(25, int(step))

    first_x = ((ox + step - 1) // step) * step
    for ax in range(first_x, ox + w, step):
        lx = ax - ox
        draw.line([(lx, 0), (lx, h)], fill=(0, 220, 255, 75), width=1)
        draw.text((lx + 2, 2), str(ax), fill=(0, 240, 255, 200))

    first_y = ((oy + step - 1) // step) * step
    for ay in range(first_y, oy + h, step):
        ly = ay - oy
        draw.line([(0, ly), (w, ly)], fill=(0, 220, 255, 75), width=1)
        draw.text((2, ly + 2), str(ay), fill=(0, 240, 255, 200))

    composited = Image.alpha_composite(pil, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


def render_som_overlay(
    image: np.ndarray,
    marks: Iterable[Mark],
    offset: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, list[dict]]:
    """Render compact numbered Set-of-Mark badges onto an RGB image copy."""
    ox, oy = offset
    h, w = image.shape[:2]
    pil = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(pil)
    rendered: list[dict] = []

    for m in marks:
        x0 = m.x - ox
        y0 = m.y - oy
        x1 = x0 + m.w
        y1 = y0 + m.h
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        x0_c = max(0, x0)
        y0_c = max(0, y0)
        x1_c = min(w - 1, x1)
        y1_c = min(h - 1, y1)
        draw.rectangle([x0_c, y0_c, x1_c, y1_c], outline=(255, 80, 0), width=2)
        tag = f"#{m.id}"
        tw = max(18, len(tag) * 7 + 4)
        th = 14
        bx0 = x0_c
        by0 = max(0, y0_c - th)
        draw.rectangle([bx0, by0, min(w - 1, bx0 + tw), by0 + th], fill=(255, 80, 0))
        draw.text((bx0 + 2, by0 + 1), tag, fill=(255, 255, 255))
        rendered.append(m.to_dict())

    return np.asarray(pil, dtype=np.uint8), rendered


def encode_jpeg_base64(
    image: np.ndarray,
    quality: int = 70,
    max_width: int = 1280,
    max_height: int = 1280,
) -> dict:
    """Downscale if needed and JPEG-encode an RGB frame to base64."""
    h, w = image.shape[:2]
    scale = 1.0
    if max_width > 0 and w > max_width:
        scale = min(scale, max_width / float(w))
    if max_height > 0 and h > max_height:
        scale = min(scale, max_height / float(h))

    if scale < 0.999:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nw, nh = w, h
        resized = image

    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(20, min(95, int(quality)))],
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    raw = encoded.tobytes()
    return {
        "mime_type": "image/jpeg",
        "data_base64": base64.b64encode(raw).decode("ascii"),
        "bytes": len(raw),
        "width": nw,
        "height": nh,
        "coord_width": w,
        "coord_height": h,
        "scale": round(scale, 4),
    }
