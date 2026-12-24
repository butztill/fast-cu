"""Persistent window-relative UI element cache for fast-cu (human-like 'notes' per app).

Stores normalized coordinates (rx, ry) relative to the target window rect plus an
optional lightweight 3x3 average RGB patch signature so elements stay accurate even
when a window moves across monitors or resizes.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .capture import CACHE_DIR
from .quiet import ignored

DEFAULT_MAP_PATH = CACHE_DIR / "ui_map.json"
_MIN_STABLE_HITS = 2
_DRIFT_TOL_PX = 18
_TEMPLATE_HALF = 8  # 16x16 patch
_TEMPLATE_MIN_STD = 6.0  # skip NCC on flat solid-color swatches


def _patch_rgb_sig(image: np.ndarray, x: int, y: int, half: int = 6) -> list[int] | None:
    """Compute a cursor-robust median RGB signature over a small patch around (x, y)."""
    if image is None or image.ndim != 3:
        return None
    ih, iw = image.shape[:2]
    if iw <= 0 or ih <= 0:
        return None
    x0 = max(0, min(iw - 1, int(x) - half))
    y0 = max(0, min(ih - 1, int(y) - half))
    x1 = max(x0 + 1, min(iw, int(x) + half + 1))
    y1 = max(y0 + 1, min(ih, int(y) + half + 1))
    med = np.median(image[y0:y1, x0:x1, :3], axis=(0, 1))
    return [int(round(float(v))) for v in med]


def _rgb_dist(a: list[int], b: list[int]) -> float:
    return float(max(abs(int(a[i]) - int(b[i])) for i in range(3)))


def _patch_gray(image: np.ndarray, x: int, y: int, half: int = _TEMPLATE_HALF) -> np.ndarray | None:
    """Extract a (2*half)x(2*half) uint8 grayscale patch centered near (x, y)."""
    if image is None or image.ndim != 3:
        return None
    ih, iw = image.shape[:2]
    size = half * 2
    if iw < size or ih < size:
        return None
    x0 = max(0, min(iw - size, int(x) - half))
    y0 = max(0, min(ih - size, int(y) - half))
    crop = image[y0 : y0 + size, x0 : x0 + size, :3]
    gray = np.round(0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]).astype(np.uint8)
    return gray


def _encode_template(gray: np.ndarray) -> str:
    return base64.b64encode(gray.tobytes()).decode("ascii")


def _decode_template(b64: str, size: int = _TEMPLATE_HALF * 2) -> np.ndarray | None:
    try:
        raw = base64.b64decode(b64.encode("ascii"))
        if len(raw) != size * size:
            return None
        return np.frombuffer(raw, dtype=np.uint8).reshape((size, size))
    except Exception:
        ignored("decode the saved picture")
        return None


def _template_score(image: np.ndarray, cx: int, cy: int, ref: np.ndarray, margin: int = 4) -> float | None:
    """Return normalized cross-correlation in [-1, 1] over a small search window, or None if flat."""
    if float(np.std(ref)) < _TEMPLATE_MIN_STD:
        return None
    ih, iw = image.shape[:2]
    th, tw = ref.shape[:2]
    half = th // 2
    x0 = max(0, int(cx) - half - margin)
    y0 = max(0, int(cy) - half - margin)
    x1 = min(iw, int(cx) - half + tw + margin)
    y1 = min(ih, int(cy) - half + th + margin)
    if x1 - x0 < tw or y1 - y0 < th:
        return -1.0
    crop = image[y0:y1, x0:x1, :3]
    gray = np.round(0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]).astype(np.uint8)
    return float(np.max(cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)))


def _norm_context(context: str | None) -> str:
    return " ".join(str(context or "").strip().lower().split())[:120]


def _place_of(entry: dict, win_rect: dict | None, max_size_drift: float | None) -> tuple[int, int, str] | None:
    """Where the element is now: x, y and how that was found. None if the window has another size than back then."""
    if not ("rx" in entry and "ry" in entry and win_rect and int(win_rect.get("w", 0)) > 0 and int(win_rect.get("h", 0)) > 0):
        return int(entry["x"]), int(entry["y"]), "abs"
    width, height = int(win_rect["w"]), int(win_rect["h"])
    old_width, old_height = int(entry.get("win_w", 0)), int(entry.get("win_h", 0))
    if max_size_drift is not None and old_width > 0 and old_height > 0:
        drift = max(abs(width - old_width) / old_width, abs(height - old_height) / old_height)
        if drift > max_size_drift:
            return None
    x = int(round(int(win_rect["x"]) + float(entry["rx"]) * width))
    y = int(round(int(win_rect["y"]) + float(entry["ry"]) * height))
    return x, y, "window_rel"


def _still_looks_right(
    entry: dict, image: np.ndarray | None, x: int, y: int, max_rgb_diff: float | None, min_template_score: float | None
) -> tuple[bool, float | None] | None:
    """Compare the colour and the picture of the element with what was saved: (yes or no, score of the picture).

    None if there was nothing to compare.
    """
    if image is None:
        return None
    result: tuple[bool, float | None] | None = None
    if max_rgb_diff is not None and "rgb" in entry:
        colour = _patch_rgb_sig(image, x, y)
        if colour is None or _rgb_dist(colour, entry["rgb"]) > float(max_rgb_diff):
            return False, None
        result = True, None
    if min_template_score is not None and "tpl" in entry and (saved := _decode_template(entry["tpl"])) is not None:
        score = _template_score(image, x, y, saved)
        if score is not None:
            result = score >= float(min_template_score), round(score, 4)
    return result


class UiMapStore:
    """Thread-safe-enough JSON store mapping (app_id, key) -> relative window position."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_MAP_PATH
        self._data: dict[str, dict[str, dict]] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
        except Exception:
            ignored("read the map of known places")
            self._data = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            ignored("save the map of known places")

    @staticmethod
    def _norm_app(app_id: str) -> str:
        return str(app_id or "global").strip().lower() or "global"

    @staticmethod
    def _norm_key(key: str) -> str:
        return str(key or "").strip().lower()

    def remember(
        self,
        app_id: str,
        key: str,
        x: int,
        y: int,
        win_rect: dict | None = None,
        image: np.ndarray | None = None,
        meta: dict | None = None,
        context: str | None = None,
        force: bool = False,
    ) -> dict:
        """Record an observation; promote to 'stable' once seen consistently at the same spot."""
        app = self._norm_app(app_id)
        k = self._norm_key(key)
        if not k:
            return {"ok": False, "error": "empty ui_map key"}
        prev = self._data.get(app, {}).get(k)
        rx = ry = None
        ww = wh = 0
        if win_rect and int(win_rect.get("w", 0)) > 0 and int(win_rect.get("h", 0)) > 0:
            wx, wy = int(win_rect["x"]), int(win_rect["y"])
            ww, wh = int(win_rect["w"]), int(win_rect["h"])
            rx = round((int(x) - wx) / float(ww), 6)
            ry = round((int(y) - wy) / float(wh), 6)

        hits = 1
        if force:
            hits = _MIN_STABLE_HITS
        elif prev is not None:
            px, py = int(prev.get("x", x)), int(prev.get("y", y))
            if win_rect and "rx" in prev and rx is not None:
                px = int(round(int(win_rect["x"]) + float(prev["rx"]) * ww))
                py = int(round(int(win_rect["y"]) + float(prev["ry"]) * wh))
            dist = ((int(x) - px) ** 2 + (int(y) - py) ** 2) ** 0.5
            if dist <= _DRIFT_TOL_PX:
                hits = int(prev.get("hits", 1)) + 1
            else:
                # Element moved: stay provisional and reset hits
                hits = 1

        entry: dict = {
            "x": int(x),
            "y": int(y),
            "ts": round(time.time(), 2),
            "hits": hits,
            "misses": 0,
            "status": "stable" if hits >= _MIN_STABLE_HITS else "provisional",
        }
        if rx is not None and ry is not None:
            entry["rx"] = rx
            entry["ry"] = ry
            entry["win_w"] = ww
            entry["win_h"] = wh
        if image is not None:
            sig = _patch_rgb_sig(image, int(x), int(y))
            if sig is not None:
                entry["rgb"] = sig
            gray = _patch_gray(image, int(x), int(y))
            if gray is not None and float(np.std(gray)) >= _TEMPLATE_MIN_STD:
                entry["tpl"] = _encode_template(gray)
        norm_ctx = _norm_context(context)
        if norm_ctx:
            entry["context"] = norm_ctx
        if meta:
            entry["meta"] = dict(meta)
        self._data.setdefault(app, {})[k] = entry
        self._save()
        return {"ok": True, "app_id": app, "key": k, **entry}

    def lookup(
        self,
        app_id: str,
        key: str,
        win_rect: dict | None = None,
        image: np.ndarray | None = None,
        max_rgb_diff: float | None = None,
        min_template_score: float | None = None,
        context: str | None = None,
        require_context: bool = False,
        max_size_drift: float = 0.20,
        force: bool = False,
    ) -> dict | None:
        """Return cached coords only once an element proved stable (unless force=True)."""
        app = self._norm_app(app_id)
        k = self._norm_key(key)
        entry = self._data.get(app, {}).get(k)
        if not entry or not (force or entry.get("status") == "stable"):
            return None
        place = _place_of(entry, win_rect, None if force else max_size_drift)
        if place is None:
            return None
        cx, cy, coord_mode = place
        asked, known = _norm_context(context), entry.get("context")
        if require_context and asked and asked != known:
            return None
        context_match = asked == known if asked and known else None

        looks_right = _still_looks_right(entry, image, cx, cy, max_rgb_diff, min_template_score)
        if looks_right is None:
            verified, template_score = None, None
        else:
            verified, template_score = looks_right
            entry["misses"] = 0 if verified else int(entry.get("misses", 0)) + 1
            if not verified:
                if entry["misses"] >= 2:
                    self._data.get(app, {}).pop(k, None)
                self._save()
                return None
        out = {
            "ok": True,
            "app_id": app,
            "key": k,
            "cx": cx,
            "cy": cy,
            "coord_mode": coord_mode,
            "verified": verified,
            "meta": entry.get("meta"),
        }
        if template_score is not None:
            out["template_score"] = template_score
        if context_match is not None:
            out["context_match"] = context_match
        return out

    def list_app(self, app_id: str) -> dict[str, dict]:
        return dict(self._data.get(self._norm_app(app_id), {}))

    def forget(self, app_id: str, key: str | None = None) -> dict:
        app = self._norm_app(app_id)
        if key is None:
            removed = len(self._data.pop(app, {}))
            self._save()
            return {"ok": True, "app_id": app, "removed": removed}
        k = self._norm_key(key)
        existed = self._data.get(app, {}).pop(k, None) is not None
        if existed:
            self._save()
        return {"ok": True, "app_id": app, "key": k, "removed": int(existed)}
