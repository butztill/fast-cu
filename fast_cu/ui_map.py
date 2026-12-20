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
from typing import Optional

import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

from .capture import CACHE_DIR

DEFAULT_MAP_PATH = CACHE_DIR / "ui_map.json"
_MIN_STABLE_HITS = 2
_DRIFT_TOL_PX = 18
_TEMPLATE_HALF = 8  # 16x16 patch
_TEMPLATE_MIN_STD = 6.0  # skip NCC on flat solid-color swatches


def _patch_rgb_sig(image: np.ndarray, x: int, y: int, half: int = 6) -> Optional[list[int]]:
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


def _patch_gray(image: np.ndarray, x: int, y: int, half: int = _TEMPLATE_HALF) -> Optional[np.ndarray]:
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


def _decode_template(b64: str, size: int = _TEMPLATE_HALF * 2) -> Optional[np.ndarray]:
    try:
        raw = base64.b64decode(b64.encode("ascii"))
        if len(raw) != size * size:
            return None
        return np.frombuffer(raw, dtype=np.uint8).reshape((size, size))
    except Exception:
        return None


def _template_score(image: np.ndarray, cx: int, cy: int, ref: np.ndarray, margin: int = 4) -> Optional[float]:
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
    if cv2 is not None:
        res = cv2.matchTemplate(gray, ref, cv2.TM_CCOEFF_NORMED)
        return float(np.max(res))
    # Pure numpy fallback (center crop Pearson correlation)
    cur = _patch_gray(image, cx, cy, half=half)
    if cur is None or float(np.std(cur)) < 1e-6:
        return -1.0
    a = cur.astype(np.float32) - float(np.mean(cur))
    b = ref.astype(np.float32) - float(np.mean(ref))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / denom) if denom > 1e-6 else -1.0


def _norm_context(context: Optional[str]) -> str:
    return " ".join(str(context or "").strip().lower().split())[:120]


class UiMapStore:
    """Thread-safe-enough JSON store mapping (app_id, key) -> relative window position."""

    def __init__(self, path: Optional[Path] = None) -> None:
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
            self._data = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass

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
        win_rect: Optional[dict] = None,
        image: Optional[np.ndarray] = None,
        meta: Optional[dict] = None,
        context: Optional[str] = None,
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
            if "rx" in prev and rx is not None and ww > 0 and wh > 0:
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
        win_rect: Optional[dict] = None,
        image: Optional[np.ndarray] = None,
        max_rgb_diff: Optional[float] = None,
        min_template_score: Optional[float] = None,
        context: Optional[str] = None,
        require_context: bool = False,
        max_size_drift: float = 0.20,
        force: bool = False,
    ) -> Optional[dict]:
        """Return cached coords only once an element proved stable (unless force=True)."""
        app = self._norm_app(app_id)
        k = self._norm_key(key)
        entry = self._data.get(app, {}).get(k)
        if not entry:
            return None
        if not force and entry.get("status") != "stable":
            return None
        if "rx" in entry and "ry" in entry and win_rect and int(win_rect.get("w", 0)) > 0 and int(win_rect.get("h", 0)) > 0:
            ww, wh = int(win_rect["w"]), int(win_rect["h"])
            ew, eh = int(entry.get("win_w", 0)), int(entry.get("win_h", 0))
            if not force and ew > 0 and eh > 0:
                if abs(ww - ew) / float(ew) > max_size_drift or abs(wh - eh) / float(eh) > max_size_drift:
                    return None
            cx = int(round(int(win_rect["x"]) + float(entry["rx"]) * ww))
            cy = int(round(int(win_rect["y"]) + float(entry["ry"]) * wh))
            coord_mode = "window_rel"
        else:
            cx, cy = int(entry["x"]), int(entry["y"])
            coord_mode = "abs"
        verified = None
        template_score = None
        norm_ctx = _norm_context(context)
        entry_ctx = entry.get("context")
        context_match: Optional[bool] = None
        if require_context and norm_ctx:
            if not entry_ctx or norm_ctx != entry_ctx:
                return None
            context_match = True
        elif norm_ctx and entry_ctx:
            context_match = norm_ctx == entry_ctx
        if max_rgb_diff is not None and image is not None and "rgb" in entry:
            cur_sig = _patch_rgb_sig(image, cx, cy)
            if cur_sig is None or _rgb_dist(cur_sig, entry["rgb"]) > float(max_rgb_diff):
                entry["misses"] = int(entry.get("misses", 0)) + 1
                if entry["misses"] >= 2:
                    self._data.get(app, {}).pop(k, None)
                self._save()
                return None
            entry["misses"] = 0
            verified = True
        if min_template_score is not None and image is not None and "tpl" in entry:
            ref_tpl = _decode_template(entry["tpl"])
            if ref_tpl is not None:
                sc = _template_score(image, cx, cy, ref_tpl)
                if sc is not None:
                    template_score = round(sc, 4)
                    if sc < float(min_template_score):
                        entry["misses"] = int(entry.get("misses", 0)) + 1
                        if entry["misses"] >= 2:
                            self._data.get(app, {}).pop(k, None)
                        self._save()
                        return None
                    entry["misses"] = 0
                    verified = True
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

    def forget(self, app_id: str, key: Optional[str] = None) -> dict:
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
