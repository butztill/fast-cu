"""Local icon template matching & visual memory store (OpenCV, 2-8ms, 0 vision tokens).

Closes the non-text icon toolbar gap (Blender, Krita, VS Code, CAD) by matching
saved 32x32+ icon patches against the live PipeWire RAM frame or ROI.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

ICONS_DIR = Path.home() / ".local" / "share" / "fast-cu" / "icons"


def _safe(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    if not cleaned:
        raise ValueError("icon name must contain alphanumeric characters")
    return cleaned


class IconStore:
    """File-backed store for app icon templates with fast multi-scale gradient matching."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self._dir = directory or ICONS_DIR
        self._cache: dict[tuple[str, float], np.ndarray] = {}

    def _path_for(self, app: str, name: str) -> Path:
        return self._dir / _safe(app) / f"{_safe(name)}.png"

    def save_patch(self, image: np.ndarray, x: int, y: int, app: str, name: str, size: int = 32) -> dict:
        """Save a square patch centered on (x, y) as a reusable icon template."""
        h, w = image.shape[:2]
        half = max(8, int(size) // 2)
        x0 = max(0, min(w - 1, int(x) - half))
        y0 = max(0, min(h - 1, int(y) - half))
        x1 = max(x0 + 1, min(w, int(x) + half))
        y1 = max(y0 + 1, min(h, int(y) + half))
        patch = image[y0:y1, x0:x1]
        path = self._path_for(app, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(patch).save(path, format="PNG")
        return {"ok": True, "app": _safe(app), "name": _safe(name), "size": [patch.shape[1], patch.shape[0]], "path": str(path)}

    def list_icons(self, app: Optional[str] = None) -> list[dict]:
        if not self._dir.exists():
            return []
        out: list[dict] = []
        base = self._dir / _safe(app) if app else self._dir
        if not base.exists():
            return []
        for p in sorted(base.rglob("*.png")):
            out.append({"app": p.parent.name, "name": p.stem, "path": str(p)})
        return out

    def match(
        self,
        image: np.ndarray,
        app: str,
        name: str,
        roi: Optional[list[int]] = None,
        min_score: float = 0.72,
        scales: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
        use_color: bool = False,
    ) -> dict:
        """Locate a saved icon template in the current frame or ROI (2-8ms on CPU)."""
        path = self._path_for(app, name)
        if not path.exists():
            return {"ok": False, "error": f"icon '{app}/{name}' not found"}

        mtime = path.stat().st_mtime
        ck = (str(path), mtime)
        tmpl_rgb = self._cache.get(ck)
        if tmpl_rgb is None:
            tmpl_rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            self._cache[ck] = tmpl_rgb
        tmpl_src = tmpl_rgb if use_color else cv2.cvtColor(tmpl_rgb, cv2.COLOR_RGB2GRAY)

        work = image
        ox, oy = 0, 0
        if roi and len(roi) == 4:
            rx, ry, rw, rh = [int(v) for v in roi]
            ih, iw = image.shape[:2]
            x0 = max(0, min(iw - 1, rx))
            y0 = max(0, min(ih - 1, ry))
            x1 = max(x0 + 1, min(iw, x0 + max(1, rw)))
            y1 = max(y0 + 1, min(ih, y0 + max(1, rh)))
            work = image[y0:y1, x0:x1]
            ox, oy = x0, y0
        work_src = work if use_color else cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)

        best_score = -1.0
        best_box: Optional[tuple[int, int, int, int]] = None
        for sc in scales:
            tw = max(6, int(round(tmpl_src.shape[1] * sc)))
            th = max(6, int(round(tmpl_src.shape[0] * sc)))
            if th >= work_src.shape[0] or tw >= work_src.shape[1]:
                continue
            resized = cv2.resize(tmpl_src, (tw, th), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            res = cv2.matchTemplate(work_src, resized, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
            if float(max_v) > best_score:
                best_score = float(max_v)
                best_box = (max_l[0] + ox, max_l[1] + oy, tw, th)

        if best_box is None or best_score < min_score:
            return {"ok": False, "score": round(best_score, 3), "error": f"icon '{app}/{name}' below min_score {min_score}"}

        bx, by, bw, bh = best_box
        return {
            "ok": True,
            "app": _safe(app),
            "name": _safe(name),
            "score": round(best_score, 3),
            "cx": bx + bw // 2,
            "cy": by + bh // 2,
            "box": [bx, by, bw, bh],
            "color_match": bool(use_color),
        }
