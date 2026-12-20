#!/usr/bin/env python3
"""Adversarial stress tests for fast-cu v0.5.0:
- #2 Incremental dirty-rect OCR (ghost labels, disappearing labels, boundary edits)
- #4 Ambiguous / duplicate labels (exact vs partial priority)
- #6 100x continuous loop RSS memory & file-descriptor leak check
"""

from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fast_cu.capture import PipeWireFrameCache
from fast_cu.grounding import _INCR_STATE, _OCR_CACHE, find_text_in_image, ocr_extract_marks
from fast_cu.vision import compute_dirty_rect


def _font(size: int):
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except Exception:
        return -1


def test_incremental_ocr_ghost_and_boundary() -> dict:
    _INCR_STATE.clear()
    _OCR_CACHE.clear()
    f = _font(15)

    # Frame A: "SaveFile" + "DeleteOld" + "KeepThis"
    img_a = Image.new("RGB", (440, 220), (48, 48, 48))
    da = ImageDraw.Draw(img_a)
    da.text((30, 30), "SaveFile", fill=(225, 225, 225), font=f)
    da.text((30, 90), "DeleteOld", fill=(225, 225, 225), font=f)
    da.text((30, 150), "KeepThis", fill=(225, 225, 225), font=f)
    arr_a = np.asarray(img_a, dtype=np.uint8)

    m_a = [m["label"] for m in ocr_extract_marks(arr_a, min_conf=55.0)]

    # Frame B: Erase "DeleteOld" completely (<35% dirty area) -> MUST NOT stay as ghost!
    img_b = img_a.copy()
    db = ImageDraw.Draw(img_b)
    db.rectangle([25, 85, 160, 118], fill=(48, 48, 48))
    arr_b = np.asarray(img_b, dtype=np.uint8)
    m_b = [m["label"] for m in ocr_extract_marks(arr_b, min_conf=55.0)]
    ghost_present = any("delete" in lbl.casefold() for lbl in m_b)
    kept_present = any("keep" in lbl.casefold() for lbl in m_b)

    # Frame C: Partially overwrite ONLY the right half of "SaveFile" -> "SaveData"
    img_c = img_b.copy()
    dc = ImageDraw.Draw(img_c)
    dc.rectangle([68, 25, 160, 58], fill=(48, 48, 48))
    dc.text((68, 30), "Data", fill=(225, 225, 225), font=f)
    arr_c = np.asarray(img_c, dtype=np.uint8)
    m_c = [m["label"] for m in ocr_extract_marks(arr_c, min_conf=55.0)]
    old_savefile_ghost = any("savefile" in lbl.casefold() for lbl in m_c)
    new_savedata_ok = any("savedata" in lbl.casefold() for lbl in m_c)

    ok = (not ghost_present) and kept_present and (not old_savefile_ghost) and new_savedata_ok
    return {
        "ok": ok,
        "labels_A": m_a,
        "labels_B_after_erase": m_b,
        "ghost_after_erase": ghost_present,
        "kept_present": kept_present,
        "labels_C_after_partial_edit": m_c,
        "old_savefile_ghost": old_savefile_ghost,
        "new_savedata_ok": new_savedata_ok,
    }


def test_ambiguous_labels() -> dict:
    _INCR_STATE.clear()
    _OCR_CACHE.clear()
    f = _font(15)
    img = Image.new("RGB", (440, 220), (48, 48, 48))
    d = ImageDraw.Draw(img)
    d.text((30, 30), "SaveAsDialog", fill=(220, 220, 220), font=f)
    d.text((30, 90), "Save", fill=(220, 220, 220), font=f)
    d.text((220, 90), "Save", fill=(220, 220, 220), font=f)
    arr = np.asarray(img, dtype=np.uint8)

    hits = find_text_in_image(arr, "Save", min_score=0.65)
    exact_first = bool(hits and hits[0].text.casefold() == "save")
    return {
        "ok": exact_first and len(hits) >= 2,
        "hit_count": len(hits),
        "hits": [(h.text, round(h.score, 2), h.center) for h in hits],
        "exact_first": exact_first,
    }


def test_100x_leak_and_memory() -> dict:
    _INCR_STATE.clear()
    _OCR_CACHE.clear()
    cache = PipeWireFrameCache(ring_size=60)
    f = _font(14)

    base_img = Image.new("RGB", (420, 200), (50, 50, 50))
    db = ImageDraw.Draw(base_img)
    db.text((20, 20), "Status:", fill=(220, 220, 220), font=f)
    base_arr = np.asarray(base_img, dtype=np.uint8)

    # Warmup
    ocr_extract_marks(base_arr, min_conf=55.0)
    cache.inject_frame(base_arr)
    rss0 = _rss_mb()
    fd0 = _fd_count()

    t0 = time.monotonic()
    prev = base_arr
    for i in range(100):
        im = base_img.copy()
        d = ImageDraw.Draw(im)
        d.text((90, 20), f"tick-{i}", fill=(220, 220, 220), font=f)
        arr = np.asarray(im, dtype=np.uint8)
        cache.inject_frame(arr)
        _ = compute_dirty_rect(prev, arr)
        _ = ocr_extract_marks(arr, min_conf=55.0)
        prev = arr
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    rss1 = _rss_mb()
    fd1 = _fd_count()
    ring_len = len(cache.get_recent_frames(0))

    rss_delta = round(rss1 - rss0, 2)
    fd_delta = fd1 - fd0
    ok = ring_len == 60 and rss_delta < 30.0 and fd_delta <= 2
    return {
        "ok": ok,
        "iterations": 100,
        "elapsed_ms": elapsed_ms,
        "avg_ms_per_iter": round(elapsed_ms / 100.0, 2),
        "ring_len": ring_len,
        "ocr_cache_len": len(_OCR_CACHE),
        "incr_state_len": len(_INCR_STATE),
        "rss_delta_mb": rss_delta,
        "fd_delta": fd_delta,
    }


def main() -> None:
    results = {
        "incremental_ocr_ghost_and_boundary": test_incremental_ocr_ghost_and_boundary(),
        "ambiguous_labels": test_ambiguous_labels(),
        "loop_100x_leak_and_memory": test_100x_leak_and_memory(),
    }
    passed = sum(1 for v in results.values() if v["ok"])
    print(f"fast-cu stress tests: {passed}/{len(results)} passed")
    for k, v in results.items():
        print(f"  [{'PASS' if v['ok'] else 'FAIL'}] {k}: {v}")


if __name__ == "__main__":
    main()
