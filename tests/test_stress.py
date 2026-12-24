"""Reading that reuses earlier results: no ghosts of erased text, exact labels first, and no leaks in a long run."""

from __future__ import annotations

import os
import resource
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def test_incremental_ocr_ghost_and_boundary():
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

    assert any("delete" in m["label"].casefold() for m in ocr_extract_marks(arr_a, min_conf=55.0))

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

    assert not ghost_present, m_b
    assert kept_present, m_b
    assert not old_savefile_ghost, m_c
    assert new_savedata_ok, m_c


def test_ambiguous_labels():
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
    assert len(hits) >= 2
    assert hits[0].text.casefold() == "save"


def test_100x_leak_and_memory():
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
    rss1 = _rss_mb()
    fd1 = _fd_count()
    ring_len = len(cache.get_recent_frames(0))

    assert ring_len == 60
    assert rss1 - rss0 < 30.0
    assert fd1 - fd0 <= 2
