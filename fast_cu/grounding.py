"""Local visual/text grounding via system Tesseract OCR + dark-UI preprocessing + fuzzy matching.

Allows `cu_click_text("Rotation X", roi=[...], dx=110)` to run locally in ~40-200ms
with 0 cloud vision tokens — including on dark OpenGL UIs like Blender.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import subprocess
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

from .vision import roi_edges

# Tiny LRU cache keyed by (blake2b(raw_image_bytes), shape, lang, min_conf).
# Eliminates repeated ~25ms libtesseract calls when batches run multiple checks on the same frame.
_READ_IN_PARTS: set[tuple] = set()  # pictures in _OCR_CACHE of which only the changed lines were read
_OCR_CACHE: OrderedDict[tuple, list[tuple[str, int, int, int, int, float]]] = OrderedDict()
_OCR_CACHE_MAX = 16
SURE_SCORE = 0.85  # what fuzzy_find_boxes gives when the text itself is there, perhaps with more around it
_CONF_FLOOR = 10.0  # the lowest limit any caller uses (read_phrases)

# Incremental dirty-rect OCR patch state (per shape+roi_key+lang+min_conf):
# If < 35% of the frame changed, OCR ONLY the dirty ROI and merge updated word boxes.
_INCR_STATE: OrderedDict[tuple, tuple[np.ndarray, list[tuple[str, int, int, int, int, float]]]] = OrderedDict()
_INCR_STATE_MAX = 6
_LONE_DIGITS_MAX = 80  # single characters that one read_text looks at again

# Secondary cache for the morphological top-hat 0-match fallback (gradients & colored pills).
_DARK_BELOW = 115.0  # mean brightness
_TOPHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
_OCR_FB_CACHE: OrderedDict[tuple, list[tuple[str, int, int, int, int, float]]] = OrderedDict()


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _encode_pgm(gray: np.ndarray) -> bytes:
    """Encode a 2D uint8 grayscale array as raw P5 PGM bytes (~15x faster than PNG)."""
    arr = np.ascontiguousarray(gray, dtype=np.uint8)
    h, w = arr.shape
    return f"P5\n{w} {h}\n255\n".encode("ascii") + arr.tobytes()


def _tesseract_env() -> dict[str, str]:
    """One OpenMP thread, for the reason given in tess_ffi._one_openmp_thread."""
    return {**os.environ, "OMP_THREAD_LIMIT": "1"}


def _run_tesseract_cached(
    work_img: np.ndarray,
    lang: str,
    min_conf: float,
    timeout_s: float = 3.0,
    roi_key: tuple[int, int] | None = None,
    exact_lang: bool = False,
    incremental: bool = True,
    enlarge: bool = False,
) -> list[tuple[str, int, int, int, int, float]]:
    """Words with at least `min_conf`. Callers want different limits, so the picture is read once with a low one."""
    floor = min(float(min_conf), _CONF_FLOOR)
    boxes = _ocr_words(
        work_img, lang, floor, timeout_s=timeout_s, roi_key=roi_key, exact_lang=exact_lang, incremental=incremental, enlarge=enlarge
    )
    return [b for b in boxes if b[5] >= min_conf]


def _ocr_words(
    work_img: np.ndarray,
    lang: str,
    min_conf: float,
    timeout_s: float = 3.0,
    roi_key: tuple[int, int] | None = None,
    exact_lang: bool = False,
    incremental: bool = True,  # False for unrelated pictures of one size: do not take over what the last one said
    enlarge: bool = False,  # light pages too: about half as slow again, but small gray text is read correctly
) -> list[tuple[str, int, int, int, int, float]]:
    """Run dark-UI-aware Tesseract (--oem 1, --psm 11, PGM stdin) with an LRU frame-hash cache."""
    use_lang = lang if (exact_lang and lang) else (detect_default_lang() if not lang or lang == "auto" else lang)
    buf = memoryview(work_img) if work_img.flags["C_CONTIGUOUS"] else work_img.tobytes()
    digest = hashlib.blake2b(buf, digest_size=12).digest()
    enlarge = enlarge and float(np.mean(cv2.cvtColor(work_img, cv2.COLOR_RGB2GRAY))) >= _DARK_BELOW  # dark ones always are
    cache_key = (digest, work_img.shape, use_lang, round(min_conf, 1), enlarge)
    better_key = (*cache_key[:-1], True)
    if better_key in _OCR_CACHE and better_key not in _READ_IN_PARTS:
        cache_key = better_key
    cached = _OCR_CACHE.get(cache_key)
    read_again = not incremental and cache_key in _READ_IN_PARTS
    if cached is not None and not read_again:
        _OCR_CACHE.move_to_end(cache_key)
        return cached

    boxes: list[tuple[str, int, int, int, int, float]] = []

    # Fast path: in-process libtesseract.so.5 (zero subprocess fork / zero LSTM reload)
    try:
        from .tess_ffi import get_tess_engine
        from .vision import changed_rect

        eng = get_tess_engine(use_lang)
        if eng is not None:
            incr_key = (work_img.shape, roi_key, use_lang, round(min_conf, 1), enlarge)
            prev_entry = _INCR_STATE.get(incr_key) if incremental else None
            used_incremental = False
            if prev_entry is not None:
                prev_img, prev_boxes = prev_entry
                rect = changed_rect(prev_img, work_img)  # a missed change would keep the old text for good
                if rect is None:
                    boxes = list(prev_boxes)
                    used_incremental = True
                else:
                    # Re-read whole lines: Tesseract misreads small text cut out of its line ("Total 119" -> "1119").
                    # Grow the band until it slices no previously known word.
                    img_h, img_w = work_img.shape[:2]
                    ey0, ey1 = rect.y, rect.y + rect.h
                    while hit := [
                        b for b in prev_boxes if b[2] < ey1 and b[2] + b[4] > ey0 and (max(0, b[2]) < ey0 or min(img_h, b[2] + b[4]) > ey1)
                    ]:
                        ey0 = min(ey0, *(max(0, b[2] - 4) for b in hit))
                        ey1 = max(ey1, *(min(img_h, b[2] + b[4] + 4) for b in hit))
                if rect is not None and ey1 - ey0 < 0.35 * img_h:
                    patch_rgb = work_img[ey0:ey1]
                    patch_gray, p_scale, _ = preprocess_for_ocr(patch_rgb, enlarge)
                    p_boxes = eng.recognize_gray(patch_gray, min_conf=min_conf, coord_scale=p_scale)
                    shifted = [(t, x, y + ey0, w, h, c) for (t, x, y, w, h, c) in p_boxes]
                    # Keep Tesseract's order: phrases are searched in neighbouring words, and the words of one line
                    # start at slightly different heights, so sorting by position would tear them apart.
                    outside = [b[2] + b[4] <= ey0 or b[2] >= ey1 for b in prev_boxes]
                    cut = outside.index(False) if False in outside else len(prev_boxes)
                    boxes = prev_boxes[:cut] + shifted + [b for b, out in zip(prev_boxes[cut:], outside[cut:], strict=True) if out]
                    used_incremental = True
            if not used_incremental:
                proc_img, scale, _is_dark = preprocess_for_ocr(work_img, enlarge)
                boxes = eng.recognize_gray(proc_img, min_conf=min_conf, coord_scale=scale)
            if incremental or read_again:  # the next change builds on the better reading
                _INCR_STATE[incr_key] = (work_img.copy(), list(boxes))
                _INCR_STATE.move_to_end(incr_key)
            while len(_INCR_STATE) > _INCR_STATE_MAX:
                _INCR_STATE.popitem(last=False)
            _OCR_CACHE[cache_key] = boxes
            _OCR_CACHE.move_to_end(cache_key)
            (_READ_IN_PARTS.add if used_incremental else _READ_IN_PARTS.discard)(cache_key)
            while len(_OCR_CACHE) > _OCR_CACHE_MAX:
                _READ_IN_PARTS.discard(_OCR_CACHE.popitem(last=False)[0])
            return boxes
    except Exception:
        pass

    proc_img, scale, _is_dark = preprocess_for_ocr(work_img, enlarge)

    img_bytes = _encode_pgm(proc_img)
    cmd = ["tesseract", "stdin", "stdout", "--oem", "1", "--psm", "11", "-l", use_lang, "tsv"]
    try:
        proc = subprocess.run(cmd, input=img_bytes, capture_output=True, timeout=timeout_s, env=_tesseract_env(), check=False)
    except (subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        cmd_fb = ["tesseract", "stdin", "stdout", "--oem", "1", "--psm", "11", "-l", detect_default_lang(), "tsv"]
        try:
            proc = subprocess.run(cmd_fb, input=img_bytes, capture_output=True, timeout=timeout_s, env=_tesseract_env(), check=False)
        except (subprocess.TimeoutExpired, OSError):
            return []
        if proc.returncode != 0:
            return []

    boxes = parse_tesseract_tsv(
        proc.stdout.decode("utf-8", errors="replace"),
        min_conf=min_conf,
        coord_scale=scale,
    )
    _OCR_CACHE[cache_key] = boxes
    _OCR_CACHE.move_to_end(cache_key)
    while len(_OCR_CACHE) > _OCR_CACHE_MAX:
        _OCR_CACHE.popitem(last=False)
    return boxes


@dataclass
class OcrMatch:
    text: str
    score: float
    x: int
    y: int
    w: int
    h: int
    conf: float

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def to_dict(self) -> dict:
        cx, cy = self.center
        return {
            "text": self.text,
            "score": round(self.score, 3),
            "conf": round(self.conf, 1),
            "cx": cx,
            "cy": cy,
            "box": [self.x, self.y, self.w, self.h],
        }


def parse_tesseract_tsv(
    tsv_text: str,
    min_conf: float = 20.0,
    coord_scale: float = 1.0,
) -> list[tuple[str, int, int, int, int, float]]:
    """Parse tesseract TSV output into (text, x, y, w, h, conf) word boxes."""
    results: list[tuple[str, int, int, int, int, float]] = []
    inv = 1.0 / coord_scale if coord_scale > 0 else 1.0
    lines = tsv_text.splitlines()
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        if not text:
            continue
        try:
            conf = float(parts[10])
            x = int(round(int(parts[6]) * inv))
            y = int(round(int(parts[7]) * inv))
            w = max(1, int(round(int(parts[8]) * inv)))
            h = max(1, int(round(int(parts[9]) * inv)))
        except ValueError:
            continue
        if conf < min_conf or w <= 0 or h <= 0:
            continue
        results.append((text, x, y, w, h, conf))
    return results


_DEFAULT_LANG: str | None = None
_FALLBACK_LANG: str | None = None


def detect_default_lang() -> str:
    """Detect installed Tesseract language once (defaults to `deu+eng` for DE/EN desktop UIs; override via FAST_CU_OCR_LANG)."""
    global _DEFAULT_LANG, _FALLBACK_LANG
    if _DEFAULT_LANG is not None:
        return _DEFAULT_LANG
    import os

    override = os.environ.get("FAST_CU_OCR_LANG", "").strip()
    if override:
        _DEFAULT_LANG = override
        _FALLBACK_LANG = "eng+deu" if override == "eng" else None
        return _DEFAULT_LANG
    try:
        proc = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=2.0, check=False)
        langs = {line.strip() for line in proc.stdout.splitlines()[1:] if line.strip()}
        if "deu" in langs and "eng" in langs:
            _DEFAULT_LANG = "deu+eng"
            _FALLBACK_LANG = None
        elif "eng" in langs:
            _DEFAULT_LANG = "eng"
            _FALLBACK_LANG = None
        elif "deu" in langs:
            _DEFAULT_LANG = "deu"
            _FALLBACK_LANG = None
        elif langs:
            _DEFAULT_LANG = sorted(langs)[0]
            _FALLBACK_LANG = None
        else:
            _DEFAULT_LANG = "eng"
            _FALLBACK_LANG = None
    except Exception:
        _DEFAULT_LANG = "eng"
        _FALLBACK_LANG = None
    return _DEFAULT_LANG


def detect_fallback_lang() -> str | None:
    """Return multi-language fallback (e.g. `eng+deu`) when fast single-model OCR finds 0 matches."""
    if _DEFAULT_LANG is None:
        detect_default_lang()
    return _FALLBACK_LANG


def preprocess_for_ocr(image: np.ndarray, enlarge: bool = False) -> tuple[np.ndarray, float, bool]:
    """Prepare RGB image for Tesseract; auto-inverts, stretches faint contrast, & 2x cubic-upscales dark UIs (light ones with `enlarge`)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mean_lum = float(np.mean(gray))
    is_dark = mean_lum < _DARK_BELOW
    scale = 1.0
    work = gray
    if is_dark:
        work = cv2.bitwise_not(work)
        lo = float(np.min(work))
        hi = float(np.max(work))
        if 20.0 < (hi - lo) < 145.0:
            # Stretch faint dark-UI text and push muted button fills toward white so bordered buttons aren't dropped
            work = np.clip(((work.astype(np.float32) - lo) * (255.0 / (hi - lo)) - 20.0) * 1.3, 0, 255).astype(np.uint8)
    if is_dark or enlarge:
        scale = 2.0
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return work, scale, is_dark


def _preprocess_tophat(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Morphological top-hat fallback: removes diagonal gradients, blurred borders, and colored pills."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _TOPHAT_KERNEL)
    hi = float(np.max(th))
    if hi <= 16.0:
        return np.full(gray.shape, 255, dtype=np.uint8), 1.0
    alpha = min(4.0, 255.0 / max(hi * 0.75, 1.0))
    work = cv2.bitwise_not(cv2.convertScaleAbs(th, alpha=alpha))
    return cv2.resize(work, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), 2.0


def _only_areas(image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """The picture with everything white except the larger areas in `mask` (a quarter of its size); None if there are none."""
    _n, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = None
    for x, y, w, h, area in stats[1:]:
        if w < 12 or h < 5 or area < 0.5 * w * h:  # text and thin lines are not areas
            continue
        if out is None:
            out = np.full_like(image, 255)
        part = np.s_[y * 4 : (y + h) * 4, x * 4 : (x + w) * 4]
        out[part] = image[part]
    return out


def _quarter_gray(image: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)


def _light_areas(image: np.ndarray) -> np.ndarray | None:
    """On a mostly dark picture, only its light areas (a light menu on a dark desktop); None if there are none.
    Such a picture is inverted as a whole before it is read, and dark text on a light menu gets lost in that."""
    small = _quarter_gray(image)
    return None if float(np.mean(small)) >= _DARK_BELOW else _only_areas(image, small > 150)


def _areas_for_tophat(image: np.ndarray) -> np.ndarray | None:
    """The part of a picture where light text may stand on something darker, which is all that a top-hat can find.
    On a light page that is a few buttons, and reading the rest again takes four times as long as the first read."""
    half = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if float(np.mean(half)) < _DARK_BELOW:
        return image
    # the median is the color behind the text: dark on a button, light in a paragraph, and thin lines vanish in it
    behind: np.ndarray = (cv2.medianBlur(half, 7) < 200).astype(np.uint8)
    behind = cv2.morphologyEx(behind, cv2.MORPH_OPEN, np.ones((3, 12), np.uint8))  # single letters of large text
    behind = cv2.dilate(behind, np.ones((7, 7), np.uint8))
    if not behind.any():
        return None
    out = image.copy()
    out[cv2.resize(behind, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST) == 0] = 255
    return out


def _run_tesseract_tophat_cached(
    work_img: np.ndarray,
    lang: str,
    min_conf: float = 20.0,
    timeout_s: float = 3.0,
) -> list[tuple[str, int, int, int, int, float]]:
    use_lang = detect_default_lang() if not lang or lang == "auto" else lang
    buf = memoryview(work_img) if work_img.flags["C_CONTIGUOUS"] else work_img.tobytes()
    digest = hashlib.blake2b(buf, digest_size=12).digest()
    cache_key = (digest, work_img.shape, use_lang, round(min_conf, 1))
    cached = _OCR_FB_CACHE.get(cache_key)
    if cached is not None:
        _OCR_FB_CACHE.move_to_end(cache_key)
        return cached
    proc_img, scale = _preprocess_tophat(work_img)
    boxes: list[tuple[str, int, int, int, int, float]] = []
    try:
        from .tess_ffi import get_tess_engine

        eng = get_tess_engine(use_lang)
        if eng is not None:
            boxes = eng.recognize_gray(proc_img, min_conf=min_conf, coord_scale=scale)
            _OCR_FB_CACHE[cache_key] = boxes
            _OCR_FB_CACHE.move_to_end(cache_key)
            while len(_OCR_FB_CACHE) > _OCR_CACHE_MAX:
                _OCR_FB_CACHE.popitem(last=False)
            return boxes
    except Exception:
        pass
    img_bytes = _encode_pgm(proc_img)
    cmd = ["tesseract", "stdin", "stdout", "--oem", "1", "--psm", "11", "-l", use_lang, "tsv"]
    try:
        proc = subprocess.run(cmd, input=img_bytes, capture_output=True, timeout=timeout_s, env=_tesseract_env(), check=False)
    except (subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    boxes = parse_tesseract_tsv(proc.stdout.decode("utf-8", errors="replace"), min_conf=min_conf, coord_scale=scale)
    _OCR_FB_CACHE[cache_key] = boxes
    _OCR_FB_CACHE.move_to_end(cache_key)
    while len(_OCR_FB_CACHE) > _OCR_CACHE_MAX:
        _OCR_FB_CACHE.popitem(last=False)
    return boxes


def numbers_present(query: str, text: str) -> bool:
    """True if every word of `query` with a digit is in `text` as a whole number: "118" is not in "119", "1180" or "118.5"."""
    for word in query.split():
        core = re.sub(r"^\W+|\W+$", "", word)
        if any(ch.isdigit() for ch in core):
            before = r"(?<!\d)(?<!\d[.,])" if core[0].isdigit() else ""
            after = r"(?!\d|[.,]\d)" if core[-1].isdigit() else ""
            if not re.search(before + re.escape(core) + after, text):
                return False
    return True


def contains_text(query: str, text: str) -> bool:
    """Substring test, but words of up to three letters must stand alone: "ok" is not in "bookmarks", nor "no" in "now"."""
    if query not in text:
        return False
    if len(query) > 3 or not query.isalpha() or max(query) > "\u024f":  # other scripts do not separate words
        return True
    return re.search(rf"(?<![^\W\d_]){re.escape(query)}(?![^\W\d_])", text) is not None


def fuzzy_find_boxes(
    query: str,
    boxes: list[tuple[str, int, int, int, int, float]],
    min_score: float = 0.65,
    offset: tuple[int, int] = (0, 0),
) -> list[OcrMatch]:
    """Match a single-word or multi-word query against OCR word boxes.

    Letters may differ (OCR misreads them), numbers may not: "Status 118" is 90% similar to "Status 119" and still wrong.
    """
    q = query.casefold().strip()
    if not q or not boxes:
        return []
    ox, oy = offset
    matches: list[OcrMatch] = []

    q_words = q.split()
    if len(q_words) == 1:
        for text, x, y, w, h, conf in boxes:
            cand = text.casefold()
            if not numbers_present(q, cand):
                continue
            if q == cand:
                score = 1.0
            elif q in cand:
                if not contains_text(q, cand):
                    continue
                score = max(SURE_SCORE, len(q) / max(1, len(cand)))
            else:
                score = difflib.SequenceMatcher(None, q, cand).ratio()
            if score >= min_score:
                matches.append(OcrMatch(text=text, score=score, x=x + ox, y=y + oy, w=w, h=h, conf=conf))
    else:
        window = len(q_words)
        for i in range(0, max(0, len(boxes) - window + 1)):
            chunk = boxes[i : i + window]
            phrase = " ".join(c[0] for c in chunk)
            cand = phrase.casefold()
            if not numbers_present(q, cand):
                continue
            if q == cand:
                score = 1.0
            elif q in cand:
                score = 0.9
            else:
                score = difflib.SequenceMatcher(None, q, cand).ratio()
            if score >= min_score:
                x0 = min(c[1] for c in chunk)
                y0 = min(c[2] for c in chunk)
                x1 = max(c[1] + c[3] for c in chunk)
                y1 = max(c[2] + c[4] for c in chunk)
                avg_conf = sum(c[5] for c in chunk) / len(chunk)
                matches.append(
                    OcrMatch(
                        text=phrase,
                        score=score,
                        x=x0 + ox,
                        y=y0 + oy,
                        w=x1 - x0,
                        h=y1 - y0,
                        conf=avg_conf,
                    )
                )

    matches.sort(key=lambda m: (m.score, m.conf), reverse=True)
    return matches


def find_text_in_image(
    image: np.ndarray,
    query: str,
    lang: str = "auto",
    min_score: float = 0.65,
    offset: tuple[int, int] = (0, 0),
    roi: list[int] | None = None,
    timeout_s: float = 3.0,
    allow_tophat: bool = True,
    full: bool = False,
) -> list[OcrMatch]:
    """Run local Tesseract TSV OCR via stdin bytes with optional ROI crop and dark-UI preprocessing.

    Usually only the changed lines are read anew. That can miss words, so `full` reads everything once more if it was done that way.
    """
    work_img = image
    ox, oy = offset
    if roi and len(roi) == 4:
        x0, y0, x1, y1 = roi_edges(image.shape[1], image.shape[0], roi)
        work_img = image[y0:y1, x0:x1]
        ox += x0
        oy += y0

    boxes = _run_tesseract_cached(work_img, lang=lang, min_conf=20.0, timeout_s=timeout_s, roi_key=(ox, oy), incremental=not full)
    matches = fuzzy_find_boxes(query, boxes, min_score=min_score, offset=(ox, oy))
    if not matches and (not lang or lang == "auto"):
        fb_lang = detect_fallback_lang()
        if fb_lang:
            fb_boxes = _run_tesseract_cached(work_img, lang=fb_lang, min_conf=20.0, timeout_s=timeout_s, roi_key=(ox, oy), exact_lang=True)
            matches = fuzzy_find_boxes(query, fb_boxes, min_score=min_score, offset=(ox, oy))
    if not matches and allow_tophat and (areas := _areas_for_tophat(work_img)) is not None:
        fb_boxes = _run_tesseract_tophat_cached(areas, lang=lang, min_conf=20.0, timeout_s=timeout_s)
        matches = fuzzy_find_boxes(query, fb_boxes, min_score=min_score, offset=(ox, oy))
    if allow_tophat and (not matches or matches[0].score < SURE_SCORE) and (light := _light_areas(work_img)) is not None:
        fb_boxes = _run_tesseract_cached(light, lang=lang, min_conf=20.0, timeout_s=timeout_s, roi_key=(-1 - ox, -1 - oy))
        light_matches = fuzzy_find_boxes(query, fb_boxes, min_score=min_score, offset=(ox, oy))
        if light_matches and (not matches or light_matches[0].score > matches[0].score):
            matches = light_matches
    return matches


def ocr_boxes_to_marks(
    boxes: list[tuple[str, int, int, int, int, float]],
    offset: tuple[int, int] = (0, 0),
    max_marks: int = 40,
    min_conf: float = 55.0,
) -> list[dict]:
    """Convert OCR word boxes into filtered Set-of-Mark dicts for OpenGL/Canvas apps without AT-SPI."""
    ox, oy = offset
    candidates: list[tuple[float, dict]] = []
    for text, x, y, w, h, conf in boxes:
        label = text.strip()
        if not label or w < 6 or h < 6 or h > 64 or w > 420:
            continue
        if conf < min_conf:
            continue
        # Drop single-character icon artifacts except high-confidence axis labels (X/Y/Z)
        if len(label) == 1:
            if label.upper() not in {"X", "Y", "Z"} or conf < 75.0 or not (8 <= h <= 36):
                continue
        elif not any(ch.isalnum() for ch in label):
            continue
        candidates.append(
            (
                conf,
                {
                    "id": 0,
                    "x": x + ox,
                    "y": y + oy,
                    "w": w,
                    "h": h,
                    "label": label[:60],
                    "role": "ocr_label",
                },
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    marks: list[dict] = []
    for _conf, m in candidates[:max_marks]:
        m["id"] = len(marks) + 1
        marks.append(m)
    return marks


def ocr_extract_marks(
    image: np.ndarray,
    lang: str = "auto",
    roi: list[int] | None = None,
    max_marks: int = 40,
    min_conf: float = 55.0,
    timeout_s: float = 3.0,
) -> list[dict]:
    """Run dark-UI-aware OCR on an image/ROI and return filtered Set-of-Mark candidate boxes."""
    work_img = image
    ox, oy = 0, 0
    if roi and len(roi) == 4:
        x0, y0, x1, y1 = roi_edges(image.shape[1], image.shape[0], roi)
        work_img = image[y0:y1, x0:x1]
        ox, oy = x0, y0

    boxes = _run_tesseract_cached(work_img, lang=lang, min_conf=min_conf, timeout_s=timeout_s, roi_key=(ox, oy))
    return ocr_boxes_to_marks(boxes, offset=(ox, oy), max_marks=max_marks, min_conf=min_conf)


def extract_text_lines(
    boxes: list[tuple[str, int, int, int, int, float]],
    min_conf: float = 45.0,
    y_tol: int = 12,
) -> list[str]:
    """Group OCR word boxes into top-to-bottom, left-to-right reading-order lines.

    Preserves numeric punctuation (/, :, -, .) needed for Minecraft F3 and HUD readouts.
    """
    filtered = [(t.strip(), x, y, w, h, c) for (t, x, y, w, h, c) in boxes if t.strip() and c >= min_conf]
    if not filtered:
        return []
    filtered.sort(key=lambda b: (b[2] + b[4] // 2, b[1]))
    rows: list[list[tuple[str, int, int, int, int, float]]] = []
    for item in filtered:
        cy = item[2] + item[4] // 2
        if rows:
            prev_cy = sum(r[2] + r[4] // 2 for r in rows[-1]) / len(rows[-1])
            if abs(cy - prev_cy) <= y_tol:
                rows[-1].append(item)
                continue
        rows.append([item])
    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda b: b[1])
        lines.append(" ".join(b[0] for b in row))
    return lines


def extract_key_values(text: str, patterns: dict[str, str] | None = None) -> dict:
    """Universally extract structured key/value fields from OCR text.

    - If `patterns` ({field_name: regex}) is provided, evaluates each regex and returns
      captured groups (or full match) for every hit.
    - Otherwise parses generic `Key: Value` lines (works across Blender panels, game HUDs,
      system monitors, and dialogs) without hardcoding any single app.
    """

    fields: dict = {}
    if patterns:
        for key, pat in patterns.items():
            try:
                m = re.search(str(pat), text, re.IGNORECASE | re.DOTALL)
            except re.error:
                continue
            if not m:
                continue
            groups = [g.strip() for g in m.groups() if g is not None]
            fields[key] = groups if len(groups) > 1 else (groups[0] if groups else m.group(0).strip())
        return {"ok": bool(fields), "fields": fields}

    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß0-9 _\-]{0,28})\s*[:=]\s*(.+?)\s*$", line)
        if not m:
            continue
        k = m.group(1).strip().lower().replace(" ", "_")
        v = m.group(2).strip()
        if k and v:
            fields[k] = v
    return {"ok": bool(fields), "fields": fields}


def _find_lone_digits(gray: np.ndarray, known: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Where a single character of a digit's shape stands on its own, outside the `known` boxes."""
    img_h, img_w = gray.shape
    half = cv2.resize(gray, (max(1, img_w // 2), max(1, img_h // 2)), interpolation=cv2.INTER_AREA)
    background = cv2.resize(cv2.medianBlur(half, 21), (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    ink = (cv2.absdiff(gray, background) > 45).astype(np.uint8)
    taken = np.zeros_like(ink)
    for left, top, width, height in known:
        taken[max(0, top) : top + height, max(0, left) : left + width] = 1
    _n, _labels, stats, _centers = cv2.connectedComponentsWithStats(ink)
    w, h, area = stats[:, 2], stats[:, 3], stats[:, 4]
    # digits are narrower than round icons, checkboxes and the letter O, and wider than separators and text cursors
    shaped = (h >= 7) & (h <= 60) & (w >= 0.3 * h) & (w <= 0.92 * h) & (area >= 0.12 * w * h)
    found = []
    for x, y, w, h, _area in stats[shaped].tolist():
        if taken[y : y + h, x : x + w].any():
            continue
        gap = h // 2 + 1
        if np.count_nonzero(ink[y : y + h, max(0, x - gap) : x + w + gap]) == np.count_nonzero(ink[y : y + h, x : x + w]):
            found.append((x, y, w, h))
    return found


def _read_three_times(
    gray: np.ndarray, spots: list[tuple[int, int, int, int]], size: int, gap: int, border: int
) -> list[tuple[str, float]]:
    """The digit at each of `spots` with its confidence, "" where it is none. Tesseract drops a single character as a
    speck but reads the same one written three times in a row; only three times the same digit counts."""
    if not spots:
        return []
    pitch, margin = size + 38, 20
    sheet = np.full((margin + pitch * len(spots), margin * 2 + 3 * (size * 2 + 2 * gap)), 255, dtype=np.uint8)
    for i, (x, y, w, h) in enumerate(spots):
        glyph = gray[max(0, y - border) : y + h + border, max(0, x - border) : x + w + border].astype(np.float32)
        edge = np.concatenate([glyph[0], glyph[-1], glyph[:, 0], glyph[:, -1]])
        contrast = np.abs(glyph - np.median(edge))
        dark_on_white = 255.0 - contrast * (255.0 / max(1.0, float(contrast.max())))
        zoom = size / h
        big = np.clip(cv2.resize(dark_on_white, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
        row = np.hstack([cv2.copyMakeBorder(big, 0, 0, gap, gap, cv2.BORDER_CONSTANT, value=255)] * 3)
        top = margin + pitch * i
        sheet[top : top + row.shape[0], margin : margin + row.shape[1]] = row
    lines: list[list[tuple[str, int, int, int, int, float]]] = [[] for _ in spots]
    for word in _read_block(sheet):
        middle = word[2] + word[4] / 2
        lines[min(len(spots) - 1, max(0, int(middle - margin + (pitch - size) / 2) // pitch))].append(word)
    texts = ["".join(word[0] for word in sorted(line, key=lambda word: word[1])) for line in lines]
    return [(t[0], min(w[5] for w in line)) if re.fullmatch(r"([0-9])\1\1", t) else ("", 0.0) for t, line in zip(texts, lines, strict=True)]


def _lone_digits(image: np.ndarray, boxes: list[tuple[str, int, int, int, int, float]]) -> list[tuple[str, int, int, int, int, float]]:
    """Digits that stand alone, such as a count in its own table cell, which are missing in `boxes`.

    A missing number can be noticed, a wrong one cannot: one way of writing a 7 can come back as a clear 2. So a digit
    is written in two more ways, one of which has to say the same and none something else."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    spots = _find_lone_digits(gray, [b[1:5] for b in boxes])
    if len(spots) > _LONE_DIGITS_MAX:  # photos are full of specks; numbers mostly stand in a row with words
        spots.sort(key=lambda s: not any(abs((s[1] + s[3] / 2) - (b[2] + b[4] / 2)) < 0.5 * s[3] for b in boxes))
        spots = spots[:_LONE_DIGITS_MAX]
    # wide shapes are bold digits, but a wide 0 is the letter O or a round icon
    first = [
        (s, d, c)
        for s, (d, c) in zip(spots, _read_three_times(gray, spots, 20, 5, 1), strict=True)
        if d and not (d == "0" and s[2] > 0.8 * s[3])
    ]
    likely = [s for s, _digit, _conf in first]
    others = zip(_read_three_times(gray, likely, 20, 8, 1), _read_three_times(gray, likely, 24, 6, 1), strict=True)
    found = []
    for (spot, digit, conf), again in zip(first, others, strict=True):
        agreeing = [c for d, c in again if d == digit]
        if agreeing and all(d in ("", digit) for d, _conf in again):
            found.append((digit, *spot, max(conf, *agreeing)))
    return found


def _read_block(gray: np.ndarray, timeout_s: float = 3.0) -> list[tuple[str, int, int, int, int, float]]:
    """Words of a clean picture with nothing but lines of text."""
    from .tess_ffi import PSM_SINGLE_BLOCK, get_tess_engine

    lang = detect_default_lang()
    eng = get_tess_engine(lang)
    if eng is not None:
        return eng.recognize_gray(gray, min_conf=0.0, psm=PSM_SINGLE_BLOCK)
    cmd = ["tesseract", "stdin", "stdout", "--oem", "1", "--psm", str(PSM_SINGLE_BLOCK), "-l", lang, "tsv"]
    try:
        proc = subprocess.run(cmd, input=_encode_pgm(gray), capture_output=True, timeout=timeout_s, env=_tesseract_env(), check=False)
    except (subprocess.TimeoutExpired, OSError):
        return []
    return parse_tesseract_tsv(proc.stdout.decode("utf-8", errors="replace"), min_conf=0.0) if proc.returncode == 0 else []


def ocr_read_text(
    image: np.ndarray,
    lang: str = "auto",
    roi: list[int] | None = None,
    min_conf: float = 45.0,
    y_tol: int = 12,
    timeout_s: float = 3.0,
) -> dict:
    """Read text from an image/ROI in reading order (unlike ocr_extract_marks which sorts by conf)."""
    work_img = image
    if roi and len(roi) == 4:
        x0, y0, x1, y1 = roi_edges(image.shape[1], image.shape[0], roi)
        work_img = image[y0:y1, x0:x1]

    roi_k = (x0, y0) if roi and len(roi) == 4 else (0, 0)
    boxes = _run_tesseract_cached(work_img, lang=lang, min_conf=min_conf, timeout_s=timeout_s, roi_key=roi_k, enlarge=True)
    boxes = boxes + [b for b in _lone_digits(work_img, boxes) if b[5] >= min_conf]
    lines = extract_text_lines(boxes, min_conf=min_conf, y_tol=y_tol)
    return {"ok": True, "text": "\n".join(lines), "lines": lines, "count": len(boxes)}


def read_label(gray: np.ndarray | None, spot: tuple[int, int]) -> tuple[str, tuple[int, int], str]:
    """The text on the button or line at `spot`: (the words that belong together there, from which column to which, all words).

    Tesseract takes the frame of a button for part of the letters and reads nothing, so this reads a narrow, enlarged
    strip that leaves the frame out. `gray` is None for a place outside the screen, see look.cut."""
    if gray is None:
        return "", (0, 0), ""
    x, y = spot
    top, left, zoom = max(0, y - 12), max(0, x - 70), 3
    strip = gray[top : y + 12, left : x + 70]
    if min(strip.shape) < 8:
        return "", (0, 0), ""
    big = cv2.cvtColor(cv2.resize(strip, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    words = sorted(
        (b for b in _run_tesseract_cached(big, lang="auto", min_conf=45.0, incremental=False) if any(ch.isalnum() for ch in b[0])),
        key=lambda b: b[1],
    )
    groups: list[list[tuple]] = []
    for word in words:
        gap = word[1] - (groups[-1][-1][1] + groups[-1][-1][3]) if groups else 0
        if groups and gap < 0.9 * max(word[4], groups[-1][-1][4]):
            groups[-1].append(word)
        else:
            groups.append([word])
    at = (x - left) * zoom
    here = next((g for g in groups if g[0][1] - 6 * zoom <= at <= g[-1][1] + g[-1][3] + 6 * zoom), None)
    everything = " ".join(w[0] for w in words)
    if here is None:
        return "", (0, 0), everything
    return " ".join(w[0] for w in here), (left + here[0][1] // zoom, left + (here[-1][1] + here[-1][3]) // zoom + 1), everything


def read_phrases(image: np.ndarray) -> list[str]:
    """Texts that stand on their own (buttons, labels, whole text lines), including text on coloured buttons.

    The normal pass misses text whose polarity is opposite to the page (white on a blue button, black on a
    yellow one in a dark theme), so a second pass looks for exactly that.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if float(np.mean(gray)) < 115.0:
        image = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2RGB)
    # low min_conf: a dropped "a" would tear a sentence into pieces that look like buttons
    boxes = list(_run_tesseract_cached(image, lang="auto", min_conf=10.0))
    seen = [b[1:5] for b in boxes if b[5] >= 45.0 and any(ch.isalnum() for ch in b[0])]
    boxes += [b for b in _run_tesseract_tophat_cached(image, lang="auto", min_conf=45.0) if not any(_overlaps(b[1:5], s) for s in seen)]
    lines: list[list[tuple]] = []
    for b in sorted(boxes, key=lambda b: b[1]):
        for line in lines:
            _, px, py, pw, ph, _ = line[-1]
            size = max(ph, b[4])
            if abs((py + ph / 2) - (b[2] + b[4] / 2)) < 0.6 * size and b[1] - (px + pw) < 1.1 * size:
                line.append(b)
                break
        else:
            lines.append([b])
    return [" ".join(b[0] for b in line) for line in lines]


def tesseract_available() -> bool:
    try:
        r = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, timeout=2.0, check=False)
        return r.returncode == 0
    except Exception:
        return False
