#!/usr/bin/env python3
"""Diagnostic ScreenSpot-/OSWorld-style benchmark for fast-cu (100% local, zero downloads).

Measures real weaknesses across 5 tracks using only tools already on the system:
  A. Visual text grounding (tiny fonts, low contrast, light/dark UI, crowded toolbar, mixed DE/EN)
  B. Generic HUD / panel OCR reading order & Key:Value extraction
  C. Multi-scale icon template grounding (0.75x .. 1.5x DPI + brightness shift)
  D. Full-resolution 2560x1440 frame diff, dirty-rect & JPEG encode throughput
  E. Optional local VLM grounding probe (--with-vlm) against Ollama / OpenAI-compat endpoint

Usage:
  python3 bench/grounding_bench.py
  python3 bench/grounding_bench.py --with-vlm
  python3 bench/grounding_bench.py --save bench/results/grounding_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fast_cu.grounding import extract_key_values, find_text_in_image, ocr_read_text
from fast_cu.icons import IconStore
from fast_cu.vision import compute_dirty_rect, compute_frame_diff_ratio, encode_jpeg_base64


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_text_scene(
    labels: list[tuple[str, int, int]],
    size: tuple[int, int] = (960, 420),
    bg: tuple[int, int, int] = (32, 34, 38),
    fg: tuple[int, int, int] = (230, 232, 235),
    font_size: int = 14,
    panel_rects: bool = True,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for text, x, y in labels:
        bbox = draw.textbbox((x, y), text, font=font)
        x0, y0, x1, y1 = bbox
        if panel_rects:
            pad_x, pad_y = 6, 4
            btn_bg = tuple(min(255, c + 18) for c in bg) if bg[0] < 128 else tuple(max(0, c - 18) for c in bg)
            btn_bd = tuple(min(255, c + 40) for c in bg) if bg[0] < 128 else tuple(max(0, c - 45) for c in bg)
            draw.rectangle([x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y], fill=btn_bg, outline=btn_bd, width=1)
        draw.text((x, y), text, fill=fg, font=font)
        boxes[text] = (x0, y0, x1 - x0, y1 - y0)
    return np.array(img), boxes


def _hit_in_box(pt: tuple[int, int], box: tuple[int, int, int, int], margin: int = 8) -> tuple[bool, float]:
    bx, by, bw, bh = box
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    px, py = pt
    inside = (bx - margin <= px <= bx + bw + margin) and (by - margin <= py <= by + bh + margin)
    err = float(((px - cx) ** 2 + (py - cy) ** 2) ** 0.5)
    return inside, err


def _make_hard_scene(
    labels: list[tuple[str, int, int]],
    mode: str,
    size: tuple[int, int] = (960, 420),
    font_size: int = 12,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Create harder real-world UI scenes (gradient+blur, noisy 3D HUD, colored pills)."""
    w, h = size
    if mode == "dark_gradient_blur":
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0] = np.clip(22 + 34 * x + 16 * y, 0, 255).astype(np.uint8)
        arr[..., 1] = np.clip(24 + 28 * x + 22 * y, 0, 255).astype(np.uint8)
        arr[..., 2] = np.clip(34 + 42 * x + 18 * y, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        fg = (232, 236, 242)
    elif mode == "noisy_3d_hud":
        rng = np.random.default_rng(42)
        arr = rng.integers(35, 115, size=(h, w, 3), dtype=np.uint8)
        arr = cv2.GaussianBlur(arr, (7, 7), 1.5)
        img = Image.fromarray(arr)
        fg = (248, 250, 252)
    elif mode == "colored_pills":
        img = Image.new("RGB", size, (30, 32, 38))
        fg = (255, 255, 255)
    else:
        img = Image.new("RGB", size, (232, 236, 242))
        fg = (139, 144, 154)

    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    pill_colors = [(37, 99, 235), (22, 163, 74), (220, 38, 38), (217, 119, 6), (124, 58, 237)]
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for idx, (text, px, py) in enumerate(labels):
        bbox = draw.textbbox((px, py), text, font=font)
        x0, y0, x1, y1 = bbox
        if mode == "colored_pills":
            col = pill_colors[idx % len(pill_colors)]
            draw.rounded_rectangle([x0 - 10, y0 - 6, x1 + 10, y1 + 6], radius=8, fill=col)
        elif mode == "dark_gradient_blur":
            draw.rectangle([x0 - 8, y0 - 5, x1 + 8, y1 + 5], fill=(44, 48, 60), outline=(72, 78, 96), width=1)
        draw.text((px, py), text, fill=fg, font=font)
        boxes[text] = (x0, y0, x1 - x0, y1 - y0)

    out = np.array(img)
    if mode == "dark_gradient_blur":
        out = cv2.GaussianBlur(out, (3, 3), 0.55)
    return out, boxes


def bench_grounding_track() -> dict:
    """Track A: ScreenSpot-style visual text grounding across hard UI variants."""
    variants = [
        {
            "name": "dark_14px_normal",
            "bg": (32, 34, 38),
            "fg": (232, 234, 238),
            "font_size": 14,
            "labels": [
                ("Speichern", 40, 40),
                ("Abbrechen", 180, 40),
                ("Transform", 40, 120),
                ("Export", 180, 120),
                ("Einstellungen", 40, 200),
            ],
        },
        {
            "name": "light_13px_normal",
            "bg": (242, 244, 248),
            "fg": (28, 30, 35),
            "font_size": 13,
            "labels": [("Datei", 30, 30), ("Bearbeiten", 110, 30), ("Ansicht", 230, 30), ("Hilfe", 330, 30), ("Suchen", 430, 30)],
        },
        {
            "name": "dark_11px_low_contrast",
            "bg": (44, 46, 52),
            "fg": (132, 136, 146),
            "font_size": 11,
            "labels": [("Location", 40, 50), ("Rotation", 160, 50), ("Scale", 280, 50), ("Dimensions", 380, 50), ("Normals", 520, 50)],
        },
        {
            "name": "dark_9px_tiny",
            "bg": (28, 30, 34),
            "fg": (210, 214, 220),
            "font_size": 9,
            "labels": [("Open", 30, 40), ("Save", 100, 40), ("Build", 170, 40), ("Debug", 240, 40), ("Terminal", 320, 40)],
        },
        {
            "name": "crowded_toolbar_mixed",
            "bg": (38, 40, 46),
            "fg": (225, 228, 234),
            "font_size": 12,
            "labels": [
                ("File", 16, 20),
                ("Edit", 66, 20),
                ("View", 116, 20),
                ("Tools", 172, 20),
                ("Filter", 234, 20),
                ("Export", 296, 20),
                ("Help", 370, 20),
                ("Apply", 16, 90),
                ("Reset", 86, 90),
                ("Löschen", 156, 90),
            ],
        },
        {
            "name": "pixel_like_hud_en",
            "bg": (22, 42, 26),
            "fg": (245, 245, 245),
            "font_size": 12,
            "labels": [("Inventory", 30, 40), ("Crafting", 150, 40), ("Position", 30, 110), ("Facing", 150, 110), ("Settings", 270, 110)],
        },
        {
            "name": "dark_gradient_blur_12px",
            "hard_mode": "dark_gradient_blur",
            "font_size": 12,
            "labels": [("Overview", 40, 40), ("Pipeline", 160, 40), ("Console", 280, 40), ("Metrics", 40, 120), ("Deploy", 160, 120)],
        },
        {
            "name": "noisy_3d_hud_12px",
            "hard_mode": "noisy_3d_hud",
            "font_size": 12,
            "labels": [("Vertices", 40, 40), ("Edges", 160, 40), ("Faces", 280, 40), ("Camera", 40, 120), ("Render", 160, 120)],
        },
        {
            "name": "light_low_contrast_11px",
            "hard_mode": "light_low_contrast",
            "font_size": 11,
            "labels": [("Disabled", 40, 40), ("Archive", 160, 40), ("Optional", 280, 40), ("Caption", 40, 120), ("Details", 160, 120)],
        },
        {
            "name": "colored_pills_12px",
            "hard_mode": "colored_pills",
            "font_size": 12,
            "labels": [("Primary", 40, 40), ("Confirm", 160, 40), ("Delete", 280, 40), ("Warning", 40, 120), ("Upgrade", 160, 120)],
        },
    ]

    results = []
    total_queries = 0
    total_hits = 0
    total_ms = 0.0
    for v in variants:
        if "hard_mode" in v:
            frame, boxes = _make_hard_scene(v["labels"], mode=v["hard_mode"], font_size=v["font_size"])
        else:
            frame, boxes = _make_text_scene(v["labels"], bg=v["bg"], fg=v["fg"], font_size=v["font_size"], panel_rects=True)
        hits = 0
        errs = []
        t0 = time.perf_counter()
        misses = []
        for label, box in boxes.items():
            matches = find_text_in_image(frame, label, min_score=0.65)
            total_queries += 1
            if matches:
                ok, err = _hit_in_box(matches[0].center, box, margin=10)
                if ok:
                    hits += 1
                    total_hits += 1
                    errs.append(err)
                else:
                    misses.append(f"{label}(off {err:.1f}px)")
            else:
                misses.append(f"{label}(miss)")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms
        n = len(boxes)
        results.append(
            {
                "variant": v["name"],
                "hit_rate": round(hits / n, 3),
                "hits": hits,
                "total": n,
                "avg_err_px": round(sum(errs) / len(errs), 2) if errs else None,
                "avg_ms": round(elapsed_ms / n, 1),
                "misses": misses,
            }
        )

    return {
        "track": "A_grounding_precision",
        "overall_hit_rate": round(total_hits / max(1, total_queries), 3),
        "hits": total_hits,
        "total": total_queries,
        "avg_ms_per_query": round(total_ms / max(1, total_queries), 1),
        "variants": results,
    }


def bench_kv_track() -> dict:
    """Track B: Universal reading-order OCR & Key:Value extraction."""
    img = Image.new("RGB", (680, 260), (26, 28, 34))
    draw = ImageDraw.Draw(img)
    font = _load_font(15)
    expected = {
        "position": "-19.25 / 64.0 / 12.5",
        "facing": "west 98.4",
        "location_x": "3.50",
        "cpu": "42%",
        "status": "Bereit",
    }
    lines_in = [
        "Position: -19.25 / 64.0 / 12.5",
        "Facing: west 98.4",
        "Location X: 3.50",
        "CPU: 42%",
        "Status: Bereit",
    ]
    y = 24
    for ln in lines_in:
        draw.text((24, y), ln, fill=(235, 238, 242), font=font)
        y += 42
    frame = np.array(img)

    t0 = time.perf_counter()
    res = ocr_read_text(frame, min_conf=45.0, y_tol=14)
    kv = extract_key_values(res["text"])
    ms = (time.perf_counter() - t0) * 1000.0

    got = kv["fields"]
    key_hits = sum(1 for k in expected if k in got)
    exact_hits = sum(1 for k, v in expected.items() if got.get(k, "").strip() == v)
    return {
        "track": "B_universal_kv_reading",
        "elapsed_ms": round(ms, 1),
        "key_recall": round(key_hits / len(expected), 3),
        "exact_value_rate": round(exact_hits / len(expected), 3),
        "expected": expected,
        "got": got,
        "lines": res["lines"],
    }


def bench_icon_multiscale_track() -> dict:
    """Track C: Multi-scale icon template grounding across DPI/brightness shifts."""
    with tempfile.TemporaryDirectory() as td:
        store = IconStore(Path(td))
        # Build a crisp 32x32 distinctive UI icon (orange gear/plus emblem)
        icon = np.full((32, 32, 3), 38, dtype=np.uint8)
        cv2.circle(icon, (16, 16), 11, (255, 145, 35), -1)
        cv2.line(icon, (10, 16), (22, 16), (25, 25, 28), 3)
        cv2.line(icon, (16, 10), (16, 22), (25, 25, 28), 3)
        # save_from_frame expects a larger frame containing the icon at (cx, cy)
        seed = np.full((200, 200, 3), 38, dtype=np.uint8)
        seed[84:116, 84:116] = icon
        store.save_patch(seed, 100, 100, app="bench", name="accent_plus", size=32)

        cases = [
            ("scale_0.75", 0.75, 1.0),
            ("scale_1.00", 1.00, 1.0),
            ("scale_1.25_kde", 1.25, 1.0),
            ("scale_1.50", 1.50, 1.0),
            ("scale_1.00_dark", 1.00, 0.75),
        ]
        results = []
        hits = 0
        total_ms = 0.0
        for name, sc, br in cases:
            frame = np.full((480, 640, 3), 38, dtype=np.uint8)
            dim = max(8, int(round(32 * sc)))
            patch = cv2.resize(icon, (dim, dim), interpolation=cv2.INTER_CUBIC)
            patch = np.clip(patch.astype(np.float32) * br, 0, 255).astype(np.uint8)
            tx, ty = 320, 220
            frame[ty : ty + dim, tx : tx + dim] = patch
            gt_cx, gt_cy = tx + dim / 2.0, ty + dim / 2.0

            t0 = time.perf_counter()
            hit = store.match(frame, app="bench", name="accent_plus", min_score=0.72)
            ms = (time.perf_counter() - t0) * 1000.0
            total_ms += ms
            if hit.get("ok"):
                err = float(((hit["cx"] - gt_cx) ** 2 + (hit["cy"] - gt_cy) ** 2) ** 0.5)
                ok = err <= 4.0
                if ok:
                    hits += 1
                results.append({"case": name, "ok": ok, "score": round(hit["score"], 3), "err_px": round(err, 2), "ms": round(ms, 1)})
            else:
                results.append(
                    {
                        "case": name,
                        "ok": False,
                        "score": round(hit.get("score", 0.0), 3) if "score" in hit else None,
                        "err_px": None,
                        "ms": round(ms, 1),
                    }
                )

        return {
            "track": "C_icon_multiscale",
            "hit_rate": round(hits / len(cases), 3),
            "hits": hits,
            "total": len(cases),
            "avg_ms": round(total_ms / len(cases), 1),
            "cases": results,
        }


def bench_2560x1440_pipeline_track() -> dict:
    """Track D: Throughput on real PipeWire capture resolution (2560x1440)."""
    rng = np.random.default_rng(7)
    base = np.full((1440, 2560, 3), 30, dtype=np.uint8)
    # Add realistic UI blocks
    base[0:60, :] = (42, 46, 54)
    base[1380:1440, :] = (42, 46, 54)
    base[120:980, 80:720] = (50, 54, 62)
    base[120:980, 760:2480] = (24, 26, 30)
    # Small animated region
    curr = base.copy()
    curr[400:520, 900:1120] = rng.integers(80, 220, size=(120, 220, 3), dtype=np.uint8)

    t0 = time.perf_counter()
    for _ in range(10):
        ratio = compute_frame_diff_ratio(base, curr)
    diff_ratio_ms = ((time.perf_counter() - t0) * 1000.0) / 10.0

    t0 = time.perf_counter()
    for _ in range(10):
        rect = compute_dirty_rect(base, curr)
    dirty_rect_ms = ((time.perf_counter() - t0) * 1000.0) / 10.0

    t0 = time.perf_counter()
    enc_full = encode_jpeg_base64(curr, quality=70, max_width=1280)
    jpeg_full_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "track": "D_2560x1440_throughput",
        "diff_ratio_ms": round(diff_ratio_ms, 2),
        "diff_ratio_val": round(ratio, 5),
        "dirty_rect_ms": round(dirty_rect_ms, 2),
        "dirty_rect_ok": rect is not None,
        "jpeg_1280_ms": round(jpeg_full_ms, 2),
        "jpeg_1280_bytes": enc_full["bytes"],
    }


def bench_vlm_track() -> dict:
    """Track E (optional): Live local VLM grounding probe via FAST_CU_VLM_URL."""
    from fast_cu.local_vlm import ground_with_local_vlm, query_local_vlm, vlm_configured, vlm_status

    if not vlm_configured():
        return {"track": "E_local_vlm", "skipped": True, "reason": "FAST_CU_VLM_URL not set"}

    frame, boxes = _make_text_scene(
        [("Save", 80, 80), ("Cancel", 260, 80), ("Export", 460, 80)],
        size=(640, 240),
        bg=(32, 34, 38),
        fg=(235, 238, 242),
        font_size=18,
    )
    t0 = time.perf_counter()
    g = ground_with_local_vlm(frame, "Export button", timeout_s=15.0)
    g_ms = (time.perf_counter() - t0) * 1000.0
    g_ok, g_err = (False, None)
    if g.get("ok"):
        g_ok, g_err = _hit_in_box((g["cx"], g["cy"]), boxes["Export"], margin=18)

    t0 = time.perf_counter()
    q = query_local_vlm(frame, "List the three button labels separated by commas.", max_tokens=32, timeout_s=15.0)
    q_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "track": "E_local_vlm",
        "skipped": False,
        "status": vlm_status(),
        "ground_ok": g_ok,
        "ground_err_px": round(g_err, 1) if g_err is not None else None,
        "ground_ms": round(g_ms, 1),
        "ground_raw": g,
        "query_ok": q.get("ok", False),
        "query_ms": round(q_ms, 1),
        "query_text": q.get("text"),
    }


# Each prints one track and returns its weak areas.


def print_grounding(t: dict) -> list[str]:
    weakest = []
    print(f"[A] Grounding Precision: {t['hits']}/{t['total']} ({t['overall_hit_rate'] * 100:.1f}%) avg {t['avg_ms_per_query']} ms/query")
    for v in t["variants"]:
        flag = "OK" if v["hit_rate"] == 1.0 else "WEAK"
        print(
            f"    [{flag:4s}] {v['variant']:24s} {v['hits']}/{v['total']}  err={v['avg_err_px']}px  {v['avg_ms']}ms  misses={v['misses']}"
        )
        if v["hit_rate"] < 1.0:
            weakest.append(f"A:{v['variant']} ({v['hits']}/{v['total']}): {v['misses']}")
    return weakest


def print_kv(t: dict) -> list[str]:
    weakest = []
    print(
        f"[B] Universal KV Reading: key_recall={t['key_recall'] * 100:.1f}% exact={t['exact_value_rate'] * 100:.1f}% ({t['elapsed_ms']} ms)"
    )
    print(f"    expected: {t['expected']}")
    print(f"    got:      {t['got']}")
    if t["exact_value_rate"] < 1.0:
        weakest.append(f"B:kv_exact ({t['exact_value_rate'] * 100:.1f}%)")
    return weakest


def print_icons(t: dict) -> list[str]:
    weakest = []
    print(f"[C] Icon Multi-Scale: {t['hits']}/{t['total']} ({t['hit_rate'] * 100:.1f}%) avg {t['avg_ms']} ms")
    for c in t["cases"]:
        flag = "OK" if c["ok"] else "WEAK"
        print(f"    [{flag:4s}] {c['case']:18s} score={c['score']} err={c['err_px']}px {c['ms']}ms")
        if not c["ok"]:
            weakest.append(f"C:{c['case']} (score={c['score']})")
    return weakest


def print_throughput(t: dict) -> list[str]:
    weakest = []
    print(
        f"[D] 2560x1440 Throughput: diff_ratio={t['diff_ratio_ms']}ms  dirty_rect={t['dirty_rect_ms']}ms  jpeg_1280={t['jpeg_1280_ms']}ms ({t['jpeg_1280_bytes']} B)"
    )
    if t["jpeg_1280_ms"] > 25.0:
        weakest.append(f"D:jpeg_1280 ({t['jpeg_1280_ms']}ms)")
    return weakest


def print_vlm(t: dict) -> list[str]:
    weakest = []
    if t.get("skipped"):
        print(f"[E] Local VLM: skipped ({t.get('reason')})")
    else:
        print(
            f"[E] Local VLM: ground_ok={t['ground_ok']} err={t['ground_err_px']}px ({t['ground_ms']}ms)  query_ok={t['query_ok']} ({t['query_ms']}ms) text={t['query_text']!r}"
        )
        if not t["ground_ok"]:
            weakest.append(f"E:local_vlm_ground ({t['ground_raw']})")
    return weakest


PRINTERS = {
    "A_grounding_precision": print_grounding,
    "B_universal_kv_reading": print_kv,
    "C_icon_multiscale": print_icons,
    "D_2560x1440_throughput": print_throughput,
    "E_local_vlm": print_vlm,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-vlm", action="store_true", help="Also run optional local VLM probe")
    ap.add_argument("--save", type=str, default="", help="Save JSON report to path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    tracks = [
        bench_grounding_track(),
        bench_kv_track(),
        bench_icon_multiscale_track(),
        bench_2560x1440_pipeline_track(),
    ]
    if args.with_vlm:
        tracks.append(bench_vlm_track())
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    report = {"total_ms": total_ms, "tracks": tracks}
    print(f"fast-cu diagnostic benchmark completed in {total_ms} ms\n")

    weakest = [area for t in tracks for area in PRINTERS[t["track"]](t)]
    print("\n--- WEAKEST AREAS (Upgrade Targets) ---")
    if weakest:
        for w in weakest:
            print(f"  - {w}")
    else:
        print("  (none! raise benchmark difficulty further)")

    if args.save:
        out_p = Path(args.save)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
