#!/usr/bin/env python3
"""Repeatable, headless benchmark harness for fast-cu (RSI baseline & regression gate).

Tests real subsystems with objective metrics (accuracy, precision, latency, bytes):
1. Dark-UI OCR grounding & SoM noise filtering (real Tesseract on Blender-style dark panel)
2. Dirty-rect ROI compression & zero-math rx/ry roundtrip accuracy
3. Wait-until-settled animation detection overhead
4. AT-SPI2 tree diff byte reduction on a 300-node UI tree
5. Mid-batch emergency PAUSE abort safety gate
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fast_cu.atspi_tree import TreeNode, compute_tree_diff
from fast_cu.grounding import find_text_in_image, ocr_extract_marks
from fast_cu.policy import Policy
from fast_cu.safety import SafetyGuard
from fast_cu.server import FastCuRuntime
from fast_cu.vision import compute_dirty_rect, crop_rect, encode_jpeg_base64, wait_until_settled

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_dark_blender_panel(y_shift: int = 0) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Render a realistic dark Blender-style Transform panel + noisy icons."""
    w, h = 420, 380
    img = Image.new("RGB", (w, h), (52, 52, 52))
    draw = ImageDraw.Draw(img)
    font = _load_font(14)

    # Panel box
    top = 24 + y_shift
    draw.rectangle([10, top, w - 10, top + 270], fill=(61, 61, 61), outline=(40, 40, 40))
    draw.text((28, top + 10), "Transform", fill=(220, 220, 220), font=font)

    expected: dict[str, tuple[int, int]] = {"Transform": (62, top + 18)}
    rows = [
        ("Location", "0.68 m", 46),
        ("Rotation", "22.0°", 98),
        ("Scale", "0.420", 150),
        ("Delta", "0.000", 204),
    ]
    for label, val, dy in rows:
        ry = top + dy
        draw.text((52, ry), label, fill=(195, 195, 195), font=font)
        draw.rounded_rectangle([160, ry - 4, 360, ry + 20], radius=3, fill=(84, 84, 84))
        draw.text((230, ry), val, fill=(230, 230, 230), font=font)
        # Small distracting lock/keyframe icons
        draw.rectangle([372, ry + 2, 384, ry + 14], outline=(160, 160, 160))
        draw.ellipse([392, ry + 4, 400, ry + 12], fill=(210, 210, 210))
        expected[label] = (80, ry + 8)

    return np.asarray(img, dtype=np.uint8), expected


def bench_ocr_dark_ui() -> dict:
    panel0, exp0 = _render_dark_blender_panel(y_shift=0)
    panel1, exp1 = _render_dark_blender_panel(y_shift=26)  # Outliner shift!

    t0 = time.monotonic()
    marks = ocr_extract_marks(panel0, min_conf=55.0, max_marks=40)
    som_ms = round((time.monotonic() - t0) * 1000.0, 1)

    mark_labels = [m["label"].casefold() for m in marks]
    hits = 0
    for key in exp0:
        if any(key.casefold() in ml for ml in mark_labels):
            hits += 1
    recall = round(hits / len(exp0), 3)
    noise_marks = sum(1 for m in marks if len(m["label"]) == 1 and m["label"].upper() not in {"X", "Y", "Z"})

    # Measure anchor shift tracking accuracy
    t1 = time.monotonic()
    m_before = find_text_in_image(panel0, "Transform", min_score=0.7)
    m_after = find_text_in_image(panel1, "Transform", min_score=0.7)
    locate_ms = round((time.monotonic() - t1) * 1000.0 / 2.0, 1)

    shift_err_px = None
    if m_before and m_after:
        measured_shift = m_after[0].center[1] - m_before[0].center[1]
        shift_err_px = abs(measured_shift - 26)

    return {
        "ok": recall >= 0.75 and shift_err_px is not None and shift_err_px <= 4,
        "som_ms": som_ms,
        "locate_ms": locate_ms,
        "marks_count": len(marks),
        "noise_marks": noise_marks,
        "label_recall": recall,
        "shift_err_px": shift_err_px,
    }


def bench_ocr_dark_ui_small_low_contrast() -> dict:
    """Tougher generalization test: 11px low-contrast grey labels (Blender N-panel)."""
    w, h = 420, 260
    img = Image.new("RGB", (w, h), (48, 48, 48))
    draw = ImageDraw.Draw(img)
    font = _load_font(11)
    expected = ["Location X", "Rotation Y", "Scale Z", "Dimensions", "Viewport"]
    for i, lbl in enumerate(expected):
        draw.text((28, 22 + i * 38), lbl, fill=(175, 175, 175), font=font)
        draw.rounded_rectangle([140, 18 + i * 38, 340, 38 + i * 38], radius=3, fill=(76, 76, 76))
        draw.text((210, 22 + i * 38), "0.680", fill=(205, 205, 205), font=font)
    panel = np.asarray(img, dtype=np.uint8)

    t0 = time.monotonic()
    marks = ocr_extract_marks(panel, min_conf=55.0, max_marks=40)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    text_all = " ".join(m["label"].casefold() for m in marks)
    hits = sum(1 for k in expected if all(tok in text_all for tok in k.casefold().split()))
    recall = round(hits / len(expected), 3)
    return {"ok": recall >= 0.8, "ms": ms, "label_recall": recall, "marks_count": len(marks)}


def bench_dirty_roi_compression() -> dict:
    full_a = np.full((1440, 2560, 3), 40, dtype=np.uint8)
    full_b = full_a.copy()
    # Small popup/dropdown change (320x220)
    full_b[500:720, 900:1220] = (90, 140, 220)

    t0 = time.monotonic()
    full_enc = encode_jpeg_base64(full_b, quality=70, max_width=1280)
    full_ms = round((time.monotonic() - t0) * 1000.0, 1)

    t1 = time.monotonic()
    rect = compute_dirty_rect(full_a, full_b)
    assert rect is not None
    crop = crop_rect(full_b, rect)
    dirty_enc = encode_jpeg_base64(crop, quality=70, max_width=1280)
    dirty_ms = round((time.monotonic() - t1) * 1000.0, 1)

    # Zero-math rx/ry roundtrip check
    rt = FastCuRuntime()
    rt._last_obs_meta = {"offset": (rect.x, rect.y), "scale": dirty_enc["scale"]}
    target_x, target_y = rect.x + 120, rect.y + 80
    rx = int(round((target_x - rect.x) * dirty_enc["scale"]))
    ry = int(round((target_y - rect.y) * dirty_enc["scale"]))
    resolved = rt._resolve_point({"rx": rx, "ry": ry})
    err_px = abs(resolved[0] - target_x) + abs(resolved[1] - target_y) if resolved else 999

    savings_pct = round((1.0 - dirty_enc["bytes"] / max(1, full_enc["bytes"])) * 100.0, 1)
    return {
        "ok": savings_pct > 50.0 and err_px <= 1,
        "full_bytes": full_enc["bytes"],
        "dirty_bytes": dirty_enc["bytes"],
        "byte_savings_pct": savings_pct,
        "full_ms": full_ms,
        "dirty_ms": dirty_ms,
        "rx_ry_err_px": err_px,
    }


def bench_wait_until_settled() -> dict:
    # Simulate 3 animation frames followed by static settled frames
    seq = [
        np.full((120, 160, 3), 20, dtype=np.uint8),
        np.full((120, 160, 3), 80, dtype=np.uint8),
        np.full((120, 160, 3), 160, dtype=np.uint8),
        np.full((120, 160, 3), 220, dtype=np.uint8),
        np.full((120, 160, 3), 220, dtype=np.uint8),
        np.full((120, 160, 3), 220, dtype=np.uint8),
    ]
    idx = [0]

    def _get():
        f = seq[min(idx[0], len(seq) - 1)]
        idx[0] += 1
        return f

    res = wait_until_settled(_get, baseline=seq[0], stable_ms=60, timeout_ms=600, poll_ms=15)
    return {
        "ok": bool(res["settled"] and res["changed"]),
        "elapsed_ms": res["elapsed_ms"],
        "frames_seen": res["frames_seen"],
    }


def bench_atspi_tree_diff() -> dict:
    prev = [
        TreeNode(key=f"0.{i}:push button:Item{i}", index=i, role="push button", name=f"Item {i}", states=["enabled"]) for i in range(300)
    ]
    curr = list(prev)
    curr[10] = TreeNode(key=prev[10].key, index=10, role="push button", name="Item 10", states=["enabled", "focused"])
    curr.append(TreeNode(key="0.300:dialog:Save", index=300, role="dialog", name="Save", states=["enabled", "showing"]))

    full_json = json.dumps([n.to_compact("minimal") for n in curr])
    t0 = time.monotonic()
    diff = compute_tree_diff(prev, curr)
    diff_ms = round((time.monotonic() - t0) * 1000.0, 2)
    diff_json = json.dumps(diff)
    savings_pct = round((1.0 - len(diff_json) / max(1, len(full_json))) * 100.0, 1)
    return {
        "ok": savings_pct > 90.0 and len(diff["added"]) == 1 and len(diff["changed"]) == 1,
        "full_bytes": len(full_json),
        "diff_bytes": len(diff_json),
        "byte_savings_pct": savings_pct,
        "diff_ms": diff_ms,
    }


def bench_safety_mid_batch_abort() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = FastCuRuntime()
        rt.policy = Policy(allow_unguarded=True)
        rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")
        executed = []
        orig_exec = rt.execute_step

        def _wrapped(step: dict) -> dict:
            if len(executed) == 2:
                rt.safety.pause("bench simulated user takeover")
            res = orig_exec(step)
            executed.append((step.get("op"), res.get("ok"), res.get("paused", False)))
            return res

        rt.execute_step = _wrapped  # type: ignore[method-assign]
        steps = [{"op": "sleep_ms", "ms": 1} if i < 2 else {"op": "click", "x": 10, "y": 10} for i in range(10)]
        t0 = time.monotonic()
        out, _ = rt.handle_tool(
            "cu_batch",
            {"steps": steps, "stop_on_error": True, "require_window": False, "unguarded_reason": "headless benchmark, input is faked"},
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": (not out["ok"]) and len(executed) == 3 and executed[-1][2] is True,
            "steps_before_abort": len(executed),
            "elapsed_ms": elapsed_ms,
        }


def main() -> None:
    t_all = time.monotonic()
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "benchmarks": {
            "ocr_dark_ui": bench_ocr_dark_ui(),
            "ocr_dark_ui_11px_low": bench_ocr_dark_ui_small_low_contrast(),
            "dirty_roi_compression": bench_dirty_roi_compression(),
            "wait_until_settled": bench_wait_until_settled(),
            "atspi_tree_diff": bench_atspi_tree_diff(),
            "safety_mid_batch_abort": bench_safety_mid_batch_abort(),
        },
    }
    report["total_ms"] = round((time.monotonic() - t_all) * 1000.0, 1)
    report["passed"] = sum(1 for v in report["benchmarks"].values() if v.get("ok"))
    report["total"] = len(report["benchmarks"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = RESULTS_DIR / "latest.json"
    baseline_path = RESULTS_DIR / "baseline.json"
    latest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not baseline_path.exists():
        baseline_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"fast-cu benchmark: {report['passed']}/{report['total']} passed in {report['total_ms']} ms")
    for name, m in report["benchmarks"].items():
        status = "PASS" if m.get("ok") else "FAIL"
        print(f"  [{status}] {name}: {json.dumps(m)}")


if __name__ == "__main__":
    main()
