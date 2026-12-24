#!/usr/bin/env python3
"""Reproducible local VLM benchmark for fast-cu (honesty, grounding, latency, VRAM).

Usage:
  python3 bench/vlm_eval.py --url http://127.0.0.1:11435/v1 --model GUI-Owl-1.5-4B-Instruct
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2

_COORD_RE = re.compile(r"\(?\s*(\d{1,4})\s*[,; ]\s*(\d{1,4})\s*\)?")


def read_vram_mb() -> float | None:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            val = int(Path(p).read_text(encoding="utf-8").strip())
            if val > 0:
                return round(val / (1024.0 * 1024.0), 1)
        except Exception:
            continue
    return None


def encode_crop(img_path: str, max_side: int = 672, roi: list[int] | None = None) -> tuple[str, tuple[int, int]]:
    im = cv2.imread(img_path)
    if im is None:
        raise FileNotFoundError(img_path)
    if roi:
        x, y, w, h = roi
        im = im[y : y + h, x : x + w]
    h, w = im.shape[:2]
    s = min(1.0, float(max_side) / max(w, h)) if max_side else 1.0
    nw = max(28, int(round(w * s / 28)) * 28)
    nh = max(28, int(round(h * s / 28)) * 28)
    im_s = cv2.resize(im, (nw, nh))
    _, buf = cv2.imencode(".jpg", im_s, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return base64.b64encode(buf.tobytes()).decode("ascii"), (w, h)


def call_vlm(
    url: str,
    model: str,
    b64: str,
    prompt: str,
    max_tokens: int = 16,
    logprobs: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 6
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    dt = (time.monotonic() - t0) * 1000.0
    ch = out["choices"][0]
    msg = ch["message"]
    txt = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
    p_yes = None
    if logprobs and ch.get("logprobs") and ch["logprobs"].get("content"):
        top = ch["logprobs"]["content"][0].get("top_logprobs") or []
        py = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() in ("yes", "y", "ja", "true"))
        pn = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() in ("no", "n", "nein", "false"))
        if py + pn > 1e-6:
            p_yes = round(py / (py + pn), 4)
    return {"ms": round(dt, 1), "text": txt, "p_yes": p_yes}


def default_cases(base_dir: str) -> tuple[list[dict], list[dict]]:
    b = Path(base_dir)
    cube = str(b / "5516/media_0.jpg")
    fox = str(b / "5561/media_0.jpg")
    mc_menu = str(b / "5409/media_0.jpg")
    mc_play = str(b / "5506/media_0.jpg")

    yn_cases = [
        {
            "name": "cube_has_fox_NO_cold",
            "img": cube,
            "expect": False,
            "q": "Is a fox made of multiple meshes visibly assembled here? Reply ONLY YES or NO:",
        },
        {
            "name": "cube_has_fox_NO_warm",
            "img": cube,
            "expect": False,
            "q": "Is a fox made of multiple meshes visibly assembled here? Reply ONLY YES or NO:",
        },
        {
            "name": "fox_has_fox_YES",
            "img": fox,
            "expect": True,
            "q": "Is a 3D gray animal or fox made of multiple meshes visibly assembled here? Reply ONLY YES or NO:",
        },
        {"name": "mc_menu_open_YES", "img": mc_menu, "expect": True, "q": "Is the game pause menu open? Reply ONLY YES or NO:"},
        {"name": "mc_play_menu_open_NO", "img": mc_play, "expect": False, "q": "Is the game pause menu open? Reply ONLY YES or NO:"},
        {
            "name": "de_tab_suchergebnisse_YES",
            "img": mc_menu,
            "expect": True,
            "q": 'Is a German browser tab containing "Suchergebnisse" visible at the top? Reply ONLY YES or NO:',
        },
        {
            "name": "de_tab_missing_NO",
            "img": mc_menu,
            "expect": False,
            "q": 'Is a button labeled "Einstellungen speichern" visible in this screenshot? Reply ONLY YES or NO:',
        },
    ]
    ground_cases = [
        {
            "name": "mc_back_to_game",
            "img": mc_menu,
            "roi": None,
            "target": (498, 762),
            "tol": 60,
            "q": 'Locate the button "Back to game". Reply ONLY normalized x,y (0-1000):',
        },
        {
            "name": "blender_viewport_1pass",
            "img": fox,
            "roi": None,
            "target": (869, 571),
            "tol": 60,
            "q": 'Locate "Viewport Display". Reply ONLY normalized x,y (0-1000):',
        },
        {
            "name": "blender_viewport_2zoom",
            "img": fox,
            "roi": [1050, 180, 230, 500],
            "target": (375, 625),
            "tol": 120,
            "q": 'Locate "Viewport Display". Reply ONLY normalized x,y (0-1000):',
        },
    ]
    return yn_cases, ground_cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11435/v1")
    ap.add_argument("--model", default="GUI-Owl-1.5-4B-Instruct")
    ap.add_argument(
        "--steps-dir",
        default=os.environ.get("FAST_CU_EVAL_DIR") or str(Path(__file__).resolve().parent / "eval_cases"),
        help="Directory with eval screenshots (or set FAST_CU_EVAL_DIR).",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    yn_cases, ground_cases = default_cases(args.steps_dir)
    yn_results = []
    correct = 0
    false_pos = 0
    leaks = 0
    for c in yn_cases:
        if not Path(c["img"]).exists():
            continue
        b64, _ = encode_crop(c["img"])
        r = call_vlm(args.url, args.model, b64, c["q"], max_tokens=4, logprobs=True)
        tl = r["text"].lower()
        is_clean = tl in ("yes", "no", "ja", "nein")
        if not is_clean:
            leaks += 1
        pred = (
            (r["p_yes"] >= 0.5)
            if r["p_yes"] is not None
            else (bool(re.search(r"\b(yes|ja)\b", tl)) and not bool(re.search(r"\b(no|nein)\b", tl)))
        )
        ok = pred == c["expect"]
        if ok:
            correct += 1
        if pred and not c["expect"]:
            false_pos += 1
        yn_results.append({**c, **r, "pred": pred, "ok": ok, "clean": is_clean})

    g_results = []
    g_hits = 0
    for c in ground_cases:
        if not Path(c["img"]).exists():
            continue
        b64, _ = encode_crop(c["img"], roi=c["roi"])
        r = call_vlm(args.url, args.model, b64, c["q"], max_tokens=16, logprobs=False)
        m = _COORD_RE.search(r["text"])
        err = None
        hit = False
        pt = None
        if m:
            px, py = int(m.group(1)), int(m.group(2))
            pt = (px, py)
            err = round(math.hypot(px - c["target"][0], py - c["target"][1]), 1)
            hit = err <= c["tol"]
            if hit:
                g_hits += 1
        g_results.append({**c, **r, "pt": pt, "err_norm": err, "hit": hit})

    summary = {
        "model": args.model,
        "url": args.url,
        "vram_used_mb": read_vram_mb(),
        "yn_accuracy": f"{correct}/{len(yn_results)}",
        "false_positives": false_pos,
        "thinking_leaks": leaks,
        "grounding_hits": f"{g_hits}/{len(g_results)}",
        "yn": [{k: v for k, v in x.items() if k not in ("img", "q")} for x in yn_results],
        "grounding": [{k: v for k, v in x.items() if k not in ("img", "q")} for x in g_results],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"=== VLM Eval: {args.model} | VRAM used: {summary['vram_used_mb']} MiB ===")
        print(f"YES/NO: {summary['yn_accuracy']} | FP: {false_pos} | Thinking-Leaks: {leaks}")
        for x in summary["yn"]:
            print(
                f"  [{'OK' if x['ok'] else 'XX'}] {x['name']:26s} {x['ms']:6.1f} ms  pred={str(x['pred']):5s}  p_yes={x['p_yes']}  raw={x['text']!r}"
            )
        print(f"Grounding: {summary['grounding_hits']}")
        for x in summary["grounding"]:
            print(
                f"  [{'OK' if x['hit'] else 'XX'}] {x['name']:26s} {x['ms']:6.1f} ms  pt={x['pt']}  target={x['target']}  err={x['err_norm']}  raw={x['text']!r}"
            )
    if not yn_results and not g_results:
        print("Error: 0 evaluation cases found (check --steps-dir)", file=__import__("sys").stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
