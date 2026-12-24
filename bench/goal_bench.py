#!/usr/bin/env python3
"""Whole cu_goal tasks on small web pages in a hidden browser: how many are solved, and does cu_goal notice?

Needs `pip install playwright`, a Chromium-based browser and a running local model. Nothing opens on your screen.

Usage:
  python3 bench/goal_bench.py --url http://127.0.0.1:11435/v1 --browser /usr/bin/chromium
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
_KEYS = {
    "ctrl": "Control",
    "shift": "Shift",
    "alt": "Alt",
    "enter": "Enter",
    "return": "Enter",
    "tab": "Tab",
    "esc": "Escape",
    "escape": "Escape",
    "space": "Space",
    "backspace": "Backspace",
    "delete": "Delete",
    "home": "Home",
    "end": "End",
    "pagedown": "PageDown",
    "pageup": "PageUp",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}


class Screen:
    """Stands in for the screen capture: the picture of a browser page."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.last: Any = None

    def get_latest(self) -> Any:
        png = np.frombuffer(self.page.screenshot(), np.uint8)
        image = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.last is None or not np.array_equal(image, self.last.image):
            self.last = SimpleNamespace(image=image, seq=self.last.seq + 1 if self.last else 1)
        return self.last


# What a browser tells accessibility tools about a page, in short.
_CONTROLS_JS = """() => [...document.querySelectorAll('button,input,select,textarea,a,[onclick]')].map(e => {
  const r = e.getBoundingClientRect(), t = e.type || '', tag = e.tagName;
  const role = t == 'checkbox' ? 'check box' : t == 'radio' ? 'radio button' : tag == 'SELECT' ? 'combo box' : tag == 'A' ? 'link'
    : tag == 'INPUT' || tag == 'TEXTAREA' ? 'entry' : 'push button';
  const name = e.closest('label')?.innerText || e.placeholder || (tag == 'SELECT' ? '' : e.innerText) || '';
  return {role, name: name.trim(), on: t == 'checkbox' || t == 'radio' ? e.checked : null, box: [r.x, r.y, r.width, r.height].map(Math.round)};
}).filter(c => c.box[2] > 0 && c.box[3] > 0 && c.box[1] >= 0 && c.box[1] + c.box[3] <= innerHeight)"""


def execute(page: Any, screen: Screen, step: dict[str, Any]) -> dict[str, Any]:
    from fast_cu.grounding import find_text_in_image

    op = step["op"]
    try:
        if op == "click":
            page.mouse.click(step["x"], step["y"], button=step["button"], click_count=step["count"])
        elif op == "click_text":
            image = screen.get_latest().image
            found = find_text_in_image(image, step["text"]) or find_text_in_image(image, step["text"], full=True)
            if not found:
                return {"ok": False, "error": "not found"}
            page.mouse.click(*found[0].center)
        elif op == "type":
            page.keyboard.type(step["text"])
            if step["submit"]:
                page.keyboard.press("Enter")
        elif op == "key":
            page.keyboard.press("+".join(_KEYS.get(k, k) for k in step["combo"].lower().split("+")))
        elif op == "scroll":
            page.mouse.move(400, 400)
            page.mouse.wheel(0, 100 * step["count"] * {"down": 1, "up": -1}.get(step["direction"], 0))
        else:
            return {"ok": False, "error": f"{op} does nothing here"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:80]}
    return {"ok": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:11435/v1")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--browser", help="path of the browser, if Playwright has not installed one")
    ap.add_argument("--group", choices=("known", "new", "unseen"), help="only these tasks (default: all)")
    ap.add_argument("--only", help="task names, separated by commas")
    ap.add_argument("--max-side", type=int, help="longest side of the picture the model gets (default: that of cu_goal)")
    ap.add_argument("--controls", action="store_true", help="tell cu_goal the real controls, like a program with accessibility switched on")
    ap.add_argument("--repo", default=str(HERE.parent), help="fast-cu checkout to test, to compare versions")
    ap.add_argument("--out", help="write all results as JSON to this file")
    args = ap.parse_args()

    os.environ.update(FAST_CU_VLM_URL=args.url, FAST_CU_VLM_MODEL=args.model)
    os.environ.setdefault("FAST_CU_VLM_BACKEND", "llama")
    sys.path.insert(0, args.repo)
    from goal_tasks import TASKS
    from goal_tasks import page as build
    from playwright.sync_api import sync_playwright

    from fast_cu import local_vlm
    from fast_cu.agent_loop import run_local_goal
    from fast_cu.fast_start import EpochController

    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser)
        for name, group, body, goal, check in TASKS:
            if (args.group and group != args.group) or (args.only and name not in args.only.split(",")):
                continue
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.set_content(build(body))
            screen = Screen(page)
            rt = MagicMock(epoch=EpochController(lambda: False), capture=screen, user_wants_stop=lambda: False)
            rt.safety.check.return_value = None
            rt.execute_step = lambda step, page=page, screen=screen: execute(page, screen, step)
            if args.controls:
                from fast_cu.controls import Control

                rt.visible_controls = lambda page=page: [
                    Control(c["role"], c["name"], tuple(c["box"]), c["on"]) for c in page.evaluate(_CONTROLS_JS)
                ]
            else:
                rt.visible_controls = lambda: []
            calls: list[float] = []

            def chat(*a: Any, calls: list[float] = calls, **k: Any) -> tuple[dict, float]:
                data, ms = local_vlm._post_chat(*a, **{**k, "timeout_s": 300.0})
                calls.append(ms)
                return data, ms

            extra = {"max_side": args.max_side} if args.max_side else {}
            t0 = time.monotonic()
            res = run_local_goal(rt, goal=goal, max_steps=15, timeout_s=300.0, post_chat_fn=chat, **extra)
            seconds = time.monotonic() - t0
            solved = bool(page.evaluate(f"!!({check})"))
            said = res.get("status") or res.get("error")
            results.append(
                {
                    "task": name,
                    "group": group,
                    "solved": solved,
                    "said": said,
                    "steps": res.get("steps_run"),
                    "seconds": round(seconds, 1),
                    "call_ms": [round(c) for c in calls],
                    "trace": res.get("trace"),
                }
            )
            print(
                f"{name:10} {group:5} {'solved' if solved else 'FAILED':6} says {said:9} {res.get('steps_run'):2} steps {seconds:6.1f} s",
                flush=True,
            )
            page.close()
            if args.out:  # after every task, so that a stopped run keeps its traces
                Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        browser.close()

    for group in ("known", "new", "unseen"):
        if rows := [r for r in results if r["group"] == group]:
            done = [r for r in rows if r["said"] == "done"]
            print(
                f"{group}: {sum(r['solved'] for r in rows)} of {len(rows)} solved, {sum(r['solved'] for r in done)} of them reported as done, "
                f"{sum(not r['solved'] for r in done)} wrongly reported as done, "
                f"model call {np.median([c for r in rows for c in r['call_ms']] or [0]):.0f} ms (median), {sum(r['seconds'] for r in rows):.0f} s in all"
            )


if __name__ == "__main__":
    main()
