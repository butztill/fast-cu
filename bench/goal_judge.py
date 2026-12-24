#!/usr/bin/env python3
"""Compare ways to ask a model whether a goal is reached, on the states along right and wrong ways through the goal_bench tasks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
# "=x" clicks the text x exactly, "#n" the nth button, "@i:x" types x into the ith field, "!js" runs a script
WAYS = {
    "form": ["@0:Berlin", "=Express", "=Continue"], "agree": ["!ag.click()", "#0"], "menu": ["=Tools", "=Export"], "cookie": ["=Accept", "=Rivers of Europe"],
    "tabs": ["=Display", "=Dark mode"], "search": ["@0:Dune", "Enter"], "slow": ["=Open files", "wait", "=Report.pdf"], "del": ["#1"],
    "counter": ["#1", "#1", "#1", "=Order"], "login": ["@0:sam", "@1:4711", "#0"], "dialog": ["#0", "=Save"], "accordion": ["How do I return"],
    "slowload": ["#0", "wait", "wait", "wait", "=Install update 2.1"], "cart": ["#1", "#2"], "radio": ["=A5", "=Save"], "wizard": ["=Next", "=Next", "=Finish"],
    "language": ["=English", "=German", "=Apply"], "contact": ["@0:anna", "=Anna Berg"], "calendar": ["=Next month", "=17"], "volume": ["#1", "#1", "#1"],
    "rename": ["@0:Budget", "#0"], "archive": ["=Photos from the trip", "=Archive"], "switches": ["#0", "#1"], "delete": ["#0", "=Delete for good"],
    "flight": ["#1"], "message": ["@0:See you at 8", "=Send"], "export": ["=File", "=Export as...", "=PDF"],
}  # fmt: skip
# the same with a mistake at the end
WRONG = {
    "del": ["#0"], "counter": ["#1", "#1", "#1", "#1", "=Order"], "radio": ["=A4", "=Save"], "cart": ["#0", "#1"], "dialog": ["#0", "=Discard"],
    "accordion": ["Where is my order"], "language": ["=English", "=French", "=Apply"], "contact": ["=Tom Reed"], "calendar": ["=17"],
    "volume": ["#1", "#1", "#1", "#1"], "rename": ["#0"], "archive": ["=Lunch on Friday?", "=Archive"], "switches": ["#0", "#1", "#1"],
    "delete": ["#1"], "flight": ["#0"], "message": ["@0:See you", "=Send"], "export": ["=File", "=Export as...", "=PNG"], "login": ["@0:sam", "@1:4712", "#0"],
}  # fmt: skip
QUESTIONS = {  # "now" is the one cu_goal asks, filled in below
    "now": "",
    "again": "Do not act now. Goal: {goal}\nActions so far:\n{done}\nDid these actions, together with what the screen shows, do everything the goal asks for? Reply ONLY YES or NO:",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:11435/v1")
    ap.add_argument("--browser")
    ap.add_argument("--max-side", type=int, default=1288)
    ap.add_argument("--out")
    args = ap.parse_args()
    from goal_bench import Screen
    from goal_tasks import TASKS
    from goal_tasks import page as build
    from playwright.sync_api import sync_playwright

    from fast_cu import goal_commands, goal_model, goal_screen, local_vlm

    QUESTIONS["now"] = goal_model._DONE_QUESTION
    rows = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.browser)
        todo = [(task, ways[task[0]]) for ways in (WAYS, WRONG) for task in TASKS if task[0] in ways]
        for (name, _group, body, goal, check), way in todo:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.set_default_timeout(5000)
            page.set_content(build(body))
            screen, history = Screen(page), []
            before = screen.get_latest().image
            for step in ["start", *way]:
                if step == "wait":
                    page.wait_for_timeout(1500)
                elif step == "Enter":
                    page.keyboard.press("Enter")
                    history.append("key enter changed the screen")
                elif step.startswith("!"):
                    page.evaluate(step[1:])
                    history.append("click on a spot without text changed the screen")
                elif step.startswith("@"):
                    nth, text = step[1:].split(":")
                    field = page.locator("input:visible, textarea:visible").nth(int(nth))
                    field.click()
                    page.keyboard.press("Control+a")
                    page.keyboard.type(text)
                    history += ["click put the focus into an input field", f'type "{text}" changed the screen']
                elif step != "start":
                    if step.startswith("#"):
                        spot = page.locator("button:visible").nth(int(step[1:]))
                    else:
                        spot = page.get_by_text(step.lstrip("="), exact=step.startswith("=")).locator("visible=true").last
                    box = spot.bounding_box()
                    x, y = int(box["x"] + min(box["width"], 120) / 2), int(box["y"] + box["height"] / 2)
                    label, beside = goal_screen.label_at(before, x, y)
                    page.mouse.click(x, y)
                    where = f'"{label}"' + (f' beside "{beside}"' if beside else "") if label else "a spot without text"
                    history.append(f"click on {where} changed the screen")
                page.wait_for_timeout(200)
                now = screen.get_latest().image
                if goal_screen.differs(before, now):
                    history += goal_screen.text_change(before, now)
                before = now
                reached = bool(page.evaluate(f"!!({check})"))
                enc = local_vlm._encode_aligned_cached(now, None, max_side=args.max_side, align=28, quality=75, use_cache=False)
                done = "\n".join(f"- {h}" for h in history[-8:]) or "(none yet)"
                row = {"task": name, "step": step, "reached": reached, "history": list(history)}
                for key, question in QUESTIONS.items():
                    text = question.format(goal=goal, done=done)
                    image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc['data_base64']}"}}
                    messages = [
                        {"role": "system", "content": goal_commands.SYSTEM_PROMPT},
                        {"role": "user", "content": [image, {"type": "text", "text": text}]},
                    ]
                    payload = {
                        "messages": messages,
                        "temperature": 0,
                        "max_tokens": 2,
                        "logprobs": True,
                        "top_logprobs": 20,
                        "cache_prompt": True,
                    }
                    data, _ms = local_vlm._post_chat(args.url, payload, timeout_s=200)
                    top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                    p = {w: sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == w) for w in ("yes", "no")}
                    row[key] = round(p["yes"] / ((p["yes"] + p["no"]) or 1), 3)
                rows.append(row)
                print(name, step, reached, {k: row[k] for k in QUESTIONS}, flush=True)
            page.close()
        browser.close()
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for key in QUESTIONS:
        score = {done: sorted((r[key] for r in rows if r["reached"] is done), reverse=True) for done in (True, False)}
        cut = max(score.get(False) or [0])
        print(
            f"{key}: finished {score.get(True)}\n   not finished, highest: {score.get(False, [])[:12]}\n   finished states above every unfinished one: {sum(v > cut for v in score.get(True, []))} of {len(score.get(True, []))}"
        )


if __name__ == "__main__":
    main()
