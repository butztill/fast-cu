"""Saving what was just done as a skill, and replaying it with a look at the screen before every step.

A replay sends its input through the same `execute_step` as everything else, so permissions, the user's
confirmations, pause and cancel apply to it as to any other action. A recorded "yes" is not stored.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

from . import deps, grounding, look
from .batch_helpers import window_hit
from .policy import Denied
from .recorder import NOTE, Entry, _portable_condition, brief, unpack, window_changed

_REACT_S = 6.0  # for a window to open, a page to load, a button to appear
_RAISE_AFTER_S = 1.0  # a window that the last step opened comes by itself
_ELSE_AFTER_S = 1.5  # then look for the text instead of the picture
_CHECK_S = 10.0
_CONDITIONS = {"text", "gone", "window", "vlm", "color"}
_SAVE_AGAIN = " When the task is done, cu_skill_save with the same name and without steps stores the repaired version."


class ReplayMixin:
    """Part of FastCuRuntime; relies on the state set up in runtime.py."""

    # --- saving ---

    def _save_skill(self, args: dict) -> dict:
        name = str(args.get("name", ""))
        steps, check = args.get("steps"), args.get("check")
        given = {str(k): str(v) for k, v in (args.get("params") or {}).items()}
        if steps:
            if given or check or args.get("drop"):
                return {"ok": False, "error": "params, check and drop are for a recorded task; leave out steps to save what was just done"}
            return self.skills.save(name, steps, str(args.get("description", "")), bool(args.get("keep", False)), triggers=args.get("triggers"))
        old = self.skills.load(name) or {}
        old = old if old.get("recorded") else {}
        entries = self.recorder.entries
        if not entries and old and (given or check or args.get("drop")):  # change the saved one
            entries = [Entry(s, sent=True, done=True) for s in old["steps"]]
        if not entries:
            return {"ok": False, "error": "nothing was recorded; do the task first, or pass steps"}
        if check is not None and (why := self._check_problem(check)):
            return {"ok": False, "error": why}
        drop = {int(i) for i in args.get("drop") or []}
        if len(drop & set(range(len(entries)))) == len(entries):
            return {"ok": False, "error": "no step would be left"}
        # strict, because a check that also accepts a similar text says nothing
        done = {"min_score": 0.85, **_portable_condition(check, self._active_app_and_rect({})[1])} if check is not None else old.get("check")
        made = self.recorder.compile(given, drop, entries, done)
        if made.get("error"):
            return {"ok": False, **made, "hint": "Nothing was saved. Save again with drop:[numbers] to leave steps out."}
        still = {k: v for k, v in (old.get("params") or {}).items() if "{" + k + "}" in repr(made["steps"])}
        params = {**still, **made["params"]}
        res = self.skills.save(
            name, made["steps"],
            str(args.get("description") or old.get("description") or ""),
            bool(args.get("keep", old.get("keep", False))),
            triggers=args.get("triggers", old.get("triggers")),
            recorded={"params": params, "check": made["check"]},
        )
        self.recorder.clear()
        out = {**res, "params": params, "steps": [f"{i}: {brief(s)}" for i, s in enumerate(made["steps"])]}
        out.update({k: made[k] for k in ("warnings", "unchecked") if made[k]})
        out["hint"] = ("Steps that do not belong to the task: save again under this name with drop:[numbers]. "
                       "Values that differ next time: params:{name: value as typed}. Typed text that never showed on the screen was not stored; its params are needed for each run.")
        return out

    def _check_problem(self, check: Any) -> str:
        """The condition for "done" has to hold now, otherwise it is wrong or the task is not done."""
        if not isinstance(check, dict) or not any(check.get(k) for k in _CONDITIONS) or check.get("changed"):
            return f"check needs one or more of {', '.join(sorted(_CONDITIONS))}"
        frame = self.capture.get_latest()
        met, why = self._expect_met(self._in_window(check), None, frame) if frame is not None else (False, "no frame")
        return "" if met else f"nothing was saved: check does not hold on the screen now ({why})"

    # --- replaying ---

    def _run_skill(self, args: dict) -> dict:
        name, given = str(args.get("name", "")), args.get("params") or {}
        skill = self.skills.load(name)
        if skill is None or not skill.get("recorded"):
            return self.skills.run(name, given, self.execute_step)
        want = args.get("require_window")
        want = want.strip() if isinstance(want, str) else ""
        steps, first = skill["steps"], int(args.get("from_step", 0))
        needed = {k: v for k, v in (skill.get("params") or {}).items() if k not in given and any("{" + k + "}" in repr(s) for s in steps[first:])}
        if needed:
            return {"ok": False, "error": "nothing was sent: these params are needed", "params": needed}
        if unknown := set(given) - set(skill.get("params") or {}):
            return {"ok": False, "error": f"nothing was sent: the skill has no params {sorted(unknown)}", "params": skill.get("params") or {}}
        if not 0 <= first < len(steps):
            return {"ok": False, "error": f"nothing was sent: from_step must be 0 to {len(steps) - 1}"}
        apps = [str((s.get(NOTE) or {}).get("app") or "") for s in steps[first:] if s.get("op") != "focus_window"]
        if want and not want.lower().startswith("title:"):
            if other := sorted({a for a in apps if a and not window_hit(want, {"app_id": a})}):
                return {"ok": False, "error": f"nothing was sent: this task also uses {', '.join(other)}. Leave out require_window; every step is checked against the window it was recorded in"}
        elif not want and not all(apps):
            return {"ok": False, "error": "nothing was sent: the window of some steps is unknown; pass require_window"}
        if first == 0:
            self.recorder.clear()
        started = time.monotonic()
        for i in range(first, len(steps)):
            sent = self.recorder.sent
            try:
                with self.recorder:
                    res = self._replay_step(_fill(steps[i], given), steps[i + 1] if i + 1 < len(steps) else None, want, i == first)
            except Denied as exc:
                res = {"ok": False, "denied": True, "error": str(exc)}
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            was_sent = self.recorder.sent > sent
            if res.get("ok") or was_sent:
                self.recorder.add(Entry(steps[i], sent=True, done=True))  # so that a repaired task can be saved again
            if not res.get("ok"):
                done = "its input was sent" if was_sent else "nothing was sent for it"
                out = {**{k: v for k, v in res.items() if k in ("denied", "cancelled", "aborted", "paused", "window_mismatch", "epoch_mismatch")},
                       "ok": False, "skill": skill["name"], "failed_step": i, "do": brief(steps[i]), "error": f"step {i}: {res.get('error', 'failed')} ({done})",
                       "still_to_do": [f"{n}: {brief(s)}" for n, s in enumerate(steps) if n > i][:20]}
                if not res.get("denied"):
                    out["hint"] = _what_next(i, len(steps), was_sent)
                return out
        out = {"ok": True, "skill": skill["name"], "steps": len(steps) - first, "ms": round((time.monotonic() - started) * 1000)}
        if check := skill.get("check"):
            if why := self._wait_for(lambda: self._holds(_fill(check, given)), _CHECK_S):
                return {**out, "ok": False, "error": f"all steps ran, but the result is not there: {why}"}
            out["checked"] = True
        self.skills.mark_used(name)
        self.recorder.clear()
        return out

    def _holds(self, cond: dict) -> str:
        frame = self.capture.get_latest()
        if frame is None:
            return "no picture of the screen"
        met, why = self._expect_met(self._in_window(cond), None, frame)
        return "" if met else why

    def _wait_for(self, missing: Any, timeout_s: float) -> str:
        """Ask `missing` until it returns "" (then so does this) or the time is over (then its last answer)."""
        cancelled = self._cancel_check()
        deadline = time.monotonic() + timeout_s
        while why := missing():
            if cancelled() or self.user_wants_stop():
                return "stopped"
            if time.monotonic() >= deadline:
                return why
            time.sleep(0.04)
        return ""

    def _replay_step(self, step: dict, following: Optional[dict], want: str, first: bool) -> dict:
        note = step.get(NOTE) or {}
        step = {k: v for k, v in step.items() if k != NOTE}
        app = str(note.get("app") or "")
        op = str(step.get("op", ""))
        if isinstance(step.get("expect"), dict):
            step["expect"] = {**step["expect"], "within_ms": max(int(step["expect"].get("within_ms", 0)), int(_REACT_S * 1000))}
        if op in ("wait_for_text", "assert_text"):
            step = {**step, "op": "wait_for_text", "timeout_ms": max(int(step.get("timeout_ms", 0)), int(_REACT_S * 1000))}
        if op == "focus_window":
            self._batch_require_window = want
        else:
            if why := self._reach_window(app, want, first):
                return {"ok": False, "window_mismatch": True, "error": why}
            self._batch_require_window = want or app
        self._batch_guard_checked = False
        if "look" in note:
            point, other, why = self._find_again(note, step)
            if other is not None:
                return other
            if point is None:
                return {"ok": False, "error": why}
            step = _at(step, *point)
        else:
            if "at" in note:
                rect = self._active_app_and_rect({})[1]
                if rect is None:
                    return {"ok": False, "error": "the position of the window is unknown"}
                step = _at(step, rect["x"] + note["at"][0], rect["y"] + note["at"][1])
            self._let_settle()
        before, rect = self.capture.get_latest(), self._active_app_and_rect({})[1]
        res = self.execute_step(step)
        # The next picture shows by itself whether this step worked. Where none follows, the screen has to react as it did.
        if res.get("ok") and note.get("changes") and "look" not in ((following or {}).get(NOTE) or {}) and before is not None and rect:
            def _unchanged() -> str:
                now = self.capture.get_latest()
                return "" if now is not None and window_changed(before.image, now.image, rect) else "nothing changed on the screen, unlike when it was recorded"
            if why := self._wait_for(_unchanged, _REACT_S):
                return {**res, "ok": False, "error": why}
        return res

    def _reach_window(self, app: str, want: str, first: bool) -> str:
        raise_at = time.monotonic() + (0.0 if first else _RAISE_AFTER_S)

        def _elsewhere() -> str:
            nonlocal raise_at
            now = time.monotonic()
            hit, active = self._active_matches(want or app, refocus=now >= raise_at)
            if now >= raise_at:
                raise_at = now + 2.0
            if hit and window_hit(app, active):
                return ""
            return f"needs a window of '{app or want}', active is '{(active or {}).get('app_id')}'; open it first"

        return self._wait_for(_elsewhere, _REACT_S)

    def _let_settle(self) -> None:
        def _picture() -> Any:
            frame = self.capture.get_latest()
            return frame.image if frame is not None else None

        if _picture() is not None:
            deps.wait_until_settled(get_frame=_picture, stable_ms=80, timeout_ms=1000)

    def _find_again(self, note: dict, step: dict) -> tuple[Optional[tuple[int, int]], Optional[dict], str]:
        """Where the recorded place is now: (point, None, ""). Or the result of the step that looked for its text
        instead of the picture: (None, result, ""). Or (None, None, reason)."""
        picture, spot = unpack(note["look"]["png"]), tuple(note["look"]["spot"])
        around = (unpack(note["field"]["png"]), tuple(note["field"]["spot"])) if "field" in note else None
        pointer = tuple(note["look"]["pointer"]) if "pointer" in note["look"] else None
        label = str(note.get("label") or "")
        else_at = time.monotonic() + _ELSE_AFTER_S
        point = other = moved_to = None
        uncovered = pointer is not None

        def _is_it(image: Any, x: int, y: int) -> bool:
            sure = look.is_there(image, picture, spot, x, y, (pointer, self.pointer_near(x, y)))
            if not label or not (sure or look.alike(image, picture, spot, x, y)):
                return sure
            now = grounding.read_label(*look.cut(image, x, y))[0]
            if sure:  # one digit is hardly any ink; everything else was compared better than reading could
                return not now or re.findall(r"\d+", now) == re.findall(r"\d+", label)
            return now == label and sum(ch.isalnum() for ch in now) > 1

        def _missing() -> str:
            nonlocal point, other, moved_to, else_at, uncovered
            frame, rect = self.capture.get_latest(), self._active_app_and_rect({})[1]
            if frame is None or rect is None:
                return "no picture of the window"
            image = frame.image
            x, y = rect["x"] + note["at"][0], rect["y"] + note["at"][1]
            if not uncovered and self.pointer_near(x, y) is not None:  # it would hide what is written there
                uncovered = True
                below = y + look.SIZE[1]
                self.uinput.move_to(x, below if below + look.POINTER < image.shape[0] else y - look.SIZE[1] - look.POINTER)
                return "the pointer is in the way"
            if _is_it(image, x, y) or around is not None and look.is_there(image, *around, x, y, field=True):
                point = (x, y)
                return ""
            reach = look.SIZE[0]  # menus reach out of their window
            found, why = look.find(image, picture, spot, (rect["x"] - reach, rect["y"] - reach, rect["x"] + rect["w"] + reach, rect["y"] + rect["h"] + reach))
            if found is None and "word" in note["look"] and len(label) > 1:
                word, word_spot = look.word_of(picture, spot, note["look"]["word"])
                found, why = look.find(image, word, word_spot, (rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
            if found:
                if moved_to and max(abs(found[0] - moved_to[0]), abs(found[1] - moved_to[1])) <= 1:  # twice: it is not moving any more
                    point = found
                    return ""
                moved_to = found
                time.sleep(0.12)
                return "the place is still moving"
            moved_to = None
            if "else" in note and time.monotonic() >= else_at:
                else_at = time.monotonic() + 1.0
                sent = self.recorder.sent
                res = self.execute_step({**note["else"], **({"expect": step["expect"]} if "expect" in step else {})})
                if res.get("ok") or self.recorder.sent > sent or res.get("cancelled") or res.get("paused"):
                    other = res
                    return ""
                self._batch_guard_checked = False
            what = f"'{label}'" if label else "the place to click"
            return f"{what}: {why or 'something else is written there now'}"

        why = self._wait_for(_missing, _REACT_S)
        return point, other, why


def _what_next(i: int, count: int, was_sent: bool) -> str:
    retry = "" if was_sent else f"If something was in the way, remove it and go on with cu_skill_run from_step:{i}. "
    own = "do this step yourself with cu_batch" if not was_sent else "correct it with cu_batch if necessary"
    after = f", then go on with from_step:{i + 1}" if i + 1 < count else ""
    return f"Look at the screen. {retry}{'Otherwise ' if retry else ''}{own}{after}.{_SAVE_AGAIN}"


def _at(step: dict, x: int, y: int) -> dict:
    op = step.get("op")
    if op == "drag_relative":
        return {**step, "start_x": x, "start_y": y}
    if op == "stroke":
        return {**step, "points": [[x + dx, y + dy] for dx, dy in step.get("points") or []]}
    return {**step, "x": x, "y": y}


def _fill(value: Any, given: dict) -> Any:
    """Put the parameters in. In one pass, so that a value that looks like a parameter stays what it is."""
    if isinstance(value, str):
        return re.sub(r"\{(\w+)\}", lambda m: str(given.get(m[1], m[0])), value)
    if isinstance(value, dict):
        return {k: _fill(v, given) for k, v in value.items()}
    return [_fill(v, given) for v in value] if isinstance(value, list) else value
