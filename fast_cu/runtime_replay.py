"""Saving what was just done as a skill, and replaying it with a look at the screen before every step.

A replay sends its input through the same `execute_step` as everything else, so permissions, the user's
confirmations, pause and cancel apply to it as to any other action. A recorded "yes" is not stored.
"""

from __future__ import annotations

import re
import time
from typing import Any

from . import deps, landmark, look
from .batch_helpers import window_hit
from .policy import Denied
from .recorder import CHANGED, NOTE, Entry, _portable_condition, brief, changed_pixels
from .replay_search import PlaceSearch, hides, unpacked
from .runtime_base import RuntimeBase

_REACT_S = 6.0  # for a window to open, a page to load, a button to appear
_RAISE_AFTER_S = 1.0  # a window that the last step opened comes by itself
_CHECK_S = 10.0
_STILL_S = 0.2
_STILL_AFTER_S = 1.5  # do not wait longer than this for something that keeps moving
_REACTION = 0.25  # of the pixels that a click changed when it was recorded
_ENOUGH = 600  # pixels, about one word; the result may be shorter next time
_REPORTED = ("denied", "cancelled", "aborted", "paused", "window_mismatch", "epoch_mismatch")  # of a step that failed
_CONDITIONS = {"text", "gone", "window", "vlm", "color"}
_SAVE_AGAIN = " When the task is done, cu_skill_save with the same name and without steps stores the repaired version."


class ReplayMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    # --- saving ---

    def _save_skill(self, args: dict) -> dict:
        name = str(args.get("name", ""))
        steps, check = args.get("steps"), args.get("check")
        given = {str(k): str(v) for k, v in (args.get("params") or {}).items()}
        if steps:
            if given or check or args.get("drop"):
                return {"ok": False, "error": "params, check and drop are for a recorded task; leave out steps to save what was just done"}
            return self.skills.save(
                name, steps, str(args.get("description", "")), bool(args.get("keep", False)), triggers=args.get("triggers")
            )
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
        done = (
            {"min_score": 0.85, **_portable_condition(check, self._active_app_and_rect({})[1])} if check is not None else old.get("check")
        )
        made = self.recorder.compile(given, drop, entries, done)
        if made.get("error"):
            return {"ok": False, **made, "hint": "Nothing was saved. Save again with drop:[numbers] to leave steps out."}
        still = {k: v for k, v in (old.get("params") or {}).items() if "{" + k + "}" in repr(made["steps"])}
        params = {**still, **made["params"]}
        res = self.skills.save(
            name,
            made["steps"],
            str(args.get("description") or old.get("description") or ""),
            bool(args.get("keep", old.get("keep", False))),
            triggers=args.get("triggers", old.get("triggers")),
            recorded={"params": params, "check": made["check"]},
        )
        self.recorder.clear()
        out = {**res, "params": params, "steps": [f"{i}: {brief(s)}" for i, s in enumerate(made["steps"])]}
        out.update({k: made[k] for k in ("warnings", "unchecked") if made[k]})
        out["hint"] = (
            "Steps that do not belong to the task: save again under this name with drop:[numbers]. "
            "Values that differ next time: params:{name: value as typed}. Typed text that never showed on the screen was not stored; its params are needed for each run."
        )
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
        if (refusal := _why_not_to_run(skill, given, want, first)) is not None:
            return {"ok": False, **refusal, "error": f"nothing was sent: {refusal['error']}"}
        if first == 0:
            self.recorder.clear()
        self._shift = (0, 0)  # how far a scrolled page moved the places in the window
        started = time.monotonic()
        for i in range(first, len(steps)):
            if (failed := self._run_recorded_step(steps, i, given, want, i == first)) is not None:
                return {"skill": skill["name"], **failed}
        out = {"ok": True, "skill": skill["name"], "steps": len(steps) - first, "ms": round((time.monotonic() - started) * 1000)}
        if check := skill.get("check"):
            if why := self._wait_for(lambda: self._holds(_fill(check, given)), _CHECK_S):
                return {**out, "ok": False, "error": f"all steps ran, but the result is not there: {why}"}
            out["checked"] = True
        self.skills.mark_used(name)
        self.recorder.clear()
        return out

    def _run_recorded_step(self, steps: list[dict], i: int, given: dict, want: str, is_first: bool) -> dict | None:
        """Repeat one step. Returns the report if it failed."""
        sent, text = self.recorder.sent, steps[i].get("text")
        following = steps[i + 1] if i + 1 < len(steps) else None
        try:
            with self.recorder:
                res = self._replay_step(_fill(steps[i], given), following, want, is_first, _fill(text, given) != text)
        except Denied as exc:
            res = {"ok": False, "denied": True, "error": str(exc)}
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        was_sent = self.recorder.sent > sent
        if res.get("ok") or was_sent:
            self.recorder.add(Entry(steps[i], sent=True, done=True))  # so that a repaired task can be saved again
        if res.get("ok"):
            return None
        out = {
            **{k: v for k, v in res.items() if k in _REPORTED},
            "ok": False,
            "failed_step": i,
            "do": brief(steps[i]),
            "error": f"step {i}: {res.get('error', 'failed')} ({'its input was sent' if was_sent else 'nothing was sent for it'})",
            "still_to_do": [f"{n}: {brief(s)}" for n, s in enumerate(steps) if n > i][:20],
        }
        if not res.get("denied"):
            out["hint"] = _what_next(i, len(steps), was_sent)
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

    def _replay_step(self, step: dict, following: dict | None, want: str, first: bool, filled: bool) -> dict:
        note = step.get(NOTE) or {}
        app = str(note.get("app") or "")
        step = _with_time_to_react({k: v for k, v in step.items() if k != NOTE})
        if step.get("op") == "focus_window":
            self._batch_require_window = want
        elif why := self._reach_window(app, want, first):
            return {"ok": False, "window_mismatch": True, "error": why}
        else:
            self._batch_require_window = want or app
        self._batch_guard_checked = False
        point = None
        if "look" in note:
            search = PlaceSearch(self, note, step)
            why = self._wait_for(search.missing, _REACT_S)
            if search.other is not None:
                return search.other
            if (point := search.point) is None:
                return {"ok": False, "error": why}
            rect = self._active_app_and_rect({})[1]
            if rect is not None:
                self._shift = (point[0] - rect["x"] - note["at"][0], point[1] - rect["y"] - note["at"][1])
            step = _at(step, *point)
        else:
            if "at" in note:
                rect = self._active_app_and_rect({})[1]
                if rect is None:
                    return {"ok": False, "error": "the position of the window is unknown"}
                step = _at(step, rect["x"] + note["at"][0], rect["y"] + note["at"][1])
            self._let_settle()
            if note.get("typed") and (why := self._check_typing_places(note["typed"])):
                return {"ok": False, "error": why}
            if note.get("typed") == [] and filled:
                return {
                    "ok": False,
                    "error": "it is unknown which field this went to when it was recorded; click into the field and type it",
                }
        # The next picture shows by itself whether this step worked. Where none follows, the screen has to react as it did.
        changes = int(note.get("changes") or 0)
        if not changes or "look" in ((following or {}).get(NOTE) or {}):
            return self.execute_step(step)
        return self._run_and_see_it_react(step, changes, point if note.get("same") != "field" else None)

    def _run_and_see_it_react(self, step: dict, changes: int, pressed: tuple[int, int] | None) -> dict:
        """`changes` is how many pixels changed when it was recorded, `pressed` the button it clicks."""
        if pressed is not None:  # what the pointer lights up is no reaction to the click
            self.uinput.move_to(*pressed)
            self._wait_until_still()
        before, cursor = self.capture.get_latest(), self.pointer_at()
        rect = self._active_app_and_rect({})[1]
        res = self.execute_step(step)
        if not res.get("ok") or before is None or not rect:
            return res
        enough = min(_REACTION * changes, _ENOUGH) if pressed is not None else 0

        def _too_little() -> str:
            now = self.capture.get_latest()
            count = changed_pixels(before.image, now.image, rect, (cursor, self.pointer_at()), pressed) if now is not None else 0
            if count >= max(CHANGED // 2, enough):
                return ""
            what = "hardly anything" if count >= CHANGED else "nothing"
            return f"{what} changed on the screen, unlike when it was recorded. Check whether it worked before you do it again"

        def _unchanged() -> str:
            why = _too_little()
            if not why and enough:  # a pressed button looks different too, but only for a moment
                self._wait_until_still()
                why = _too_little()
            return why

        why = self._wait_for(_unchanged, _REACT_S)
        return {**res, "ok": False, "error": why} if why else res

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

    def _wait_until_still(self) -> None:
        """No more changes in the window, however small: a fading button is a small part of a large screen."""
        deadline = time.monotonic() + _STILL_AFTER_S
        last, since = self.capture.get_latest(), time.monotonic()
        while time.monotonic() < min(deadline, since + _STILL_S):
            time.sleep(0.02)
            now, rect = self.capture.get_latest(), self._active_app_and_rect({})[1]
            if now is None or last is None or rect is None:
                last = now
            elif now is not last and changed_pixels(last.image, now.image, rect) >= CHANGED // 2:
                last, since = now, time.monotonic()

    def _let_settle(self) -> None:
        def _picture() -> Any:
            frame = self.capture.get_latest()
            return frame.image if frame is not None else None

        if _picture() is not None:
            deps.wait_until_settled(get_frame=_picture, stable_ms=80, timeout_ms=1000)

    def _marks_there(self, image: Any, marks: list[dict], x: int, y: int) -> bool:
        """Do the texts that stood next to the place stand next to (x, y)?"""
        for m in marks:
            mx, my = x + m["at"][0], y + m["at"][1]
            if not landmark.is_there(image, m.get("picture"), tuple(m["spot"]), m["label"], mx, my, self.pointer_near(mx, my)):
                return False
        return True

    def _move_aside(self, places: list[tuple[int, int]], image: Any, window: tuple[int, int, int, int]) -> None:
        """Take the pointer to where it hides nothing."""
        spot = look.blank_near(image, window, *places[0], lambda px, py: any(hides(px - x, py - y) for x, y in places))
        if spot is not None:
            self.uinput.move_to(*spot)

    def _check_typing_places(self, places: list[dict]) -> str:
        """Text without a click goes where the keyboard is. That cannot be seen, but a form with other rows can."""
        todo = [(p["at"], unpacked(p["marks"])) for p in places]

        def _missing() -> str:
            frame, rect = self.capture.get_latest(), self._active_app_and_rect({})[1]
            if frame is None or rect is None:
                return "no picture of the window"
            for (x, y), marks in todo:
                if not self._marks_there(frame.image, marks, rect["x"] + x + self._shift[0], rect["y"] + y + self._shift[1]):
                    return f"'{marks[0]['label']}' is not where it was, so the text could land in another field"
            return ""

        return self._wait_for(_missing, _REACT_S)


def _with_time_to_react(step: dict) -> dict:
    """An agent took its time between the steps; a replay is fast, so its checks have to wait longer."""
    at_least = int(_REACT_S * 1000)
    if isinstance(step.get("expect"), dict):
        step["expect"] = {**step["expect"], "within_ms": max(int(step["expect"].get("within_ms", 0)), at_least)}
    if step.get("op") in ("wait_for_text", "assert_text"):
        step = {**step, "op": "wait_for_text", "timeout_ms": max(int(step.get("timeout_ms", 0)), at_least)}
    return step


def _why_not_to_run(skill: dict, given: dict, want: str, first: int) -> dict[str, Any] | None:
    """What is wrong with the call, found before the first step."""
    steps, params = skill["steps"], skill.get("params") or {}
    if needed := {k: v for k, v in params.items() if k not in given and any("{" + k + "}" in repr(s) for s in steps[first:])}:
        return {"error": "these params are needed", "params": needed}
    if unknown := set(given) - set(params):
        return {"error": f"the skill has no params {sorted(unknown)}", "params": params}
    if not 0 <= first < len(steps):
        return {"error": f"from_step must be 0 to {len(steps) - 1}"}
    apps = [str((s.get(NOTE) or {}).get("app") or "") for s in steps[first:] if s.get("op") != "focus_window"]
    if not want and not all(apps):
        return {"error": "the window of some steps is unknown; pass require_window"}
    by_title = want.lower().startswith("title:")  # the skill does not know the titles
    other = sorted({a for a in apps if want and a and not by_title and not window_hit(want, {"app_id": a})})
    if not other:
        return None
    return {
        "error": f"this task also uses {', '.join(other)}. Leave out require_window; "
        "every step is checked against the window it was recorded in"
    }


def _what_next(i: int, count: int, was_sent: bool) -> str:
    retry = "" if was_sent else f"If something was in the way, remove it and go on with cu_skill_run from_step:{i}. "
    own = "do this step yourself with cu_batch" if not was_sent else "correct it with cu_batch if necessary"
    after = f", then go on with from_step:{i + 1}" if i + 1 < count else ""
    return f"Look at the screen, also at what the steps before this one filled in. {retry}{'Otherwise ' if retry else ''}{own}{after}.{_SAVE_AGAIN}"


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
