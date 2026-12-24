"""The loop behind `cu_goal`: look, let the local model decide, act, and check what came of it.

It works with any OpenAI-compatible endpoint and sends nothing to the cloud. goal_commands.py knows the model's commands,
goal_screen.py compares pictures, goal_model.py asks the questions, agent_plan.py is `cu_plan`.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from . import controls, goal_screen, grounding, local_vlm, policy
from .goal_commands import QUOTED, described, map_action_to_step, parse_agent_action, parse_review, signature, spelled
from .goal_model import CLEARLY_DONE, DONE_IF_CLAIMED, LIKELY_DONE, ChatFn, GoalModel, on_off
from .goal_screen import FIELD_REACH, NEW_TEXT, SELECT_CHANGE, differs, is_small_change
from .quiet import ignored

if TYPE_CHECKING:
    from .runtime_base import RuntimeBase

_OPENS_S = 0.3  # how long to see whether a single click opens something
_REACT_S = 1.5  # how long a program may take to show the effect of an action before the action counts as failed
_WAIT_S = 2.0  # one "wait" ends at the first change, or after this
_WAIT_MIN_S = 0.3  # a spinner or blinking cursor must not use up all steps within a second
_MAX_IDLE_WAITS = 3
_MAX_REVIEWS = 3  # looks back when the model is stuck or goes in circles; a rejected "done" has its own limit
_CIRCLE_STEPS = 8  # how far back the same action on the same picture counts as going in circles
_UNNOTICED = "nothing is left to do, found by checking the screen"
_NOT_TYPED = (
    "The text did not appear anywhere, so no input field has the focus. "
    "Click into the empty box itself with click X Y, not on its label, then type again."
)
_TYPED = "The text is in the field now. Reply key enter to confirm it, or click its button if there is one."
_SCROLL_DOWN = "scroll down 5, because the control may be further down"


class _Ended(Exception):
    """The run is over; carries what cu_goal returns."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__()
        self.result = result


class _LookAgain(Exception):
    """This step is over: take a new picture before anything else."""


@dataclass
class _View:
    """The picture that a decision is based on."""

    picture: np.ndarray
    seq: int
    roi: list[int] | None
    left: int  # of the picture on the screen
    top: int
    jpeg: str


@dataclass
class _Aim:
    """An action of the model and what it would hit."""

    action: dict[str, Any]
    signature: tuple
    step: dict[str, Any]  # {} if the target was not found
    what: str  # for the history
    label: str
    beside: str
    control: controls.Control | None

    @property
    def op(self) -> str:
        return self.action["op"]

    @property
    def button(self) -> str:
        return self.label or str(self.action.get("text", ""))

    @property
    def risky(self) -> bool:
        return self.op in ("click", "click_text") and policy.is_risky(self.button)

    @property
    def by_name_only(self) -> bool:
        """A click by text does not say which row it means."""
        return self.op == "click_text" and not self.beside


class GoalRun:
    """One run of `cu_goal`: what has been done so far, and what is known about it."""

    def __init__(
        self,
        rt: RuntimeBase,
        model: GoalModel,
        *,
        require_window: str,
        roi: list[int] | None,
        max_steps: int,
        max_side: int,
        verify_done: bool,
        settle_s: float,
        epoch: int,
    ) -> None:
        self.rt = rt
        self.model = model
        self.goal = model.goal
        self.require_window = require_window
        self.fixed_roi = roi
        self.max_steps = max_steps
        self.max_side = max_side
        self.verify_done = verify_done
        self.settle_s = settle_s
        self.epoch = epoch
        self.ocr_mode = os.environ.get("FAST_CU_GOAL_OCR", "").strip()

        self.started = time.monotonic()
        self.step = 0
        self.history: list[str] = []  # as the model reads it
        self.trace: list[dict[str, Any]] = []  # as the caller reads it
        self.view: _View
        self.previous: np.ndarray | None = None  # picture of the last decision
        self.vlm_ms = 0.0

        # told to the model with the next picture
        self.warning = ""
        self.advice = ""  # next step from the last look back, until an action changes the screen
        self.need_words = False  # a click_text missed: show the model which words are readable

        # the last action
        self.acted_at: float | None = None
        self.acted_name = ""
        self.acted_place: tuple[int, int] | None = None  # where it clicked
        self.clicked_at: tuple[int, int] | None = None  # the same place, until its effect has been looked at
        self.pressed: controls.Control | None = None  # the control it clicked, until its effect has been looked at
        self.pressed_sign = ""  # name of the control, if it is a calculator key
        self.typed = False  # it was typing, and its effect has not been looked at
        self.just_typed = ""  # its text, if it typed without enter
        self.react_until = 0.0  # until then it may still show its effect
        self.unanswered: np.ndarray | None = None  # picture before it, while it shows no effect
        self.last_effect = ""  # text that the last change brought or took away
        self.previous_signature: tuple | None = None
        self.same_in_a_row = 0  # also counts actions that had an effect
        self.failed_signature: tuple | None = None  # the last action, if it changed nothing
        self.failed_tries = 0

        # everything before it
        self.achieved: list[str] = []  # names of all actions that had an effect
        self.done_before: list[tuple[tuple, np.ndarray]] = []  # recent actions that changed the screen, with the picture before
        self.risky_done: list[tuple[str, np.ndarray]] = []  # delete, send and similar buttons that had an effect, with the picture before
        self.repeat_held: set[tuple] = set()  # actions that were already held back once because they had worked before
        self.wrong_row: set[str] = set()  # risky clicks held back because the goal names something else
        self.field_at: tuple[int, int] | None = None  # last click that put the focus into an input field
        self.scroll_is_useless = False  # the last scroll moved nothing
        self.misses = 0  # clicks in a row that did nothing
        self.idle_waits = 0
        self.done_rejects = 0
        self.reviews = 0

        # goals that name their own end
        self.awaited = controls.awaited_text(self.goal)
        self.keys_pressed = ""  # signs of the calculator keys clicked so far
        self.opened: set[str] = set()  # files and folders that enter or f2 was pressed on
        self.opening: tuple[str, str] | None = None  # what the last click may have opened if that is the whole goal, and the title before
        self.clicked_title = ""  # window title before the last click on an entry
        self._seen_controls: tuple[np.ndarray, list[controls.Control], bool] | None = (
            None  # picture, its controls, whether to ask once more
        )

    def run(self) -> dict[str, Any]:
        try:
            for step in range(self.max_steps):
                self.step = step
                try:
                    self._take_step()
                except _LookAgain:
                    continue
            if (frame := self.rt.capture.get_latest()) is not None:
                self.view = self._view_of(frame, self.view.roi)
                if self._nothing_left():
                    self._finish(_UNNOTICED)
            return self._result({"ok": False, "status": "max_steps"}, steps_run=self.max_steps)
        except _Ended as end:
            return end.result

    def _take_step(self) -> None:
        self._check_may_go_on()
        self._look()
        changed = self._notice_changes()
        self._judge_last_action()
        # The next action would undo what is done, so look first. The picture is then already read for the decision.
        if changed and self._nothing_left(CLEARLY_DONE):
            self._finish(_UNNOTICED)
        action = self._next_action()
        self.warning = ""
        if action["op"] == "done":
            self._on_done(action)
        elif action["op"] == "stuck":
            self._on_stuck(action)
        elif action["op"] == "wait":
            self._on_wait()
        else:
            self._on_input(action)

    # --- how a run ends ---

    def _result(self, result: dict[str, Any], steps_run: int) -> dict[str, Any]:
        elapsed_ms = round((time.monotonic() - self.started) * 1000.0, 1)
        return {**result, "steps_run": steps_run, "trace": self.trace, "elapsed_ms": elapsed_ms}

    def _abort(self, result: dict[str, Any]) -> NoReturn:
        """End before this step has done anything."""
        raise _Ended(self._result(result, steps_run=self.step))

    def _end(self, **result: Any) -> NoReturn:
        raise _Ended(self._result({"ok": False, **result}, steps_run=self.step + 1))

    def _finish(self, reason: str, ms: float = 0.0) -> NoReturn:
        self._note(op="done", reason=reason, vlm_ms=ms, verified=self.verify_done)
        self._end(ok=True, status="done", verified=self.verify_done, reason=reason)

    def _note(self, **entry: Any) -> None:
        self.trace.append({"step": self.step, **entry})

    def _hold_back(self, aim_or_action: _Aim | dict[str, Any], warning: str = "") -> NoReturn:
        """Do not do this action, and tell the model why."""
        action = aim_or_action.action if isinstance(aim_or_action, _Aim) else aim_or_action
        self._note(action=action, held_back=True, vlm_ms=self.vlm_ms)
        self.warning = warning
        raise _LookAgain

    def _stopped(self) -> bool:
        return self.rt.epoch.is_stale(self.epoch) or self.rt.safety.check() is not None or self.rt.user_wants_stop()

    def _check_epoch(self, when: str) -> None:
        if self.rt.epoch.is_stale(self.epoch):
            self._abort(self.rt.epoch.abort_dict(self.epoch, kind="batch", detail=f"cu_goal {when} {self.step}"))

    def _check_may_go_on(self) -> None:
        self._check_epoch("step")
        if (paused := self.rt.safety.check()) is not None:
            self._abort(paused)
        if self.require_window:
            is_active, window = self.rt._active_matches(self.require_window)
            if not is_active:
                self._abort({"ok": False, "window_mismatch": True, "active": window})

    # --- what the screen shows ---

    def _look(self) -> None:
        frame = self.rt.capture.get_latest()
        if frame is None:
            self._abort({"ok": False, "error": "no PipeWire frame cached"})
        roi = self.fixed_roi
        if roi is None and self.require_window:
            roi = self.rt._resolve_vlm_roi({}, frame.image)
        self.view = self._view_of(frame, roi)

    def _view_of(self, frame: Any, roi: list[int] | None) -> _View:
        picture, left, top = local_vlm._crop_roi(frame.image, roi)
        jpeg = local_vlm._encode_aligned_cached(picture, roi, max_side=self.max_side, align=28, quality=75)["data_base64"]
        return _View(picture, int(getattr(frame, "seq", -1)), roi, left, top, jpeg)

    def _picture_now(self) -> np.ndarray:
        frame = self.rt.capture.get_latest()
        return self.view.picture if frame is None else local_vlm._crop_roi(frame.image, self.view.roi)[0]

    def _wait_for_change(self, timeout_s: float) -> bool:
        """Wait until the region differs from the picture the model decided on. False on timeout or stop."""
        deadline = time.monotonic() + timeout_s
        seq = self.view.seq
        while not self._stopped():
            frame = self.rt.capture.get_latest()
            if frame is not None and int(getattr(frame, "seq", -1)) != seq:
                seq = int(getattr(frame, "seq", -1))
                if differs(self.view.picture, local_vlm._crop_roi(frame.image, self.view.roi)[0]):
                    return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.015, remaining))
        return False

    def _controls(self) -> list[controls.Control]:
        """The real controls on this picture, read once per picture. [] if the program does not tell them."""
        picture = self.view.picture
        is_new = self._seen_controls is None or differs(self._seen_controls[0], picture)
        if self._seen_controls is None or is_new or not self._seen_controls[1] and self._seen_controls[2]:
            # An empty answer is asked for once more: programs may still be preparing the list.
            self._seen_controls = (picture, self._controls_now() or [], is_new)
        return self._seen_controls[1]

    def _controls_now(self) -> list[controls.Control] | None:
        """The controls as the program shows them at this moment, None if they cannot be read."""
        try:
            return list(self.rt.visible_controls())
        except Exception:
            ignored("read the controls of the window")
            return None

    def _shown_now(self, control: controls.Control) -> controls.Control | None:
        """The same control as the program shows it at this moment, None if it is gone."""
        return controls.same(self._controls_now() or [], control)

    def _title(self) -> str:
        try:
            return str(self.rt._active_window().get("caption") or "")
        except Exception:
            ignored("read the title of the window")
            return ""

    def _title_names(self, entry: str, before: str) -> bool:
        """True if the window title has started to name this file or folder. Titles change a moment after the picture."""
        until = time.monotonic() + _OPENS_S
        while not self._stopped():
            if (now := self._title()) != before and re.search(rf"(?<!\w){re.escape(entry)}(?!\w)", now, re.IGNORECASE):
                return True
            if time.monotonic() > until:
                break
            time.sleep(0.02)
        return False

    def _is_renamed(self, old: str, new: str) -> bool:
        """True as soon as the program lists the new name and no longer the old one."""
        until = time.monotonic() + _REACT_S
        while not self._stopped() and time.monotonic() < until:
            if (shown := self._controls_now()) is None:
                return False
            names = {c.name.casefold() for c in shown if c.is_entry}
            if new.casefold() in names and old.casefold() not in names:
                return True
            time.sleep(0.05)
        return False

    def _shows_awaited(self) -> bool:
        """True if the awaited text is on the screen: read where something changed, told by the program, or read anywhere."""

        def _found(text: str) -> bool:
            return grounding.contains_text(self.awaited.casefold(), text.casefold()) and grounding.numbers_present(self.awaited, text)

        picture = self.view.picture
        if self.previous is not None:
            changes = goal_screen.text_change(self.previous, picture)
            if any(_found(c) for c in changes if c.startswith(NEW_TEXT)):
                return True
        try:
            self._controls()  # reads the elements of the program
            shown = (n for n in self.rt.atspi.last_nodes if n.role in ("text", "label", "panel"))
            if any(_found(t) for n in shown for t in (n.name, n.text)):
                return True
            return any(_found(t) for t, *_ in goal_screen.read_words(picture))
        except Exception:
            ignored("check whether the action worked")
            return False

    # --- what the last action did ---

    def _notice_changes(self) -> bool:
        """Compare with the picture of the last decision. True if more changed than the focus of a field."""
        before, picture = self.previous, self.view.picture
        effect = ""
        if self.clicked_at is not None and before is not None:
            effect = goal_screen.click_effect(before, picture, *self.clicked_at)
        changed = before is not None and not effect and differs(before, picture)
        self._finish_if_awaited(changed)
        if self.opening is not None and changed:
            (name, title), self.opening = self.opening, None
            if self._title_names(name, title):
                self._finish(f'"{name}" is open: the window title names it')
        if before is not None:
            self._use_selected_entry(before, changed)
            if changed:
                self._note_changes(before)
            if effect:
                self._note_click_effect(effect, before)
        self.pressed = None
        self.clicked_at = None
        self.previous = picture
        return changed

    def _finish_if_awaited(self, changed: bool) -> None:
        if self.awaited and self.previous is None and self._shows_awaited():
            self.awaited = ""  # it was there before, so it proves nothing
        if self.awaited and changed and not self.keys_pressed.endswith(self.awaited) and self._shows_awaited():
            self._finish(f'"{self.awaited}" is shown now')

    def _note_changes(self, before: np.ndarray) -> None:
        picture = self.view.picture
        if self.ocr_mode != "0":
            changes = goal_screen.text_change(before, picture)
            self.history.extend(changes)
            self.last_effect = ", ".join(changes)
        if self.typed and goal_screen.only_moved_focus(before, picture):
            self.history.append(f"{self.acted_name} did not reach an input field")
            self.just_typed = ""
            self.warning = _NOT_TYPED
            self._forget_last_success()
        self.typed = False
        only_selected = self.pressed is not None and self.pressed.is_entry and is_small_change(before, picture)
        if self.pressed is None or self.pressed.on is None and not only_selected:
            return
        now = controls.same(self._controls(), self.pressed)
        if now is None:
            return
        if self.pressed.on is not None and now.on != self.pressed.on:
            self.last_effect = f'"{now.name}" is now {"on" if now.on else "off"}'
            self.history.append(self.last_effect)
        if only_selected:
            self.warning = self.warning or f'"{self.pressed.name}" is only selected now. key enter opens it, key f2 renames it.'

    def _note_click_effect(self, effect: str, before: np.ndarray) -> None:
        assert self.clicked_at is not None  # there is no effect without a click
        if effect == "field":
            self.history.append(f"{self.acted_name} put the focus into an input field")
            self.advice = "the input field has the focus now, so type the text that belongs into it"
            self.field_at = self.clicked_at
            self._was_answered()
        elif effect == "missed":
            self.history.append(f"{self.acted_name} missed: an input field lost its focus, and nothing else happened")
            self.warning = f"{self.acted_name} hit nothing. {goal_screen.way_out(before, *self.clicked_at, self.goal)}"
            self._forget_last_success()

    def _was_answered(self) -> None:
        """The last action had an effect after all."""
        self.unanswered = None
        self.failed_signature = None
        self.failed_tries = 0

    def _forget_last_success(self) -> None:
        """The last action changed the screen, but not as it should."""
        if self.done_before and self.done_before[-1][0] == self.previous_signature:
            self.done_before.pop()

    def _remember_success(self, done: tuple, before: np.ndarray) -> None:
        self.done_before = [*self.done_before, (done, before)][-_CIRCLE_STEPS:]

    def _use_selected_entry(self, before: np.ndarray, changed: bool) -> None:
        """Open or rename the file that the last click only selected.

        The desktop opens files with a double click. Small models then keep clicking.
        """
        entry = self.pressed
        if entry is None or not entry.is_entry:
            return
        new_name = controls.new_name(self.goal, entry.name)
        if not new_name and not controls.asks_to_open(self.goal, entry.name):
            return
        now = self._shown_now(entry)  # read again, because an entry can be selected without a visible change
        if now is None or now.name in self.opened:
            return
        if not now.selected and not (changed and is_small_change(before, self.view.picture, SELECT_CHANGE)):
            return
        self.opened.add(now.name)
        if not new_name:
            if self._title_names(now.name, self.clicked_title):
                if controls.only_opens(self.goal, now.name):
                    self._finish(f'"{now.name}" is open: the window title names it')
                raise _LookAgain  # a single click opens it
            later = self._picture_now()
            if self._shown_now(now) is None or not is_small_change(before, later, SELECT_CHANGE):
                raise _LookAgain  # the same, in a program that keeps its list or its title
        if self._stopped() or self.rt.capture.get_latest() is None:  # never press Enter without seeing the screen
            raise _LookAgain
        self._press_on_entry(now.name, new_name)
        raise _LookAgain

    def _press_on_entry(self, name: str, new_name: str) -> None:
        """Enter on the selected entry, or f2 and the new name."""
        key = "f2" if new_name else "enter"
        title = self._title()
        res = self.rt.execute_step({"op": "key", "combo": key})
        ok = bool(res.get("ok"))
        self.acted_name, self.acted_place, self.clicked_at = f'key {key} on "{name}"', None, None
        self._start_reacting(ok)
        changed = self._wait_for_change(self.settle_s)
        outcome = "lets you type the new name" if new_name else "opens it"
        self.history.append(f"{self.acted_name} {outcome if ok else self._failure(res)}")
        self._note(action={"op": "key", "combo": key}, entry=name, ok=ok, changed=changed)
        self.previous, self.pressed = self.view.picture, None
        self._was_answered()
        self.unanswered = None if changed else self.view.picture
        if ok and new_name:
            self._type_new_name(name, new_name, changed)
        elif ok and controls.only_opens(self.goal, name):
            self.opening = name, title

    def _type_new_name(self, name: str, new_name: str, can_type: bool) -> None:
        stem, dot, ending = new_name.rpartition(".")
        if not (can_type and stem and name.casefold().endswith(dot + ending.casefold())):
            self.warning = f'The name of "{name}" can be changed now. Type the new name, then key enter.'
            return
        # Only the part before the ending is marked, so typing the whole name would double the ending.
        action = {"op": "type", "text": stem, "submit": True}
        ok = bool(self.rt.execute_step(dict(action)).get("ok"))
        self.acted_at, self.acted_name = time.monotonic(), f'type "{stem}" enter'
        self._note(action=action, entry=name, ok=ok)
        self.history.append(f"{self.acted_name} {'gives the file its new name' if ok else 'FAILED'}")
        if ok and self._is_renamed(name, new_name):
            self._finish(f'"{name}" is called "{new_name}" now')

    def _start_reacting(self, ok: bool) -> None:
        self.acted_at = time.monotonic()
        self.react_until = self.acted_at + (_REACT_S if ok else 0.0)  # a refused or failed action has no effect to wait for

    @staticmethod
    def _failure(res: dict) -> str:
        return f"FAILED: {str(res.get('error') or 'refused')[:120]}"

    def _judge_last_action(self) -> None:
        """Tell the model if its last action did nothing, or if it does the same all the time."""
        picture = self.view.picture
        if self.unanswered is not None:
            since_s = time.monotonic() - self.acted_at if self.acted_at is not None else 0.0
            if differs(self.unanswered, picture):
                self.history.append(f"screen changed within {since_s:.1f} s after {self.acted_name}")
                if self.failed_signature is not None:
                    self._remember_success(self.failed_signature, self.unanswered)
                self.advice = ""
                self._was_answered()
            elif not self.warning and time.monotonic() < self.react_until:
                self.warning = (
                    f"No visible effect of {self.acted_name} yet, only {since_s:.1f} s later. The program may still be reacting: "
                    "reply wait to look again. Do not repeat the action yet."
                )
            elif time.monotonic() >= self.react_until and self._nothing_left():
                self._finish(_UNNOTICED)
            elif not self.warning:
                self.warning = self._why_nothing_happened(since_s)
        if self.same_in_a_row >= 3 and not self.warning:
            self.warning = (
                f"{self.acted_name} was done {self.same_in_a_row} times in a row. Do it again only if the goal needs it that often."
            )

    def _why_nothing_happened(self, since_s: float) -> str:
        field, place = self.field_at, self.acted_place
        if field and place and np.hypot(field[0] - place[0], field[1] - place[1]) < FIELD_REACH:
            has_typed = any(h.startswith("type ") for h in self.history)
            return _TYPED if has_typed else "This input field already has the focus: type into it."
        if self.history and "FAILED" in self.history[-1]:
            return f"{self.history[-1]}. Do NOT repeat it — choose a different command, for example click with coordinates."
        if self.acted_name.startswith("type "):
            return _NOT_TYPED
        way_out = (
            goal_screen.way_out(self.view.picture, *place, self.goal) if place else "Try a click, a key or click_text, or reply stuck."
        )
        return f"{self.acted_name} caused NO visible change within {since_s:.1f} s. Do NOT repeat it. {way_out}"

    # --- questions to the model ---

    def _done_so_far(self) -> str:
        return "\n".join(f"- {h}" for h in self.history[-8:]) or "(none yet)"

    def _nothing_left(self, enough: float = LIKELY_DONE) -> bool:
        """Small models often go on after the goal is reached. `enough` is how sure the model must be that it is."""
        if not self.verify_done or not self.done_before or self._stopped():
            return False

        def _done_and_switches() -> str:
            switches = controls.states(self._controls())
            return self._done_so_far() + (f"\nSwitches now: {switches}" if switches else "")

        return self.model.sure_of_done(self.view.picture, self.view.jpeg, _done_and_switches) >= enough

    def _goal_reached(self) -> bool:
        return self.model.sees_goal_reached(self.view.picture, self.view.jpeg)

    def _look_back(self, why: str, tried: str = "") -> str:
        """Let the model check its work so far and name the next step, "" if it knows none.

        It acts without thinking first, so this is where mistakes are caught.
        """
        try:
            raw, ms = self.model.review(why, self._done_so_far(), self.view.jpeg)
        except Exception as exc:
            self._note(op="review", why=why, error=str(exc))
            return ""
        claims_done, next_step = parse_review(raw)
        self._note(op="review", why=why, done=claims_done, next=next_step, vlm_ms=ms)
        if claims_done:
            return "the goal looks completed, reply done"
        # Neither giving up nor the action that has just failed is a new idea.
        if re.match(r"(wait|stuck)\b", next_step, re.IGNORECASE) or (tried and next_step.startswith(tried)):
            return "" if self.scroll_is_useless else _SCROLL_DOWN
        # Coordinates found while thinking about a mistake are often those of the mistake.
        if re.match(r"click \d+ \d+.*[^\W\d]", next_step):
            return re.sub(r"^click \d+ \d+\W*", "click ", next_step).strip()
        return next_step

    def _may_look_back(self) -> bool:
        if self.reviews >= _MAX_REVIEWS:
            return False
        self.reviews += 1
        return True

    def _prompt(self) -> str:
        wants_words = self.ocr_mode == "1" or self.need_words and self.ocr_mode != "0"
        words = goal_screen.ocr_labels_hint(self.view.picture) if wants_words else ""
        self.need_words = False
        switches = controls.states(self._controls())
        lines = [
            f"Goal: {self.goal}",
            f"Step {self.step + 1}/{self.max_steps}.",
            *([f"Visible OCR labels: {words}"] if words else []),
            f"Recent actions:\n{self._done_so_far()}",
            *([f"Switches now: {switches}"] if switches else []),
            *([warning] if (warning := self._warning_line()) else []),
            *([f"Next step found by checking the screen: {self.advice}"] if self.advice else []),
            "Next command:",
        ]
        return "\n".join(lines)

    def _warning_line(self) -> str:
        if self.warning:
            return f"IMPORTANT: {self.warning}"
        clicked = list(dict.fromkeys(a for a in self.achieved if a.startswith("click")))[-5:]
        if not clicked:
            return ""
        # The first ending keeps the model from doing more than was asked. In lists it makes it forget the other rows.
        rest = (
            "Is everything the goal asks for done? Then reply done. Otherwise do only the part that is still missing, not these again."
            if '" beside "' not in clicked[-1]
            else "Do the part of the goal that is still missing."
        )
        return f"Already done: {'; '.join(clicked)}. {rest}"

    def _next_action(self) -> dict[str, Any]:
        try:
            raw, self.vlm_ms = self.model.next_command(self._prompt(), self.view.jpeg)
        except Exception as exc:
            self._abort({"ok": False, "error": f"local VLM call failed: {exc}"})
        self._check_epoch("post-vlm step")
        if (action := parse_agent_action(raw)) is not None:
            return action
        bare = re.match(r"click\s+(.+)", raw.strip(), re.IGNORECASE)
        if bare and controls.named(self._controls(), bare.group(1).strip()):
            return {"op": "click_text", "text": bare.group(1).strip()}  # a real control, only without quotes
        self._note(vlm_ms=self.vlm_ms, raw=raw[:120], error="invalid command")
        self.history.append(f"invalid reply: {raw[:60]}")
        self.warning = "Your last reply was not a command. Reply with one command from the list and nothing else."
        raise _LookAgain

    # --- done, stuck and wait ---

    def _on_done(self, action: dict[str, Any]) -> None:
        reason = action.get("reason", "")
        if not self.verify_done:
            self._finish(str(reason), self.vlm_ms)
        if self.done_rejects >= 2:
            self._note(op="done_unverified", reason=reason, vlm_ms=self.vlm_ms)
            self._end(status="stuck", verified=False, reason="done rejected twice by independent visual verification")
        if self._goal_reached() or self._nothing_left(DONE_IF_CLAIMED):
            self._finish(str(reason), self.vlm_ms)
        self.done_rejects += 1
        self._note(op="done_rejected", reason=reason, vlm_ms=self.vlm_ms)
        self.history.append("REJECTED done: independent visual check says goal is NOT completed yet!")
        self.warning = (
            "Your last 'done' was REJECTED by visual verification. The goal is NOT achieved yet — "
            "inspect the screenshot honestly and take a real different action or return 'stuck'."
        )
        self.advice = self._look_back("you said done, but a check of the screen says the goal is not completed")

    def _on_stuck(self, action: dict[str, Any]) -> None:
        if self._nothing_left():
            self._finish(_UNNOTICED, self.vlm_ms)
        reason = action.get("reason", "")
        if self._may_look_back():
            self.advice = self._look_back(f"you gave up: {reason}")
            if self.advice or self._stopped():
                self.history.append("gave up, then checked the screen again")
                return
        self._note(op="stuck", reason=reason, vlm_ms=self.vlm_ms)
        self._end(status="stuck", reason=str(reason))

    def _on_wait(self) -> None:
        started = time.monotonic()
        changed = self._wait_for_change(_WAIT_S)
        while not self._stopped() and (left := started + _WAIT_MIN_S - time.monotonic()) > 0:
            time.sleep(min(0.015, left))
        waited_ms = round((time.monotonic() - started) * 1000.0, 1)
        self._note(op="wait", changed=changed, waited_ms=waited_ms, vlm_ms=self.vlm_ms)
        if changed or self._stopped():
            self.idle_waits = 0
            return
        self.idle_waits += 1
        self.misses += self.acted_place is not None and self.unanswered is not None
        if self.misses >= 2 and not self.scroll_is_useless and not self.advice:
            self.advice = _SCROLL_DOWN
        if self._nothing_left():
            self._finish(_UNNOTICED, self.vlm_ms)
        self.warning = "You waited and nothing changed, so nothing is loading. Do not wait again: do the next step of the goal."
        if any(h.startswith("type ") for h in self.history[-3:]):
            self.warning += f" {_TYPED}"
        if self.idle_waits < _MAX_IDLE_WAITS:
            return
        if self._may_look_back():
            self.advice = self._look_back("you keep waiting, but nothing changes any more")
            if self.advice or self._stopped():
                self.history.append("waited, and nothing changed any more")
                self.idle_waits -= 1  # one more wait without a change ends it
                return
        self._end(status="stuck", reason=f"waited {self.idle_waits}x in a row and nothing changed on screen")

    # --- input ---

    def _on_input(self, action: dict[str, Any]) -> None:
        self.idle_waits = 0
        if action["op"] == "type" and action.get("submit") and self.just_typed and action.get("text") == self.just_typed:
            action = {"op": "key", "combo": "enter", "instead_of": "typing the same text again"}
        if self.unanswered is not None and signature(action) == self.failed_signature:
            # The same action again before the program had time to react would often undo the first one
            # (a second press of the launcher key closes the launcher), so give it that time first.
            left = self.react_until - time.monotonic()
            if left > 0 and (self._wait_for_change(left) or self._stopped()):
                self._hold_back(action)
        aim = self._aim(action)
        self._hold_back_circles(aim)
        self._hold_back_repeats(aim)
        self._act(aim)

    def _aim(self, action: dict[str, Any]) -> _Aim:
        view = self.view
        height, width = view.picture.shape[:2]
        step = map_action_to_step(action, view.left, view.top, width, height)
        label = beside = ""
        control = None
        if action["op"] == "click":
            control = self._control_for_click(action, step)
            if self.ocr_mode != "0":
                label, beside = goal_screen.label_at(view.picture, step["x"] - view.left, step["y"] - view.top)
            if control is not None and control.name:
                label = control.name
        elif action["op"] == "click_text":
            text = str(action.get("text", ""))
            if action.get("beside"):
                beside = str(action["beside"])
                spot = goal_screen.find_in_row(view.picture, text, beside)
                step = self._click_at(view.left + spot[0], view.top + spot[1]) if spot else {}
            elif shown := self._controls():
                control, spot = self._control_named(shown, text)
                if control is not None:
                    step = self._click_at(*(spot or control.center))
        return _Aim(action, signature(action), step, described(action, label, beside), label, beside, control)

    @staticmethod
    def _click_at(x: int, y: int) -> dict[str, Any]:
        return {"op": "click", "x": x, "y": y, "button": "left", "count": 1}

    def _control_for_click(self, action: dict[str, Any], step: dict[str, Any]) -> controls.Control | None:
        """The real control that a click by position means. Moves the step onto it if it just missed."""
        shown, x, y = self._controls(), step["x"], step["y"]
        hit = controls.at(shown, x, y) or controls.field_beside(shown, x, y)
        if hit is None:
            return None
        control = controls.meant(shown, hit, self.goal)
        if hit != control and self.pressed_sign and self.pressed_sign == control.name:
            # The model aims at this place again, but the sign it means is pressed already.
            self.pressed_sign = ""
            self._hold_back(action, f'"{control.name}" is pressed already. Click the next key of the goal, or reply done.')
        if not controls.contains(control, x, y):
            step["x"], step["y"] = control.center
        return control

    def _control_named(self, shown: list[controls.Control], text: str) -> tuple[controls.Control | None, tuple[int, int] | None]:
        """The real control with this text, and the place of the word if that is a better target than the middle."""
        control = controls.named(shown, text)
        if control is not None and control.is_one_line:
            return control, None
        if not (found := grounding.find_text_in_image(self.view.picture, text)):
            return control, None
        word = found[0].center[0] + self.view.left, found[0].center[1] + self.view.top
        control = controls.at(shown, *word) or controls.field_beside(shown, *word)
        # In an open list the word is the target, not the middle of the list.
        return control, word if control is not None and controls.contains(control, *word) else None

    def _hold_back_circles(self, aim: _Aim) -> None:
        picture = self.view.picture
        here = [k for k, (done, before) in enumerate(self.done_before) if aim.signature == done and not differs(before, picture)]
        if not here or not self._may_look_back():
            return
        why = f"you are going in circles: {aim.what} was already done on exactly this screen and led back here"
        self.advice = self._look_back(why, spelled(aim.action))
        self.warning = f"{aim.what} on this screen led back here before. Choose another control that is visible now."
        self.done_before = [d for k, d in enumerate(self.done_before) if k not in here]  # if the model still wants it, let it
        self.history.append(f"{aim.what} not repeated: it led back to this screen before")
        raise _LookAgain

    def _hold_back_repeats(self, aim: _Aim) -> None:
        """What worked before may hit something else the second time, such as the next file, or undo the first time."""
        picture, button, by_name_only = self.view.picture, aim.button.casefold(), aim.by_name_only
        # A name is better than the place, which shifts by a few pixels from one time to the next.
        key: tuple = (aim.what,) if aim.button and aim.beside else aim.signature
        worked = any(aim.signature == done for done, _before in self.done_before) or aim.what in self.achieved and len(key) == 1
        if worked and self._nothing_left():
            self._finish(_UNNOTICED, self.vlm_ms)
        pressed = [before for name, before in self.risky_done if name == button] if aim.risky else []
        next_row = any(goal_screen.is_another_row(before, aim.button, aim.beside, self.goal, by_name_only) for before in pressed)
        # The page may have moved the button, so without a row its name counts, not its place.
        sent_before = not aim.beside and any(goal_screen.is_same_button(before, picture, aim.button) for before in pressed)
        if sent_before:
            key = (button,)
        # After the first press, one more such button is the one in the dialog that asks whether to go on.
        if aim.risky and (not pressed or not by_name_only and goal_screen.is_same_button(pressed[-1], picture, aim.button)):
            self._hold_back_wrong_row(aim)
        needed = self._switch_needs_click(aim)
        if needed:
            worked = False  # it got into the wrong state, so this click is no repeat
        if not (worked or next_row or sent_before):
            return
        # One lamp was asked for unless the goal gives a number.
        names_number = re.search(r"\b\d{1,3}\b", re.sub(QUOTED, "", self.goal))
        too_often = not needed and len(key) == 1 and aim.what in self.achieved and not names_number
        # The same text over and over helps nobody.
        too_often = too_often or aim.op == "type" and self.achieved.count(aim.what) >= 2
        if key in self.repeat_held:
            if not (aim.risky or too_often):
                return
            self._note(op="stuck", reason="risky repeat", vlm_ms=self.vlm_ms)
            self._end(
                status="stuck",
                reason=f"{aim.what} was about to repeat something that worked already, "
                "and could hit something else. Check the screen: the goal may be reached. "
                "If it has to be done several times, start again for the rest.",
            )
        self.repeat_held.add(key)
        if aim.risky:
            hint = "Once more could hit something else. Reply done if the goal is reached."
        elif aim.beside:
            hint = f'For another row use click_text "{aim.button}" beside the name in that row. Reply done if nothing is missing.'
        else:
            hint = "Do the part of the goal that is still missing, or reply done. Repeat it only if the goal needs it once more."
        self._hold_back(aim, f"{aim.what} worked already{f': {self.last_effect}' if self.last_effect else ''}. {hint}")

    def _hold_back_wrong_row(self, aim: _Aim) -> None:
        """A risky button in the row of something that the goal does not name."""
        target, visible = goal_screen.other_target(self.view.picture, aim.button, aim.beside, self.goal, aim.by_name_only)
        warned = aim.what in self.wrong_row
        if not target or warned and visible and not aim.by_name_only:
            return
        if warned:
            self._note(op="stuck", reason="wrong row", vlm_ms=self.vlm_ms)
            self._end(
                status="stuck",
                reason=f'{aim.what} was not done, because the goal names "{target}" and this button may belong to something else.',
            )
        self.wrong_row.add(aim.what)
        way = f'Use click_text "{aim.button}" beside "{target}".' if visible else "It is not visible here, so reply scroll down 5."
        self._hold_back(aim, f'{aim.what} was not done: the goal names "{target}". {way}')

    def _switch_needs_click(self, aim: _Aim) -> bool:
        """True for a switch that the goal needs changed. Holds the click back if the switch is right already."""
        switch = aim.control
        if switch is None or not switch.flips or not switch.name or not self.verify_done:
            return False
        if self.model.wants_flip(switch.name, bool(switch.on), self.view.jpeg):
            return True
        if self._goal_reached():
            self._finish(_UNNOTICED, self.vlm_ms)
        state, other = on_off(bool(switch.on))
        held = (switch.role, switch.name, switch.on)
        if held in self.repeat_held:
            self._note(op="stuck", reason="switch is right", vlm_ms=self.vlm_ms)
            self._end(
                status="stuck",
                reason=f'"{switch.name}" is {state}, which looks right for this goal, so it was not turned {other}. '
                "Check the screen: the goal may be reached.",
            )
        self.repeat_held.add(held)
        self._hold_back(
            aim,
            f'"{switch.name}" is {state} already, and a click would turn it {other}. Leave it as it is. '
            "Do the part of the goal that is still missing, or reply done.",
        )

    def _act(self, aim: _Aim) -> None:
        self.same_in_a_row = self.same_in_a_row + 1 if aim.signature == self.previous_signature else 1
        self.previous_signature = aim.signature
        self.clicked_title = self._title() if aim.control is not None and aim.control.is_entry else ""
        res = self.rt.execute_step(aim.step) if aim.step else {"ok": False, "error": "this text was not found in that row"}
        if res.get("paused"):
            self._note(action=aim.action, result=res, vlm_ms=self.vlm_ms)
            self._end(paused=True)
        ok = bool(res.get("ok"))
        self._remember_action(aim, ok)
        # Brief reactive wait for a changed frame before the next VLM call
        changed = self._wait_for_change(self.settle_s)
        tries = self.failed_tries + 1 if aim.signature == self.failed_signature else 1
        if not changed and tries >= 3:  # the last try gets its full time too
            left = self.react_until - time.monotonic()
            changed = left > 0 and self._wait_for_change(left)
            if not changed and self._stopped():
                self._note(action=aim.action, ok=ok, changed=False, vlm_ms=self.vlm_ms)
                raise _LookAgain
        if changed:
            self._was_answered()
            self._remember_effect(aim)
        else:
            self.failed_tries, self.failed_signature, self.unanswered = tries, aim.signature, self.view.picture
            if tries >= 3:
                self._on_third_failure(aim, ok)
        if aim.op == "scroll":
            self.scroll_is_useless = not changed
        if not ok:
            self.history.append(f"{self.acted_name} {self._failure(res)}")
        elif changed:
            self.history.append(f"{self.acted_name} changed the screen")
        self._note(action=aim.action, ok=ok, changed=changed, vlm_ms=self.vlm_ms)

    def _remember_action(self, aim: _Aim, ok: bool) -> None:
        control = aim.control if ok else None
        text = str(aim.action.get("text", ""))
        self._start_reacting(ok)
        self.acted_name = aim.what
        self.pressed = control
        self.pressed_sign = control.name if control is not None and controls.sign(control.name) else ""
        only_opens = control is not None and control.is_entry and controls.only_opens(self.goal, control.name)
        self.opening = (control.name, self.clicked_title) if control is not None and only_opens else None
        if aim.op == "type" and self.awaited and self.awaited in text:
            self.awaited = ""  # typed, so seeing it proves nothing
        if control is not None and "button" in control.role:
            self.keys_pressed += controls.sign(control.name)
        self.typed = aim.op == "type" and ok
        self.just_typed = text if self.typed and not aim.action.get("submit") else ""
        is_click = aim.step.get("op") == "click" and ok
        self.acted_place = (aim.step["x"] - self.view.left, aim.step["y"] - self.view.top) if is_click else None
        self.clicked_at = self.acted_place
        self.need_words = aim.op == "click_text" and not ok

    def _remember_effect(self, aim: _Aim) -> None:
        self.advice = ""
        self._remember_success(aim.signature, self.view.picture)
        self.achieved.append(aim.what)
        self.misses = int(aim.op == "scroll")  # looking further down, one more miss is enough to go on
        if aim.risky:
            self.risky_done.append((aim.button.casefold(), self.view.picture))

    def _on_third_failure(self, aim: _Aim, ok: bool) -> None:
        """The same action changed nothing three times: the goal is reached, the model finds another way, or the run ends."""
        if self._nothing_left():
            self._note(action=aim.action, ok=ok, changed=False, vlm_ms=self.vlm_ms)
            self._finish(_UNNOTICED)
        if self._may_look_back():
            self.history.append(f"{self.acted_name} 3x without any effect")
            self._note(action=aim.action, ok=ok, changed=False, vlm_ms=self.vlm_ms)
            self.advice = self._look_back(f"{self.acted_name} was tried 3 times and changed nothing", spelled(aim.action))
            if self.advice or self._stopped():
                self.failed_tries = 2  # the same action once more ends it
                raise _LookAgain
        self._note(action=aim.action, ok=False, changed=False, vlm_ms=self.vlm_ms, auto_stuck=True)
        self._end(status="stuck", reason=f"auto-stopped: repeated '{aim.op}' 3x with no visible change")


def run_local_goal(
    rt: RuntimeBase,
    *,
    goal: str,
    require_window: str = "",
    roi: list[int] | None = None,
    max_steps: int = 12,
    max_side: int = 1288,
    thinking: bool | None = None,
    verify_done: bool = True,
    settle_timeout_ms: int = 250,
    timeout_s: float = 20.0,
    epoch: int | None = None,
    post_chat_fn: ChatFn | None = None,
) -> dict[str, Any]:
    """Execute a universal goal locally using the configured OpenAI-compatible VLM."""
    goal_text = str(goal or "").strip()
    if not goal_text:
        return {"ok": False, "error": "goal is required"}
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url and post_chat_fn is None:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    use_thinking = (os.environ.get("FAST_CU_GOAL_THINKING") == "1") if thinking is None else bool(thinking)

    active_epoch = rt.epoch.ensure_epoch(epoch)
    before = rt._active_epoch, rt._batch_require_window
    rt._active_epoch, rt._batch_require_window = active_epoch, require_window
    try:
        return GoalRun(
            rt,
            GoalModel(goal_text, base_url, timeout_s, use_thinking, post_chat_fn),
            require_window=require_window,
            roi=roi,
            max_steps=max(1, min(40, int(max_steps))),
            max_side=max_side,
            verify_done=verify_done,
            settle_s=max(0.05, float(settle_timeout_ms) / 1000.0),
            epoch=active_epoch,
        ).run()
    finally:
        rt._active_epoch, rt._batch_require_window = before
        rt.uinput.release_all()
