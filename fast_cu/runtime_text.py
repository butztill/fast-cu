"""Typing text and filling form fields."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Any

from . import deps, grounding
from .batch_helpers import compare_read_values
from .capture import CachedFrame
from .input_ctrl import NUMPAD_CHAR_MAP
from .runtime_base import RuntimeBase

_LABEL_CACHE_S = 30.0
_LABEL_CACHE_SIZE = 64
_CLICK_ANSWER_RATIO = 0.004  # part of the pixels around a field that changes when the field gets the focus
_FIELD_OPTIONS = (  # that one entry of "fields" may set for itself
    "check_change",
    "fail_on_no_change",
    "roi",
    "change_timeout_ms",
    "min_diff_ratio",
    "lang",
    "below",
    "occurrence",
)


def _around(frame: CachedFrame, x: int, y: int, *, sides: int, above: int, below: int) -> list[int]:
    """The region [x, y, w, h] around a place, cut off at the edges of the picture."""
    x0, y0 = max(0, x - sides), max(0, y - above)
    x1, y1 = min(frame.width, x + sides), min(frame.height, y + below)
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


class TextMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    # --- typing ---

    def type_text(self, args: dict) -> dict:
        text = str(args.get("text", "")).replace("\r\n", "\n").replace("\r", "\n")
        self._gate("input")  # the EIS typing path does not go through UInputController
        if not self._approved and ("\n" in text or args.get("submit")):
            app, desktop = self._active_names()
            if risk := self._risk_of_enter_in(app, desktop):
                self._confirm(f"type and {risk}: {text[:200]}", app)
                self._approved = True
                try:
                    return self.type_text(args)
                finally:
                    self._approved = False
        method = str(args.get("method", "auto")).lower()
        clear, submit = bool(args.get("clear", False)), bool(args.get("submit", False))
        if ("\t" in text or "\n" in text) and method not in ("paste", "clipboard"):
            return self._type_with_keys_between(text, args, clear, submit)
        typed = self._type_with_eis(text, method, clear, submit) or self._type_with_numpad(text, method, clear, submit)
        return typed or self._paste(text, clear, submit, str(args.get("paste_combo", "ctrl+v")))

    def _risk_of_enter_in(self, app: str, desktop: str) -> str | None:
        """What enter could set off in this program, if the user wants to be asked first."""
        if not self.policy.asks(app, desktop):
            return None
        return "submit" if self.policy.confirm_app(app, desktop) else self._enter_risk(app)

    def _type_with_keys_between(self, text: str, args: dict, clear: bool, submit: bool) -> dict:
        """The clipboard would turn Tab into a space; send Tab and Enter as real key presses instead."""
        res: dict = {"ok": True}
        for i, part in enumerate(p for p in re.split(r"(\t|\n)", text) if p):
            if (paused := self.safety.check()) is not None:
                return paused
            if part in ("\t", "\n"):
                res = self.uinput.press_combo("tab" if part == "\t" else "enter")
            else:
                res = self.type_text({**args, "text": part, "clear": clear and i == 0, "submit": False})
            if not res.get("ok", False):
                return res
        return self.uinput.press_combo("enter") if submit else res

    def _wait_after_click(self, wait: Callable[[float], None] | None = None) -> None:
        """Toolkits (Blender/Qt/GTK) need a moment after a click to enter edit mode; typing earlier drops characters."""
        click_wait = self.uinput.timing.click_wait
        since_click = time.monotonic() - float(getattr(self.uinput, "last_click_ts", 0.0) or 0.0)
        if since_click < click_wait:
            (wait or (lambda left: time.sleep(max(0.015, left))))(click_wait - since_click)

    def _type_with_eis(self, text: str, method: str, clear: bool, submit: bool) -> dict | None:
        """None if this way does not work here and another one should be tried."""
        if method not in ("auto", "eis") or not text or not self.eis.kbd_ready():
            return None
        self._wait_after_click()
        if clear:
            self.uinput.press_combo("ctrl+a")
            self.uinput.press_combo("backspace")
        if self.eis.type_text(text):
            if submit:
                self.uinput.press_combo("enter")
            return {"ok": True, "length": len(text), "method": "eis_xkb"}
        return {"ok": False, "error": "EIS XKB keymap does not contain all characters"} if method == "eis" else None

    def _type_with_numpad(self, text: str, method: str, clear: bool, submit: bool) -> dict | None:
        """Digits and operators. None if the text has others, or if it did not work and the clipboard should be tried.

        The main-row digits and the NumLock-independent keypad operators are the same on every layout, so numbers
        bypass the asynchronous clipboard of Klipper and Wayland.
        """
        is_short_number = bool(text) and len(text) <= 16 and all(ch in NUMPAD_CHAR_MAP for ch in text)
        if method != "numpad" and not (method == "auto" and is_short_number):
            return None
        self._wait_after_click()
        if clear:
            for combo in ("ctrl+a", "backspace"):
                self.uinput.press_combo(combo)
                time.sleep(0.03)
        res = self.uinput.type_numpad(text, submit=submit)
        return res if res.get("ok") or method == "numpad" else None

    def _paste(self, text: str, clear: bool, submit: bool, paste_combo: str) -> dict:
        fast = self._batch_profile == "fast"
        copied_before = None
        if not self._in_batch_clip:
            copied_before = deps.clipboard_save()
        elif self._batch_saved_clip is None:  # the batch puts it back at its end
            self._batch_saved_clip = deps.clipboard_save()

        # Set clipboard BEFORE select-all so Klipper propagates to Wayland while we focus/select.
        copied = deps.clipboard_set(text)
        if not copied.get("ok"):
            return {"ok": False, "error": f"clipboard_set failed: {copied.get('error')}"}
        if clear:
            self.uinput.press_combo("ctrl+a")
            time.sleep(0.03)
        else:
            time.sleep(0.025 if fast else 0.035)
        res = self.uinput.press_combo(paste_combo)
        if fast:
            time.sleep(0.07 if submit else 0.05)
        else:
            time.sleep(0.12 if submit else 0.08)
        if submit and res.get("ok"):
            self.uinput.press_combo("enter")
            time.sleep(0.04 if fast else 0.075)
        if copied_before is not None:
            time.sleep(0.02 if submit else 0.06)
            deps.clipboard_restore(copied_before)
        return {**res, "text_len": len(text), "submit": submit, "method": "clipboard_paste"}

    def command_palette(self, target: str) -> dict:
        pal = deps.resolve_palette(target)
        if not pal:
            return {"ok": False, "error": f"unknown palette target '{target}'"}
        res = self.uinput.press_combo(pal["combo"])
        return {**res, "palette": pal}

    @staticmethod
    def _combo_of(step: dict) -> str:
        # Accept the aliases models commonly guess; canonical name is "combo".
        return str(step.get("combo") or step.get("keys") or step.get("key") or "")

    # --- form fields ---

    def set_fields(self, step: dict) -> dict:
        """Click (or locate by label + dx/dy) a field, then type values via Tab/Enter, or fill multi-label fields."""
        if step.get("fields") is not None:
            return self._set_labeled_fields(step)
        values = step.get("values")
        if not isinstance(values, list) or not values:
            return {"ok": False, "error": 'set_fields needs "values": [..] (with x+y/rx+ry or "label") or "fields"'}
        label = str(step.get("label", "")).strip()
        frame = self.capture.get_latest()
        clicked, cached_key = self._click_field(step, label, frame)
        if not clicked.get("ok"):
            return clicked
        place = (int(clicked["x"]), int(clicked["y"])) if "x" in clicked and "y" in clicked else None

        if frame is not None and place and bool(step.get("dynamic_click_wait", True)):
            before = frame
            self._wait_after_click(lambda left: self._wait_for_focus(before, *place, left))
        else:
            self._wait_after_click()
        frame = self.capture.get_latest() or frame  # after the click: its own highlight must not count
        if (failed := self._type_values(values, step)) is not None:
            return failed

        out: dict[str, Any] = {"ok": True, "fields": len(values)}
        if place is None:
            return out
        check_change = bool(step.get("check_change", os.environ.get("FAST_CU_SET_FIELDS_CHECK", "1") != "0"))
        if check_change and frame is not None and self._has_changed(frame, *place, len(values), step) is False:
            if cached_key is not None:
                self._label_cache.pop(cached_key, None)
            out["no_visible_change"] = True
            out["hint"] = "clicked field may be collapsed or missed; check panel state or use expect/check_values"
            if step.get("fail_on_no_change"):
                out["ok"] = False
                out["error"] = "set_fields produced no visible change in field band"
        if not label:
            if step.get("check_values"):
                out.update(self._check_values(values, *place, frame))
            return out
        out["anchor"] = [clicked["x"], clicked["y"]]
        if cached_key is not None:
            out["label_cache_hit"] = True
        if clicked.get("grounding"):
            out["grounding"] = clicked["grounding"]
        if step.get("verify"):
            out.update(self._read_back(out["anchor"], step))
        return out

    @staticmethod
    def _clicks(step: dict) -> int:
        return max(1, int(step.get("count", 2)))

    def _set_labeled_fields(self, step: dict) -> dict:
        """One field per label, so no blind Tab onto a unit dropdown."""
        fields = step["fields"]
        items: list[dict[str, Any]] = []
        if isinstance(fields, dict):
            items = [{"label": str(k), "value": v} for k, v in fields.items()]
        elif isinstance(fields, list):
            items = [f for f in fields if isinstance(f, dict) and f.get("label") is not None]
        if not items:
            return {"ok": False, "error": 'set_fields "fields" must be a non-empty dict or list of {label, value}'}
        filled: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            if (paused := self.safety.check()) is not None:
                return {**paused, "failed_field_index": i}
            one = self._step_for_field(item, step)
            res = self.set_fields(one)
            if not res.get("ok"):
                return {**res, "failed_field_index": i, "failed_label": one["label"]}
            entry: dict[str, Any] = {"label": one["label"], "ok": True}
            if "anchor" in res:
                entry["anchor"] = res["anchor"]
                if step.get("verify"):
                    entry.update(self._read_back(res["anchor"], step))
            filled.append(entry)
        return {"ok": True, "fields": len(filled), "details": filled}

    def _step_for_field(self, item: dict, step: dict) -> dict[str, Any]:
        """The set_fields step for one entry of "fields": its own options, else those of the whole step."""

        def _option(key: str, default: Any = None) -> Any:
            return item.get(key, step.get(key, default))

        one: dict[str, Any] = {
            "label": str(item["label"]),
            "values": [item.get("value", "")],
            "dx": int(_option("dx", 130)),
            "dy": int(_option("dy", 0)),
            "min_score": float(_option("min_score", 0.85)),
            "count": int(item.get("count", self._clicks(step))),
            "submit": bool(_option("submit", True)),
        }
        for key in _FIELD_OPTIONS:
            if (value := _option(key)) is not None:
                one[key] = bool(value) if key in ("check_change", "fail_on_no_change") else value
        return one

    def _click_field(self, step: dict, label: str, frame: CachedFrame | None) -> tuple[dict, tuple | None]:
        """The result of the click, and the key of the remembered label if one was used."""
        if label:
            return self._click_label(step, label, frame)
        if (point := self._resolve_point(step)) is not None:
            return self.execute_step({"op": "click", "x": point[0], "y": point[1], "count": self._clicks(step)}), None
        return {"ok": False, "error": 'set_fields needs "values": [..] and either x+y/rx+ry or "label"'}, None

    def _click_label(self, step: dict, label: str, frame: CachedFrame | None) -> tuple[dict, tuple | None]:
        """Click the field beside this label. Returns the click, and the cache key if the place was still known."""
        dx, dy, roi = int(step.get("dx", 130)), int(step.get("dy", 0)), step.get("roi")
        roi_key = tuple(int(v) for v in roi) if isinstance(roi, (list, tuple)) and len(roi) == 4 else None
        app_id, win_rect = self._active_app_and_rect(step)
        below = str(step.get("below", "")).strip().lower()
        key = (app_id, label.lower(), roi_key, dx, dy, step.get("occurrence"), below)
        known = self._label_cache.get(key) if step.get("use_cache", True) else None
        if known is not None:
            x, y, known_rect, found_at, seen = known
            if time.monotonic() - found_at < _LABEL_CACHE_S and known_rect == win_rect and self._still_shows(frame, *seen):
                res = self.execute_step({"op": "click", "x": x, "y": y, "count": self._clicks(step)})
                return {**res, "x": x, "y": y}, key
        click_args: dict[str, Any] = {
            "text": label,
            "count": self._clicks(step),
            "dx": dx,
            "dy": dy,
            "min_score": float(step.get("min_score", 0.85)),
            **{k: step[k] for k in ("roi", "lang", "below", "occurrence") if step.get(k) is not None},
        }
        res = self.click_text(click_args)
        box = (res.get("match") or {}).get("box")
        if res.get("ok") and "x" in res and "y" in res and box and frame is not None:
            if len(self._label_cache) >= _LABEL_CACHE_SIZE:
                self._label_cache.pop(next(iter(self._label_cache)))
            seen = (box, frame.crop_rgb(box).copy())
            self._label_cache[key] = (int(res["x"]), int(res["y"]), win_rect, time.monotonic(), seen)
        return res, None

    @staticmethod
    def _still_shows(frame: CachedFrame | None, box: list[int], seen: Any) -> bool:
        """Is the label still where it was read? A panel that scrolled has another field there now."""
        return frame is not None and deps.same_pixels(frame.crop_rgb(box), seen)

    def _wait_for_focus(self, before: CachedFrame, x: int, y: int, left_s: float) -> None:
        """Wait until the clicked field shows a highlight or caret, at most `left_s`."""
        roi = _around(before, x, y, sides=90, above=16, below=16)
        old, seq = before.crop_rgb(roi), before.seq
        started = time.monotonic()
        while time.monotonic() < started + left_s:
            now = self.capture.get_latest()
            if now is not None and now.seq != seq:
                seq = now.seq
                is_settled = time.monotonic() >= started + 0.012  # tiny floor so focus settles before ctrl+a
                same_size = (now.width, now.height) == (before.width, before.height)
                if is_settled and same_size and deps.compute_frame_diff_ratio(old, now.crop_rgb(roi)) >= _CLICK_ANSWER_RATIO:
                    return
            time.sleep(0.003)

    def _type_values(self, values: list, step: dict) -> dict | None:
        """Type the values with Tab between them. Returns the error, if any."""
        timing = self.uinput.timing
        select_all = bool(step.get("select_all_on_tab", True))
        for i, value in enumerate(values):
            if (paused := self.safety.check()) is not None:
                return {**paused, "failed_value_index": i}
            is_last = i == len(values) - 1
            end = "tab" if not is_last else "enter" if step.get("submit", True) else ""
            res = self.uinput.press_combo("ctrl+a") if i == 0 or select_all else {"ok": True}
            if res.get("ok", False):
                res = self.type_text({"text": str(value)})
            if res.get("ok", False) and end:
                res = self.uinput.press_combo(end)
                if res.get("ok", False):
                    time.sleep(timing.enter_wait if end == "enter" else timing.tab_wait)
            if not res.get("ok", False):
                return {**res, "failed_value_index": i}
        return None

    def _has_changed(self, before: CachedFrame, x: int, y: int, count: int, step: dict) -> bool | None:
        """Whether typing changed the picture around the fields. None if there is no picture to tell.

        Typing into a field nobody hit changes only hover/cursor specks: check a tight band around the fields
        with a real pixel-fraction floor so a blinking caret or outline flicker cannot mask a missed click.
        """
        min_ratio = float(step.get("min_diff_ratio", 0.0005))
        deadline = time.monotonic() + float(step.get("change_timeout_ms", 80)) / 1000.0
        roi = _around(before, x, y, sides=180, above=24, below=max(60, 26 * count + 24))
        old, seq = before.crop_rgb(roi), before.seq
        while True:  # poll so a normal edit returns at the first changed frame instead of waiting a fixed time
            now = self.capture.get_latest()
            if now is not None and now.seq != seq and (now.width, now.height) == (before.width, before.height):
                seq = now.seq
                if deps.compute_frame_diff_ratio(old, now.crop_rgb(roi)) >= min_ratio:
                    return True
            if time.monotonic() >= deadline:
                return None if now is None else False
            time.sleep(0.005)

    def _check_values(self, values: list, x: int, y: int, before: CachedFrame | None) -> dict[str, Any]:
        """Read the fields again. OCR of small UI text misses rows (hover hides one, signs get dropped): report, never abort on it."""
        self.uinput.move_to(x, max(0, y - 110))  # the pointer hides the hovered field's value
        latest = self.capture.get_latest() or before
        seq = latest.seq if latest is not None else 0
        frame = self.capture.wait_for_next(seq, timeout_s=0.15) or self.capture.get_latest()  # let the committed value render
        if frame is None:
            return {}
        band = [max(0, x - 170), max(0, y - 25), 340, 25 + 22 * len(values) + 40]
        read = grounding.ocr_read_text(frame.crop_rgb(band), lang="eng", y_tol=12)
        bad = compare_read_values(values, read.get("lines", []))
        out: dict[str, Any] = {"verified": f"{len(values) - len(bad)}/{len(values)}"}
        if bad:
            out["unverified"] = [b["i"] for b in bad]
        return out

    def _read_back(self, anchor: list[int], step: dict) -> dict[str, str]:
        """The text that the field shows now."""
        frame = self.capture.get_latest()
        if frame is None:
            return {}
        x, y = anchor
        crop = frame.crop_rgb([max(0, x - 80), max(0, y - 16), 160, 32])
        read = grounding.ocr_read_text(crop, lang=str(step.get("lang", "auto")))
        return {"read_back": str(read.get("text", "")).strip()}
