"""Typing text and filling form fields."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from . import deps, grounding
from .batch_helpers import compare_read_values
from .input_ctrl import NUMPAD_CHAR_MAP


class TextMixin:
    """Part of FastCuRuntime; relies on the state set up in runtime.py."""

    def type_text(self, args: dict) -> dict:
        text = str(args.get("text", "")).replace("\r\n", "\n").replace("\r", "\n")
        self._gate("input")  # the EIS typing path does not go through UInputController
        if not self._approved and ("\n" in text or args.get("submit")) and self.policy.asks(*self._active_names()):
            app, desktop = self._active_names()
            risk = "submit" if self.policy.confirm_app(app, desktop) else self._enter_risk(app)
            if risk:
                self._confirm(f"type and {risk}: {text[:200]}", app)
                self._approved = True
                try:
                    return self.type_text(args)
                finally:
                    self._approved = False
        if ("\t" in text or "\n" in text) and str(args.get("method", "auto")).lower() not in ("paste", "clipboard"):
            # The clipboard would turn Tab into a space; send them as real key presses instead.
            res: dict = {"ok": True}
            first_seg = True
            for part in re.split(r"(\t|\n)", text):
                if (perr := self.safety.check()) is not None:
                    return perr
                if part in ("\t", "\n"):
                    res = self.uinput.press_combo("tab" if part == "\t" else "enter")
                    first_seg = False
                elif part:
                    res = self.type_text({**args, "text": part, "clear": bool(args.get("clear", False)) and first_seg, "submit": False})
                    first_seg = False
                if not res.get("ok", False):
                    return res
            if bool(args.get("submit", False)):
                res = self.uinput.press_combo("enter")
            return res
        method = str(args.get("method", "auto")).lower()
        clear = bool(args.get("clear", False))
        submit = bool(args.get("submit", False))
        paste_combo = str(args.get("paste_combo", "ctrl+v"))

        if method in ("auto", "eis") and bool(text) and self.eis.kbd_ready():
            click_wait = self.uinput.timing.click_wait
            since_click = time.monotonic() - float(getattr(self.uinput, "last_click_ts", 0.0) or 0.0)
            if since_click < click_wait:
                time.sleep(max(0.015, click_wait - since_click))
            if clear:
                self.uinput.press_combo("ctrl+a")
                self.uinput.press_combo("backspace")
            if self.eis.type_text(text):
                if submit:
                    self.uinput.press_combo("enter")
                return {"ok": True, "length": len(text), "method": "eis_xkb"}
            if method == "eis":
                return {"ok": False, "error": "EIS XKB keymap does not contain all characters"}

        # Main-row KEY_0..KEY_9 + KEY_DOT + NumLock-independent keypad operators
        # (KEY_KPMINUS/KPPLUS/KPSLASH/KPASTERISK) emit identically on DE & US with NumLock OFF/ON,
        # so numeric floats bypass Klipper/Wayland async clipboard completely in auto mode.
        use_numpad = method == "numpad" or (
            method == "auto"
            and bool(text)
            and len(text) <= 16
            and all(ch in NUMPAD_CHAR_MAP for ch in text)
        )
        prof = str(getattr(self, "_batch_profile", "balanced") or "balanced").lower()
        fast_prof = prof == "fast"
        if use_numpad:
            # Toolkits (Blender/Qt/GTK) need ~120 ms after a click to enter edit mode in balanced mode;
            # verified live: <=45 ms dropped typed values. fast profile uses a tighter 70 ms floor.
            click_wait = self.uinput.timing.click_wait
            since_click = time.monotonic() - float(getattr(self.uinput, "last_click_ts", 0.0) or 0.0)
            if since_click < click_wait:
                time.sleep(max(0.015, click_wait - since_click))
            if clear:
                self.uinput.press_combo("ctrl+a")
                time.sleep(0.03)
                self.uinput.press_combo("backspace")
                time.sleep(0.03)
            res = self.uinput.type_numpad(text, submit=submit)
            if res.get("ok"):
                return res
            if method == "numpad":
                return res

        if self._in_batch_clip:
            if self._batch_saved_clip is None:
                prev_clip = deps.clipboard_get()
                if prev_clip.get("ok"):
                    self._batch_saved_clip = prev_clip.get("output", "")
            prev_clip_restore = None
        else:
            prev_clip = deps.clipboard_get()
            prev_clip_restore = prev_clip.get("output", "") if prev_clip.get("ok") else None

        # Set clipboard BEFORE select-all so Klipper propagates to Wayland while we focus/select.
        set_res = deps.clipboard_set(text)
        if not set_res.get("ok"):
            return {"ok": False, "error": f"clipboard_set failed: {set_res.get('error')}"}
        if clear:
            self.uinput.press_combo("ctrl+a")
            time.sleep(0.03)
        else:
            time.sleep(0.025 if fast_prof else 0.035)
        paste_res = self.uinput.press_combo(paste_combo)
        if fast_prof:
            time.sleep(0.07 if submit else 0.05)
        else:
            time.sleep(0.12 if submit else 0.08)
        if submit and paste_res.get("ok"):
            self.uinput.press_combo("enter")
            time.sleep(0.04 if fast_prof else 0.075)
        if prev_clip_restore is not None:
            time.sleep(0.02 if submit else 0.06)
            deps.clipboard_set(prev_clip_restore)
        return {**paste_res, "text_len": len(text), "submit": submit, "method": "clipboard_paste"}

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

    @staticmethod
    def _crop(frame: Any, box: list[int]) -> Any:
        if hasattr(frame, "crop_rgb"):
            return frame.crop_rgb(box).copy()
        x, y, w, h = box
        return frame.image[y : y + h, x : x + w].copy()

    def _still_shows(self, frame: Any, box: list[int], seen: Any) -> bool:
        """Is the label still where it was read? A panel that scrolled has another field there now."""
        return frame is not None and deps.same_pixels(self._crop(frame, box), seen)

    def set_fields(self, step: dict) -> dict:
        """Click (or locate by label + dx/dy) a field, then type values via Tab/Enter, or fill multi-label fields."""
        count = max(1, int(step.get("count", 2)))
        verify = bool(step.get("verify", False))
        # Mode 1: label-keyed multi-field list/dict (no blind Tab onto unit dropdowns)
        fields_arg = step.get("fields")
        if fields_arg is not None:
            items: list[dict[str, Any]] = []
            if isinstance(fields_arg, dict):
                items = [{"label": str(k), "value": v} for k, v in fields_arg.items()]
            elif isinstance(fields_arg, list):
                items = [f for f in fields_arg if isinstance(f, dict) and f.get("label") is not None]
            if not items:
                return {"ok": False, "error": 'set_fields "fields" must be a non-empty dict or list of {label, value}'}
            filled: list[dict[str, Any]] = []
            for idx, item in enumerate(items):
                if (perr := self.safety.check()) is not None:
                    return {**perr, "failed_field_index": idx}
                sub_step: dict[str, Any] = {
                    "label": str(item["label"]),
                    "values": [item.get("value", "")],
                    "dx": int(item.get("dx", step.get("dx", 130))),
                    "dy": int(item.get("dy", step.get("dy", 0))),
                    "min_score": float(item.get("min_score", step.get("min_score", 0.85))),
                    "count": int(item.get("count", count)),
                    "submit": bool(item.get("submit", step.get("submit", True))),
                }
                for opt_k in ("check_change", "fail_on_no_change", "roi", "change_timeout_ms", "min_diff_ratio", "lang", "below", "occurrence"):
                    val = item.get(opt_k, step.get(opt_k))
                    if val is not None:
                        sub_step[opt_k] = bool(val) if opt_k in ("check_change", "fail_on_no_change") else val
                r = self.set_fields(sub_step)
                if not r.get("ok"):
                    return {**r, "failed_field_index": idx, "failed_label": sub_step["label"]}
                entry: dict[str, Any] = {"label": sub_step["label"], "ok": True}
                if "anchor" in r:
                    entry["anchor"] = r["anchor"]
                if verify and "anchor" in r:
                    cached = self.capture.get_latest()
                    if cached is not None:
                        ax, ay = r["anchor"]
                        vroi = [max(0, ax - 80), max(0, ay - 16), 160, 32]
                        vcrop = cached.crop_rgb(vroi) if hasattr(cached, "crop_rgb") else cached.image
                        vroi_arg = None if hasattr(cached, "crop_rgb") else vroi
                        read = grounding.ocr_read_text(vcrop, roi=vroi_arg, lang=str(step.get("lang", "auto")))
                        entry["read_back"] = read.get("text", "").strip()
                filled.append(entry)
            return {"ok": True, "fields": len(filled), "details": filled}

        values = step.get("values")
        if not isinstance(values, list) or not values:
            return {"ok": False, "error": 'set_fields needs "values": [..] (with x+y/rx+ry or "label") or "fields"'}
        label = str(step.get("label", "")).strip()
        frame_before = self.capture.get_latest()
        label_cache_key = None
        used_label_cache = False
        if label:
            dx_val = int(step.get("dx", 130))
            dy_val = int(step.get("dy", 0))
            roi_val = step.get("roi")
            roi_key = tuple(int(v) for v in roi_val) if isinstance(roi_val, (list, tuple)) and len(roi_val) == 4 else None
            app_id, win_rect = self._active_app_and_rect(step)
            label_cache_key = (
                app_id,
                label.lower(),
                roi_key,
                dx_val,
                dy_val,
                step.get("occurrence"),
                str(step.get("below", "")).strip().lower(),
            )
            cache = getattr(self, "_label_cache", None)
            if cache is None:
                cache = {}
                self._label_cache = cache
            entry = cache.get(label_cache_key)
            if (
                entry is not None
                and step.get("use_cache", True)
                and (time.monotonic() - entry[3]) < 30.0
                and entry[2] == win_rect
                and self._still_shows(frame_before, *entry[4])
            ):
                res = self.execute_step({"op": "click", "x": entry[0], "y": entry[1], "count": count})
                res["x"], res["y"] = entry[0], entry[1]
                used_label_cache = True
            else:
                click_args: dict[str, Any] = {
                    "text": label,
                    "count": count,
                    "dx": dx_val,
                    "dy": dy_val,
                    "min_score": float(step.get("min_score", 0.85)),
                }
                for opt_k in ("roi", "lang", "below", "occurrence"):
                    if step.get(opt_k) is not None:
                        click_args[opt_k] = step[opt_k]
                res = self.click_text(click_args)
                box = (res.get("match") or {}).get("box")
                if res.get("ok") and "x" in res and "y" in res and box and frame_before is not None:
                    if len(cache) >= 64:
                        cache.pop(next(iter(cache)))
                    seen = (box, self._crop(frame_before, box))
                    cache[label_cache_key] = (int(res["x"]), int(res["y"]), win_rect, time.monotonic(), seen)
        else:
            pt = self._resolve_point(step)
            if pt is None:
                return {"ok": False, "error": 'set_fields needs "values": [..] and either x+y/rx+ry or "label"'}
            res = self.execute_step({"op": "click", "x": pt[0], "y": pt[1], "count": count})
        if not res.get("ok"):
            return res
        click_wait = self.uinput.timing.click_wait
        enter_wait = self.uinput.timing.enter_wait
        tab_wait = self.uinput.timing.tab_wait
        since_click = time.monotonic() - float(getattr(self.uinput, "last_click_ts", 0.0) or 0.0)
        if since_click < click_wait:
            rem = click_wait - since_click
            if frame_before is not None and "x" in res and "y" in res and bool(step.get("dynamic_click_wait", True)):
                # Event-driven click wait: return as soon as the clicked field visibly responds (highlight/caret)
                # inside a tight ROI, capped safely at `click_wait` when no visual change is seen.
                fb_w = getattr(frame_before, "width", None) or frame_before.image.shape[1]
                fb_h = getattr(frame_before, "height", None) or frame_before.image.shape[0]
                cx0 = max(0, int(res["x"]) - 90)
                cy0 = max(0, int(res["y"]) - 16)
                cx1 = min(fb_w, int(res["x"]) + 90)
                cy1 = min(fb_h, int(res["y"]) + 16)
                c_roi = [cx0, cy0, max(1, cx1 - cx0), max(1, cy1 - cy0)]
                c_before = frame_before.crop_rgb(c_roi) if hasattr(frame_before, "crop_rgb") else frame_before.image[cy0:cy1, cx0:cx1]
                c_seq = frame_before.seq
                c_deadline = time.monotonic() + rem
                c_min_wait = time.monotonic() + 0.012  # tiny floor so focus settles before ctrl+a
                while time.monotonic() < c_deadline:
                    c_fr = self.capture.get_latest()
                    if c_fr is not None and c_fr.seq != c_seq:
                        c_seq = c_fr.seq
                        if time.monotonic() >= c_min_wait:
                            cf_w = getattr(c_fr, "width", None) or c_fr.image.shape[1]
                            cf_h = getattr(c_fr, "height", None) or c_fr.image.shape[0]
                            if cf_w == fb_w and cf_h == fb_h:
                                c_after = c_fr.crop_rgb(c_roi) if hasattr(c_fr, "crop_rgb") else c_fr.image[cy0:cy1, cx0:cx1]
                                if deps.compute_frame_diff_ratio(c_before, c_after) >= 0.004:
                                    break
                    time.sleep(0.003)
            else:
                time.sleep(max(0.015, rem))
        frame_before = self.capture.get_latest() or frame_before  # after the click: its own highlight must not count
        last = len(values) - 1
        select_all_on_tab = bool(step.get("select_all_on_tab", True))
        for i, v in enumerate(values):
            if (perr := self.safety.check()) is not None:
                return {**perr, "failed_value_index": i}
            end = "enter" if i == last else "tab"
            if i == last and not step.get("submit", True):
                end = ""
            if i == 0 or select_all_on_tab:
                r = self.uinput.press_combo("ctrl+a")
            else:
                r = {"ok": True}
            if r.get("ok", False):
                r = self.type_text({"text": str(v)})
            if r.get("ok", False) and end:
                r = self.uinput.press_combo(end)
                if r.get("ok", False):
                    time.sleep(enter_wait if end == "enter" else tab_wait)
            if not r.get("ok", False):
                return {**r, "failed_value_index": i}
        out: dict[str, Any] = {"ok": True, "fields": len(values)}
        check_change = bool(step.get("check_change", os.environ.get("FAST_CU_SET_FIELDS_CHECK", "1") != "0"))
        if check_change and "x" in res and "y" in res and frame_before is not None:
            # Typing into a field nobody hit changes only hover/cursor specks: check a tight band around the fields
            # with a real pixel-fraction floor so a blinking caret or outline flicker cannot mask a missed click.
            min_ratio = float(step.get("min_diff_ratio", 0.0005))
            fb_w = getattr(frame_before, "width", None) or frame_before.image.shape[1]
            fb_h = getattr(frame_before, "height", None) or frame_before.image.shape[0]
            bx0 = max(0, int(res["x"]) - 180)
            by0 = max(0, int(res["y"]) - 24)
            bx1 = min(fb_w, int(res["x"]) + 180)
            by1 = min(fb_h, int(res["y"]) + max(60, 26 * len(values) + 24))
            band_roi = [bx0, by0, max(1, bx1 - bx0), max(1, by1 - by0)]
            before_band = frame_before.crop_rgb(band_roi) if hasattr(frame_before, "crop_rgb") else frame_before.image[by0:by1, bx0:bx1]
            last_seq = frame_before.seq
            frame_after = None
            changed, deadline = False, time.monotonic() + float(step.get("change_timeout_ms", 80)) / 1000.0
            while True:  # poll so a normal edit returns at the first changed frame instead of waiting a fixed time
                frame_after = self.capture.get_latest()
                fa_w = (getattr(frame_after, "width", None) or frame_after.image.shape[1]) if frame_after is not None else -1
                fa_h = (getattr(frame_after, "height", None) or frame_after.image.shape[0]) if frame_after is not None else -1
                if frame_after is not None and frame_after.seq != last_seq and fa_w == fb_w and fa_h == fb_h:
                    last_seq = frame_after.seq
                    after_band = frame_after.crop_rgb(band_roi) if hasattr(frame_after, "crop_rgb") else frame_after.image[by0:by1, bx0:bx1]
                    if deps.compute_frame_diff_ratio(before_band, after_band) >= min_ratio:
                        changed = True
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
            if not changed and frame_after is not None:
                if used_label_cache and label_cache_key is not None:
                    getattr(self, "_label_cache", {}).pop(label_cache_key, None)
                out["no_visible_change"] = True
                out["hint"] = "clicked field may be collapsed or missed; check panel state or use expect/check_values"
                if step.get("fail_on_no_change"):
                    out["ok"] = False
                    out["error"] = "set_fields produced no visible change in field band"
        if step.get("check_values") and "x" in res and "y" in res and not label:
            self.uinput.move_to(int(res["x"]), max(0, int(res["y"]) - 110))  # the pointer hides the hovered field's value
            seq0 = (self.capture.get_latest() or frame_before).seq if (self.capture.get_latest() or frame_before) else 0
            fr = self.capture.wait_for_next(seq0, timeout_s=0.15) or self.capture.get_latest()  # let the committed value render
            if fr is not None:
                vroi = [max(0, int(res["x"]) - 170), max(0, int(res["y"]) - 25), 340, 25 + 22 * max(len(values), 1) + 40]
                x0, y0, rw, rh = vroi
                crop = fr.crop_rgb(vroi) if hasattr(fr, "crop_rgb") else fr.image[y0:y0 + rh, x0:x0 + rw]
                read = grounding.ocr_read_text(crop, lang="eng", y_tol=12)
                bad = compare_read_values(values, read.get("lines", []))
                # OCR of small UI text misses rows (hover hides one, signs get dropped): report, never abort on it.
                out["verified"] = f"{len(values) - len(bad)}/{len(values)}"
                if bad:
                    out["unverified"] = [b["i"] for b in bad]
        if label and "x" in res and "y" in res:
            out["anchor"] = [res["x"], res["y"]]
            if used_label_cache:
                out["label_cache_hit"] = True
            if res.get("grounding"):
                out["grounding"] = res["grounding"]
        if verify and "anchor" in out:
            cached = self.capture.get_latest()
            if cached is not None:
                ax, ay = out["anchor"]
                vroi = [max(0, ax - 80), max(0, ay - 16), 160, 32]
                vcrop = cached.crop_rgb(vroi) if hasattr(cached, "crop_rgb") else cached.image
                vroi_arg = None if hasattr(cached, "crop_rgb") else vroi
                read = grounding.ocr_read_text(vcrop, roi=vroi_arg, lang=str(step.get("lang", "auto")))
                out["read_back"] = read.get("text", "").strip()
        return out
