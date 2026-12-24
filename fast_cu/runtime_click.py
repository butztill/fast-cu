"""Clicks by coordinate, text, mark or accessibility element, plus servo drags and scrolls."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import deps, kwin_bridge
from .batch_helpers import window_hit, wrong_window
from .grounding import SURE_SCORE
from .quiet import ignored
from .runtime_base import RuntimeBase
from .servo import servo_drag, servo_hold_until, servo_scroll_to

_MENU_REACH = 200  # pixels


_Found = tuple[tuple[int, int], dict[str, Any]]


def _is_plain_click(args: dict) -> bool:
    """One left click right on the text, anywhere: what an element's own action does too."""
    is_single = str(args.get("button", "left")) == "left" and int(args.get("count", 1)) == 1
    return is_single and not args.get("roi") and int(args.get("dx", 0)) == 0 and int(args.get("dy", 0)) == 0


class ClickMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _click_at(self, cx: int, cy: int, button: str = "left", count: int = 1) -> dict:
        self._sync_screen_size()
        self._emit_cursor_event(int(cx), int(cy), "click")
        return self.uinput.move_and_click(int(cx), int(cy), button=button, count=count)

    def _ui_map_lookup(
        self,
        app_id: str,
        key: str,
        win_rect: dict | None,
        img: np.ndarray | None,
        step: dict,
        default_min_tpl: float | None = None,
    ) -> dict | None:
        max_diff = float(step["max_rgb_diff"]) if "max_rgb_diff" in step else None
        raw_tpl = step.get("min_template_score")
        min_tpl = float(raw_tpl) if raw_tpl is not None else default_min_tpl
        return self.ui_map.lookup(
            app_id,
            key,
            win_rect=win_rect,
            image=img,
            max_rgb_diff=max_diff,
            min_template_score=min_tpl,
            context=step.get("context"),
            require_context=bool(step.get("require_context", False)),
        )

    def _find_text_with_roi_fallback(
        self,
        image: np.ndarray,
        query: str,
        lang: str,
        min_score: float,
        roi: list[int] | None,
        prefer_window: bool = True,
    ) -> tuple[list[Any], str | None]:
        """Without a roi, look in the active window first: the same word may also stand in another window.
        The rest of the screen comes second, for menus and dialogs that reach out of the window. It also wins
        when the window only has something similar ("Zebra Hold") and the menu has the text itself ("Zebra tools")."""
        in_window: list[Any] = []
        if not roi and prefer_window and (win_roi := self._resolve_vlm_roi({}, image)):
            in_window = deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=win_roi)
            if in_window and in_window[0].score >= SURE_SCORE:
                return in_window, None
            # menus open next to their window, and small text is read better in a part than on the whole screen
            x, y, w, h = (int(v) for v in win_roi)
            left, top = max(0, x - _MENU_REACH), max(0, y - _MENU_REACH)
            near = [left, top, x + w + _MENU_REACH - left, y + h + _MENU_REACH - top]
            matches = deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=near)
            if matches and matches[0].score >= SURE_SCORE:
                return matches, None
        matches = deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=roi)
        if in_window and not (matches and matches[0].score >= SURE_SCORE):
            return in_window, None
        if matches:
            return matches, None
        win_roi = self._resolve_vlm_roi({}, image)
        if roi and win_roi and list(win_roi) != list(roi):
            matches = deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=win_roi)
            if matches:
                return matches, "active_window"
        return deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=roi, full=True), None

    def click_text(self, args: dict) -> dict:
        query = str(args.get("text", "")).strip()
        if not query:
            return {"ok": False, "error": "text is required"}
        button, count = str(args.get("button", "left")), int(args.get("count", 1))
        dx, dy = int(args.get("dx", 0)), int(args.get("dy", 0))
        # 1) Try AT-SPI first (fastest, exact, 0 OCR/vision) when no explicit ROI/offset/disambiguation
        may_be_any = not args.get("below") and args.get("occurrence") is None and _is_plain_click(args)
        if may_be_any and (clicked := self._click_element(query, args.get("app_filter"))) is not None:
            clicked.pop("place", None)
            return clicked

        # 2) Fallback: dark-UI-aware local Tesseract OCR on cached RAM frame
        cached = self.capture.get_latest()
        if cached is None:
            return {"ok": False, "error": f"'{query}' not found in AT-SPI and no PipeWire frame cached"}
        best, roi_fallback, error = self._choose_text(cached.image, query, args)
        if best is None:
            return {"ok": False, "error": error}
        res = self._click_at(best.center[0] + dx, best.center[1] + dy, button=button, count=count)
        out = {**res, "grounding": "local_ocr", "match": best.to_dict(), "offset_applied": [dx, dy]}
        if roi_fallback:
            out["roi_fallback"] = roi_fallback
        return out

    def _choose_text(self, image: np.ndarray, query: str, args: dict) -> tuple[Any | None, str | None, str]:
        """The place of a text that `below` and `occurrence` name: (match, where it was found instead of the roi, error)."""

        def _find(text: str) -> tuple[list[Any], str | None]:
            return self._find_text_with_roi_fallback(
                image,
                text,
                lang=str(args.get("lang", "auto")),
                min_score=float(args.get("min_score", 0.65)),
                roi=args.get("roi"),
                prefer_window=occurrence is None,  # saved occurrence numbers count matches on the whole screen
            )

        occurrence, below = args.get("occurrence"), str(args.get("below") or "").strip()
        matches, roi_fallback = _find(query)
        if not matches:
            return None, None, f"'{query}' not found via AT-SPI or local OCR"
        if below:
            anchors, _ = _find(below)
            if not anchors:
                return None, None, f"below anchor '{below}' not found via local OCR"
            anchor_y = min(h.center[1] for h in anchors)
            matches = [m for m in matches if m.center[1] > anchor_y]
            if not matches:
                return None, None, f"'{query}' not found below '{below}'"
        if occurrence is not None:
            ordered, i = sorted(matches, key=lambda m: (m.center[1], m.center[0])), int(occurrence)
            if not -len(ordered) <= i < len(ordered):
                return None, None, f"occurrence {i} out of range for {len(ordered)} match(es) of '{query}'"
            return ordered[i], roi_fallback, ""
        best = min(matches, key=lambda m: (-m.score, m.center[1], m.center[0])) if below else matches[0]
        return best, roi_fallback, ""

    def _visible_elements(self, app_filter: Any) -> list:
        """What the named program shows, or without a name the active one, to click on by name."""
        if app_filter:
            return self.atspi.snapshot(app_filter=str(app_filter), visible_only=True)
        win = self._active_window()
        app = str(win.get("app_id") or "")
        return self.atspi.snapshot(app_filter=app, pid=int(win.get("pid") or 0), visible_only=True) if app else []

    def _click_element(self, text: str, app_filter: Any) -> dict | None:
        """Press the element with this name: through its own action, or in its middle (then with "place"). None if there is none."""
        if not self.atspi.available or not (nodes := self._visible_elements(app_filter)):
            return None
        hits = self.atspi.find_semantic(text=text, nodes=nodes)
        if not hits:
            return None
        node = hits[0]
        self._gate("click", label=str(node.name or ""), node=node)
        act = self.atspi.invoke_action(node, only_preferred=True)
        if act.get("ok"):
            return {"ok": True, "matched": node.name, "role": node.role, **act}
        if not node.bounds:
            return None
        x, y, w, h = node.bounds
        place = x + w // 2, y + h // 2
        return {**self._click_at(*place), "matched": node.name, "grounding": "atspi_bounds", "place": place}

    def _smart_click(self, step: dict) -> dict:
        """Unified grounding cascade: AT-SPI -> ui_map (stable) -> OCR -> Icon -> Color -> Local VLM."""
        text = str(step.get("text") or "").strip()
        query = str(step.get("query") or text).strip()
        key = str(step.get("key") or step.get("name") or query).strip()
        button, count = str(step.get("button", "left")), int(step.get("count", 1))
        dx, dy = int(step.get("dx", 0)), int(step.get("dy", 0))
        if text and _is_plain_click(step):  # exact, fastest, 0 pixels
            clicked = self._click_element(text, step.get("app_filter") or step.get("app_id"))
            if clicked is not None:
                place = clicked.pop("place", None)
                if place is None:
                    return {**clicked, "source": "atspi_action"}
                clicked.pop("grounding")
                return {**clicked, "source": "atspi_bounds", "cx": place[0], "cy": place[1]}

        app_id, win_rect = self._active_app_and_rect(step)
        # The learned spot already includes dx/dy, so it gets a key of its own and dx/dy is not added again.
        spot_key = f"{key}@{dx},{dy}" if key and (dx or dy) else key
        cached = self.capture.get_latest()
        img = cached.image if cached is not None else None
        if key and (spot := self._learned_spot(step, app_id, key, spot_key, win_rect, img)) is not None:
            cx, cy, coord_mode = spot
            res = self._click_at(cx, cy, button=button, count=count)
            return {**res, "source": "ui_map", "key": key, "cx": cx, "cy": cy, "coord_mode": coord_mode}

        found = None
        if img is not None:
            found = (
                self._find_by_text(step, text, img)
                or self._find_by_icon(step, app_id, img)
                or self._find_by_color(step)
                or self._find_by_model(step, query, img)
            )
        if img is None or found is None:
            return {"ok": False, "error": f"smart_click failed for '{key or query}' across all enabled backends"}
        (x, y), details = found
        cx, cy = x + dx, y + dy
        out = {**self._click_at(cx, cy, button=button, count=count), "cx": cx, "cy": cy, **details}
        if key and bool(step.get("learn", True)):
            saved = self.ui_map.remember(app_id, spot_key, cx, cy, win_rect=win_rect, image=img, context=step.get("context"))
            if saved.get("ok"):
                out["ui_map_status"] = str(saved.get("status"))
        return out

    def _learned_spot(
        self, step: dict, app_id: str, key: str, spot_key: str, win_rect: dict | None, img: np.ndarray | None
    ) -> tuple[int, int, str] | None:
        """Where this was clicked before (only stable entries, verified with median RGB + optional template NCC)."""
        if hit := self._ui_map_lookup(app_id, spot_key, win_rect, img, step, default_min_tpl=0.55):
            return int(hit["cx"]), int(hit["cy"]), hit["coord_mode"]
        if spot_key == key or any(step.get(k) for k in ("text", "query", "icon", "hex", "color")):
            return None
        if hit := self._ui_map_lookup(app_id, key, win_rect, img, step, default_min_tpl=0.55):  # a spot saved with remember_ui
            return int(hit["cx"]) + int(step.get("dx", 0)), int(hit["cy"]) + int(step.get("dy", 0)), hit["coord_mode"]
        return None

    # Each _find_by_* returns the place and what to report about it, or None.

    def _find_by_text(self, step: dict, text: str, img: np.ndarray) -> _Found | None:
        if not text:
            return None
        lang, min_score = str(step.get("lang", "auto")), float(step.get("min_score", 0.65))
        matches, roi_fallback = self._find_text_with_roi_fallback(img, text, lang=lang, min_score=min_score, roi=step.get("roi"))
        if not matches:
            return None
        fallback = {"roi_fallback": roi_fallback} if roi_fallback else {}
        return matches[0].center, {"source": "local_ocr", "match": matches[0].to_dict(), **fallback}

    def _find_by_icon(self, step: dict, app_id: str, img: np.ndarray) -> _Found | None:
        name = step.get("icon") or (step.get("name") if step.get("app") else None)
        if not name:
            return None
        res = self.icons.match(
            img,
            str(step.get("app") or app_id),
            str(name),
            roi=step.get("roi"),
            min_score=float(step.get("min_icon_score", 0.72)),
            use_color=bool(step.get("use_color", False)),
        )
        if not res.get("ok"):
            return None
        return (int(res["cx"]), int(res["cy"])), {"source": "icon_template", "score": res["score"]}

    def _find_by_color(self, step: dict) -> _Found | None:
        if not (step.get("hex") or step.get("color")):
            return None
        res = self.execute_step({**step, "op": "find_color"})
        if not res.get("ok"):
            return None
        return (int(res["cx"]), int(res["cy"])), {"source": "color_blob", "color": res["hex"], "count": res["count"]}

    def _find_by_model(self, step: dict, query: str, img: np.ndarray) -> _Found | None:
        """Ask the local model (auto normalized_1000 for Qwen3-VL)."""
        if not query or not bool(step.get("allow_vlm", True)) or not deps.vlm_status().get("configured"):
            return None
        res = deps.ground_with_local_vlm(
            img,
            query,
            roi=self._resolve_vlm_roi(step, img),
            normalized_1000=step.get("normalized_1000"),
            zoom_pass=bool(step.get("zoom_pass", True)),
            timeout_s=float(step.get("timeout_s", 8.0)),
        )
        return ((int(res["cx"]), int(res["cy"])), {"source": "local_vlm", "vlm": res}) if res.get("ok") else None

    def _check_cursor_in_window(self, req_win: str) -> dict | None:
        """Refuse coordinate-free clicks/holds when the desktop cursor is outside require_window."""
        want = str(req_win or "").strip()
        if not want:
            return None
        aw = deps.active_window_kwin()
        if isinstance(aw, dict) and isinstance(aw.get("window"), dict):
            aw = aw["window"]
        if not window_hit(want, aw):
            return {
                "ok": False,
                "window_mismatch": True,
                "active": aw,
                "error": f"cursor guard aborted: expected '{want}', active is '{(aw or {}).get('app_id', '')}'",
            }
        cur_seq = kwin_bridge.cursor_seq()
        pos = deps.cursor_pos_kwin()
        if pos is None or not isinstance(aw, dict):
            return None
        try:
            cx, cy = int(pos[0]), int(pos[1])
            wx, wy = int(aw.get("x", 0)), int(aw.get("y", 0))
            ww, wh = int(aw.get("w", 0)), int(aw.get("h", 0))
        except (TypeError, ValueError):
            return None
        if ww > 0 and wh > 0 and not (wx <= cx < wx + ww and wy <= cy < wy + wh):
            # After an immediate eis_abs move, KWin's ReportCursor can lag a few ms.
            try:
                pos2 = deps.wait_cursor_pos_update(timeout_s=0.025, after_seq=cur_seq)
                if pos2 is not None:
                    cx, cy = int(pos2[0]), int(pos2[1])
            except Exception:
                ignored("wait for a newer cursor position")
        if ww > 0 and wh > 0 and not (wx <= cx < wx + ww and wy <= cy < wy + wh):
            return {
                "ok": False,
                "cursor_outside_window": True,
                "cursor": [cx, cy],
                "window": {"app_id": aw.get("app_id"), "x": wx, "y": wy, "w": ww, "h": wh},
                "error": f"cursor guard aborted: cursor [{cx}, {cy}] is outside '{want}' [{wx}, {wy}, {ww}, {wh}]",
            }
        return None

    def servo_drag(self, **kwargs: Any) -> dict:
        self._gate(
            "drag", dx=int(kwargs.get("dx", 0)), dy=int(kwargs.get("dy", 0)), button=str(kwargs.get("button", "left"))
        )  # writes to the device directly
        app_id, _ = self._active_app_and_rect({})
        eff_epoch = self._active_epoch
        res = servo_drag(
            self.capture,
            self.uinput,
            cancel_check=self._cancel_check(eff_epoch),
            correlator=self.correlator,
            app_id=app_id,
            **kwargs,
        )
        if res.get("cancelled") and eff_epoch is not None and self.epoch.is_stale(eff_epoch):
            return {**res, **self.epoch.abort_dict(eff_epoch, kind="servo", detail="servo_drag")}
        return res

    def _scrolled_area(self) -> list[int] | None:
        """The window under the pointer, which is the one the wheel scrolls. Reading only that is faster than every
        monitor, and nothing else on the screen passes for the text or for the page still moving."""
        frame, spot = self.capture.get_latest(), self.uinput.cursor()
        if frame is None or spot is None:
            return None
        wins = self._windows_at(spot)
        if len(wins) != 1:  # the desktop, or the stacking order is unknown
            return None
        ui = self.uinput
        return deps.window_rect_in_capture(wins[0], frame.width, frame.height, (ui._offset_x, ui._offset_y), (ui._logical_w, ui._logical_h))

    def servo_scroll_to(self, **kwargs: Any) -> dict:
        app_id, _ = self._active_app_and_rect({})
        eff_epoch = self._active_epoch
        if not kwargs.get("roi"):
            kwargs["roi"] = self._scrolled_area()
        res = servo_scroll_to(
            self.capture,
            self.uinput,
            find_text_fn=deps.find_text_in_image,
            cancel_check=self._cancel_check(eff_epoch),
            correlator=self.correlator,
            app_id=app_id,
            **kwargs,
        )
        if res.get("cancelled") and eff_epoch is not None and self.epoch.is_stale(eff_epoch):
            return {**res, **self.epoch.abort_dict(eff_epoch, kind="servo", detail="servo_scroll_to")}
        return res

    def servo_hold_until(self, **kwargs: Any) -> dict:
        app_id, _ = self._active_app_and_rect({})
        eff_epoch = self._active_epoch
        res = servo_hold_until(
            self.capture,
            self.uinput,
            cancel_check=self._cancel_check(eff_epoch),
            correlator=self.correlator,
            app_id=app_id,
            **kwargs,
        )
        if res.get("cancelled") and eff_epoch is not None and self.epoch.is_stale(eff_epoch):
            return {**res, **self.epoch.abort_dict(eff_epoch, kind="servo", detail="servo_hold_until")}
        return res

    def click(self, args: dict) -> tuple[dict, dict | None]:
        require_window = str(args.get("require_window", "") or "").strip()
        detect_dialog = bool(args.get("detect_dialog", False))
        before = self._window_or_none() if require_window or detect_dialog else None
        if require_window and not window_hit(require_window, before):
            return wrong_window(require_window, before), None
        self._sync_screen_size()
        res = self._click_target(args, require_window)
        if not res.get("ok"):
            return res, None
        after = self._window_or_none() if detect_dialog and before is not None else None
        if before is not None and after is not None and any(after.get(k) != before.get(k) for k in ("caption", "app_id")):
            res["window_changed"] = {"from": before.get("caption", ""), "to": after.get("caption", ""), "to_app": after.get("app_id", "")}
        mode, tree = args.get("observe_after", "none"), args.get("tree_after", "none")
        picture = None
        if mode != "none" or tree != "none":
            res["observation"], picture = self.observe({"mode": mode, "tree": tree, "wait_settled": bool(args.get("wait_settled", True))})
        return res, picture

    @staticmethod
    def _window_or_none() -> dict | None:
        """The active window, None if KWin does not tell it."""
        res = deps.active_window_kwin()
        if not isinstance(res, dict):
            return None
        return res["window"] if isinstance(res.get("window"), dict) else res

    def _click_target(self, args: dict, require_window: str) -> dict:
        """Click what the arguments name: a mark, an element, a text, a place, or wherever the pointer is."""
        hold_ms = int(args.get("hold_ms", 0))
        if args.get("mark") is not None:
            mark = self._last_marks.get(int(args["mark"]))
            if not mark:
                return {"ok": False, "error": f"mark #{int(args['mark'])} not in latest SoM snapshot"}
            return {**self._click_place(args, int(mark["cx"]), int(mark["cy"])), "mark": mark}
        if hold_ms > 0 and (args.get("text") or args.get("element_index") is not None):
            return {"ok": False, "error": "hold_ms needs x/y, rx/ry or mark (locate_text finds the position of a text)"}
        if args.get("element_index") is not None:
            return self._click_listed_element(args)
        if args.get("text"):
            return self.click_text(args)
        if (pt := self._resolve_point(args)) is not None:
            return self._click_place(args, pt[0], pt[1])
        if "button" in args or hold_ms > 0:
            # Coordinate-free click/hold on _rel_ui (zero EV_ABS warping for 3D games).
            # Guard against clicking the taskbar / another monitor when pointer-lock is lost.
            outside = self._check_cursor_in_window(require_window or self._batch_require_window)
            return self._hold_button(args) if outside is None else outside
        return {"ok": False, "error": "provide mark, element_index, text, x+y, rx+ry, or button"}

    def _click_listed_element(self, args: dict) -> dict:
        node = self.atspi.get_by_index(int(args["element_index"]))
        if node is None:
            return {"ok": False, "error": f"element_index {args['element_index']} not found"}
        self._gate("click", label=str(node.name or ""), node=node)
        act = self.atspi.invoke_action(node)
        if act.get("ok"):
            return {"ok": True, "element": node.name, **act}
        if not node.bounds:
            return {"ok": False, "error": "element has neither action nor bounds"}
        x, y, w, h = node.bounds
        return self._click_place(args, x + w // 2, y + h // 2)

    def _click_place(self, args: dict, x: int, y: int) -> dict:
        self._emit_cursor_event(x, y, "click")
        count = int(args.get("count", 1))
        if int(args.get("hold_ms", 0)) > 0:
            moved = self.uinput.move_to(x, y)
            if not moved.get("ok"):
                return moved
            time.sleep(self.uinput.timing.hover_settle)
            return {**self._hold_button(args), "x": x, "y": y}
        if str(args.get("delivery", "pointer")).lower() == "pen":
            return self.uinput.pen_tap(x, y, count=count)
        return self.uinput.move_and_click(x, y, button=str(args.get("button", "left")), count=count)

    def _hold_button(self, args: dict) -> dict:
        return self.uinput.rel_button(
            button=str(args.get("button", "left")),
            count=int(args.get("count", 1)),
            hold_ms=int(args.get("hold_ms", 0)),
            cancel_check=self._cancel_check(self.epoch.current_epoch if self._active_epoch is None else None),
        )
