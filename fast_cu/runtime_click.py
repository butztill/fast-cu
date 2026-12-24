"""Clicks by coordinate, text, mark or accessibility element, plus servo drags and scrolls."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from . import deps, kwin_bridge
from .batch_helpers import window_hit
from .grounding import SURE_SCORE
from .servo import servo_drag, servo_hold_until, servo_scroll_to

_MENU_REACH = 200  # pixels


class ClickMixin:
    """Part of FastCuRuntime; relies on the state set up in runtime.py."""

    def _click_at(self, cx: int, cy: int, button: str = "left", count: int = 1) -> dict:
        self._sync_screen_size()
        self._emit_cursor_event(int(cx), int(cy), "click")
        return self.uinput.move_and_click(int(cx), int(cy), button=button, count=count)

    def _ui_map_lookup(
        self,
        app_id: str,
        key: str,
        win_rect: Optional[dict],
        img: Optional[np.ndarray],
        step: dict,
        default_min_tpl: Optional[float] = None,
    ) -> Optional[dict]:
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
        roi: Optional[list[int]],
        prefer_window: bool = True,
    ) -> tuple[list[Any], Optional[str]]:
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
        win_roi = self._resolve_vlm_roi({}, image) if roi else None
        if win_roi and list(win_roi) != list(roi):
            matches = deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=win_roi)
            if matches:
                return matches, "active_window"
        return deps.find_text_in_image(image, query, lang=lang, min_score=min_score, roi=roi, full=True), None

    def click_text(self, args: dict) -> dict:
        query = str(args.get("text", "")).strip()
        button = str(args.get("button", "left"))
        count = int(args.get("count", 1))
        min_score = float(args.get("min_score", 0.65))
        lang = str(args.get("lang", "auto"))
        app_filter = args.get("app_filter")
        roi = args.get("roi")
        dx = int(args.get("dx", 0))
        dy = int(args.get("dy", 0))

        if not query:
            return {"ok": False, "error": "text is required"}

        # 1) Try AT-SPI first (fastest, exact, 0 OCR/vision) when no explicit ROI/offset/disambiguation
        if (
            self.atspi.available
            and button == "left"
            and count == 1
            and not roi
            and dx == 0
            and dy == 0
            and not args.get("below")
            and args.get("occurrence") is None
        ):
            nodes = self._visible_elements(app_filter)
            hits = self.atspi.find_semantic(text=query, nodes=nodes) if nodes else []
            if hits:
                node = hits[0]
                self._gate("click", label=str(node.name or ""), node=node)
                act = self.atspi.invoke_action(node, only_preferred=True)
                if act.get("ok"):
                    return {"ok": True, "matched": node.name, "role": node.role, **act}
                if node.bounds:
                    x, y, w, h = node.bounds
                    self._sync_screen_size()
                    res = self.uinput.move_and_click(x + w // 2, y + h // 2, button=button, count=count)
                    return {**res, "matched": node.name, "grounding": "atspi_bounds"}

        # 2) Fallback: dark-UI-aware local Tesseract OCR on cached RAM frame
        cached = self.capture.get_latest()
        if cached is None:
            return {"ok": False, "error": f"'{query}' not found in AT-SPI and no PipeWire frame cached"}
        prefer_window = args.get("occurrence") is None  # saved occurrence numbers count matches on the whole screen
        matches, roi_fallback = self._find_text_with_roi_fallback(cached.image, query, lang=lang, min_score=min_score, roi=roi, prefer_window=prefer_window)
        if not matches:
            return {"ok": False, "error": f"'{query}' not found via AT-SPI or local OCR"}
        below = str(args.get("below") or "").strip()
        if below:
            below_hits, _ = self._find_text_with_roi_fallback(cached.image, below, lang=lang, min_score=min_score, roi=roi, prefer_window=prefer_window)
            if not below_hits:
                return {"ok": False, "error": f"below anchor '{below}' not found via local OCR"}
            anchor_y = min(h.center[1] for h in below_hits)
            matches = [m for m in matches if m.center[1] > anchor_y]
            if not matches:
                return {"ok": False, "error": f"'{query}' not found below '{below}'"}
        occ = args.get("occurrence")
        if occ is not None:
            ordered = sorted(matches, key=lambda m: (m.center[1], m.center[0]))
            idx = int(occ)
            if idx < -len(ordered) or idx >= len(ordered):
                return {"ok": False, "error": f"occurrence {idx} out of range for {len(ordered)} match(es) of '{query}'"}
            best = ordered[idx]
        else:
            best = sorted(matches, key=lambda m: (-m.score, m.center[1], m.center[0]))[0] if below else matches[0]
        tx, ty = best.center[0] + dx, best.center[1] + dy
        self._sync_screen_size()
        self._emit_cursor_event(tx, ty, "click")
        res = self.uinput.move_and_click(tx, ty, button=button, count=count)
        out = {**res, "grounding": "local_ocr", "match": best.to_dict(), "offset_applied": [dx, dy]}
        if roi_fallback:
            out["roi_fallback"] = roi_fallback
        return out

    def _visible_elements(self, app_filter: Any) -> list:
        """What the named program shows, or without a name the active one, to click on by name."""
        if app_filter:
            return self.atspi.snapshot(app_filter=str(app_filter), visible_only=True)
        win = self._active_window()
        app = str(win.get("app_id") or "")
        return self.atspi.snapshot(app_filter=app, pid=int(win.get("pid") or 0), visible_only=True) if app else []

    def _smart_click(self, step: dict) -> dict:
        """Unified grounding cascade: AT-SPI -> ui_map (stable) -> OCR -> Icon -> Color -> Local VLM."""
        button = str(step.get("button", "left"))
        count = int(step.get("count", 1))
        dx = int(step.get("dx", 0))
        dy = int(step.get("dy", 0))
        roi = step.get("roi")
        app_id, win_rect = self._active_app_and_rect(step)
        text = str(step.get("text") or "").strip()
        query = str(step.get("query") or text).strip()
        key = str(step.get("key") or step.get("name") or query).strip()
        # The learned spot already includes dx/dy, so it gets a key of its own and dx/dy is not added again.
        spot_key = f"{key}@{dx},{dy}" if key and (dx or dy) else key
        learn = bool(step.get("learn", True))
        context = step.get("context")
        cached = self.capture.get_latest()
        img = cached.image if cached is not None else None

        def _maybe_learn(cx: int, cy: int) -> Optional[str]:
            if not learn or not key:
                return None
            saved = self.ui_map.remember(app_id, spot_key, int(cx), int(cy), win_rect=win_rect, image=img, context=context)
            return str(saved.get("status")) if saved.get("ok") else None

        # 1) AT-SPI (exact, fastest, 0 pixels)
        if self.atspi.available and text and button == "left" and count == 1 and not roi and dx == 0 and dy == 0:
            nodes = self._visible_elements(step.get("app_filter") or step.get("app_id"))
            hits = self.atspi.find_semantic(text=text, nodes=nodes) if nodes else []
            if hits:
                node = hits[0]
                self._gate("click", label=str(node.name or ""), node=node)
                act = self.atspi.invoke_action(node, only_preferred=True)
                if act.get("ok"):
                    return {"ok": True, "source": "atspi_action", "matched": node.name, "role": node.role, **act}
                if node.bounds:
                    bx, by, bw, bh = node.bounds
                    cx, cy = bx + bw // 2, by + bh // 2
                    self._sync_screen_size()
                    self._emit_cursor_event(cx, cy, "click")
                    res = self.uinput.move_and_click(cx, cy, button=button, count=count)
                    return {**res, "source": "atspi_bounds", "cx": cx, "cy": cy, "matched": node.name}

        # 2) ui_map (only stable entries, verified with median RGB + optional template NCC)
        if key:
            hit = self._ui_map_lookup(app_id, spot_key, win_rect, img, step, default_min_tpl=0.55)
            add_x = add_y = 0
            if not hit and spot_key != key and not any(step.get(k) for k in ("text", "query", "icon", "hex", "color")):
                hit = self._ui_map_lookup(app_id, key, win_rect, img, step, default_min_tpl=0.55)  # a spot saved with remember_ui
                add_x, add_y = dx, dy
            if hit:
                cx, cy = int(hit["cx"]) + add_x, int(hit["cy"]) + add_y
                res = self._click_at(cx, cy, button=button, count=count)
                return {**res, "source": "ui_map", "key": key, "cx": cx, "cy": cy, "coord_mode": hit["coord_mode"]}

        # 3) Local OCR
        if text and img is not None:
            matches, roi_fallback = self._find_text_with_roi_fallback(
                img,
                text,
                lang=str(step.get("lang", "auto")),
                min_score=float(step.get("min_score", 0.65)),
                roi=roi,
            )
            if matches:
                best = matches[0]
                cx, cy = best.center[0] + dx, best.center[1] + dy
                res = self._click_at(cx, cy, button=button, count=count)
                status = _maybe_learn(cx, cy)
                out: dict[str, Any] = {**res, "source": "local_ocr", "cx": cx, "cy": cy, "match": best.to_dict()}
                if status:
                    out["ui_map_status"] = status
                if roi_fallback:
                    out["roi_fallback"] = roi_fallback
                return out

        # 4) Icon template
        icon_name = step.get("icon") or (step.get("name") if step.get("app") else None)
        if icon_name and img is not None:
            icon_app = str(step.get("app") or app_id)
            ires = self.icons.match(
                img,
                icon_app,
                str(icon_name),
                roi=roi,
                min_score=float(step.get("min_icon_score", 0.72)),
                use_color=bool(step.get("use_color", False)),
            )
            if ires.get("ok"):
                cx, cy = int(ires["cx"]) + dx, int(ires["cy"]) + dy
                res = self._click_at(cx, cy, button=button, count=count)
                status = _maybe_learn(cx, cy)
                out = {**res, "source": "icon_template", "cx": cx, "cy": cy, "score": ires["score"]}
                if status:
                    out["ui_map_status"] = status
                return out

        # 5) Color blob
        if (step.get("hex") or step.get("color")) and img is not None:
            cres = self.execute_step({**step, "op": "find_color"})
            if cres.get("ok"):
                cx, cy = int(cres["cx"]) + dx, int(cres["cy"]) + dy
                res = self._click_at(cx, cy, button=button, count=count)
                status = _maybe_learn(cx, cy)
                out = {**res, "source": "color_blob", "cx": cx, "cy": cy, "color": cres["hex"], "count": cres["count"]}
                if status:
                    out["ui_map_status"] = status
                return out

        # 6) Optional local VLM grounding (auto normalized_1000 for Qwen3-VL)
        if bool(step.get("allow_vlm", True)) and query and img is not None and deps.vlm_status().get("configured"):
            vlm_roi = self._resolve_vlm_roi(step, img)
            vres = deps.ground_with_local_vlm(
                img,
                query,
                roi=vlm_roi,
                normalized_1000=step.get("normalized_1000"),
                zoom_pass=bool(step.get("zoom_pass", True)),
                timeout_s=float(step.get("timeout_s", 8.0)),
            )
            if vres.get("ok"):
                cx, cy = int(vres["cx"]) + dx, int(vres["cy"]) + dy
                res = self._click_at(cx, cy, button=button, count=count)
                status = _maybe_learn(cx, cy)
                out = {**res, "source": "local_vlm", "cx": cx, "cy": cy, "vlm": vres}
                if status:
                    out["ui_map_status"] = status
                return out

        return {"ok": False, "error": f"smart_click failed for '{key or query}' across all enabled backends"}

    def _check_cursor_in_window(self, req_win: str) -> Optional[dict]:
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
                pass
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
        self._gate("drag", dx=int(kwargs.get("dx", 0)), dy=int(kwargs.get("dy", 0)), button=str(kwargs.get("button", "left")))  # writes to the device directly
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

    def _scrolled_area(self) -> Optional[list[int]]:
        """The window under the pointer, which is the one the wheel scrolls. Reading only that is faster than every
        monitor, and nothing else on the screen passes for the text or for the page still moving."""
        frame, spot = self.capture.get_latest(), self.uinput.cursor()
        wins = self._windows_at(spot) if frame is not None and spot is not None else []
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

    def click(self, args: dict) -> tuple[dict, Optional[dict]]:
        button = str(args.get("button", "left"))
        count = int(args.get("count", 1))
        hold_ms = int(args.get("hold_ms", 0))
        delivery = str(args.get("delivery", "pointer")).lower()
        require_window = str(args.get("require_window", "") or "").strip()
        detect_dialog = bool(args.get("detect_dialog", False))
        win_before = None
        if require_window or detect_dialog:
            wb = deps.active_window_kwin()
            if isinstance(wb, dict):
                win_before = wb.get("window") if isinstance(wb.get("window"), dict) else wb
            if require_window:
                if not window_hit(require_window, win_before):
                    return {
                        "ok": False,
                        "window_mismatch": True,
                        "active": win_before,
                        "error": f"window guard aborted: expected '{require_window}', active is '{(win_before or {}).get('app_id', '')}' ({(win_before or {}).get('caption', '')})",
                    }, None
        self._sync_screen_size()

        def _hold() -> dict:
            return self.uinput.rel_button(
                button=button,
                count=count,
                hold_ms=hold_ms,
                cancel_check=self._cancel_check(self.epoch.current_epoch if self._active_epoch is None else None),
            )

        def _ptr_click(cx: int, cy: int) -> dict:
            self._emit_cursor_event(cx, cy, "click")
            if hold_ms > 0:
                moved = self.uinput.move_to(cx, cy)
                if not moved.get("ok"):
                    return moved
                time.sleep(self.uinput.timing.hover_settle)
                return {**_hold(), "x": cx, "y": cy}
            if delivery == "pen":
                return self.uinput.pen_tap(cx, cy, count=count)
            return self.uinput.move_and_click(cx, cy, button=button, count=count)

        if "mark" in args and args["mark"] is not None:
            mid = int(args["mark"])
            m = self._last_marks.get(mid)
            if not m:
                return {"ok": False, "error": f"mark #{mid} not in latest SoM snapshot"}, None
            res = _ptr_click(int(m["cx"]), int(m["cy"]))
            res["mark"] = m
        elif hold_ms > 0 and (args.get("text") or args.get("element_index") is not None):
            return {"ok": False, "error": "hold_ms needs x/y, rx/ry or mark (locate_text finds the position of a text)"}, None
        elif "element_index" in args and args["element_index"] is not None:
            node = self.atspi.get_by_index(int(args["element_index"]))
            if node is None:
                return {"ok": False, "error": f"element_index {args['element_index']} not found"}, None
            self._gate("click", label=str(node.name or ""), node=node)
            act = self.atspi.invoke_action(node)
            if act.get("ok"):
                res = {"ok": True, "element": node.name, **act}
            elif node.bounds:
                x, y, w, h = node.bounds
                res = _ptr_click(x + w // 2, y + h // 2)
            else:
                return {"ok": False, "error": "element has neither action nor bounds"}, None
        elif "text" in args and args["text"]:
            res = self.click_text(args)
        elif (pt := self._resolve_point(args)) is not None:
            res = _ptr_click(pt[0], pt[1])
        elif "button" in args or hold_ms > 0:
            # Coordinate-free click/hold on _rel_ui (zero EV_ABS warping for 3D games).
            # Guard against clicking the taskbar / another monitor when pointer-lock is lost.
            guard_win = require_window or str(getattr(self, "_batch_require_window", "") or "").strip()
            if (cerr := self._check_cursor_in_window(guard_win)) is not None:
                return cerr, None
            res = _hold()
        else:
            return {"ok": False, "error": "provide mark, element_index, text, x+y, rx+ry, or button"}, None

        if detect_dialog and res.get("ok") and win_before is not None:
            wa = deps.active_window_kwin()
            if isinstance(wa, dict):
                win_after = wa.get("window") if isinstance(wa.get("window"), dict) else wa
                if win_after.get("caption") != win_before.get("caption") or win_after.get("app_id") != win_before.get("app_id"):
                    res["window_changed"] = {
                        "from": win_before.get("caption", ""),
                        "to": win_after.get("caption", ""),
                        "to_app": win_after.get("app_id", ""),
                    }
        obs_mode = args.get("observe_after", "none")
        tree_after = args.get("tree_after", "none")
        img_block = None
        if res.get("ok") and (obs_mode != "none" or tree_after != "none"):
            obs, img_block = self.observe(
                {
                    "mode": obs_mode,
                    "tree": tree_after,
                    "wait_settled": bool(args.get("wait_settled", True)),
                }
            )
            res["observation"] = obs
        return res, img_block
