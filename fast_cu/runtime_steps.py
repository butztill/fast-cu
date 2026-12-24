"""Running one step: window-relative coordinates, `expect` conditions and dispatch to steps.py."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from . import deps
from .batch_helpers import window_hit, wrong_window
from .quiet import ignored
from .runtime_base import RuntimeBase
from .schema import _READ_ONLY_OPS
from .steps import dispatch_step

if TYPE_CHECKING:
    from .runtime import FastCuRuntime


def _slices(img: np.ndarray, roi: list[int] | None) -> tuple[slice, slice] | None:
    """The part of a picture that `roi` names, None if it lies outside."""
    if roi is None:
        return slice(None), slice(None)
    rect = deps.clamp_roi(img.shape, roi)
    return None if rect is None else (slice(rect.y, rect.y + rect.h), slice(rect.x, rect.x + rect.w))


def _looks_the_same(before: np.ndarray, now: np.ndarray, roi: list[int] | None) -> bool:
    part = _slices(now, roi)
    return part is not None and before.shape == now.shape and deps.same_pixels(before[part], now[part])


def _rgb_of(hex_color: str) -> tuple[int, int, int] | None:
    digits = hex_color.strip().lstrip("#")
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", digits):
        return None
    r, g, b = bytes.fromhex(digits)
    return r, g, b


class StepMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _resolve_vlm_roi(self, step: dict, img: np.ndarray) -> list[int] | None:
        """Use explicit roi, else auto-crop active window (keeps dual-monitor frames sharp for 3B VLM)."""
        roi = step.get("roi")
        if roi and len(roi) == 4:
            return [int(v) for v in roi]
        if bool(step.get("full_screen", False)):
            return None
        try:
            aw = deps.active_window_kwin()
            if isinstance(aw, dict) and aw.get("app_id"):
                self._sync_screen_size()
                wrect = deps.window_rect_in_capture(
                    aw,
                    img.shape[1],
                    img.shape[0],
                    (self.uinput._offset_x, self.uinput._offset_y),
                    (self.uinput._logical_w, self.uinput._logical_h),
                )
                if wrect and len(wrect) == 4:
                    return list(wrect)
        except Exception:
            ignored("find the active window")
        return None

    def _eval_predicate(self, pred: dict, prev_img: np.ndarray | None = None) -> dict:
        """Evaluate a fast local predicate for repeat_until (text, color, dirty, vlm)."""
        ptype = str(pred.get("type", "text")).strip().lower()
        cached = self.capture.get_latest()
        if cached is None:
            return {"ok": False, "matched": False, "error": "no PipeWire frame cached"}
        if ptype == "text":
            query = str(pred.get("text", "")).strip()
            hits = deps.find_text_in_image(
                cached.image,
                query,
                lang=str(pred.get("lang", "auto")),
                min_score=float(pred.get("min_score", 0.7)),
                roi=pred.get("roi"),
            )
            return {"ok": True, "type": "text", "matched": bool(hits), "hit": hits[0].to_dict() if hits else None}
        if ptype == "color":
            r = self.execute_step({"op": "find_color", **{k: v for k, v in pred.items() if k != "type"}})
            return {"ok": True, "type": "color", "matched": bool(r.get("ok")), "result": r}
        if ptype == "dirty":
            if prev_img is None:
                return {"ok": True, "type": "dirty", "matched": False, "ratio": 0.0}
            ratio = float(deps.compute_frame_diff_ratio(prev_img, cached.image))
            thr = float(pred.get("min_ratio", 0.005))
            return {"ok": True, "type": "dirty", "matched": ratio >= thr, "ratio": round(ratio, 5)}
        if ptype == "vlm":
            q = str(pred.get("question", "")).strip()
            if not q:
                return {"ok": False, "matched": False, "error": "vlm predicate requires 'question'"}
            roi = self._resolve_vlm_roi(pred, cached.image)
            vr = deps.check_with_local_vlm(
                cached.image,
                q,
                roi=roi,
                max_side=int(pred["max_side"]) if pred.get("max_side") is not None else None,
                timeout_s=float(pred.get("timeout_s", 4.0)),
            )
            expect = bool(pred.get("expect", True))
            return {
                "ok": bool(vr.get("ok")),
                "type": "vlm",
                "matched": bool(vr.get("ok")) and (bool(vr.get("passed")) == expect),
                "result": vr,
            }
        return {"ok": False, "matched": False, "error": f"unknown predicate type '{ptype}'"}

    def _apply_window_relative(self, step: dict) -> tuple[dict, dict | None]:
        """Turn wx/wy/wroi (pixels from the active window's top-left; negative = from the right/bottom edge)
        into absolute x/y/roi, so saved skills keep working when the window moves."""
        if not any(k in step for k in ("wx", "wy", "wroi")):
            return step, None
        _app, rect = self._active_app_and_rect(step)
        raw = deps.active_window_kwin() or {}
        raw = raw["window"] if isinstance(raw.get("window"), dict) else raw
        cap = self.capture.get_latest()
        ui = self.uinput
        left, top = int(raw.get("x", 0)) - ui._offset_x, int(raw.get("y", 0)) - ui._offset_y
        # judge the raw geometry: rect is already clamped to the capture
        if (
            rect
            and cap is not None
            and (left < -8 or top < -8 or left + int(raw.get("w", 0)) > ui._logical_w + 8 or top + int(raw.get("h", 0)) > ui._logical_h + 8)
        ):
            # KWin reports stale geometry for freshly started windows; clicking relative to it would miss.
            return step, {
                "ok": False,
                "error": f"active window geometry {raw.get('x')},{raw.get('y')} {raw.get('w')}x{raw.get('h')} lies outside the capture; use absolute x/y or wait until the window settles",
            }
        if not rect:
            return step, {"ok": False, "error": "window-relative coordinates (wx/wy/wroi) need an active window"}

        def _ax(v: Any) -> int:
            v = int(v)
            return rect["x"] + (v if v >= 0 else rect["w"] + v)

        def _ay(v: Any) -> int:
            v = int(v)
            return rect["y"] + (v if v >= 0 else rect["h"] + v)

        out = {k: v for k, v in step.items() if k not in ("wx", "wy", "wroi")}
        if "wx" in step and "wy" in step:
            out["x"], out["y"] = _ax(step["wx"]), _ay(step["wy"])
        elif "wx" in step or "wy" in step:
            return step, {"ok": False, "error": "wx and wy must be given together"}
        if "wroi" in step:
            rx, ry, rw, rh = step["wroi"]
            out["roi"] = [_ax(rx), _ay(ry), int(rw), int(rh)]
        return out, None

    def _expect_met(self, exp: dict, before: Any | None, frame: Any) -> tuple[bool, str]:
        """One check of an `expect` block against `frame` (all given conditions must hold)."""
        roi = exp.get("roi")
        if exp.get("wroi") is not None:
            moved, error = self._apply_window_relative({"wroi": exp["wroi"]})
            if error is not None or "roi" not in moved:
                return False, (error or {}).get("error", "wroi needs an active window")
            roi = moved["roi"]
        if exp.get("window") is not None and not window_hit(str(exp["window"]), deps.active_window_kwin()):
            return False, f"window != {exp['window']}"
        why = (
            self._text_unexpected(exp, roi, frame.image)
            or self._model_disagrees(exp, roi, frame.image)
            or (exp.get("changed") and self._nothing_changed(exp, roi, before, frame.image))
            or (isinstance(exp.get("color"), dict) and self._color_unexpected(exp["color"], frame))
        )
        return not why, why or ""

    @staticmethod
    def _text_unexpected(exp: dict, roi: list[int] | None, img: np.ndarray) -> str:
        for key, wanted in (("text", True), ("gone", False)):
            if query := str(exp.get(key) or "").strip():
                lang, min_score = str(exp.get("lang", "auto")), float(exp.get("min_score", 0.65))
                if bool(deps.find_text_in_image(img, query, lang=lang, min_score=min_score, roi=roi)) != wanted:
                    return f"text '{query}' {'missing' if wanted else 'still present'}"
        return ""

    def _model_disagrees(self, exp: dict, roi: list[int] | None, img: np.ndarray) -> str:
        question = str(exp.get("vlm") or "").strip()
        if not question:
            return ""
        vlm_roi = self._resolve_vlm_roi({**exp, "roi": roi}, img)
        res = deps.check_with_local_vlm(img, question, roi=vlm_roi, timeout_s=float(exp.get("vlm_timeout_s", 4.0)))
        return "" if res.get("ok") and res.get("passed") else f"vlm '{question}' -> {res.get('raw') or res.get('error') or 'no'}"

    @staticmethod
    def _nothing_changed(exp: dict, roi: list[int] | None, before: Any | None, img: np.ndarray) -> str:
        if before is None or before.image.shape != img.shape:
            return "no comparable frame"
        if (part := _slices(img, roi)) is None:
            return "expect roi outside frame"
        ratio = deps.compute_frame_diff_ratio(before.image[part], img[part])
        return "no visible change" if ratio < float(exp.get("threshold", 0.0005)) else ""

    def _color_unexpected(self, col: dict, frame: Any) -> str:
        x, y = col.get("x"), col.get("y")
        if col.get("wx") is not None or col.get("wy") is not None:
            if col.get("wx") is None or col.get("wy") is None:
                return "color wx and wy must be given together"
            moved, error = self._apply_window_relative({"wx": col["wx"], "wy": col["wy"]})
            if error is not None or "x" not in moved or "y" not in moved:
                return (error or {}).get("error", "color window-relative coordinates need an active window")
            x, y = moved["x"], moved["y"]
        if x is None or y is None:
            return "color check needs x,y (or wx,wy)"
        x, y = int(x), int(y)
        height, width = frame.image.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return f"color point ({x},{y}) outside frame {width}x{height}"
        if (wanted := _rgb_of(str(col.get("hex", "#000000")))) is None:
            return f"invalid hex color '{col.get('hex')}'"
        shown = [int(c) for c in frame.image[y, x, :3]]
        if max(abs(a - b) for a, b in zip(shown, wanted, strict=True)) <= int(col.get("tol", 40)):
            return ""
        return f"color at {x},{y} is #{bytes(shown).hex()}, wanted #{bytes(wanted).hex()}"

    def _in_window(self, cond: dict) -> dict:
        """A condition without its own roi looks at the active window only: full-screen OCR takes seconds, this milliseconds."""
        if cond.get("roi") is not None or cond.get("wroi") is not None:
            return cond
        self._sync_screen_size()
        _, rect = self._active_app_and_rect({})
        return {**cond, "roi": [rect["x"], rect["y"], rect["w"], rect["h"]]} if rect else cond

    def execute_step(self, step: dict) -> dict:
        """Run a step, and remember it for cu_skill_save."""
        return self.recorder.run(step, lambda: self._execute_step(step))

    def _execute_step(self, step: dict) -> dict:
        """Optional `expect` waits for the resulting state, `effect` reports what changed on screen."""
        exp = step.get("expect") if isinstance(step.get("expect"), dict) else None
        want_effect = bool(step.get("effect", False) or self._batch_effects)
        if not exp and not want_effect:
            return self._execute_step_core(step)
        before = self.capture.get_latest()
        t0 = time.monotonic()
        res = self._execute_step_core({k: v for k, v in step.items() if k not in ("expect", "effect")})
        if not res.get("ok", False):
            return res
        if exp:
            res = {**res, **self._wait_for_expected(exp, before, t0)}
            if not res["ok"]:
                return res
        if want_effect and before is not None:
            after = self.capture.wait_for_next(before.seq, timeout_s=0.06) or self.capture.get_latest()
            if after is not None and after.image.shape == before.image.shape:
                ratio = deps.compute_frame_diff_ratio(before.image, after.image)
                dr = deps.compute_dirty_rect(before.image, after.image) if ratio > 0 else None
                res["effect"] = {"changed": ratio > 0, "ratio": round(float(ratio), 5), "bbox": [dr.x, dr.y, dr.w, dr.h] if dr else None}
        return res

    def _wait_for_expected(self, exp: dict, before: Any | None, started: float) -> dict[str, Any]:
        """Wait until the screen shows what the step should lead to. Returns "ok" and what to report."""
        within_ms = exp.get("within_ms", 1500)
        deadline = started + max(0.05, float(within_ms) / 1000.0)
        seq = before.seq - 1 if before is not None else -1
        why = "no frame"
        # slow checks: only re-run when the region changed
        is_slow = bool(exp.get("text") or exp.get("gone") or exp.get("vlm")) and exp.get("window") is None
        roi = exp.get("roi")
        if exp.get("wroi") is not None:
            moved, error = self._apply_window_relative({"wroi": exp["wroi"]})
            roi = None if error is not None else moved.get("roi")
        checked: np.ndarray | None = None
        cancelled = self._cancel_check(self.epoch.current_epoch if self._active_epoch is None else None)
        while not cancelled():
            frame = self.capture.wait_for_next(seq, timeout_s=0.05) if seq >= 0 else self.capture.get_latest()
            if frame is None:
                time.sleep(0.02)
            else:
                seq = frame.seq
                if not (is_slow and checked is not None and _looks_the_same(checked, frame.image, roi)):
                    checked = frame.image
                    met, why = self._expect_met(exp, before, frame)
                    if met:
                        return {"ok": True, "expect": {"ok": True, "ms": round((time.monotonic() - started) * 1000.0, 1)}}
            if time.monotonic() >= deadline:
                return {"ok": False, "expect_failed": why, "error": f"expect failed after {within_ms} ms: {why}"}
        return {"ok": False, "cancelled": True, "aborted": True, "error": "stopped while waiting for expect"}

    def _execute_step_core(self, step: dict) -> dict:
        step, wrel_err = self._apply_window_relative(step)
        if wrel_err is not None:
            return wrel_err
        op = str(step.get("op", "")).strip().lower()
        if (op not in _READ_ONLY_OPS or op == "focus_window") and self.user_wants_stop():
            return {"ok": False, "cancelled": True, "aborted": True, "error": "stopped: the user is writing to you"}
        if op not in _READ_ONLY_OPS:
            blocked = self.safety.check()
            if blocked is not None:
                return blocked
            epoch_err = self._check_active_epoch(kind="step", detail=op)
            if epoch_err is not None:
                return epoch_err
            req_win = self._batch_require_window
            if req_win and op != "focus_window" and not self._batch_guard_checked:
                ok_w, aw = self._active_matches(req_win)
                if not ok_w:
                    return wrong_window(req_win, aw)
            # one check covers one input step: nested branch/loop steps re-check, the previous one may have moved focus
            self._batch_guard_checked = False
            _pre = self.capture.get_latest()
            if _pre is not None:
                self._prev_action_frame = _pre
            self._vlm_batch_frame = None
        elif op in {"sleep_ms", "wait_settled", "wait_for_dirty", "wait_for_text"}:
            self._vlm_batch_frame = None
        return dispatch_step(cast("FastCuRuntime", self), op, step)
