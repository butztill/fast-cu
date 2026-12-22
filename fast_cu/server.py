#!/usr/bin/env python3
"""Zero-dependency stdio JSON-RPC 2.0 MCP server for fast-cu.

Combines:
- Persistent PipeWire ScreenCast RAM frame cache (0 tokens while idle)
- Wait-until-settled watcher (keeps all KDE animations intact!)
- Dirty-rect ROI crops + Set-of-Mark overlays
- Scoped AT-SPI2 trees with compact + / - / ~ diffs
- Local OCR + AT-SPI grounding (`cu_click_text`, 0 cloud vision tokens)
- Persistent /dev/uinput absolute pointer & keyboard
- Command-Palette-First & safe KDE D-Bus hybrid routing
- Self-healing semantic skills
"""

from __future__ import annotations

import importlib
import json
try:
    import orjson as _orjson
except Exception:
    _orjson = None
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from . import __version__, agent_loop, grounding, hybrid, icons, kwin_bridge, local_vlm, vision
from .agent_loop import run_local_goal, run_local_plan
from .atspi_tree import AtSpiCache, compute_tree_diff, nodes_to_marks
from .batch_helpers import _digits, _subst, compare_read_values, expand_repeat, is_step_read_only, window_hit
from .capture import PipeWireFrameCache
from .eis_input import EisPointer
from .fast_start import EpochController, PrefetchManager, check_batch_optimistic, compute_frame_sig, is_optimistic_safe, write_highlight
from .grounding import find_text_in_image, ocr_extract_marks, tesseract_available
from .hybrid import clipboard_get, clipboard_set, dbus_action, resolve_palette
from .icons import IconStore
from .input_ctrl import NUMPAD_CHAR_MAP, UInputController
from .timing import PROFILES, timing_for
from .kwin_bridge import active_window_kwin, cursor_pos_kwin, find_window_kwin, focus_window_kwin, list_windows_kwin, wait_cursor_pos_update, window_rect_in_capture
from .local_vlm import check_with_local_vlm, compare_with_local_vlm, ground_with_local_vlm, query_local_vlm, vlm_status
from .policy import CONFIRM_LOCK, Denied, Policy, ask_user, confirm_pending_elsewhere
from .safety import SafetyGuard
from .schema import PROTOCOL_VERSION, TOOLS, _AGENT_HIDDEN, _BATCH_COVERED, _GUARDED_TOOLS, _READ_ONLY_OPS
from .servo import CausalCorrelator, servo_drag, servo_hold_until, servo_scroll_to
from .skills import SkillStore
from .steps import dispatch_step
from .ui_map import UiMapStore
from .watch import Watchers
from .vision import (
    Mark,
    Rect,
    clamp_roi,
    compute_dirty_rect,
    compute_frame_diff_ratio,
    crop_rect,
    encode_jpeg_base64,
    render_coord_grid,
    render_som_overlay,
    wait_until_settled,
)


_HOT_MODULES = (grounding, hybrid, local_vlm, vision)
_MODULE_MTIMES: dict[str, float] = {}

_HOT_MODULE_FILES = {Path(m.__file__).resolve() for m in _HOT_MODULES if getattr(m, "__file__", None)}
_CORE_FILES = [p for p in sorted(Path(__file__).parent.glob("*.py")) if p.resolve() not in _HOT_MODULE_FILES]
_CORE_MTIMES = {f: f.stat().st_mtime for f in _CORE_FILES if f.exists()}


def _stale_core_files() -> list[str]:
    """Core modules are not hot-reloadable: name the ones edited since this process started."""
    return [f.name for f, m in _CORE_MTIMES.items() if f.exists() and f.stat().st_mtime > m]


def _maybe_hot_reload() -> list[str]:
    """Reload pure-logic submodules when their .py file changes on disk (keeps PipeWire/uinput live)."""
    global find_text_in_image, ocr_extract_marks, tesseract_available
    global clipboard_get, clipboard_set, dbus_action, resolve_palette
    global check_with_local_vlm, compare_with_local_vlm, ground_with_local_vlm, query_local_vlm, vlm_status
    global Mark, Rect, clamp_roi, compute_dirty_rect, compute_frame_diff_ratio, crop_rect
    global encode_jpeg_base64, render_coord_grid, render_som_overlay, wait_until_settled

    reloaded: list[str] = []
    for mod in _HOT_MODULES:
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            mtime = Path(mod_file).stat().st_mtime
        except OSError:
            continue
        prev = _MODULE_MTIMES.get(mod.__name__)
        if prev is None:
            _MODULE_MTIMES[mod.__name__] = mtime
            continue
        if mtime > prev:
            importlib.reload(mod)
            _MODULE_MTIMES[mod.__name__] = mtime
            reloaded.append(mod.__name__.rsplit(".", 1)[-1])

    if reloaded:
        find_text_in_image = grounding.find_text_in_image
        ocr_extract_marks = grounding.ocr_extract_marks
        tesseract_available = grounding.tesseract_available
        clipboard_get = hybrid.clipboard_get
        clipboard_set = hybrid.clipboard_set
        dbus_action = hybrid.dbus_action
        resolve_palette = hybrid.resolve_palette
        check_with_local_vlm = local_vlm.check_with_local_vlm
        compare_with_local_vlm = local_vlm.compare_with_local_vlm
        ground_with_local_vlm = local_vlm.ground_with_local_vlm
        query_local_vlm = local_vlm.query_local_vlm
        vlm_status = local_vlm.vlm_status
        Mark = vision.Mark
        Rect = vision.Rect
        clamp_roi = vision.clamp_roi
        compute_dirty_rect = vision.compute_dirty_rect
        compute_frame_diff_ratio = vision.compute_frame_diff_ratio
        crop_rect = vision.crop_rect
        encode_jpeg_base64 = vision.encode_jpeg_base64
        render_coord_grid = vision.render_coord_grid
        render_som_overlay = vision.render_som_overlay
        wait_until_settled = vision.wait_until_settled
    return reloaded

class FastCuRuntime:
    """Shared runtime state across MCP tool calls."""

    def __init__(self) -> None:
        try:
            target_fps = int(os.environ.get("FAST_CU_FPS", "144"))
        except ValueError:
            target_fps = 144
        self.capture = PipeWireFrameCache(target_fps=target_fps)
        self.atspi = AtSpiCache()
        self.uinput = UInputController()
        self.uinput.set_cursor_provider(cursor_pos_kwin, wait_cursor_pos_update)
        self.uinput._get_cursor_seq = kwin_bridge.cursor_seq
        self.eis = EisPointer()
        self.uinput.set_eis_backend(self.eis)
        self.policy = Policy.load()
        self.uinput.gate = self._gate
        self._approved = False
        self.call_lock = threading.Lock()  # one source of input at a time: a tool call or a watcher
        self.watchers = Watchers(self, lambda: active_window_kwin())
        self.skills = SkillStore()
        self.icons = IconStore()
        self.ui_map = UiMapStore()
        self.safety = SafetyGuard()
        self.epoch = EpochController(self.safety.is_paused)
        self.prefetch = PrefetchManager(self.epoch)
        self._active_epoch: Optional[int] = None
        self.correlator = CausalCorrelator()
        self._busy = False
        self._last_sent_frame: Optional[np.ndarray] = None
        self._last_obs_meta: dict[str, Any] = {"offset": (0, 0), "scale": 1.0}
        self._anchors: dict[str, tuple[int, int]] = {}
        self._in_batch_clip: bool = False
        self._batch_saved_clip: Optional[str] = None
        self._last_marks: dict[int, dict] = {}
        self._prev_tree_nodes: list = []

    def is_busy(self) -> bool:
        return self._busy

    def _resolve_point(self, args: dict) -> Optional[tuple[int, int]]:
        """Resolve anchor+dx/dy, absolute x/y, or zero-math crop-relative rx/ry."""
        anchor_name = args.get("anchor")
        if anchor_name and anchor_name in self._anchors:
            ax, ay = self._anchors[anchor_name]
            return (ax + int(args.get("dx", 0)), ay + int(args.get("dy", 0)))
        if args.get("x") is not None and args.get("y") is not None:
            return (int(args["x"]), int(args["y"]))
        if args.get("rx") is not None and args.get("ry") is not None:
            ox, oy = self._last_obs_meta.get("offset", (0, 0))
            sc = float(self._last_obs_meta.get("scale", 1.0) or 1.0)
            ax = int(round(ox + float(args["rx"]) / sc))
            ay = int(round(oy + float(args["ry"]) / sc))
            return (ax, ay)
        return None

    def _emit_cursor_event(self, x: int, y: int, kind: str = "move") -> None:
        """Write lightweight ghost-cursor state for overlay.py (never fails, ~0.05 ms)."""
        try:
            p = Path.home() / ".cache" / "fast-cu" / "cursor_state.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(
                json.dumps({"x": int(x), "y": int(y), "kind": str(kind), "ts": time.time()}),
                encoding="utf-8",
            )
            os.replace(tmp, p)
        except Exception:
            pass

    def _active_app_id(self) -> str:
        aw = active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        return str(aw.get("app_id") or "")

    def _gate(self, kind: str, x: Optional[int] = None, y: Optional[int] = None, combo: str = "", button: str = "left", label: str = "") -> None:
        """Every input passes here; raises Denied. Settings come from the user's policy file, never from tool arguments."""
        app = self._active_app_id()
        if why := self.policy.blocked(app):
            raise Denied(why)
        if confirm_pending_elsewhere():
            raise Denied("a confirmation dialog of another fast-cu instance is open")
        if not self.policy.confirm or self._approved:
            return
        risk = None
        if kind == "key":
            risk = self.policy.key_risk(combo, app)
        elif kind == "click" and button == "left":
            if not label and x is not None and y is not None and (cached := self.capture.get_latest()) is not None:
                # read what is under the pointer ourselves; icon-only buttons stay unrecognised
                label = str(grounding.ocr_read_text(cached.image, roi=[int(x) - 90, int(y) - 18, 180, 36]).get("text", ""))
            risk = self.policy.text_risk(label)
        if risk:
            self._confirm(risk, app)

    @staticmethod
    def _window_identity() -> Optional[tuple]:
        """The exact active window: several windows share an app_id (three terminals), so app_id alone is not enough."""
        w = next((w for w in list_windows_kwin() if w.get("active")), None) or active_window_kwin()
        if isinstance(w, dict) and isinstance(w.get("window"), dict):
            w = w["window"]
        return tuple(w.get(k) for k in ("app_id", "pid", "caption", "x", "y", "w", "h")) if w else None

    @staticmethod
    def _same_window(a: Optional[tuple], b: Optional[tuple]) -> bool:
        if not a or not b:
            return a == b
        # shortcut: geometry may jitter by a pixel under fractional scaling; a KWin window id would be exact
        return a[:3] == b[:3] and all(abs((p or 0) - (q or 0)) <= 4 for p, q in zip(a[3:], b[3:]))

    def _confirm(self, action: str, app: str) -> None:
        before = self._window_identity()
        asked_in = self.epoch.current_epoch
        self.uinput.release_all()
        busy, self._busy = self._busy, False  # the user moving the mouse to the dialog is not a takeover
        self.safety.write_status("confirm", action, busy=False)
        try:
            CONFIRM_LOCK.parent.mkdir(parents=True, exist_ok=True)
            CONFIRM_LOCK.write_text(str(os.getpid()))
            allowed = ask_user(f"The agent wants to {action} in '{app or 'unknown window'}'.", self.policy.confirm_timeout_s)
        finally:
            CONFIRM_LOCK.unlink(missing_ok=True)
            self._busy = busy
            self.safety.write_status("confirm", action, busy=busy)
        if not allowed:
            raise Denied(f"the user did not allow to {action} (denied, timed out, or zenity is missing). Do not retry; ask the user.")
        after = self._window_identity()
        if before and before[2] and not self._same_window(before, after):
            focus_window_kwin(str(before[2]), force=True)  # by caption: raising by app_id could pick a sibling window
            after = self._window_identity()
        if not self._same_window(before, after):
            raise Denied(f"the '{app}' window that was asked about is no longer the active one; nothing was sent")
        if self.safety.check() is not None:
            raise Denied("paused while waiting for confirmation")
        if self.epoch.is_stale(asked_in):
            raise Denied("cancelled while waiting for confirmation")

    def _active_app_and_rect(self, step: dict) -> tuple[str, Optional[dict]]:
        aw = active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        app_id = str(step.get("app_id") or aw.get("app_id") or "global")
        win_rect: Optional[dict] = None
        if aw.get("w") and aw.get("h"):
            cached = self.capture.get_latest()
            if cached is not None and cached.width > 0 and cached.height > 0:
                try:
                    wrect = window_rect_in_capture(
                        aw,
                        cached.width,
                        cached.height,
                        (self.uinput._offset_x, self.uinput._offset_y),
                        (self.uinput._logical_w, self.uinput._logical_h),
                    )
                    if wrect and len(wrect) == 4 and int(wrect[2]) > 0 and int(wrect[3]) > 0:
                        win_rect = {"x": int(wrect[0]), "y": int(wrect[1]), "w": int(wrect[2]), "h": int(wrect[3])}
                except Exception:
                    win_rect = None
            if win_rect is None:
                win_rect = {"x": int(aw["x"]), "y": int(aw["y"]), "w": int(aw["w"]), "h": int(aw["h"])}
        return app_id, win_rect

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

    def _sync_screen_size(self) -> None:
        f = self.capture.get_latest()
        if f is None:
            return
        if (
            self.uinput._layout_detected
            and self.uinput._capture_w == f.width
            and self.uinput._capture_h == f.height
        ):
            return
        if not self.uinput.detect_kde_layout(f.width, f.height):
            self.uinput.set_screen_size(f.width, f.height)

    def _cancel_check(self, epoch: Optional[int] = None):
        """Return a fast cancel predicate True on PAUSE or stale/cancelled epoch."""
        eff_epoch = self._active_epoch if epoch is None else epoch
        return self.epoch.cancel_checker(eff_epoch)

    def _check_active_epoch(self, kind: str = "step", detail: str = "") -> Optional[dict]:
        """Return an abort dict if the currently bound epoch was superseded/cancelled."""
        eff = self._active_epoch
        if eff is None:
            return None
        if self.epoch.is_stale(eff):
            return self.epoch.abort_dict(eff, kind=kind, detail=detail)
        return None

    def status(self) -> dict:
        return {
            "version": __version__,
            "paused": self.safety.is_paused(),
            "pause_file": str(self.safety.pause_file),
            "background_routes": ["atspi", "dbus"],
            "policy": {"file": self.policy.path or "defaults", "error": self.policy.error, "confirm": self.policy.confirm},
            "pipewire": self.capture.status(),
            "uinput": self.uinput.status(),
            "eis": self.eis.status(),
            "atspi_available": self.atspi.available,
            "tesseract_available": tesseract_available(),
            "saved_skills": len(self.skills.list_skills()),
            "saved_icons": len(self.icons.list_icons()),
            "saved_ui_entries": sum(len(v) for v in self.ui_map._data.values()),
            "local_vlm": vlm_status(),
            "app_latencies_ema_ms": self.correlator.snapshot(),
            "fast_start": self.epoch.snapshot(),
        }

    def observe(self, args: dict) -> tuple[dict, Optional[dict]]:
        mode = args.get("mode", "dirty")
        tree_mode = args.get("tree", "diff")
        app_filter = args.get("app_filter")
        if app_filter == "*":
            app_filter = None
        elif not app_filter and tree_mode != "none":
            aw = active_window_kwin() or {}
            app_filter = str(aw.get("app_id") or "").rsplit(".", 1)[-1] or None  # default: only the focused app's tree
        do_wait = bool(args.get("wait_settled", True))
        stable_ms = int(args.get("stable_ms", 100))
        timeout_ms = int(args.get("timeout_ms", 1200))
        quality = int(args.get("quality", 70))
        max_width = int(args.get("max_width", 1280))

        payload: dict[str, Any] = {"ok": True}
        image_block: Optional[dict] = None

        # Tree snapshot / diff
        curr_nodes = []
        if tree_mode != "none" and self.atspi.available:
            curr_nodes = self.atspi.snapshot(app_filter=app_filter, interactive_only=(tree_mode != "full"))
            if tree_mode == "diff" and self._prev_tree_nodes:
                payload["tree_diff"] = compute_tree_diff(self._prev_tree_nodes, curr_nodes)
            else:
                detail = "full" if tree_mode == "full" else "minimal"
                payload["tree"] = [n.to_compact(detail) for n in curr_nodes]
            payload["snapshot_id"] = self.atspi.snapshot_id
            self._prev_tree_nodes = curr_nodes

        # Frame retrieval
        if mode != "none":
            cached = self.capture.get_latest()
            if cached is None:
                payload["frame_note"] = "No PipeWire frame cached yet. Call cu_start_stream first (one-time KDE consent)."
            else:
                if do_wait:
                    settled = wait_until_settled(
                        get_frame=lambda: (f.image if (f := self.capture.get_latest()) else None),
                        baseline=self._last_sent_frame,
                        stable_ms=stable_ms,
                        timeout_ms=timeout_ms,
                        is_busy=self.atspi.is_any_busy if self.atspi.available else None,
                    )
                    frame_img = settled["frame"] if settled["frame"] is not None else cached.image
                    payload["settled"] = {
                        "ok": settled["settled"],
                        "elapsed_ms": settled["elapsed_ms"],
                        "changed": settled["changed"],
                    }
                else:
                    frame_img = cached.image

                self._sync_screen_size()
                self.uinput.set_screen_size(frame_img.shape[1], frame_img.shape[0])
                offset = (0, 0)
                to_encode = frame_img

                if mode == "dirty" and self._last_sent_frame is not None:
                    rect = compute_dirty_rect(self._last_sent_frame, frame_img)
                    if rect is None:
                        payload["dirty_rect"] = None
                        payload["frame_note"] = "No visual change since last frame (0 image tokens sent)."
                        return payload, None
                    payload["dirty_rect"] = rect.to_dict()
                    to_encode = crop_rect(frame_img, rect)
                    offset = (rect.x, rect.y)
                elif (mode in ("roi", "full") and args.get("roi")) or mode == "window":
                    fh, fw = frame_img.shape[:2]
                    if mode == "window":
                        _, wrect = self._active_app_and_rect({})
                        raw_roi = [wrect["x"], wrect["y"], wrect["w"], wrect["h"]] if wrect else [0, 0, fw, fh]
                    else:
                        raw_roi = args["roi"]
                    rx, ry, rw, rh = [int(v) for v in raw_roi]
                    x0 = max(0, min(fw - 1, rx))
                    y0 = max(0, min(fh - 1, ry))
                    x1 = max(x0 + 1, min(fw, x0 + max(1, rw)))
                    y1 = max(y0 + 1, min(fh, y0 + max(1, rh)))
                    rect = Rect(x0, y0, x1 - x0, y1 - y0)
                    payload["roi"] = rect.to_dict()
                    to_encode = crop_rect(frame_img, rect)
                    offset = (x0, y0)
                elif mode == "som":
                    marks_list = nodes_to_marks(curr_nodes or self.atspi.last_nodes)
                    som_source = "atspi"
                    if len(marks_list) < 5:
                        ocr_marks = ocr_extract_marks(frame_img, roi=args.get("roi"), max_marks=40)
                        if ocr_marks:
                            marks_list = [
                                Mark(
                                    id=m["id"],
                                    x=m["x"],
                                    y=m["y"],
                                    w=m["w"],
                                    h=m["h"],
                                    label=m["label"],
                                    role=m["role"],
                                )
                                for m in ocr_marks
                            ]
                            som_source = "ocr_fallback"
                    to_encode, rendered = render_som_overlay(frame_img, marks_list, offset=offset)
                    self._last_marks = {m["id"]: m for m in rendered}
                    payload["marks"] = rendered
                    payload["som_source"] = som_source

                if args.get("grid") and mode in ("roi", "full", "window"):
                    to_encode = render_coord_grid(to_encode, offset=offset, step=int(args.get("grid_step", 100)))

                encoded = encode_jpeg_base64(to_encode, quality=quality, max_width=max_width)
                image_block = encoded
                self._last_obs_meta = {"offset": offset, "scale": encoded["scale"]}
                payload["image_meta"] = {
                    "mode": mode,
                    "offset": list(offset),
                    "scale": encoded["scale"],
                    "width": encoded["width"],
                    "height": encoded["height"],
                    "coord_width": encoded["coord_width"],
                    "coord_height": encoded["coord_height"],
                    "bytes": encoded["bytes"],
                }
                self._last_sent_frame = frame_img
                if local_vlm.vlm_configured() and not getattr(self, "_vlm_tip_shown", False):
                    payload["tip"] = "VLM available: vlm_end/vlm_check answer as text without image tokens."  # once per session
                    self._vlm_tip_shown = True

        return payload, image_block

    def type_text(self, args: dict) -> dict:
        text = str(args.get("text", "")).replace("\r\n", "\n").replace("\r", "\n")
        self._gate("input")  # the EIS typing path does not go through UInputController
        if not self._approved and ("\n" in text or args.get("submit")) and self.policy.confirm:
            app = self._active_app_id()
            if self.policy.confirm_app(app) and not self.policy.blocked(app):
                self._confirm(f"type and submit: {text[:200]}", app)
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
                prev_clip = clipboard_get()
                if prev_clip.get("ok"):
                    self._batch_saved_clip = prev_clip.get("output", "")
            prev_clip_restore = None
        else:
            prev_clip = clipboard_get()
            prev_clip_restore = prev_clip.get("output", "") if prev_clip.get("ok") else None

        # Set clipboard BEFORE select-all so Klipper propagates to Wayland while we focus/select.
        set_res = clipboard_set(text)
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
            clipboard_set(prev_clip_restore)
        return {**paste_res, "text_len": len(text), "submit": submit, "method": "clipboard_paste"}

    def _maybe_autostart_stream(self) -> bool:
        """Auto-start PipeWire ScreenCast silently when a restore_token already exists."""
        if self.capture.is_running or self.capture.get_latest() is not None:
            return True
        st = self.capture.status() if hasattr(self.capture, "status") else {}
        if not st.get("has_restore_token"):
            return False
        now = time.monotonic()
        if now - float(getattr(self, "_last_autostart_try", 0.0)) < 15.0:
            return False
        self._last_autostart_try = now
        try:
            ok = bool(self.capture.start(timeout_s=8.0))
            if ok and hasattr(self.capture, "wait_for_next"):
                self.capture.wait_for_next(after_seq=0, timeout_s=1.5)
            return ok
        except Exception:
            return False

    def _find_text_with_roi_fallback(
        self,
        image: np.ndarray,
        query: str,
        lang: str,
        min_score: float,
        roi: Optional[list[int]],
    ) -> tuple[list[Any], Optional[str]]:
        matches = find_text_in_image(image, query, lang=lang, min_score=min_score, roi=roi)
        if matches or not roi:
            return matches, None
        win_roi = self._resolve_vlm_roi({}, image)
        if win_roi and list(win_roi) != list(roi):
            matches = find_text_in_image(image, query, lang=lang, min_score=min_score, roi=win_roi)
            if matches:
                return matches, "active_window"
        return [], None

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
            eff_filter = app_filter
            if not eff_filter:
                aw = active_window_kwin() or {}
                if isinstance(aw.get("window"), dict):
                    aw = aw["window"]
                eff_filter = aw.get("app_id") or None
            nodes = self.atspi.snapshot(app_filter=eff_filter, interactive_only=True) if eff_filter else []
            hits = self.atspi.find_semantic(text=query, nodes=nodes) if nodes else []
            if hits:
                node = hits[0]
                self._gate("click", label=str(node.name or ""))
                act = self.atspi.invoke_action(node)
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
        matches, roi_fallback = self._find_text_with_roi_fallback(cached.image, query, lang=lang, min_score=min_score, roi=roi)
        if not matches:
            return {"ok": False, "error": f"'{query}' not found via AT-SPI or local OCR"}
        below = str(args.get("below") or "").strip()
        if below:
            below_hits, _ = self._find_text_with_roi_fallback(cached.image, below, lang=lang, min_score=min_score, roi=roi)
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
        learn = bool(step.get("learn", True))
        context = step.get("context")
        cached = self.capture.get_latest()
        img = cached.image if cached is not None else None

        def _maybe_learn(cx: int, cy: int) -> Optional[str]:
            if not learn or not key:
                return None
            saved = self.ui_map.remember(app_id, key, int(cx), int(cy), win_rect=win_rect, image=img, context=context)
            return str(saved.get("status")) if saved.get("ok") else None

        # 1) AT-SPI (exact, fastest, 0 pixels)
        if self.atspi.available and text and button == "left" and count == 1 and not roi and dx == 0 and dy == 0:
            eff_filter = step.get("app_filter") or (app_id if app_id and app_id != "global" else None)
            nodes = self.atspi.snapshot(app_filter=eff_filter, interactive_only=True) if eff_filter else []
            hits = self.atspi.find_semantic(text=text, nodes=nodes) if nodes else []
            if hits:
                node = hits[0]
                self._gate("click", label=str(node.name or ""))
                act = self.atspi.invoke_action(node)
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
            hit = self._ui_map_lookup(app_id, key, win_rect, img, step, default_min_tpl=0.55)
            if hit:
                cx, cy = int(hit["cx"]) + dx, int(hit["cy"]) + dy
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
        if bool(step.get("allow_vlm", True)) and query and img is not None and vlm_status().get("configured"):
            vlm_roi = self._resolve_vlm_roi(step, img)
            vres = ground_with_local_vlm(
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
        aw = active_window_kwin()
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
        pos = cursor_pos_kwin()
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
                pos2 = wait_cursor_pos_update(timeout_s=0.025, after_seq=cur_seq)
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
        self._gate("input")  # servo_drag writes to the device directly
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

    def servo_scroll_to(self, **kwargs: Any) -> dict:
        app_id, _ = self._active_app_and_rect({})
        eff_epoch = self._active_epoch
        res = servo_scroll_to(
            self.capture,
            self.uinput,
            find_text_fn=find_text_in_image,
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
            wb = active_window_kwin()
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

        def _ptr_click(cx: int, cy: int) -> dict:
            self._emit_cursor_event(cx, cy, "click")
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
        elif "element_index" in args and args["element_index"] is not None:
            node = self.atspi.get_by_index(int(args["element_index"]))
            if node is None:
                return {"ok": False, "error": f"element_index {args['element_index']} not found"}, None
            self._gate("click", label=str(node.name or ""))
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
            res = self.uinput.rel_button(
                button=button,
                count=count,
                hold_ms=hold_ms,
                cancel_check=self.safety.is_paused,
            )
        else:
            return {"ok": False, "error": "provide mark, element_index, text, x+y, rx+ry, or button"}, None

        if detect_dialog and res.get("ok") and win_before is not None:
            wa = active_window_kwin()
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

    def command_palette(self, target: str) -> dict:
        pal = resolve_palette(target)
        if not pal:
            return {"ok": False, "error": f"unknown palette target '{target}'"}
        res = self.uinput.press_combo(pal["combo"])
        return {**res, "palette": pal}

    @staticmethod
    def _combo_of(step: dict) -> str:
        # Accept the aliases models commonly guess; canonical name is "combo".
        return str(step.get("combo") or step.get("keys") or step.get("key") or "")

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
                int(step.get("occurrence", 0)),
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
                if res.get("ok") and "x" in res and "y" in res:
                    if len(cache) >= 64:
                        cache.pop(next(iter(cache)))
                    cache[label_cache_key] = (int(res["x"]), int(res["y"]), win_rect, time.monotonic())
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
                                if compute_frame_diff_ratio(c_before, c_after) >= 0.004:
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
                    if compute_frame_diff_ratio(before_band, after_band) >= min_ratio:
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

    def _resolve_vlm_roi(self, step: dict, img: np.ndarray) -> Optional[list[int]]:
        """Use explicit roi, else auto-crop active window (keeps dual-monitor frames sharp for 3B VLM)."""
        roi = step.get("roi")
        if roi and len(roi) == 4:
            return [int(v) for v in roi]
        if bool(step.get("full_screen", False)):
            return None
        try:
            aw = active_window_kwin()
            if isinstance(aw, dict) and aw.get("app_id"):
                wrect = window_rect_in_capture(
                    aw,
                    img.shape[1],
                    img.shape[0],
                    (self.uinput._offset_x, self.uinput._offset_y),
                    (self.uinput._logical_w, self.uinput._logical_h),
                )
                if wrect and len(wrect) == 4:
                    return list(wrect)
        except Exception:
            pass
        return None

    def _eval_predicate(self, pred: dict, prev_img: Optional[np.ndarray] = None) -> dict:
        """Evaluate a fast local predicate for repeat_until (text, color, dirty, vlm)."""
        ptype = str(pred.get("type", "text")).strip().lower()
        cached = self.capture.get_latest()
        if cached is None:
            return {"ok": False, "matched": False, "error": "no PipeWire frame cached"}
        if ptype == "text":
            query = str(pred.get("text", "")).strip()
            hits = find_text_in_image(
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
            ratio = float(compute_frame_diff_ratio(prev_img, cached.image))
            thr = float(pred.get("min_ratio", 0.005))
            return {"ok": True, "type": "dirty", "matched": ratio >= thr, "ratio": round(ratio, 5)}
        if ptype == "vlm":
            q = str(pred.get("question", "")).strip()
            if not q:
                return {"ok": False, "matched": False, "error": "vlm predicate requires 'question'"}
            roi = self._resolve_vlm_roi(pred, cached.image)
            vr = check_with_local_vlm(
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

    def _apply_window_relative(self, step: dict) -> tuple[dict, Optional[dict]]:
        """Turn wx/wy/wroi (pixels from the active window's top-left; negative = from the right/bottom edge)
        into absolute x/y/roi, so saved skills keep working when the window moves."""
        if not any(k in step for k in ("wx", "wy", "wroi")):
            return step, None
        _app, rect = self._active_app_and_rect(step)
        raw = active_window_kwin() or {}
        raw = raw.get("window") if isinstance(raw.get("window"), dict) else raw
        cap = self.capture.get_latest()
        if rect and cap is not None and (
            rect["x"] < -8 or rect["y"] < -8 or rect["x"] + rect["w"] > cap.width + 8 or rect["y"] + rect["h"] > cap.height + 8
        ):
            # KWin reports stale geometry for freshly started windows; clicking relative to it would miss.
            return step, {"ok": False, "error": f"active window geometry {rect.get('x')},{rect.get('y')} {rect.get('w')}x{rect.get('h')} lies outside the capture; use absolute x/y or wait until the window settles"}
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

    def _expect_met(self, exp: dict, before: Optional[Any], frame: Any) -> tuple[bool, str]:
        """One check of an `expect` block against `frame` (all given conditions must hold)."""
        img = frame.image
        roi = exp.get("roi")
        if exp.get("wroi") is not None:
            moved, werr = self._apply_window_relative({"wroi": exp["wroi"]})
            if werr is not None or "roi" not in moved:
                return False, (werr or {}).get("error", "wroi needs an active window")
            roi = moved["roi"]
        if exp.get("window") is not None and not window_hit(str(exp["window"]), active_window_kwin()):
            return False, f"window != {exp['window']}"
        for key, want_present in (("text", True), ("gone", False)):
            q = str(exp.get(key) or "").strip()
            if q:
                hits = find_text_in_image(img, q, lang=str(exp.get("lang", "auto")), min_score=float(exp.get("min_score", 0.65)), roi=roi)
                if bool(hits) != want_present:
                    return False, f"text '{q}' {'missing' if want_present else 'still present'}"
        vq = str(exp.get("vlm") or "").strip()
        if vq:
            vlm_roi = self._resolve_vlm_roi({**exp, "roi": roi}, img)
            vr = check_with_local_vlm(img, vq, roi=vlm_roi, timeout_s=float(exp.get("vlm_timeout_s", 4.0)))
            if not (vr.get("ok") and vr.get("passed")):
                return False, f"vlm '{vq}' -> {vr.get('raw') or vr.get('error') or 'no'}"
        if exp.get("changed"):
            if before is None or before.image.shape != img.shape:
                return False, "no comparable frame"
            crect = clamp_roi(img.shape, roi) if roi is not None else Rect(0, 0, img.shape[1], img.shape[0])
            if crect is None:
                return False, "expect roi outside frame"
            ratio = compute_frame_diff_ratio(
                before.image[crect.y : crect.y + crect.h, crect.x : crect.x + crect.w],
                img[crect.y : crect.y + crect.h, crect.x : crect.x + crect.w],
            )
            if ratio < float(exp.get("threshold", 0.0005)):
                return False, "no visible change"
        col = exp.get("color")
        if isinstance(col, dict):
            cx, cy = (col.get("x"), col.get("y"))
            if col.get("wx") is not None or col.get("wy") is not None:
                if col.get("wx") is None or col.get("wy") is None:
                    return False, "color wx and wy must be given together"
                moved, werr = self._apply_window_relative({"wx": col["wx"], "wy": col["wy"]})
                if werr is not None or "x" not in moved or "y" not in moved:
                    return False, (werr or {}).get("error", "color window-relative coordinates need an active window")
                cx, cy = moved["x"], moved["y"]
            if cx is None or cy is None:
                return False, "color check needs x,y (or wx,wy)"
            ih, iw = img.shape[:2]
            ix, iy = int(cx), int(cy)
            if not (0 <= ix < iw and 0 <= iy < ih):
                return False, f"color point ({ix},{iy}) outside frame {iw}x{ih}"
            px = np.array(frame.pixel_rgb(ix, iy), dtype=int) if hasattr(frame, "pixel_rgb") else img[iy, ix][:3].astype(int)
            hexv = str(col.get("hex", "#000000")).strip().lstrip("#")
            if len(hexv) == 3:
                hexv = "".join(c * 2 for c in hexv)
            if len(hexv) != 6:
                return False, f"invalid hex color '{col.get('hex')}'"
            try:
                want = np.array([int(hexv[i:i + 2], 16) for i in (0, 2, 4)])
            except ValueError:
                return False, f"invalid hex color '{col.get('hex')}'"
            if int(np.abs(px - want).max()) > int(col.get("tol", 40)):
                return False, f"color at {ix},{iy} is #{''.join(f'{int(v):02x}' for v in px)}, wanted #{hexv}"
        return True, ""

    def _in_window(self, cond: dict) -> dict:
        """A condition without its own roi looks at the active window only: full-screen OCR takes seconds, this milliseconds."""
        if cond.get("roi") is not None or cond.get("wroi") is not None:
            return cond
        self._sync_screen_size()
        _, rect = self._active_app_and_rect({})
        return {**cond, "roi": [rect["x"], rect["y"], rect["w"], rect["h"]]} if rect else cond

    def execute_step(self, step: dict) -> dict:
        """Run a step; optional `expect` waits for the resulting state, `effect` reports what changed on screen."""
        exp = step.get("expect") if isinstance(step.get("expect"), dict) else None
        want_effect = bool(step.get("effect", False) or getattr(self, "_batch_effects", False))
        if not exp and not want_effect:
            return self._execute_step_core(step)
        before = self.capture.get_latest()
        t0 = time.monotonic()
        res = self._execute_step_core({k: v for k, v in step.items() if k not in ("expect", "effect")})
        if not res.get("ok", False):
            return res
        if exp:
            deadline = t0 + max(0.05, float(exp.get("within_ms", 1500)) / 1000.0)
            seq = before.seq - 1 if before is not None else -1
            why = "no frame"
            ocr_wait = bool(exp.get("text") or exp.get("gone") or exp.get("vlm")) and exp.get("window") is None  # slow checks: only re-run when the region changed
            g_roi = exp.get("roi")
            if exp.get("wroi") is not None:
                moved_g, werr_g = self._apply_window_relative({"wroi": exp["wroi"]})
                g_roi = None if werr_g is not None else moved_g.get("roi")
            last_img = None
            while True:
                frame = self.capture.wait_for_next(seq, timeout_s=0.05) if seq >= 0 else self.capture.get_latest()
                if frame is not None:
                    seq = frame.seq
                    if ocr_wait and last_img is not None and last_img.shape == frame.image.shape:
                        grect = clamp_roi(frame.image.shape, g_roi) if g_roi is not None else Rect(0, 0, frame.image.shape[1], frame.image.shape[0])
                        if grect is not None and compute_frame_diff_ratio(
                            last_img[grect.y : grect.y + grect.h, grect.x : grect.x + grect.w],
                            frame.image[grect.y : grect.y + grect.h, grect.x : grect.x + grect.w],
                        ) == 0.0:
                            if time.monotonic() >= deadline:
                                return {**res, "ok": False, "expect_failed": why, "error": f"expect failed after {exp.get('within_ms', 1500)} ms: {why}"}
                            continue  # same pixels as the last OCR run: nothing new to read
                    last_img = frame.image
                    met, why = self._expect_met(exp, before, frame)
                    if met:
                        res["expect"] = {"ok": True, "ms": round((time.monotonic() - t0) * 1000.0, 1)}
                        break
                if frame is None:
                    time.sleep(0.02)
                if time.monotonic() >= deadline:
                    return {**res, "ok": False, "expect_failed": why, "error": f"expect failed after {exp.get('within_ms', 1500)} ms: {why}"}
        if want_effect and before is not None:
            after = self.capture.wait_for_next(before.seq, timeout_s=0.06) or self.capture.get_latest()
            if after is not None and after.image.shape == before.image.shape:
                ratio = compute_frame_diff_ratio(before.image, after.image)
                dr = compute_dirty_rect(before.image, after.image) if ratio > 0 else None
                res["effect"] = {"changed": ratio > 0, "ratio": round(float(ratio), 5), "bbox": [dr.x, dr.y, dr.w, dr.h] if dr else None}
        return res

    def _execute_step_core(self, step: dict) -> dict:
        step, wrel_err = self._apply_window_relative(step)
        if wrel_err is not None:
            return wrel_err
        op = str(step.get("op", "")).strip().lower()
        if op not in _READ_ONLY_OPS:
            blocked = self.safety.check()
            if blocked is not None:
                return blocked
            epoch_err = self._check_active_epoch(kind="step", detail=op)
            if epoch_err is not None:
                return epoch_err
            req_win = str(getattr(self, "_batch_require_window", "") or "").strip()
            if req_win and op != "focus_window" and not bool(getattr(self, "_batch_guard_checked", False)):
                ok_w, aw = self._active_matches(req_win)
                if not ok_w:
                    return {
                        "ok": False,
                        "window_mismatch": True,
                        "active": aw,
                        "error": f"window guard aborted: expected '{req_win}', active is '{(aw or {}).get('app_id')}' ({(aw or {}).get('caption')})",
                    }
            # one check covers one input step: nested branch/loop steps re-check, the previous one may have moved focus
            self._batch_guard_checked = False
            _pre = self.capture.get_latest()
            if _pre is not None:
                self._prev_action_frame = _pre
            self._vlm_batch_frame = None
        elif op in {"sleep_ms", "wait_settled", "wait_for_dirty", "wait_for_text"}:
            self._vlm_batch_frame = None
        deps = SimpleNamespace(
            find_text_in_image=find_text_in_image,
            active_window_kwin=active_window_kwin,
            list_windows_kwin=list_windows_kwin,
            focus_window_kwin=focus_window_kwin,
            check_with_local_vlm=check_with_local_vlm,
            query_local_vlm=query_local_vlm,
            ground_with_local_vlm=ground_with_local_vlm,
            compare_with_local_vlm=compare_with_local_vlm,
            dbus_action=dbus_action,
            wait_until_settled=wait_until_settled,
            grounding=grounding,
            compute_dirty_rect=compute_dirty_rect,
            compute_frame_diff_ratio=compute_frame_diff_ratio,
        )
        return dispatch_step(self, op, step, deps)

    def _active_matches(self, want: str, refocus: bool = True) -> tuple[bool, Optional[dict]]:
        """Is the active window `want`? If not, raise `want` once and re-check at once (the host app may steal focus back)."""
        def _check() -> tuple[bool, Optional[dict]]:
            # The watcher's cached state can go stale in BOTH directions (seen live: it said Claude while Blender had focus,
            # so it could just as well say Blender while the user is in Firefox): KWin's direct answer is the truth for input.
            live = next((w for w in list_windows_kwin() if w.get("active")), None)
            truth = live or active_window_kwin()
            return window_hit(want, truth), truth
        ok, aw = _check()
        for attempt in range(3 if refocus else 0):  # the chat app grabs focus back within ms: raise again, check at once
            if ok:
                break
            if want.lower().startswith("title:"):
                focus_window_kwin(want[6:].strip(), force=True)
            else:
                focus_window_kwin(want, class_only=True, force=True)  # a caption match could raise e.g. a browser tab
            ok, aw = _check()
        return ok, aw

    def _window_guard(self, name: str, args: dict) -> Optional[dict]:
        """Refuse input tools without an explicit target window; check the active window for one-shot tools."""
        if name not in _GUARDED_TOOLS:
            return None
        if name == "cu_batch" and all(
            is_step_read_only(st, _READ_ONLY_OPS) for st in expand_repeat(args.get("steps") or [])
        ):
            return None
        if name == "cu_start" and not bool(args.get("run_skill", True)) and not bool(args.get("plan", False)):
            return None
        if self.policy.error:
            return {"ok": False, "denied": True, "error": self.policy.blocked("")}
        rw = args.get("require_window")
        if rw is True:
            return {"ok": False, "error": 'require_window must be a window name (e.g. "blender") or false with unguarded_reason, not true'}
        if rw is False:
            if not self.policy.allow_unguarded:
                return {"ok": False, "denied": True, "error": "require_window:false is disabled by policy (allow_unguarded)"}
            if str(args.get("unguarded_reason", "")).strip():
                return None
            return {"ok": False, "error": 'require_window:false needs a non-empty "unguarded_reason" explaining why input may go to any window'}
        want = str(rw or "").strip()
        if not want:
            return {
                "ok": False,
                "error": f'{name} sends input and needs "require_window" (substring of the target app_id/caption, e.g. "blender"). '
                'To skip the check on purpose pass require_window:false plus unguarded_reason:"<why>".',
            }
        if name in {"cu_batch", "cu_skill_run"}:
            return None  # checked per step in execute_step / the batch loop
        ok_w, aw = self._active_matches(want, refocus=False)
        if not ok_w:
            return {
                "ok": False,
                "window_mismatch": True,
                "active": aw,
                "error": f"window guard aborted: expected '{want}', active is '{(aw or {}).get('app_id')}' ({(aw or {}).get('caption')})",
            }
        return None

    def handle_tool(self, name: str, args: dict) -> tuple[dict, Optional[dict]]:
        try:
            return self._handle_tool(name, args)
        except Denied as exc:
            self.uinput.release_all()
            return {"ok": False, "denied": True, "error": str(exc)}, None

    def _handle_tool(self, name: str, args: dict) -> tuple[dict, Optional[dict]]:
        guard_err = self._window_guard(name, args)
        if guard_err is not None:
            return guard_err, None
        if name == "cu_status":
            return self.status(), None
        if name == "cu_cancel":
            reason = str(args.get("reason", "cancelled by user/new input"))
            new_ep = self.epoch.cancel(reason)
            self.prefetch.clear()
            self.uinput.release_all()
            self.watchers.remove()
            return {"ok": True, "cancelled": True, "epoch": new_ep, "reason": reason, "telemetry": self.epoch.snapshot()}, None
        if name == "cu_prefetch":
            if bool(args.get("new_input", False)):
                ep = self.epoch.advance(f"prefetch: {str(args.get('hint', ''))[:40]}")
            else:
                ep = self.epoch.ensure_epoch(args.get("epoch"))
            res = self.prefetch.start(
                self,
                hint=str(args.get("hint", "")),
                app_hint=str(args.get("app_hint", "")),
                epoch=ep,
                warm_ocr=bool(args.get("warm_ocr", True)),
                warm_atspi=bool(args.get("warm_atspi", True)),
                sync=bool(args.get("sync", False)),
            )
            return res, None
        if name == "cu_pause":
            reason = str(args.get("reason", "paused by user"))
            self.epoch.cancel(f"paused: {reason}")
            self.watchers.remove()
            return self.safety.pause(reason), None
        if name == "cu_watch":
            action = str(args.get("action", "add"))
            if action == "remove":
                return self.watchers.remove(str(args.get("name", ""))), None
            if action == "list":
                return {"ok": True, "watchers": self.watchers.list()}, None
            if action != "add":
                return {"ok": False, "error": "action must be add, remove or list"}, None
            if self.policy.error:
                return {"ok": False, "denied": True, "error": self.policy.blocked("")}, None
            self._maybe_autostart_stream()
            return self.watchers.add(args), None
        if name == "cu_resume":
            if os.environ.get("FAST_CU_ALLOW_AGENT_RESUME") != "1":
                return {"ok": False, "error": "cu_resume is disabled for agents; ask the user to resume via the overlay or ./fast-cu-toggle (or set FAST_CU_ALLOW_AGENT_RESUME=1)"}, None
            self.epoch.cancel("resume")
            self.prefetch.clear()
            return self.safety.resume(), None
        if name in {
            "cu_click",
            "cu_move",
            "cu_move_rel",
            "cu_scroll",
            "cu_drag_relative",
            "cu_type",
            "cu_click_text",
            "cu_key",
            "cu_stroke",
            "cu_command_palette",
        }:
            blocked = self.safety.check()
            if blocked is not None:
                return blocked, None
        if name == "cu_start_stream":
            ok = self.capture.start(timeout_s=float(args.get("timeout_s", 20.0)))
            return {"ok": ok, **self.capture.status()}, None
        if name in {"cu_observe", "cu_batch", "cu_click_text", "cu_skill_run", "cu_goal", "cu_plan"}:
            self._maybe_autostart_stream()
        if name == "cu_observe":
            return self.observe(args)
        if name == "cu_click":
            return self.click(args)
        if name == "cu_click_text":
            return self.click_text(args), None
        if name == "cu_key":
            return (
                self.uinput.hold_keys(
                    str(args.get("combo", "")),
                    duration_ms=int(args.get("hold_ms", 0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_type":
            return self.type_text(args), None
        if name == "cu_move":
            pt = self._resolve_point(args)
            if pt is None:
                return {"ok": False, "error": "provide x+y or rx+ry"}, None
            self._sync_screen_size()
            return self.uinput.move_to(pt[0], pt[1]), None
        if name == "cu_move_rel":
            self._sync_screen_size()
            return (
                self.uinput.move_relative(
                    dx=int(args.get("dx", 0)),
                    dy=int(args.get("dy", 0)),
                    steps=int(args.get("steps", 12)),
                    step_delay_ms=float(args.get("step_delay_ms", 4.0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_scroll":
            pt = self._resolve_point(args)
            self._sync_screen_size()
            return (
                self.uinput.scroll(
                    dy=int(args.get("dy", 0)),
                    dx=int(args.get("dx", 0)),
                    x=pt[0] if pt else None,
                    y=pt[1] if pt else None,
                ),
                None,
            )
        if name == "cu_drag_relative":
            self._sync_screen_size()
            return (
                self.uinput.drag_relative(
                    dx=int(args.get("dx", 0)),
                    dy=int(args.get("dy", 0)),
                    button=str(args.get("button", "left")),
                    steps=int(args.get("steps", 12)),
                    start_x=int(args["start_x"]) if args.get("start_x") is not None else None,
                    start_y=int(args["start_y"]) if args.get("start_y") is not None else None,
                    step_delay_ms=float(args.get("step_delay_ms", 4.0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_stroke":
            self._sync_screen_size()
            raw_pts = args.get("points") or []
            pts = [(int(p[0]), int(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
            stroke_kw = dict(
                step_delay_ms=float(args.get("step_delay_ms", 1.5)),
                interpolate_px=float(args.get("interpolate_px", 0.0)),
                corner_dwell_ms=float(args.get("corner_dwell_ms", 0.0)),
                end_dwell_ms=float(args.get("end_dwell_ms", 15.0)),
                post_release_ms=float(args.get("post_release_ms", 40.0)),
                cancel_check=self._cancel_check(self.epoch.current_epoch),
            )
            if str(args.get("delivery", "pointer")).lower() == "pen":
                return self.uinput.pen_stroke(pts, **stroke_kw), None
            return self.uinput.stroke(pts, button=str(args.get("button", "left")), **stroke_kw), None
        if name == "cu_command_palette":
            return self.command_palette(str(args.get("target", "kde"))), None
        if name == "cu_batch":
            steps = expand_repeat(args.get("steps", []))
            stop_on_error = bool(args.get("stop_on_error", True))
            wait_settled_end = bool(args.get("wait_settled", True))
            require_window = str(args.get("require_window", "") or "").strip()
            timing = bool(args.get("timing", False))
            optimistic = bool(args.get("optimistic", False))
            batch_epoch = self.epoch.ensure_epoch(args.get("epoch"))
            if self.epoch.is_stale(batch_epoch):
                return self.epoch.abort_dict(batch_epoch, kind="batch", detail="cu_batch start"), None
            if optimistic:
                opt_ok, bad_idx, opt_why = check_batch_optimistic(steps)
                if not opt_ok:
                    self.epoch.record_optimistic(False)
                    return {
                        "ok": False,
                        "optimistic_blocked": True,
                        "blocked_step": bad_idx,
                        "reason": opt_why,
                        "epoch": batch_epoch,
                        "error": f"optimistic guard blocked step {bad_idx}: {opt_why}",
                    }, None
                self.epoch.record_optimistic(True)
            latest_before = self.capture.get_latest()
            if self.prefetch.has_entry():
                _, pf_win_rect = self._active_app_and_rect({})
                pf_frame_sig = compute_frame_sig(latest_before, pf_win_rect)
                pf_entry = self.prefetch.peek(
                    batch_epoch,
                    app_id=require_window,
                    win_rect=pf_win_rect,
                    frame_sig=pf_frame_sig,
                    count_hit=True,
                )
            else:
                pf_entry = self.prefetch.peek(batch_epoch, app_id=require_window, count_hit=True)
            prefetch_hit = pf_entry is not None
            t_batch = time.monotonic()
            seq_before = latest_before.seq if latest_before is not None else -1
            prev_win = active_window_kwin() if require_window else None  # whoever had focus (usually the chat) gets it back at the end
            results = []
            all_ok = True
            epoch_aborted = False
            self._in_batch_clip = True
            self._batch_saved_clip = None
            self._batch_require_window = require_window
            self._batch_guard_checked = False
            prev_epoch = self._active_epoch
            self._active_epoch = batch_epoch
            guard_ttl_s = max(0.0, float(os.environ.get("FAST_CU_GUARD_TTL_MS", "600")) / 1000.0)
            last_live_guard_ts = 0.0
            has_mutating = any(
                not is_step_read_only(s, _READ_ONLY_OPS) or str(s.get("op", "")).strip().lower() == "focus_window"
                for s in steps
            )
            self._batch_effects = bool(args.get("effects", False))
            self._batch_profile = str(args.get("profile", "fast") or "fast").lower()
            self.uinput.timing = timing_for(self._batch_profile, args.get("timing_scale"))
            self._vlm_batch_frame = None
            try:
                for i, s in enumerate(steps):
                    if self.epoch.is_stale(batch_epoch):
                        r = self.epoch.abort_dict(batch_epoch, kind="batch", detail=f"step {i}")
                        entry = {"step": i, "op": s.get("op"), "result": r}
                        if timing:
                            entry["ms"] = 0.0
                        results.append(entry)
                        all_ok = False
                        epoch_aborted = True
                        break
                    op_name = str(s.get("op", "")).strip().lower()
                    t_step = time.monotonic() if timing else 0.0
                    self._batch_guard_checked = False
                    if op_name == "focus_window":
                        last_live_guard_ts = 0.0  # force a live KWin check on the next mutating step
                    if require_window and op_name not in _READ_ONLY_OPS and op_name != "focus_window":  # focus_window checks its own target below
                        now_g = time.monotonic()
                        watcher_ok = last_live_guard_ts > 0.0 and (now_g - last_live_guard_ts) < guard_ttl_s and window_hit(require_window, active_window_kwin())
                        if watcher_ok:
                            ok_w, aw = True, None
                        else:
                            ok_w, aw = self._active_matches(require_window)
                            if ok_w:
                                last_live_guard_ts = now_g
                        if not ok_w:
                            r = {
                                "ok": False,
                                "window_mismatch": True,
                                "active": aw,
                                "error": f"window guard aborted: expected '{require_window}', active is '{(aw or {}).get('app_id')}' ({(aw or {}).get('caption')})",
                            }
                            entry: dict[str, Any] = {"step": i, "op": s.get("op"), "result": r}
                            if timing:
                                entry["ms"] = round((time.monotonic() - t_step) * 1000.0, 2)
                            results.append(entry)
                            all_ok = False
                            break
                        self._batch_guard_checked = True
                    r = self.execute_step(s)
                    entry = {"step": i, "op": s.get("op"), "result": r}
                    if timing:
                        entry["ms"] = round((time.monotonic() - t_step) * 1000.0, 2)
                    results.append(entry)
                    if r.get("epoch_mismatch"):
                        all_ok = False
                        epoch_aborted = True
                        break
                    if not r.get("ok", False):
                        all_ok = False
                        if stop_on_error:
                            break
            finally:
                self._active_epoch = prev_epoch
                self._batch_require_window = ""
                self._batch_guard_checked = False
                self._batch_profile = "balanced"
                self._batch_effects = False
                self.uinput.timing = PROFILES["balanced"]
                self._vlm_batch_frame = None
                self.uinput.release_all()
                saved_clip = self._batch_saved_clip
                self._in_batch_clip = False
                self._batch_saved_clip = None
                if saved_clip is not None:
                    time.sleep(0.08)
                    clipboard_set(saved_clip)
            if not bool(args.get("verbose", False)):
                # Success on a mutating step carries no information; keep failures, warnings, and data-returning ops.
                kept = [
                    r for r in results
                    if not r["result"].get("ok", False)
                    or r["result"].get("no_visible_change")
                    or (
                        str(r["op"]).lower() in _READ_ONLY_OPS
                        and str(r["op"]).lower() not in {"sleep_ms", "wait_for_dirty", "wait_settled", "wait_for_text"}
                    )
                    or "effect" in r["result"]
                ]  # waits and sleeps return nothing worth tokens on success; use verbose=True to inspect
                out: dict[str, Any] = {"ok": all_ok, "ran": len(results), "of": len(steps), "steps": kept}
            else:
                out = {"ok": all_ok, "steps": results}
            if timing:
                out["total_ms"] = round((time.monotonic() - t_batch) * 1000.0, 2)
                out["slowest"] = [
                    {"step": r["step"], "op": r["op"], "ms": r.get("ms", 0.0)}
                    for r in sorted(results, key=lambda x: x.get("ms", 0.0), reverse=True)[:3]
                ]
            if results and results[-1]["result"].get("paused"):
                out["paused"] = True
            if epoch_aborted:
                out["aborted"] = True
                out["cancelled"] = True
                out["epoch_mismatch"] = True
                out["epoch"] = batch_epoch
                out["current_epoch"] = self.epoch.current_epoch
            if prefetch_hit or args.get("epoch") is not None or optimistic:
                out["prefetch_hit"] = prefetch_hit
                out["epoch"] = batch_epoch
            obs_end = args.get("observe_end", "none")
            tree_end = args.get("tree_end", "none")
            settle_end = bool(args.get("settle_end", True))
            img_block = None
            if obs_end != "none" or tree_end != "none":
                if obs_end != "none" and has_mutating and settle_end and not wait_settled_end:
                    wait_until_settled(
                        get_frame=lambda: (f.image if (f := self.capture.get_latest()) else None),
                        stable_ms=80,
                        timeout_ms=400,
                    )
                elif not wait_settled_end and seq_before >= 0 and hasattr(self.capture, "wait_for_next"):
                    self.capture.wait_for_next(seq_before, timeout_s=0.15)
                obs_args: dict[str, Any] = {"mode": obs_end, "tree": tree_end, "wait_settled": wait_settled_end}
                for key in ("roi", "grid", "grid_step", "quality", "max_width"):
                    if key in args and args[key] is not None:
                        obs_args[key] = args[key]
                obs, img_block = self.observe(obs_args)
                out["observation"] = obs
            vlm_q = str(args.get("vlm_end") or "").strip()
            if vlm_q:
                if obs_end == "none" and has_mutating:
                    if wait_settled_end or settle_end:
                        wait_until_settled(
                            get_frame=lambda: (f.image if (f := self.capture.get_latest()) else None),
                            stable_ms=100 if wait_settled_end else 80,
                            timeout_ms=800 if wait_settled_end else 400,
                        )
                    elif seq_before >= 0 and hasattr(self.capture, "wait_for_next"):
                        self.capture.wait_for_next(seq_before, timeout_s=0.15)
                fr = self.capture.get_latest()
                if fr is None:
                    out["vlm"] = {"ok": False, "error": "no PipeWire frame cached"}
                else:
                    vlm_roi = self._resolve_vlm_roi({"roi": args.get("roi")}, fr.image)
                    ql = vlm_q.lower()
                    is_yn = (
                        args.get("vlm_max_tokens") is None
                        and ql.endswith("?")
                        and ql.startswith(("is ", "are ", "does ", "do ", "has ", "have ", "can ", "was ", "were ", "will ", "ist ", "sind ", "hat ", "haben ", "kann ", "gibt ", "sieht "))
                    )
                    if is_yn:
                        vr = check_with_local_vlm(fr.image, vlm_q, roi=vlm_roi, max_side=392, timeout_s=12.0)
                        out["vlm"] = {"text": vr.get("raw") or ("Yes" if vr.get("passed") else "No"), "passed": vr.get("passed"), "ms": vr.get("latency_ms"), "fast": True} if vr.get("ok") else {"ok": False, "error": vr.get("error"), "hint": "VLM unavailable: use observe_end"}
                    else:
                        vr = query_local_vlm(fr.image, vlm_q, roi=vlm_roi, max_tokens=int(args.get("vlm_max_tokens", 96)), timeout_s=30.0)
                        out["vlm"] = {"text": vr.get("text"), "ms": vr.get("latency_ms")} if vr.get("ok") else {"ok": False, "error": vr.get("error"), "hint": "VLM unavailable: use observe_end"}
            if prev_win and prev_win.get("app_id") and require_window and not window_hit(require_window, prev_win) and os.environ.get("FAST_CU_RESTORE_FOCUS") == "1":  # opt-in: the user found the focus jumping annoying
                if window_hit(require_window, active_window_kwin()):  # only if nobody else took focus meanwhile
                    focus_window_kwin(str(prev_win["app_id"]), class_only=True)
            return out, img_block
        if name == "cu_dbus":
            action = str(args.get("action", ""))
            if action.strip().lower() == "clipboard_set":
                blocked = self.safety.check()
                if blocked is not None:
                    return blocked, None
            return dbus_action(action, args.get("value")), None
        if name == "cu_skill_save":
            return (
                self.skills.save(
                    str(args.get("name", "")),
                    args.get("steps", []),
                    str(args.get("description", "")),
                    bool(args.get("keep", False)),
                    triggers=args.get("triggers"),
                ),
                None,
            )
        if name == "cu_skill_run":
            rw = args.get("require_window")
            self._batch_require_window = rw.strip() if isinstance(rw, str) else ""
            self._batch_guard_checked = False
            prev_epoch = self._active_epoch
            self._active_epoch = self.epoch.ensure_epoch(args.get("epoch"))
            try:
                return self.skills.run(str(args.get("name", "")), args.get("params"), self.execute_step), None
            finally:
                self._active_epoch = prev_epoch
                self._batch_require_window = ""
                self._batch_guard_checked = False
                self.uinput.release_all()
        if name == "cu_start":
            input_text = str(args.get("input", "")).strip()
            req_win = str(args.get("require_window", "") or "").strip()
            my_epoch = self.epoch.ensure_epoch(args.get("epoch")) if args.get("epoch") is not None else self.epoch.advance(f"cu_start: {input_text[:40]}")
            if self.epoch.is_stale(my_epoch):
                return self.epoch.abort_dict(my_epoch, kind="batch", detail="cu_start"), None
            app_id, win_rect = self._active_app_and_rect({})
            pf_frame_sig = compute_frame_sig(self.capture.get_latest(), win_rect)
            pf = self.prefetch.peek(
                my_epoch,
                app_id=req_win,
                win_rect=win_rect,
                frame_sig=pf_frame_sig,
                count_hit=True,
            )
            prefetch_hit = pf is not None
            if not prefetch_hit:
                self.prefetch.start(self, hint=input_text, app_hint=req_win, epoch=my_epoch, sync=False)
            stage0: dict[str, Any] = {"kind": "focus_check", "app_id": app_id, "win_rect": win_rect}
            out_s: dict[str, Any] = {
                "ok": True,
                "epoch": my_epoch,
                "prefetch_hit": prefetch_hit,
                "stage0": stage0,
            }
            matched_skill = self.skills.match_trigger(input_text, app_id=app_id) if bool(args.get("run_skill", True)) else None
            if matched_skill is not None:
                skill_steps = matched_skill.get("steps") or []
                optimistic = bool(args.get("optimistic", True))
                if optimistic:
                    opt_ok, bad_idx, opt_why = check_batch_optimistic(skill_steps)
                    if not opt_ok:
                        self.epoch.record_optimistic(False)
                        stage0 = {
                            "kind": "skill_blocked",
                            "skill": matched_skill.get("name"),
                            "optimistic_blocked": True,
                            "blocked_step": bad_idx,
                            "reason": opt_why,
                        }
                        out_s["stage0"] = stage0
                    else:
                        self.epoch.record_optimistic(True)
                        self.epoch.record_stage0("skill")
                        bargs: dict[str, Any] = {
                            "steps": skill_steps,
                            "epoch": my_epoch,
                            "optimistic": True,
                            "profile": str(args.get("profile", "fast")),
                            "wait_settled": False,
                        }
                        if req_win:
                            bargs["require_window"] = req_win
                        else:
                            bargs["require_window"] = False
                            bargs["unguarded_reason"] = str(args.get("unguarded_reason", "cu_start optimistic"))
                        sres, _ = self.handle_tool("cu_batch", bargs)
                        stage0 = {"kind": "skill", "skill": matched_skill.get("name"), "result": sres}
                        out_s["stage0"] = stage0
                        out_s["ok"] = bool(sres.get("ok"))
                else:
                    self.epoch.record_stage0("skill")
                    bargs = {
                        "steps": skill_steps,
                        "epoch": my_epoch,
                        "profile": str(args.get("profile", "fast")),
                        "wait_settled": False,
                    }
                    if req_win:
                        bargs["require_window"] = req_win
                    else:
                        bargs["require_window"] = False
                        bargs["unguarded_reason"] = str(args.get("unguarded_reason", "cu_start skill"))
                    sres, _ = self.handle_tool("cu_batch", bargs)
                    stage0 = {"kind": "skill", "skill": matched_skill.get("name"), "result": sres}
                    out_s["stage0"] = stage0
                    out_s["ok"] = bool(sres.get("ok"))
            elif args.get("highlight_roi"):
                self.epoch.record_stage0("highlight")
                stage0 = {"kind": "highlight", "result": write_highlight(args.get("highlight_roi"), label=input_text[:40])}
                out_s["stage0"] = stage0
            if bool(args.get("plan", False)) and str(args.get("goal", "")).strip():
                if self.epoch.is_stale(my_epoch):
                    out_s["stage1"] = self.epoch.abort_dict(my_epoch, kind="batch", detail="cu_start stage1")
                    out_s["ok"] = False
                else:
                    pres = run_local_plan(
                        self,
                        goal=str(args["goal"]),
                        require_window=req_win,
                        execute=True,
                        optimistic=bool(args.get("optimistic", True)),
                        profile=str(args.get("profile", "fast")),
                        epoch=my_epoch,
                    )
                    out_s["stage1"] = pres
                    out_s["ok"] = bool(out_s["ok"] and pres.get("ok"))
            out_s["telemetry"] = self.epoch.snapshot()
            return out_s, None
        if name == "cu_goal":
            res = run_local_goal(
                self,
                goal=str(args.get("goal", "")),
                require_window=str(args.get("require_window", "") or "").strip(),
                roi=args.get("roi"),
                max_steps=int(args.get("max_steps", 12)),
                max_side=int(args.get("max_side", 672)),
                thinking=None if args.get("thinking") is None else bool(args["thinking"]),
                verify_done=bool(args.get("verify_done", True)),
                settle_timeout_ms=int(args.get("settle_timeout_ms", 250)),
                timeout_s=float(args.get("timeout_s", 20.0)),
                epoch=args.get("epoch"),
            )
            return res, None

        if name == "cu_plan":
            res = run_local_plan(
                self,
                goal=str(args.get("goal", "")),
                require_window=str(args.get("require_window", "") or "").strip(),
                execute=bool(args.get("execute", True)),
                include_image=bool(args.get("include_image", True)),
                roi=args.get("roi"),
                max_side=int(args.get("max_side", 896)),
                max_tokens=int(args.get("max_tokens", 1024)),
                thinking=None if args.get("thinking") is None else bool(args["thinking"]),
                profile=str(args.get("profile", "fast")),
                timeout_s=float(args.get("timeout_s", 30.0)),
                epoch=args.get("epoch"),
            )
            return res, None

        if name == "cu_skill_list":
            expired = self.skills.expire()
            out = {"ok": True, "skills": self.skills.list_skills()}
            if expired:
                out["expired"] = expired
            return out, None
        if name == "cu_skill_delete":
            return self.skills.delete(str(args.get("name", ""))), None
        return {"ok": False, "error": f"unknown tool: {name}"}, None


def build_instructions() -> str:
    """Short text every MCP client puts into the agent's context once per session (token cost ~120)."""
    text = (
        "fast-cu drives the desktop with virtual input. Always pass require_window (target app_id substring). "
        "Put steps in one cu_batch; after menus/dropdowns/tabs add expect:{text|changed|color} instead of sleeps."
    )
    if local_vlm.vlm_configured():
        text += (
            " Prefer vlm_end/vlm_check/expect:{vlm} (one yes/no question, text only); "
            "when an image is needed (observe_end), use mode:\"window\" or \"roi\" on multi-monitor."
        )
    else:
        text += " Check results with expect:{text} or observe_end mode:\"window\"/\"roi\"."
    return text


def handle_jsonrpc(req: dict, runtime: FastCuRuntime) -> Optional[dict]:
    """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fast-cu", "version": __version__},
                "instructions": build_instructions(),
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        allow_resume = os.environ.get("FAST_CU_ALLOW_AGENT_RESUME") == "1"
        base = TOOLS if allow_resume else [t for t in TOOLS if t["name"] not in _AGENT_HIDDEN]
        shown = base if os.environ.get("FAST_CU_ALL_TOOLS") == "1" else [t for t in base if t["name"] not in _BATCH_COVERED]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": shown}}

    if method == "tools/call":
        try:
            reloaded = _maybe_hot_reload()
        except Exception:
            reloaded = []
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "cu_batch":
                mutating_call = any(not is_step_read_only(st, _READ_ONLY_OPS, for_pause=True) for st in expand_repeat(args.get("steps") or []))
            else:
                mutating_call = name in {
                    "cu_click",
                    "cu_move",
                    "cu_move_rel",
                    "cu_scroll",
                    "cu_drag_relative",
                    "cu_type",
                    "cu_click_text",
                    "cu_key",
                    "cu_stroke",
                    "cu_command_palette",
                    "cu_skill_run",
                    "cu_goal",
                    "cu_plan",
                }
            if name not in {"cu_status", "cu_pause", "cu_resume", "cu_cancel", "cu_prefetch"}:
                runtime._busy = mutating_call
                runtime.safety.write_status(name, busy=mutating_call)
            payload, img = runtime.handle_tool(name, args)
            if runtime.watchers.events:
                payload["watch_events"] = runtime.watchers.pop_events()
            if reloaded and isinstance(payload, dict):
                payload["hot_reloaded"] = reloaded
            stale = _stale_core_files()
            if stale and isinstance(payload, dict):
                payload["restart_needed"] = f"{', '.join(stale)} changed on disk; reload the MCP server to use it"
            runtime._busy = False
            if name not in {"cu_pause"}:
                runtime.safety.write_status("paused" if runtime.safety.is_paused() else name, busy=False)
            _dumps = (lambda obj: _orjson.dumps(obj).decode("utf-8")) if _orjson is not None else (lambda obj: json.dumps(obj, ensure_ascii=False))
            content: list[dict] = [{"type": "text", "text": _dumps(payload)}]
            if img is not None:
                content.append({"type": "image", "data": img["data_base64"], "mimeType": img["mime_type"]})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": not payload.get("ok", True)},
            }
        except Exception as exc:
            runtime._busy = False
            if name not in {"cu_pause"}:
                runtime.safety.write_status("paused" if runtime.safety.is_paused() else name, busy=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _spawn_overlay() -> Optional[subprocess.Popen]:
    """Start the clickable status overlay pill alongside the MCP server."""
    if os.environ.get("FAST_CU_NO_OVERLAY") == "1":
        return None
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "fast_cu.overlay"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
    except Exception:
        return None


def _maybe_spawn_llama() -> Optional[subprocess.Popen]:
    """Auto-start fast-cu-llama alongside the MCP server when FAST_CU_VLM_BACKEND=llama and port is free."""
    if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() != "llama":
        return None
    if os.environ.get("FAST_CU_NO_AUTO_LLAMA") == "1":
        return None
    launcher = Path(__file__).resolve().parent.parent / "fast-cu-llama"
    if not launcher.exists():
        return None
    import socket
    from urllib.parse import urlparse

    url = os.environ.get("FAST_CU_VLM_URL", "http://127.0.0.1:11435/v1")
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11435
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return None  # already listening
    except OSError:
        pass
    try:
        env = os.environ.copy()
        env.setdefault("FAST_CU_LLAMA_HOST", host)
        env.setdefault("FAST_CU_LLAMA_PORT", str(port))
        return subprocess.Popen(
            [str(launcher)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
    except Exception:
        return None


def _maybe_spawn_watchdog() -> Optional[subprocess.Popen]:
    """Start standalone GIL-free evdev safety watchdog process."""
    if os.environ.get("FAST_CU_NO_TAKEOVER") == "1":
        return None
    if os.environ.get("FAST_CU_NO_WATCHDOG_PROC") == "1":
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "fast_cu.safety_watchdog", "--pid", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
    except Exception:
        return None


_URGENT_TOOLS = frozenset({"cu_cancel", "cu_pause"})


def serve(runtime: FastCuRuntime, lines: Any, out: Any) -> None:
    """Stdio loop. A reader thread lets cancel/pause act while a call is still running; calls run one at a time here."""
    inbox: queue.Queue = queue.Queue()
    lock = threading.Lock()
    state: dict[str, Any] = {"stops": 0, "running": None}
    dropped: set = set()  # request ids the client cancelled; they get no response

    def send(resp: Optional[dict]) -> None:
        if resp is not None:
            with lock:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()

    def result(req_id: Any, payload: dict) -> dict:
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": not payload.get("ok", True)}}

    def stop(tool: str, args: dict) -> dict:
        try:
            return runtime.handle_tool(tool, args)[0]
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def read() -> None:
        try:
            for raw in lines:
                try:
                    req = json.loads(raw)
                    method, params = req.get("method"), req.get("params") or {}
                except (json.JSONDecodeError, AttributeError):
                    continue
                if method == "notifications/cancelled":  # e.g. the user pressed Esc in the client
                    rid = params.get("requestId")
                    dropped.add(rid)
                    if rid is not None and rid == state["running"]:
                        stop("cu_cancel", {"reason": "cancelled by client"})
                elif method == "tools/call" and params.get("name") in _URGENT_TOOLS:
                    state["stops"] += 1
                    send(result(req.get("id"), stop(params["name"], params.get("arguments") or {})))
                else:
                    inbox.put((state["stops"], req))
        finally:
            inbox.put(None)

    threading.Thread(target=read, name="fast-cu-stdin", daemon=True).start()
    while (item := inbox.get()) is not None:
        stops, req = item
        rid = req.get("id")
        if rid in dropped:
            continue
        # shortcut: a stop landing between this check and the call's own epoch binding is missed; PAUSE still holds
        if stops != state["stops"] and req.get("method") == "tools/call":
            send(result(rid, {"ok": False, "cancelled": True, "error": "not run: cancelled or paused while queued"}))
            continue
        state["running"] = rid
        with runtime.call_lock:
            resp = handle_jsonrpc(req, runtime)
        state["running"] = None
        if rid not in dropped:
            send(resp)


def main() -> None:
    runtime = FastCuRuntime()
    watchdog_proc = _maybe_spawn_watchdog()
    if os.environ.get("FAST_CU_NO_TAKEOVER") != "1" and watchdog_proc is None:
        def _on_takeover() -> None:
            runtime.epoch.cancel("takeover")
            runtime.prefetch.clear()
            runtime.uinput.release_all()

        runtime.safety.start_takeover_monitor(runtime.is_busy, on_pause=_on_takeover)
    overlay_proc = _spawn_overlay()
    llama_proc = _maybe_spawn_llama()
    def _warm() -> None:  # each first use would otherwise pay ~2 s (watcher, two uinput devices)
        kwin_bridge._ensure_focus_watcher()
        runtime.uinput._ensure_open()
        if os.environ.get("FAST_CU_INPUT", "").strip().lower() == "eis":
            runtime.eis.start(timeout_s=15.0)

    threading.Thread(target=_warm, name="fast-cu-warm", daemon=True).start()

    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt()

    release_event = threading.Event()
    stop_release = threading.Event()

    def _release_worker() -> None:
        while not stop_release.is_set():
            if release_event.wait(timeout=0.25):
                release_event.clear()
                try:
                    runtime.epoch.cancel("watchdog takeover")
                    runtime.prefetch.clear()
                except Exception:
                    pass
                try:
                    runtime.uinput.release_all()
                except Exception:
                    pass

    threading.Thread(target=_release_worker, name="fast-cu-sigusr1", daemon=True).start()

    def _handle_sigusr1(_signum, _frame) -> None:
        # Async-signal-safe: only set an Event; never acquire locks inside a signal handler.
        release_event.set()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _handle_sigusr1)
    except Exception:
        pass
    try:
        # own file object: a reader thread blocked inside sys.stdin can abort the interpreter at exit
        serve(runtime, open(sys.stdin.fileno(), "r", encoding="utf-8", errors="replace", closefd=False), sys.stdout)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if hasattr(signal, "SIGUSR1"):
                signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        except Exception:
            pass
        stop_release.set()
        release_event.set()
        runtime.safety.stop_takeover_monitor()
        runtime.watchers.stop()
        for proc in (watchdog_proc, overlay_proc, llama_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        runtime.capture.stop()
        runtime.eis.stop()
        runtime.uinput.close()


if __name__ == "__main__":
    main()
