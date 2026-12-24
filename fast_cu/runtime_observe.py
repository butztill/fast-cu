"""What the agent sees: frames, crops, marks and accessibility trees."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import deps, local_vlm
from .atspi_tree import TreeNode, compute_tree_diff, nodes_to_marks
from .capture import CachedFrame
from .quiet import ignored
from .runtime_base import RuntimeBase
from .vision import roi_edges


class ObserveMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _maybe_autostart_stream(self) -> bool:
        """Auto-start PipeWire ScreenCast silently when a restore_token already exists."""
        if self.capture.is_running or self.capture.get_latest() is not None:
            return True
        st = self.capture.status() if hasattr(self.capture, "status") else {}
        if not st.get("has_restore_token"):
            return False
        now = time.monotonic()
        if now - self._last_autostart_try < 15.0:
            return False
        self._last_autostart_try = now
        try:
            ok = bool(self.capture.start(timeout_s=8.0))
            if ok and hasattr(self.capture, "wait_for_next"):
                self.capture.wait_for_next(after_seq=0, timeout_s=1.5)
            return ok
        except Exception:
            ignored("start the stream")
            return False

    def observe(self, args: dict) -> tuple[dict, dict | None]:
        payload: dict[str, Any] = {"ok": True}
        tree_mode = args.get("tree", "diff")
        nodes = self._observe_tree(args, tree_mode, payload) if tree_mode != "none" and self.atspi.available else []
        if args.get("mode", "dirty") == "none":
            return payload, None
        cached = self.capture.get_latest()
        if cached is None:
            payload["frame_note"] = "No PipeWire frame cached yet. Call cu_start_stream first (one-time KDE consent)."
            if self.capture.last_error:
                payload["frame_note"] += f" Last stream error: {self.capture.last_error}"
            return payload, None
        return payload, self._observe_picture(args, cached, nodes, payload)

    def _observe_tree(self, args: dict, tree_mode: str, payload: dict[str, Any]) -> list[TreeNode]:
        """The elements that can be used, or only what changed since the last call."""
        app_filter = args.get("app_filter")
        if app_filter == "*":
            app_filter = None
        elif not app_filter:
            active = deps.active_window_kwin() or {}
            app_filter = str(active.get("app_id") or "").rsplit(".", 1)[-1] or None  # default: only the focused app's tree
        nodes = self.atspi.snapshot(app_filter=app_filter, interactive_only=(tree_mode != "full"))
        if tree_mode == "diff" and self._prev_tree_nodes:
            payload["tree_diff"] = compute_tree_diff(self._prev_tree_nodes, nodes)
        else:
            payload["tree"] = [n.to_compact("full" if tree_mode == "full" else "minimal") for n in nodes]
        payload["snapshot_id"] = self.atspi.snapshot_id
        self._prev_tree_nodes = nodes
        return nodes

    def _observe_picture(self, args: dict, cached: CachedFrame, nodes: list[TreeNode], payload: dict[str, Any]) -> dict | None:
        """The part of the screen that `mode` asks for, as an image block. None if nothing changed."""
        mode = args.get("mode", "dirty")
        frame = self._settled_frame(args, cached, payload) if args.get("wait_settled", True) else cached.image
        if (latest := self.capture.get_latest()) is not None:
            # time since the screen last changed: normal on a quiet screen, suspicious right after a visible change
            payload["frame_age_ms"] = round((time.monotonic() - latest.timestamp) * 1000.0, 1)
        self._sync_screen_size()
        self.uinput.set_screen_size(frame.shape[1], frame.shape[0])

        picture, offset = frame, (0, 0)
        if mode == "dirty" and self._last_sent_frame is not None:
            rect = deps.compute_dirty_rect(self._last_sent_frame, frame) or deps.changed_rect(self._last_sent_frame, frame)
            payload["dirty_rect"] = rect.to_dict() if rect is not None else None
            if rect is None:
                payload["frame_note"] = "No visual change since last frame (0 image tokens sent)."
                return None
            picture, offset = deps.crop_rect(frame, rect), (rect.x, rect.y)
        elif mode == "window" or (mode in ("roi", "full") and args.get("roi")):
            rect = self._window_rect(frame) if mode == "window" else self._rect_in(frame, args["roi"])
            payload["roi"] = rect.to_dict()
            picture, offset = deps.crop_rect(frame, rect), (rect.x, rect.y)
        elif mode == "som":
            picture = self._draw_marks(frame, nodes, args.get("roi"), payload)
        if args.get("grid") and mode in ("roi", "full", "window"):
            picture = deps.render_coord_grid(picture, offset=offset, step=int(args.get("grid_step", 100)))

        encoded = deps.encode_jpeg_base64(picture, quality=int(args.get("quality", 70)), max_width=int(args.get("max_width", 1280)))
        self._last_obs_meta = {"offset": offset, "scale": encoded["scale"]}
        sizes = {k: encoded[k] for k in ("scale", "width", "height", "coord_width", "coord_height", "bytes")}
        payload["image_meta"] = {"mode": mode, "offset": list(offset), **sizes}
        self._last_sent_frame = frame
        if local_vlm.vlm_configured() and not self._vlm_tip_shown:
            payload["tip"] = "VLM available: vlm_end/vlm_check answer as text without image tokens."  # once per session
            self._vlm_tip_shown = True
        return encoded

    def _settled_frame(self, args: dict, cached: CachedFrame, payload: dict[str, Any]) -> np.ndarray:
        """Wait until animations and loading have ended."""
        settled = deps.wait_until_settled(
            get_frame=lambda: f.image if (f := self.capture.get_latest()) else None,
            baseline=self._last_sent_frame,
            stable_ms=int(args.get("stable_ms", 100)),
            timeout_ms=int(args.get("timeout_ms", 1200)),
            is_busy=self.atspi.is_any_busy if self.atspi.available else None,
        )
        payload["settled"] = {"ok": settled["settled"], "elapsed_ms": settled["elapsed_ms"], "changed": settled["changed"]}
        return settled["frame"] if settled["frame"] is not None else cached.image

    def _window_rect(self, frame: np.ndarray) -> deps.Rect:
        """The active window, or everything if it is unknown."""
        _, window = self._active_app_and_rect({})
        height, width = frame.shape[:2]
        return self._rect_in(frame, [window["x"], window["y"], window["w"], window["h"]] if window else [0, 0, width, height])

    @staticmethod
    def _rect_in(frame: np.ndarray, roi: list) -> deps.Rect:
        x0, y0, x1, y1 = roi_edges(frame.shape[1], frame.shape[0], roi)
        return deps.Rect(x0, y0, x1 - x0, y1 - y0)

    def _draw_marks(self, frame: np.ndarray, nodes: list[TreeNode], roi: list | None, payload: dict[str, Any]) -> np.ndarray:
        """Number the elements, or the words on the screen if the app does not tell its elements."""
        marks = nodes_to_marks(nodes or self.atspi.last_nodes)
        payload["som_source"] = "atspi"
        if len(marks) < 5 and (words := deps.ocr_extract_marks(frame, roi=roi, max_marks=40)):
            marks = [deps.Mark(**{k: w[k] for k in ("id", "x", "y", "w", "h", "label", "role")}) for w in words]
            payload["som_source"] = "ocr_fallback"
        picture, payload["marks"] = deps.render_som_overlay(frame, marks, offset=(0, 0))
        self._last_marks = {m["id"]: m for m in payload["marks"]}
        return picture
