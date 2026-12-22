"""What the agent sees: frames, crops, marks and accessibility trees."""

from __future__ import annotations

import time
from typing import Any, Optional

from . import deps, local_vlm
from .atspi_tree import compute_tree_diff, nodes_to_marks


class ObserveMixin:
    """Part of FastCuRuntime; relies on the state set up in runtime.py."""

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

    def observe(self, args: dict) -> tuple[dict, Optional[dict]]:
        mode = args.get("mode", "dirty")
        tree_mode = args.get("tree", "diff")
        app_filter = args.get("app_filter")
        if app_filter == "*":
            app_filter = None
        elif not app_filter and tree_mode != "none":
            aw = deps.active_window_kwin() or {}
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
                if self.capture.last_error:
                    payload["frame_note"] += f" Last stream error: {self.capture.last_error}"
            else:
                if do_wait:
                    settled = deps.wait_until_settled(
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

                if (latest := self.capture.get_latest()) is not None:
                    # time since the screen last changed: normal on a quiet screen, suspicious right after a visible change
                    payload["frame_age_ms"] = round((time.monotonic() - latest.timestamp) * 1000.0, 1)
                self._sync_screen_size()
                self.uinput.set_screen_size(frame_img.shape[1], frame_img.shape[0])
                offset = (0, 0)
                to_encode = frame_img

                if mode == "dirty" and self._last_sent_frame is not None:
                    rect = deps.compute_dirty_rect(self._last_sent_frame, frame_img) or deps.changed_rect(self._last_sent_frame, frame_img)
                    if rect is None:
                        payload["dirty_rect"] = None
                        payload["frame_note"] = "No visual change since last frame (0 image tokens sent)."
                        return payload, None
                    payload["dirty_rect"] = rect.to_dict()
                    to_encode = deps.crop_rect(frame_img, rect)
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
                    rect = deps.Rect(x0, y0, x1 - x0, y1 - y0)
                    payload["roi"] = rect.to_dict()
                    to_encode = deps.crop_rect(frame_img, rect)
                    offset = (x0, y0)
                elif mode == "som":
                    marks_list = nodes_to_marks(curr_nodes or self.atspi.last_nodes)
                    som_source = "atspi"
                    if len(marks_list) < 5:
                        ocr_marks = deps.ocr_extract_marks(frame_img, roi=args.get("roi"), max_marks=40)
                        if ocr_marks:
                            marks_list = [
                                deps.Mark(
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
                    to_encode, rendered = deps.render_som_overlay(frame_img, marks_list, offset=offset)
                    self._last_marks = {m["id"]: m for m in rendered}
                    payload["marks"] = rendered
                    payload["som_source"] = som_source

                if args.get("grid") and mode in ("roi", "full", "window"):
                    to_encode = deps.render_coord_grid(to_encode, offset=offset, step=int(args.get("grid_step", 100)))

                encoded = deps.encode_jpeg_base64(to_encode, quality=quality, max_width=max_width)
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
