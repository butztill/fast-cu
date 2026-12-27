"""What all parts of the runtime share: the state, the active window, the pointer, and cancelling."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import __version__, controls, deps, kwin_bridge, look, settings
from .accessibility import share_controls
from .atspi_tree import AtSpiCache
from .capture import CachedFrame, PipeWireFrameCache
from .eis_input import EisPointer
from .fast_start import EpochController, PrefetchManager
from .icons import IconStore
from .input_ctrl import UInputController
from .pointing import Pointing
from .policy import Policy
from .quiet import ignored
from .recorder import Recorder
from .safety import SafetyGuard
from .servo import CausalCorrelator
from .skills import SkillStore
from .ui_map import UiMapStore
from .watch import Watchers

_CONTROLS_MAX_S = 0.4  # programs that answer slowly are read only in part
_USER_WAIT_S = 20.0  # then the call returns, because MCP clients give up on calls that take too long


class RuntimeBase:
    """Shared runtime state across MCP tool calls. The runtime_* mixins build on it; runtime.py puts them together."""

    def __init__(self) -> None:
        try:
            target_fps = int(os.environ.get("FAST_CU_FPS", "144"))
        except ValueError:
            target_fps = 144
        self.capture = PipeWireFrameCache(target_fps=target_fps)
        self._controls_shared = False
        self.atspi = AtSpiCache(self._element_bounds)
        self.uinput = UInputController()
        self.uinput.set_cursor_provider(deps.cursor_pos_kwin, deps.wait_cursor_pos_update)
        self.uinput._get_cursor_seq = kwin_bridge.cursor_seq
        self.eis = EisPointer()
        self.uinput.set_eis_backend(self.eis)
        self.policy = Policy.load()
        self.uinput.gate = self._gate
        self._approved = False
        # where the pointer went, and how it looked there before
        self._under_pointer: tuple[int, int, np.ndarray, tuple[int, int]] | None = None
        self._search_field: tuple[str, float] | None = None  # browser app_id, when its address/search field got focus
        self.call_lock = threading.Lock()  # one source of input at a time: a tool call or a watcher
        self.watchers = Watchers(self, lambda: deps.active_window_kwin())
        self.pointing = Pointing(self)  # type: ignore[arg-type]  # the whole runtime, see runtime.py
        self.skills = SkillStore()
        self.recorder = Recorder(self)
        self.icons = IconStore()
        self.ui_map = UiMapStore()
        self.safety = SafetyGuard()
        self.safety.agent_pid = os.getpid()
        self.epoch = EpochController(self.safety.is_paused)
        self.prefetch = PrefetchManager(self.epoch)
        self._active_epoch: int | None = None
        self.correlator = CausalCorrelator()
        self._busy = False
        self._call_running = False  # a tool call that a note may stop
        self.delivered_notes: list[dict] = []
        self.last_note: dict = {}  # user_note and pointed_at, as sent to the agent
        self.note_read_after = 0.0  # no input before this moment, see rpc._not_now
        self._last_sent_frame: np.ndarray | None = None
        self._last_obs_meta: dict[str, Any] = {"offset": (0, 0), "scale": 1.0}
        self._anchors: dict[str, tuple[int, int]] = {}
        self._in_batch_clip: bool = False
        self._batch_saved_clip: Any = None
        self._last_marks: dict[int, dict] = {}
        self._prev_tree_nodes: list = []
        self._batch_require_window = ""
        self._batch_guard_checked = False  # the window was checked just now, for the next step
        self._batch_effects = False
        self._batch_profile = "balanced"
        self._vlm_batch_frame: CachedFrame | None = None  # one picture for all questions until the next input
        self._prev_action_frame: CachedFrame | None = None  # as it was before the last input
        self._in_repeat_until = False
        self._label_cache: dict[tuple, tuple] = {}  # where set_fields found its labels
        self._last_focus_ts = 0.0
        self._last_autostart_try = -math.inf
        self._vlm_tip_shown = False
        self._call_require_window = ""

    if TYPE_CHECKING:  # calls between the parts; each is defined in one runtime_* module

        def _gate(self, kind: str, *args: Any, **target: Any) -> None: ...
        def _confirm(self, action: str, app: str) -> None: ...
        def _enter_risk(self, app: str) -> str | None: ...
        def _refuse_raising(self, query: str) -> None: ...
        def _windows_at(self, spot: tuple[float, float]) -> list[dict]: ...
        def _maybe_autostart_stream(self) -> bool: ...
        def observe(self, args: dict) -> tuple[dict, dict | None]: ...
        def click(self, args: dict) -> tuple[dict, dict | None]: ...
        def click_text(self, args: dict) -> dict: ...
        def type_text(self, args: dict) -> dict: ...
        def command_palette(self, target: str) -> dict: ...
        def execute_step(self, step: dict) -> dict: ...
        def _resolve_vlm_roi(self, step: dict, img: np.ndarray) -> list[int] | None: ...
        def _expect_met(self, exp: dict, before: Any | None, frame: Any) -> tuple[bool, str]: ...
        def _in_window(self, cond: dict) -> dict: ...
        def _active_matches(self, want: str, refocus: bool = True) -> tuple[bool, dict | None]: ...
        def handle_tool(self, name: str, args: dict) -> tuple[dict, dict | None]: ...
        def _run_batch(self, args: dict) -> tuple[dict, dict | None]: ...
        def _run_start(self, args: dict) -> tuple[dict, dict | None]: ...
        def _save_skill(self, args: dict) -> dict: ...
        def _run_skill(self, args: dict) -> dict: ...

    def user_wants_stop(self) -> bool:
        """The user wrote a note, or is writing one: the running call has to end now."""
        if not (self._busy or self._call_running):
            return False
        return self.safety.notes_waiting() or (self._busy and self.safety.holding())

    def stop_for_user(self, reason: str) -> None:
        self.epoch.cancel(reason)
        self.prefetch.clear()
        try:
            self.uinput.release_all()
        except Exception:
            ignored("release the keys and buttons")

    def wait_for_user(self) -> str:
        """Block while the user is busy. Returns "" when they are done, otherwise what they are still doing."""
        stopped = self._cancel_check(self.epoch.current_epoch)
        deadline = time.monotonic() + _USER_WAIT_S
        shown = 0.0
        while why := self.safety.user_busy():
            if self.safety.notes_waiting() or stopped() or time.monotonic() >= deadline:
                return why
            if time.monotonic() - shown > 1.0:  # the overlay shows recent states only
                self.safety.write_status("waiting", why)
                shown = time.monotonic()
            time.sleep(0.05)
        return ""

    def _resolve_point(self, args: dict) -> tuple[int, int] | None:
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
            ignored("tell the bar about the cursor")

    def _active_window(self) -> dict:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        return aw

    def _active_names(self) -> tuple[str, str]:
        aw = self._active_window()
        return str(aw.get("app_id") or ""), str(aw.get("desktop") or "")

    def pointer_at(self) -> tuple[int, int] | None:
        """The pointer's tip in the picture of the screen."""
        spot = self.uinput.cursor()
        if spot is None:
            return None
        x, y = self.uinput.to_capture(*spot)
        return int(x), int(y)

    def pointer_near(self, x: int, y: int, size: tuple[int, int] = look.SIZE) -> tuple[int, int] | None:
        """The pointer's tip, counted from (x, y), if it is in the picture that `look.cut` takes there."""
        tip = self.pointer_at()
        if tip is None:
            return None
        dx, dy = tip[0] - x, tip[1] - y
        w, h = size
        return (dx, dy) if -w // 2 - look.POINTER < dx < w // 2 + 6 and -h // 2 - look.POINTER < dy < h // 2 + 6 else None

    def _active_app_and_rect(self, step: dict) -> tuple[str, dict | None]:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        app_id = str(step.get("app_id") or aw.get("app_id") or "global")
        win_rect: dict | None = None
        if aw.get("w") and aw.get("h"):
            self._sync_screen_size()  # without the monitor layout the rect lands on other windows
            cached = self.capture.get_latest()
            if cached is not None and cached.width > 0 and cached.height > 0:
                try:
                    wrect = deps.window_rect_in_capture(
                        aw,
                        cached.width,
                        cached.height,
                        (self.uinput._offset_x, self.uinput._offset_y),
                        (self.uinput._logical_w, self.uinput._logical_h),
                    )
                    if wrect and len(wrect) == 4 and int(wrect[2]) > 0 and int(wrect[3]) > 0:
                        win_rect = {"x": int(wrect[0]), "y": int(wrect[1]), "w": int(wrect[2]), "h": int(wrect[3])}
                except Exception:
                    ignored("find the active window")
                    win_rect = None
            if win_rect is None:
                win_rect = {"x": int(aw["x"]), "y": int(aw["y"]), "w": int(aw["w"]), "h": int(aw["h"])}
        return app_id, win_rect

    def _sync_screen_size(self) -> None:
        f = self.capture.get_latest()
        if f is None:
            return
        if self.uinput._layout_detected and self.uinput._capture_w == f.width and self.uinput._capture_h == f.height:
            return
        if not self.uinput.detect_kde_layout(f.width, f.height, self.capture.stream_position):
            self.uinput.set_screen_size(f.width, f.height)

    def _element_bounds(self, pid: int, title: str, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        """An element's place in the captured picture. `box` counts from the surface its window is drawn on.
        None if it is not clear which window that is."""
        wins = [
            w for w in (deps.window_table_kwin() or ([], 0.0))[0] if pid and w.get("pid") == pid and w.get("target") and w.get("surface")
        ]
        if len(wins) > 1:
            title = " ".join(title.split())  # KWin also shortens repeated spaces
            wins = [w for w in wins if title and " ".join(str(w.get("caption") or "").split()).startswith(title)]
        if len(wins) != 1:
            return None
        self._sync_screen_size()
        left, top = wins[0]["surface"][0] + box[0], wins[0]["surface"][1] + box[1]
        (x0, y0), (x1, y1) = self.uinput.to_capture(left, top), self.uinput.to_capture(left + box[2], top + box[3])
        return x0, y0, x1 - x0, y1 - y0

    def visible_controls(self, win: dict | None = None) -> list[controls.Control]:
        """The visible buttons, boxes and fields of the active window, [] if its program does not tell them.
        With `win`, of the program of that window."""
        if settings.load().controls and not self._controls_shared:
            self._controls_shared = True  # once is enough, also if it fails
            try:
                share_controls(True)  # it does not outlive a logout
            except Exception:
                ignored("switch the reading of controls on")
        win = win or self._active_window()
        app = str(win.get("app_id") or "")
        if not app or not self.atspi.available:
            return []
        return controls.from_nodes(
            self.atspi.snapshot(app_filter=app, pid=int(win.get("pid") or 0), max_nodes=1500, max_s=_CONTROLS_MAX_S, visible_only=True)
        )

    def _cancel_check(self, epoch: int | None = None):
        """Return a fast cancel predicate True on PAUSE or stale/cancelled epoch."""
        eff_epoch = self._active_epoch if epoch is None else epoch
        return self.epoch.cancel_checker(eff_epoch)

    def _check_active_epoch(self, kind: str = "step", detail: str = "") -> dict | None:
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
            "policy": {
                "file": self.policy.path or "defaults",
                "error": self.policy.broken() or "",
                "confirm": self.policy.confirm,
                "apps_set_by_user": self.policy.apps,
            },
            "pipewire": self.capture.status(),
            "uinput": self.uinput.status(),
            "eis": self.eis.status(),
            "atspi_available": self.atspi.available,
            "atspi_error": self.atspi.error or "",
            "tesseract_available": deps.tesseract_available(),
            "saved_skills": len(self.skills.list_skills()),
            "saved_icons": len(self.icons.list_icons()),
            "saved_ui_entries": sum(len(v) for v in self.ui_map._data.values()),
            "local_vlm": deps.vlm_status(),
            "app_latencies_ema_ms": self.correlator.snapshot(),
            "fast_start": self.epoch.snapshot(),
        }
