"""Functions the runtime calls through this module, plus hot reload.

Call them as `deps.name(...)`, never import them directly: hot reload swaps them here, and tests
patch them here so that no real window, clipboard or dialog is touched.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from . import grounding, hybrid, local_vlm, vision
from .agent_loop import run_local_goal, run_local_plan
from .grounding import find_text_in_image, ocr_extract_marks, tesseract_available
from .hybrid import clipboard_restore, clipboard_save, clipboard_set, dbus_action, resolve_palette
from .kwin_bridge import active_window_kwin, cursor_pos_kwin, focus_window_kwin, is_fast_cu_window, list_windows_kwin, screen_locked, wait_cursor_pos_update, window_rect_in_capture, window_table_kwin
from .local_vlm import check_with_local_vlm, compare_with_local_vlm, ground_with_local_vlm, query_local_vlm, vlm_status
from .policy import CONFIRM_LOCK, ask_user, confirm_pending_elsewhere
from .vision import (
    Mark,
    Rect,
    changed_rect,
    clamp_roi,
    compute_dirty_rect,
    compute_frame_diff_ratio,
    crop_rect,
    encode_jpeg_base64,
    render_coord_grid,
    render_som_overlay,
    same_pixels,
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
    global clipboard_restore, clipboard_save, clipboard_set, dbus_action, resolve_palette
    global check_with_local_vlm, compare_with_local_vlm, ground_with_local_vlm, query_local_vlm, vlm_status
    global Mark, Rect, clamp_roi, compute_dirty_rect, compute_frame_diff_ratio, crop_rect
    global changed_rect, same_pixels, encode_jpeg_base64, render_coord_grid, render_som_overlay, wait_until_settled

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
        clipboard_restore = hybrid.clipboard_restore
        clipboard_save = hybrid.clipboard_save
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
        changed_rect = vision.changed_rect
        same_pixels = vision.same_pixels
        clamp_roi = vision.clamp_roi
        compute_dirty_rect = vision.compute_dirty_rect
        compute_frame_diff_ratio = vision.compute_frame_diff_ratio
        crop_rect = vision.crop_rect
        encode_jpeg_base64 = vision.encode_jpeg_base64
        render_coord_grid = vision.render_coord_grid
        render_som_overlay = vision.render_som_overlay
        wait_until_settled = vision.wait_until_settled
    return reloaded
