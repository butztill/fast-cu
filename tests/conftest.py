"""Tests never reach the real desktop."""

from __future__ import annotations

import os
import shutil
from contextlib import ExitStack
from unittest.mock import patch

import pytest
from evdev import ecodes

_NOT_INSTALLED = {"kscreen-doctor", "wl-copy", "wl-paste"}


class _FakeDevice:
    """Input written here goes nowhere."""

    def write(self, *_args):
        pass

    def syn(self):
        pass

    def close(self):
        pass


def _fake_open(self):
    self._ui = self._ui or _FakeDevice()
    self._rel_ui = self._rel_ui or _FakeDevice()
    self._ecodes = ecodes
    return True


@pytest.fixture(scope="session", autouse=True)
def no_desktop(tmp_path_factory):
    """No /dev/uinput (so no real key or mouse events), no real window raising, no screen capture, EIS, AT-SPI,
    KWin/Klipper D-Bus or writes to the overlay's state files. Applies to every test in this folder."""
    tmp = tmp_path_factory.mktemp("fast_cu")
    policy = tmp / "policy.toml"
    policy.write_text("allow_unguarded = true\n")  # many tests run unguarded batches; TestPolicy covers the defaults
    real_access, real_which = os.access, shutil.which
    no_dbus = RuntimeError("no D-Bus in tests")
    patches = [
        patch.dict(os.environ, {"FAST_CU_POLICY": str(policy), "FAST_CU_SETTINGS": str(tmp / "settings.json")}),
        patch("os.access", side_effect=lambda p, m, *a, **k: str(p) != "/dev/uinput" and real_access(p, m, *a, **k)),
        patch("shutil.which", side_effect=lambda c, *a, **k: None if c in _NOT_INSTALLED else real_which(c, *a, **k)),
        patch("fast_cu.deps.ask_user", return_value=False),
        patch("fast_cu.deps.CONFIRM_LOCK", tmp / "confirm"),
        patch("fast_cu.deps.focus_window_kwin", return_value={}),
        patch("fast_cu.kwin_bridge.focus_window_kwin", return_value={}),
        patch("fast_cu.kwin_bridge._get_bus_and_iface", side_effect=no_dbus),
        patch("fast_cu.kwin_bridge._qdbus_bin", return_value=None),
        patch("fast_cu.hybrid._get_klipper_bus", side_effect=no_dbus),
        patch("fast_cu.hybrid._qdbus_bin", return_value=None),
        patch("fast_cu.safety.PAUSE_FILE", tmp / "pause"),
        patch("fast_cu.safety.STATUS_FILE", tmp / "status"),
        patch("fast_cu.fast_start.HIGHLIGHT_FILE", tmp / "highlight"),
        patch("fast_cu.capture.PipeWireFrameCache.start", return_value=False),
        patch("fast_cu.eis_input.EisPointer.start", return_value=False),
        patch("fast_cu.atspi_tree.AtSpiCache._ensure_atspi", return_value=None),
        patch("fast_cu.runtime.FastCuRuntime._emit_cursor_event"),
        patch("fast_cu.input_ctrl.UInputController._ensure_open", _fake_open),
        patch("fast_cu.input_ctrl.UInputController._ensure_rel_open", _fake_open),
    ]
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield
