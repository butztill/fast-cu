"""The watchdog notices when the user takes the mouse or keyboard."""

from __future__ import annotations

import signal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fast_cu import safety_watchdog
from fast_cu.safety import SafetyGuard

_EV_KEY, _EV_REL, _KEY_A = 1, 2, 30
_ECODES = SimpleNamespace(EV_REL=_EV_REL, REL_X=0, REL_Y=1, EV_KEY=_EV_KEY, KEY_A=_KEY_A, BTN_LEFT=272, BTN_TOUCH=330)
_MOVED = SimpleNamespace(type=_EV_REL, code=0, value=500)
_PRESSED = SimpleNamespace(type=_EV_KEY, code=_KEY_A, value=1)


class _Selector:
    """Says at once that the first device has something to read."""

    def __init__(self):
        self._keys = {}

    def register(self, device, _events, data=None):
        self._keys[device] = SimpleNamespace(data=data)

    def unregister(self, device):
        self._keys.pop(device, None)

    def get_map(self):
        return self._keys

    def select(self, timeout=0.25):
        return [(next(iter(self._keys.values())), 1)] if self._keys else []

    def close(self):
        pass


@pytest.fixture
def files(tmp_path):
    return {"pause_file": tmp_path / "PAUSE", "status_file": tmp_path / "STATUS"}


@pytest.fixture
def guard(files):
    guard = SafetyGuard(**files)
    guard.agent_pid = 12345
    return guard


@pytest.fixture
def signals_after(files):
    """Run the watchdog for one event of a device, and return the signals that it sent."""

    def run(event):
        device = MagicMock(phys="usb-0000")
        device.name = "USB device"
        device.capabilities.return_value = {event.type: [0, 1] if event.type == _EV_REL else [_KEY_A]}
        device.read.return_value = [event]
        evdev = SimpleNamespace(ecodes=_ECODES, list_devices=lambda: ["/dev/input/eventX"], InputDevice=lambda _path: device)
        alive = iter([True, False])
        with (
            patch.dict("sys.modules", {"evdev": evdev}),
            patch.object(safety_watchdog.selectors, "DefaultSelector", _Selector),
            patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _pid: next(alive, False)),
            patch("os.kill") as kill,
        ):
            safety_watchdog.run_watchdog(12345, threshold_px=100, **files)
        return [c.args for c in kill.call_args_list]

    return run


def test_ignores_the_user_while_the_agent_does_nothing(guard, signals_after):
    guard.write_status("cu_batch", busy=False)
    assert signals_after(_MOVED) == []
    assert not guard.user_active()


def test_stops_the_agent_without_a_pause(guard, files, signals_after):
    guard.write_status("cu_batch", busy=True)
    assert signals_after(_MOVED) == [(12345, signal.SIGUSR1)]
    assert guard.user_active()
    assert not files["pause_file"].exists()


@pytest.mark.parametrize(("mine_busy", "other_busy", "stopped"), [(False, True, False), (True, False, True), (True, True, True)])
def test_a_key_counts_only_while_the_own_agent_acts(guard, files, signals_after, mine_busy, other_busy, stopped):
    other = SafetyGuard(**files)
    other.agent_pid = 999
    guard.write_status("cu_batch", busy=mine_busy)
    other.write_status("cu_observe", busy=other_busy)  # overwrites the shared status
    assert bool(signals_after(_PRESSED)) == stopped
    assert guard.user_active() == stopped
