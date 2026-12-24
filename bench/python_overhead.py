#!/usr/bin/env python3
"""Pure-Python cost of input ops: fake evdev devices, time.sleep recorded instead of waited.

Reports CPU time per op next to the deliberate dwell the code schedules, so it is clear whether Python
or the configured waits dominate. Sends nothing to the desktop (never opens /dev/uinput).
"""

import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evdev import ecodes

from fast_cu.input_ctrl import UInputController


class FakeDev:
    def write(self, *a):
        pass

    def syn(self):
        pass

    def close(self):
        pass


def main() -> None:
    uc = UInputController()
    from fast_cu.timing import PROFILES

    uc.timing = PROFILES["fast" if len(sys.argv) > 1 and sys.argv[1] == "fast" else "balanced"]
    uc._ui, uc._rel_ui, uc._ecodes = FakeDev(), FakeDev(), ecodes
    sleeps: list[float] = []
    ops = {
        "type_numpad('0.35')": lambda: uc.type_numpad("0.35"),
        "press_combo('ctrl+a')": lambda: uc.press_combo("ctrl+a"),
        "press_combo('tab')": lambda: uc.press_combo("tab"),
        "move_and_click(500,400)": lambda: uc.move_and_click(500, 400),
    }
    n = 200
    print(f"{'op':28} {'python ms/op':>13} {'scheduled sleep ms/op':>22}")
    for name, fn in ops.items():
        sleeps.clear()
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=sleeps.append):
            t = time.perf_counter()
            for _ in range(n):
                r = fn()
            cpu = (time.perf_counter() - t) * 1000 / n
        ok = r.get("ok") if isinstance(r, dict) else r
        print(f"{name:28} {cpu:13.3f} {sum(sleeps) * 1000 / n:22.1f}   ok={ok}")


if __name__ == "__main__":
    main()
