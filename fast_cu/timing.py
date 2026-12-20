"""Central input-timing table. Every pause the input layer inserts lives here, named by what it waits for.

Two kinds of pauses:
- key-level (chord_*, key_dwell, inter_key): only matter for apps that poll key state per frame (games);
  event-driven GUIs get the ordered uinput stream whatever the gap.
- app-latency (click_wait, tab_wait, enter_wait, hover_settle): the target must finish a UI transition
  (enter edit mode, move to next field, commit) before the next input is meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class Timing:
    chord_gap: float = 0.008  # modifier down -> main key down
    chord_hold: float = 0.010  # chord pressed -> release
    chord_release_gap: float = 0.006  # main key up -> modifier up
    chord_post: float = 0.015  # after chord release
    key_hold: float = 0.012  # single key pressed -> release
    key_dwell: float = 0.008  # numpad key pressed -> release
    inter_key: float = 0.010  # between numpad keys
    pre_submit: float = 0.025
    post_submit: float = 0.090
    click_wait: float = 0.120  # click -> field accepts text (Blender needs ~120 ms)
    tab_wait: float = 0.0  # Tab -> next field editable
    enter_wait: float = 0.120  # Enter -> value committed
    hover_settle: float = 0.022  # pointer arrived -> click (hit-testing)

    def scaled(self, k: float) -> "Timing":
        k = max(0.0, float(k))
        return replace(self, **{f.name: getattr(self, f.name) * k for f in fields(self)})


PROFILES: dict[str, Timing] = {
    "safe": Timing().scaled(1.5),
    "balanced": Timing(),
    # Measured live in Blender (9-field transform, whole fox): tight key-level dwells (1-2 ms) stay
    # completely reliable on event-driven GUIs while cutting chord/numpad time ~2-3x.
    # click_wait stays >= 55 ms: an older run (v0.5.6) lost values at 45 ms.
    "fast": replace(
        Timing(),
        chord_gap=0.001,
        chord_hold=0.0015,
        chord_release_gap=0.001,
        chord_post=0.002,
        key_hold=0.002,
        key_dwell=0.001,
        inter_key=0.001,
        pre_submit=0.006,
        post_submit=0.020,
        click_wait=0.055,
        tab_wait=0.0,
        enter_wait=0.025,
        hover_settle=0.005,
    ),
}


def timing_for(profile: str, scale: float | None = None) -> Timing:
    t = PROFILES.get(str(profile or "balanced").lower(), PROFILES["balanced"])
    return t if scale is None else t.scaled(scale)
