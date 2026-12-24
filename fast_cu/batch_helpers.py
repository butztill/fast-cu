"""Pure helper functions for batch expansion, window matching, and numeric OCR read-back."""

from __future__ import annotations

import re
from typing import Any

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def window_hit(want: str, win: dict | None) -> bool:
    """require_window match: substring of app_id; use "title:<text>" to match the caption instead.
    (A caption match alone would accept e.g. a Firefox tab named "Blender tutorial" for "blender".)"""
    if not win:
        return False
    want = want.strip().lower()
    if want.startswith("title:"):
        needle = want[6:].strip()
        return bool(needle) and needle in str(win.get("caption", "")).lower()
    return want in str(win.get("app_id", "")).lower()


def _digits(v: float) -> str:
    """Canonical digit string without the decimal point (OCR of small UI text often drops it): 1.55 -> "155", 0.030 -> "003"."""
    t = f"{v:.3f}".rstrip("0").rstrip(".")
    return t.replace(".", "")


def compare_read_values(values: list, lines: list[str]) -> list[dict]:
    """Which typed numbers are NOT found in the OCR read-back; [{i, want}]. Zeros and non-numeric values are skipped."""
    seen: set[str] = set()
    for ln in lines:
        for m in _NUM_RE.findall(ln.replace("\u2212", "-")):
            m = m.replace(",", ".")
            body = m.lstrip("-")
            if "." in body:
                body = body.rstrip("0").rstrip(".")
            seen.add(("-" if m.startswith("-") else "") + body.replace(".", ""))
    # shortcut: "155" cannot be told from 1.55, and a nonzero value in a zero field goes unseen; upgrade with a larger OCR crop.
    missing: list[dict] = []
    for i, w in enumerate(values):
        try:
            fv = float(w)
        except (TypeError, ValueError):
            continue
        if fv != 0 and (("-" if fv < 0 else "") + _digits(abs(fv))) not in seen:
            missing.append({"i": i, "want": fv})
    return missing


def is_step_read_only(step: Any, read_only_ops: frozenset[str], *, for_pause: bool = False) -> bool:
    """Recursively classify whether a batch step (including nested control-flow branches) is read-only.

    When `for_pause=True`, `focus_window` and `dbus clipboard_set` are treated as mutating so PAUSE blocks them.
    """
    if not isinstance(step, dict):
        return True
    op = str(step.get("op", "")).strip().lower()
    if op == "repeat":
        return all(is_step_read_only(sub, read_only_ops, for_pause=for_pause) for sub in (step.get("steps") or []))
    if op in {"if_text", "vlm_check", "vlm_compare"}:
        branches = list(step.get("then") or []) + list(step.get("else") or [])
        return all(is_step_read_only(sub, read_only_ops, for_pause=for_pause) for sub in branches)
    if op == "wait_any":
        return all(
            is_step_read_only(sub, read_only_ops, for_pause=for_pause)
            for case in (step.get("cases") or [])
            if isinstance(case, dict)
            for sub in (case.get("then") or [])
        )
    if op == "repeat_until":
        return all(is_step_read_only(sub, read_only_ops, for_pause=for_pause) for sub in (step.get("do") or []))
    if op == "dbus":
        act = str(step.get("action", "")).strip().lower()
        return act != "clipboard_set"
    if op == "focus_window":
        return not for_pause
    return op in read_only_ops


def wrong_window(want: str, active: dict | None) -> dict[str, Any]:
    """The refusal when input would go to another window than the agent asked for."""
    shown = active or {}
    error = f"window guard aborted: expected '{want}', active is '{shown.get('app_id')}' ({shown.get('caption')})"
    return {"ok": False, "window_mismatch": True, "active": active, "error": error}


def _subst(obj: Any, vals: dict) -> Any:
    """Replace whole-string "$name" values in a step template (nested lists/dicts included)."""
    if isinstance(obj, str) and obj.startswith("$") and obj[1:] in vals:
        return vals[obj[1:]]
    if isinstance(obj, list):
        return [_subst(v, vals) for v in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, vals) for k, v in obj.items()}
    return obj


_MAX_REPEAT_DEPTH = 2
_MAX_EXPANDED_STEPS = 200


def expand_repeat(steps: list, _depth: int = 0) -> list:
    """{"op":"repeat","steps":[template],"each":[{name:value},..]} -> template once per entry, "$name" filled in."""
    if _depth > _MAX_REPEAT_DEPTH:
        raise ValueError(f"repeat nesting exceeds max depth {_MAX_REPEAT_DEPTH}")
    out: list = []
    for st in steps:
        if isinstance(st, dict) and st.get("op") == "repeat":
            for vals in st.get("each") or []:
                out.extend(expand_repeat(_subst(st.get("steps") or [], vals if isinstance(vals, dict) else {}), _depth + 1))
                if len(out) > _MAX_EXPANDED_STEPS:
                    raise ValueError(f"repeat expansion exceeds max {_MAX_EXPANDED_STEPS} steps")
        else:
            out.append(st)
            if len(out) > _MAX_EXPANDED_STEPS:
                raise ValueError(f"repeat expansion exceeds max {_MAX_EXPANDED_STEPS} steps")
    return out
