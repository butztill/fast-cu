"""Immediate-start orchestration for fast-cu (no TTS).

Provides four building blocks while keeping all existing safety guards intact:
1. EpochController: monotone epoch IDs + cancel events for instant abort on new
   input or Esc, preventing stale batches/goals/plans/servos from clicking.
2. PrefetchManager: strictly read-only speculative pre-grounding (active window,
   AT-SPI snapshot, OCR label cache) tagged with the epoch it ran for.
3. Optimistic execution guard: allowlists strictly reversible actions and hard-blocks
   destructive/irreversible actions (delete, overwrite, send, confirm, pay, etc.).
4. Telemetry snapshot: prefetch_hit/miss, epoch_aborted_batches, interruption_misclicks,
   and optimistic allow/block counters.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .capture import CACHE_DIR

HIGHLIGHT_FILE = CACHE_DIR / "highlight_state.json"

# Strictly reversible navigation/view keys allowed in optimistic mode.
_OPTIMISTIC_SAFE_KEYS: frozenset[str] = frozenset(
    {
        "tab",
        "shift+tab",
        "up",
        "down",
        "left",
        "right",
        "pageup",
        "pagedown",
        "page_up",
        "page_down",
        "home",
        "end",
        "esc",
        "escape",
        "f3",
        "ctrl+tab",
        "ctrl+shift+tab",
        "ctrl+f",
        "ctrl+l",
        "ctrl+1",
        "ctrl+2",
        "ctrl+3",
        "ctrl+4",
        "ctrl+5",
        "ctrl+6",
        "ctrl+7",
        "ctrl+8",
        "ctrl+9",
    }
)

# Read-only or non-mutating ops always allowed in optimistic mode.
_OPTIMISTIC_SAFE_OPS: frozenset[str] = frozenset(
    {
        "sleep_ms",
        "wait_settled",
        "wait_for_text",
        "wait_for_dirty",
        "wait_change",
        "locate_text",
        "locate_icon",
        "locate_any",
        "assert_text",
        "assert_changed",
        "list_windows",
        "active_window",
        "assert_window",
        "recall_ui",
        "read_text",
        "sample_pixel",
        "find_color",
        "vlm_query",
        "vlm_check",
        "vlm_compare",
        "highlight",
        "cu_highlight",
    }
)

# Reversible UI navigation ops allowed in optimistic mode (require_window still applies!).
_OPTIMISTIC_REVERSIBLE_OPS: frozenset[str] = frozenset(
    {
        "servo_scroll_to",
        "scroll",
        "move",
        "focus_window",
    }
)

# Destructive/irreversible ops ALWAYS blocked from optimistic execution.
_OPTIMISTIC_BLOCKED_OPS: frozenset[str] = frozenset(
    {
        "type",
        "set_fields",
        "stroke",
        "drag_relative",
        "servo_drag",
        "mouse_hold",
        "servo_hold_until",
        "move_rel",
        "click_color",
        "click_ui",
        "click_vlm",
        "click_icon",
        "smart_click",
        "command_palette",
        "key_down",
        "key_up",
        "save_icon",
        "remember_ui",
    }
)

# DE + EN keywords that hard-block optimistic execution even if marked reversible.
_DANGEROUS_TEXT_RE = re.compile(
    r"\b("
    r"delete|del|remove|erase|clear|purge|trash|unlink|drop|truncate|wipe|format|rm|discard|revoke|terminate|deactivate|archive|"
    r"l[öo]sch(?:en|t)?|entfern(?:en|t)?|leeren|papierkorb|vernichten|verwerf(?:en|t)?|widerruf(?:en|t)?|k[üu]ndig(?:en|t)?|deaktivier(?:en|t)?|archivier(?:en|t)?|"
    r"overwrite|replace|save|save\s+as|[üu]berschreib(?:en|t)?|ersetz(?:en|t)?|speichern|"
    r"send|submit|post|publish|reply|forward|share|tweet|comment|"
    r"senden|abschicken|einreichen|ver[öo]ffentlichen|antworten|weiterleiten|teilen|"
    r"confirm|accept|approve|authorize|apply|commit|execute|run|ok|yes|ja|"
    r"best[äa]tig(?:en|t)?|akzeptier(?:en|t)?|genehmig(?:en|t)?|[üu]bernehmen|ausf[üu]hren|"
    r"pay|buy|purchase|checkout|order|subscribe|transfer|withdraw|donate|"
    r"zahl(?:en|ung)?|bezahl(?:en|t)?|kauf(?:en|t)?|bestell(?:en|t)?|abonniere?n?|[üu]berweis(?:en|ung)?|"
    r"reset|factory|uninstall|close|quit|exit|kill|reboot|shutdown|poweroff|logout|sign\s+out|"
    r"zur[üu]cksetzen|deinstallier(?:en|t)?|schlie[ßs](?:en|t)?|beenden|neustart|herunterfahren|abmelden"
    r")\b",
    re.IGNORECASE,
)

# Dangerous key combos always blocked in optimistic mode.
_DANGEROUS_KEY_RE = re.compile(
    r"(^|[+\s])(delete|del|backspace|enter|return|kp_enter|space|y|j)($|[+\s])|ctrl\+s|ctrl\+w|ctrl\+q|ctrl\+d|alt\+f4|shift\+delete",
    re.IGNORECASE,
)


def _normalize_combo(combo: str) -> str:
    parts = [p.strip().lower() for p in str(combo or "").split("+") if p.strip()]
    return "+".join(parts)


def is_optimistic_safe(step: Any) -> tuple[bool, str]:
    """Check whether a single step (incl. nested branches) is safe for optimistic execution.

    Returns (allowed, reason). Only reversible actions pass; anything destructive,
    ambiguous, or matching DE/EN danger keywords is hard-blocked.
    """
    if not isinstance(step, dict):
        return False, "invalid step definition"
    op = str(step.get("op", "")).strip().lower()
    if not op:
        return False, "missing op"

    if op == "repeat":
        for sub in step.get("steps") or []:
            ok, why = is_optimistic_safe(sub)
            if not ok:
                return False, f"repeat: {why}"
        return True, "reversible repeat"

    if op in {"if_text", "vlm_check", "vlm_compare"}:
        for branch_name in ("then", "else"):
            for sub in step.get(branch_name) or []:
                ok, why = is_optimistic_safe(sub)
                if not ok:
                    return False, f"{op}.{branch_name}: {why}"
        return True, f"read-only branch {op}"

    if op == "repeat_until":
        for sub in step.get("do") or []:
            ok, why = is_optimistic_safe(sub)
            if not ok:
                return False, f"repeat_until.do: {why}"
        return True, "reversible repeat_until"

    if op in _OPTIMISTIC_BLOCKED_OPS:
        return False, f"op '{op}' is mutating/irreversible and blocked in optimistic mode"

    if op == "dbus":
        act = str(step.get("action", "")).strip().lower()
        if act == "clipboard_set":
            return False, "dbus clipboard_set is blocked in optimistic mode"
        return True, f"read-only dbus '{act}'"

    if op in _OPTIMISTIC_SAFE_OPS:
        return True, f"read-only '{op}'"

    # Check text fields for dangerous DE/EN keywords on interactive/reversible ops.
    for field in ("text", "label", "query", "target", "value"):
        val = step.get(field)
        if val is not None and _DANGEROUS_TEXT_RE.search(str(val)):
            return False, f"dangerous keyword in {field}='{str(val)[:40]}'"

    if op in _OPTIMISTIC_REVERSIBLE_OPS:
        return True, f"reversible '{op}'"

    if op in {"key", "key_hold"}:
        combo = _normalize_combo(str(step.get("combo") or step.get("key") or ""))
        if not combo:
            return False, "missing key combo"
        if _DANGEROUS_KEY_RE.search(combo):
            return False, f"dangerous key combo '{combo}' blocked in optimistic mode"
        if combo in _OPTIMISTIC_SAFE_KEYS:
            return True, f"reversible navigation key '{combo}'"
        return False, f"key combo '{combo}' is not in optimistic allowlist"

    if op in {"click", "click_text"}:
        if bool(step.get("reversible", False)):
            return True, f"explicitly reversible '{op}'"
        return False, f"op '{op}' requires explicit reversible=true (and safe target) in optimistic mode"

    return False, f"op '{op}' is not allowlisted for optimistic execution"


def check_batch_optimistic(steps: list[dict[str, Any]]) -> tuple[bool, Optional[int], str]:
    """Expand nested repeats first, then validate every step for optimistic execution.

    Expanding prevents variable-substitution bypasses (e.g. "$btn" -> "Alle Änderungen verwerfen").
    Returns (ok, bad_index, reason).
    """
    from .batch_helpers import expand_repeat

    try:
        expanded = expand_repeat(steps)
    except Exception as exc:
        return False, 0, f"repeat expansion failed: {exc}"
    for idx, st in enumerate(expanded):
        ok, why = is_optimistic_safe(st)
        if not ok:
            return False, idx, why
    return True, None, "all steps reversible"


def compute_frame_sig(cached: Any, win_rect: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Compute a fast, allocation-light content signature for prefetch staleness detection."""
    if cached is None:
        return None
    roi = None
    if win_rect and all(k in win_rect for k in ("x", "y", "w", "h")):
        roi = [int(win_rect["x"]), int(win_rect["y"]), int(win_rect["w"]), int(win_rect["h"])]
    try:
        if hasattr(cached, "proxy_gray"):
            gray = cached.proxy_gray(roi=roi, stride=16)
        else:
            img = getattr(cached, "image", None)
            if img is None:
                return None
            if roi is not None:
                h, w = img.shape[:2]
                x0 = max(0, min(w - 1, roi[0]))
                y0 = max(0, min(h - 1, roi[1]))
                x1 = max(x0 + 1, min(w, x0 + max(1, roi[2])))
                y1 = max(y0 + 1, min(h, y0 + max(1, roi[3])))
                sub = img[y0:y1:16, x0:x1:16]
            else:
                sub = img[::16, ::16]
            gray = sub[:, :, 0] if sub.ndim == 3 else sub
        if gray is None or gray.size == 0:
            return None
        return hashlib.blake2b(bytes(memoryview(gray)), digest_size=8).hexdigest()
    except Exception:
        return None


class EpochController:
    """Thread-safe monotone epoch tracker with instant cancel events and telemetry."""

    def __init__(self, safety_paused_fn: Optional[Callable[[], bool]] = None) -> None:
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._cancel_event = threading.Event()
        self._last_reason: str = ""
        self._safety_paused_fn = safety_paused_fn
        # Telemetry counters
        self.epoch_aborted_batches: int = 0
        self.epoch_aborted_steps: int = 0
        self.epoch_aborted_servos: int = 0
        self.interruption_misclicks: int = 0
        self.prefetch_hits: int = 0
        self.prefetch_misses: int = 0
        self.prefetch_discarded_stale: int = 0
        self.last_prefetch_status: str = ""
        self.optimistic_allowed: int = 0
        self.optimistic_blocked: int = 0
        self.stage0_skill_hits: int = 0
        self.stage0_highlights: int = 0

    @property
    def current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    def advance(self, reason: str = "new input") -> int:
        """Invalidate the current epoch (setting its cancel event) and start a fresh one."""
        with self._lock:
            old_ev = self._cancel_event
            old_ev.set()
            self._epoch += 1
            self._cancel_event = threading.Event()
            self._last_reason = str(reason or "new input")
            return self._epoch

    def cancel(self, reason: str = "cancelled") -> int:
        """Cancel all in-flight work by setting the active cancel event and advancing epoch."""
        return self.advance(reason=reason)

    def ensure_epoch(self, requested: Optional[int] = None) -> int:
        """Return requested epoch if given, otherwise the current active epoch."""
        if requested is not None:
            return int(requested)
        return self.current_epoch

    def is_stale(self, epoch: int) -> bool:
        """True if `epoch` does not match the current active epoch or was cancelled."""
        with self._lock:
            return int(epoch) != self._epoch or self._cancel_event.is_set()

    def last_reason(self) -> str:
        with self._lock:
            return self._last_reason

    def cancel_checker(self, epoch: Optional[int] = None) -> Callable[[], bool]:
        """Return a fast predicate True when paused OR when `epoch` is stale/cancelled."""
        paused_fn = self._safety_paused_fn
        if epoch is None:
            def _chk_any() -> bool:
                if paused_fn is not None and paused_fn():
                    return True
                with self._lock:
                    return self._cancel_event.is_set()
            return _chk_any

        bound = int(epoch)

        def _chk_bound() -> bool:
            if paused_fn is not None and paused_fn():
                return True
            with self._lock:
                return bound != self._epoch or self._cancel_event.is_set()

        return _chk_bound

    def abort_dict(self, epoch: int, *, kind: str = "batch", detail: str = "") -> dict[str, Any]:
        """Record an epoch abort in telemetry and return a structured abort response."""
        with self._lock:
            cur = self._epoch
            reason = self._last_reason or "superseded by newer epoch"
            if kind == "batch":
                self.epoch_aborted_batches += 1
            elif kind == "servo":
                self.epoch_aborted_servos += 1
            else:
                self.epoch_aborted_steps += 1
        msg = f"epoch {epoch} aborted (active={cur}): {reason}"
        if detail:
            msg = f"{msg} [{detail}]"
        return {
            "ok": False,
            "aborted": True,
            "cancelled": True,
            "epoch_mismatch": True,
            "epoch": int(epoch),
            "current_epoch": cur,
            "reason": reason,
            "error": msg,
        }

    def record_misclick(self) -> None:
        with self._lock:
            self.interruption_misclicks += 1

    def record_prefetch_hit(self, reason: str = "hit") -> None:
        with self._lock:
            self.prefetch_hits += 1
            self.last_prefetch_status = reason

    def record_prefetch_miss(self, stale: bool = False, reason: str = "") -> None:
        with self._lock:
            if stale:
                self.prefetch_discarded_stale += 1
                self.last_prefetch_status = reason or "stale"
            else:
                self.prefetch_misses += 1
                self.last_prefetch_status = reason or "miss"

    def record_optimistic(self, allowed: bool) -> None:
        with self._lock:
            if allowed:
                self.optimistic_allowed += 1
            else:
                self.optimistic_blocked += 1

    def record_stage0(self, kind: str) -> None:
        with self._lock:
            if kind == "skill":
                self.stage0_skill_hits += 1
            elif kind == "highlight":
                self.stage0_highlights += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current_epoch": self._epoch,
                "last_reason": self._last_reason,
                "epoch_aborted_batches": self.epoch_aborted_batches,
                "epoch_aborted_steps": self.epoch_aborted_steps,
                "epoch_aborted_servos": self.epoch_aborted_servos,
                "interruption_misclicks": self.interruption_misclicks,
                "prefetch_hits": self.prefetch_hits,
                "prefetch_misses": self.prefetch_misses,
                "prefetch_discarded_stale": self.prefetch_discarded_stale,
                "last_prefetch_status": self.last_prefetch_status,
                "optimistic_allowed": self.optimistic_allowed,
                "optimistic_blocked": self.optimistic_blocked,
                "stage0_skill_hits": self.stage0_skill_hits,
                "stage0_highlights": self.stage0_highlights,
            }


class PrefetchManager:
    """Strictly read-only background pre-grounding cache tagged with epoch IDs."""

    def __init__(self, epoch_ctrl: EpochController) -> None:
        self._epoch = epoch_ctrl
        self._lock = threading.Lock()
        self._entry: Optional[dict[str, Any]] = None
        self._thread: Optional[threading.Thread] = None

    def start(
        self,
        rt: Any,
        *,
        hint: str = "",
        app_hint: str = "",
        epoch: Optional[int] = None,
        warm_ocr: bool = True,
        warm_atspi: bool = True,
        sync: bool = False,
    ) -> dict[str, Any]:
        """Warm active window, optional AT-SPI snapshot, and OCR cache read-only."""
        target_epoch = self._epoch.ensure_epoch(epoch)

        def _worker() -> dict[str, Any]:
            t0 = time.monotonic()
            if self._epoch.is_stale(target_epoch):
                self._epoch.record_prefetch_miss(stale=True)
                return {"ok": False, "stale": True, "epoch": target_epoch}
            try:
                if hasattr(rt, "_sync_screen_size"):
                    rt._sync_screen_size()
                app_id, win_rect = rt._active_app_and_rect({})
            except Exception:
                app_id, win_rect = "global", None
            if self._epoch.is_stale(target_epoch):
                self._epoch.record_prefetch_miss(stale=True)
                return {"ok": False, "stale": True, "epoch": target_epoch}

            frame_seq = -1
            frame_sig: Optional[str] = None
            ocr_labels = 0
            atspi_nodes = 0
            cached = None
            try:
                cached = rt.capture.get_latest()
                if cached is not None:
                    frame_seq = int(getattr(cached, "seq", -1))
                    frame_sig = compute_frame_sig(cached, win_rect)
            except Exception:
                cached = None

            if warm_atspi and getattr(rt, "atspi", None) is not None and getattr(rt.atspi, "available", False):
                if not self._epoch.is_stale(target_epoch):
                    try:
                        af = str(app_hint or app_id or "").rsplit(".", 1)[-1] or None
                        nodes = rt.atspi.snapshot(app_filter=af, interactive_only=True)
                        atspi_nodes = len(nodes)
                    except Exception:
                        atspi_nodes = 0

            if warm_ocr and cached is not None and not self._epoch.is_stale(target_epoch):
                try:
                    from .grounding import _run_tesseract_cached

                    img = cached.image
                    if win_rect and hasattr(cached, "crop_rgb"):
                        roi = [win_rect["x"], win_rect["y"], win_rect["w"], win_rect["h"]]
                        img = cached.crop_rgb(roi)
                    boxes = _run_tesseract_cached(img, lang="auto", min_conf=55.0, timeout_s=0.8)
                    ocr_labels = len(boxes)
                except Exception:
                    ocr_labels = 0

            if self._epoch.is_stale(target_epoch):
                self._epoch.record_prefetch_miss(stale=True)
                return {"ok": False, "stale": True, "epoch": target_epoch}

            entry = {
                "ok": True,
                "epoch": target_epoch,
                "app_id": app_id,
                "win_rect": win_rect,
                "frame_seq": frame_seq,
                "frame_sig": frame_sig,
                "ocr_labels": ocr_labels,
                "atspi_nodes": atspi_nodes,
                "hint": str(hint or "")[:120],
                "app_hint": str(app_hint or "")[:80],
                "read_only": True,
                "ts": time.monotonic(),
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            with self._lock:
                if not self._epoch.is_stale(target_epoch):
                    self._entry = entry
            return entry

        if sync:
            return _worker()

        th = threading.Thread(target=_worker, name=f"fast-cu-prefetch-e{target_epoch}", daemon=True)
        with self._lock:
            self._thread = th
        th.start()
        return {"ok": True, "started": True, "epoch": target_epoch, "read_only": True}

    def peek(
        self,
        epoch: int,
        *,
        app_id: str = "",
        win_rect: Optional[dict[str, Any]] = None,
        frame_sig: Optional[str] = None,
        max_age_s: float = 15.0,
        count_hit: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Return cached pre-grounding entry only if epoch, app, win_rect, frame_sig, and TTL all match."""
        if self._epoch.is_stale(epoch):
            if count_hit:
                self._epoch.record_prefetch_miss(stale=True, reason="epoch_stale")
            return None
        with self._lock:
            entry = self._entry
        if entry is None:
            if count_hit:
                self._epoch.record_prefetch_miss(stale=False, reason="no_entry")
            return None
        if int(entry.get("epoch", -1)) != int(epoch):
            if count_hit:
                self._epoch.record_prefetch_miss(stale=True, reason="epoch_mismatch")
            return None
        if (time.monotonic() - float(entry.get("ts", 0.0))) > max(0.05, float(max_age_s)):
            if count_hit:
                self._epoch.record_prefetch_miss(stale=False, reason="ttl_expired")
            return None
        if app_id:
            want = app_id.strip().lower()
            got = str(entry.get("app_id", "")).strip().lower()
            if want and got and want not in got and got not in want:
                if count_hit:
                    self._epoch.record_prefetch_miss(stale=False, reason="app_mismatch")
                return None
        if win_rect is not None and entry.get("win_rect") is not None:
            if dict(entry["win_rect"]) != dict(win_rect):
                if count_hit:
                    self._epoch.record_prefetch_miss(stale=True, reason="win_rect_changed")
                return None
        if frame_sig is not None and entry.get("frame_sig") is not None:
            if str(entry["frame_sig"]) != str(frame_sig):
                if count_hit:
                    self._epoch.record_prefetch_miss(stale=True, reason="frame_sig_changed")
                return None
        if count_hit:
            self._epoch.record_prefetch_hit(reason="hit")
        return dict(entry)

    def has_entry(self) -> bool:
        with self._lock:
            return self._entry is not None

    def clear(self) -> None:
        with self._lock:
            self._entry = None


def write_highlight(
    rect: Optional[list[int]],
    *,
    label: str = "",
    ttl_ms: int = 1200,
    highlight_file: Optional[Path] = None,
) -> dict[str, Any]:
    """Write a non-mutating visual highlight hint for the Wayland overlay pill."""
    path = highlight_file or HIGHLIGHT_FILE
    clean_rect = None
    if isinstance(rect, (list, tuple)) and len(rect) == 4:
        clean_rect = [int(v) for v in rect]
    payload = {
        "rect": clean_rect,
        "label": str(label or "")[:80],
        "ttl_ms": max(100, min(10000, int(ttl_ms))),
        "ts": time.time(),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass
    return {"ok": True, "highlighted": True, "rect": clean_rect, "label": payload["label"], "read_only": True}
