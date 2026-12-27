"""User safety & emergency intervention controls for fast-cu.

Checks a lightweight flag file (~/.cache/fast-cu/PAUSE) before every mutating
action and between every step of batches and skills, so the user can always
freeze automation immediately without losing control of their desktop.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from . import settings
from .capture import CACHE_DIR
from .quiet import ignored, quietly

PAUSE_FILE = CACHE_DIR / "PAUSE"
STATUS_FILE = CACHE_DIR / "STATUS.json"
HOLD_S = 3.0  # a hold that nobody renews ends after this long
GHOST_CURSOR_PX = 84  # size of the overlay's click-through pointer picture
_MAX_NOTE_CHARS = 2000
AGENT_KEY_S = 1.0  # a shortcut this soon after a key from the agent may be the agent's
DEFAULT_TAKEOVER_COUNTS = int(os.environ.get("FAST_CU_TAKEOVER_COUNTS", "220"))


class SafetyGuard:
    """Pause switch, and what the user is doing right now, as small files shared by servers, overlay and watchdog."""

    def __init__(self, pause_file: Path | None = None, status_file: Path | None = None) -> None:
        self._pause_file = pause_file or PAUSE_FILE
        self._status_file = status_file or STATUS_FILE
        self.agent_pid: int | None = None  # set by a server; notes go to the server that wrote the status last

    @property
    def pause_file(self) -> Path:
        return self._pause_file

    @property
    def status_file(self) -> Path:
        return self._status_file

    def is_paused(self) -> bool:
        return self._pause_file.exists()

    def write_status(self, action: str, detail: str = "", busy: bool = False) -> None:
        """Atomically write current activity for the desktop overlay pill."""
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "paused": self.is_paused(),
                "action": action,
                "detail": detail[:60],
                "busy": bool(busy),
                "ts": round(time.time(), 2),
                "pid": self.agent_pid or self.read_status().get("pid"),
            }
            tmp = self._status_file.with_name(f"{self._status_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._status_file)
            if self.agent_pid:  # the status is shared, so another server may overwrite it while this one acts
                mine = self._side_file(f"busy-{self.agent_pid}")
                mine.touch() if busy else mine.unlink(missing_ok=True)
        except Exception:
            ignored("write the status")

    def acting(self, pid: int) -> bool:
        """Is this server sending input right now?"""
        return self._side_file(f"busy-{pid}").exists()

    def read_status(self) -> dict:
        if not self._status_file.exists():
            return {"paused": self.is_paused(), "action": "idle", "detail": "", "busy": False, "ts": 0}
        try:
            data = json.loads(self._status_file.read_text(encoding="utf-8"))
            data["paused"] = self.is_paused()
            return data
        except Exception:
            ignored("read the status")
            return {"paused": self.is_paused(), "action": "idle", "detail": "", "busy": False, "ts": 0}

    # Running rules (cu_watch): each server lists its own, so the overlay can show them and stop them all.

    def _side_file(self, suffix: str) -> Path:
        return self._status_file.with_name(f"{self._status_file.stem}-{suffix}")

    def write_rules(self, names: list[str]) -> None:
        try:
            f = self._side_file(f"rules-{os.getpid()}.json")
            if names:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
            else:
                f.unlink(missing_ok=True)
        except OSError:
            pass

    def running_rules(self) -> list[str]:
        """Rules of every live fast-cu server."""
        names: list[str] = []
        for f in self._status_file.parent.glob(f"{self._status_file.stem}-rules-*.json"):
            try:
                os.kill(int(f.stem.rsplit("-", 1)[-1]), 0)
                names += [str(n) for n in json.loads(f.read_text(encoding="utf-8"))]
            except (ProcessLookupError, ValueError):
                f.unlink(missing_ok=True)  # left behind by a killed server, or damaged
            except OSError:
                continue
        return names

    def stop_rules(self) -> None:
        self._side_file("rules-stop").touch()

    def rules_stopped_at(self) -> float:
        try:
            return self._side_file("rules-stop").stat().st_mtime
        except OSError:
            return 0.0

    # The user is busy: with mouse or keyboard (reported by the watchdog) or with a note (reported by the overlay).
    # Both are touched again and again while they last, so a crashed writer cannot block the agent.

    def _fresh(self, suffix: str, seconds: float) -> bool:
        try:
            return abs(time.time() - self._side_file(suffix).stat().st_mtime) < seconds
        except OSError:
            return False

    def _touch(self, suffix: str) -> None:
        try:
            f = self._side_file(suffix)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
        except OSError:
            pass

    def mark_user_active(self) -> None:
        self._touch("user-active")

    def user_active(self) -> bool:
        return self._fresh("user-active", settings.load().quiet_s)

    # Two windows of ours take the keyboard, and each holds the agent on its own.

    def hold(self, on: bool = True, why: str = "note") -> None:
        if on:
            self._touch(f"hold-{why}")
        else:
            self._side_file(f"hold-{why}").unlink(missing_ok=True)

    def holding(self, why: str = "") -> bool:
        return any(self._fresh(f"hold-{w}", HOLD_S) for w in ((why,) if why else ("note", "settings")))

    def user_busy(self) -> str:
        """What the user is doing that the agent has to wait for, or ""."""
        if self.holding("note"):
            return "the user is writing you a note"
        if self.holding("settings"):
            return "the user is changing the fast-cu settings"
        return "the user is using the mouse or keyboard" if self.user_active() else ""

    # Speech (voice.py): only the user may switch on the microphone. Clicks on the bar are
    # refused by the runtime; for the shortcut, servers leave a mark whenever they press a key.

    def mark_agent_key(self) -> None:
        self._touch("agent-key")

    def maybe_agent(self, at: float) -> bool:
        """Could the shortcut at this time have come from the agent?"""
        if self.user_active():  # then the agent stands still
            return False
        try:
            sent = self._side_file("agent-key").stat().st_mtime
        except OSError:
            return False
        return abs(at - sent) < AGENT_KEY_S

    def voice_requested_at(self) -> float:
        try:
            return self._side_file("voice").stat().st_mtime
        except OSError:
            return 0.0

    # Notes from the user to the agent, one file each, removed when the agent gets them.

    def request_note(self) -> None:
        self._touch("note-open")

    def note_requested_at(self) -> float:
        try:
            return self._side_file("note-open").stat().st_mtime
        except OSError:
            return 0.0

    # Pointing (pointing.py): the shortcut leaves a mark, and the server says what lies under the pointer.

    def request_point(self) -> None:
        self._touch("point")

    def point_requested_at(self) -> float:
        try:
            return self._side_file("point").stat().st_mtime
        except OSError:
            return 0.0

    def write_pointed(self, asked: float, name: str) -> None:
        with quietly("tell the bar what the user points at", OSError):
            self._side_file("pointed.json").write_text(json.dumps({"asked": asked, "name": name}, ensure_ascii=False), encoding="utf-8")

    def pointed(self, asked: float) -> str | None:
        """What lies there, "" if it has no name, None if that is not known yet."""
        try:
            told = json.loads(self._side_file("pointed.json").read_text(encoding="utf-8"))
            return str(told["name"]) if told["asked"] >= asked else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def send_note(self, text: str, pid: int | None = None, spoken: bool = False, point: float = 0.0) -> Path | None:
        """Leave a note for the agent that used fast-cu last; None if no agent is running.
        `point` is when the user asked to point at something, 0 if the note is about nothing on the screen."""
        text = text.strip()[:_MAX_NOTE_CHARS]
        pid = pid or self.read_status().get("pid")
        try:
            if not text or not pid:
                return None
            os.kill(int(pid), 0)
            f = self._side_file(f"note-{int(pid)}-{time.time_ns()}.json")
            tmp = f.with_suffix(".tmp")
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
                json.dump({"text": text, "ts": time.time(), "spoken": spoken, "point": point}, out, ensure_ascii=False)
            tmp.replace(f)
        except (OSError, ValueError):
            return None
        return f

    def _note_files(self) -> list[Path]:
        return sorted(self._status_file.parent.glob(f"{self._status_file.stem}-note-{self.agent_pid or os.getpid()}-*.json"))

    def notes_waiting(self) -> bool:
        return bool(self._note_files())

    def take_notes(self) -> list[dict]:
        notes = []
        for f in self._note_files():
            try:
                note = json.loads(f.read_text(encoding="utf-8"))
                notes.append({"text": str(note["text"]), "ago_s": round(max(0.0, time.time() - float(note["ts"])), 1)})
                if note.get("spoken"):
                    notes[-1]["spoken"] = "from speech recognition: a word may be misheard, ask if it makes no sense"
                if note.get("point"):
                    notes[-1]["point"] = float(note["point"])  # rpc.py replaces it by what is there
            except (OSError, ValueError, KeyError, TypeError):
                pass
            f.unlink(missing_ok=True)
        return notes

    def pause(self, reason: str = "paused by user") -> dict:
        self._pause_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._pause_file.with_name(f"{self._pause_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(reason.strip() + "\n", encoding="utf-8")
        tmp.replace(self._pause_file)
        self.write_status("paused", reason, busy=False)
        return {"ok": True, "paused": True, "pause_file": str(self._pause_file), "reason": reason}

    def resume(self) -> dict:
        self._pause_file.unlink(missing_ok=True)
        self.write_status("idle", "", busy=False)
        return {"ok": True, "paused": False, "pause_file": str(self._pause_file)}

    def check(self) -> dict | None:
        """Return an abort dict if paused, else None."""
        if self.is_paused():
            try:
                reason = self._pause_file.read_text(encoding="utf-8").strip() or "paused by user"
            except (OSError, ValueError):
                reason = "paused by user"
            return {
                "ok": False,
                "paused": True,
                "error": f"fast-cu aborted: {reason}",
                "pause_file": str(self._pause_file),
            }
        return None
