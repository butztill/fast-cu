"""User-owned limits the agent cannot switch off: app allow/block list and confirmation of risky input.

Read once at server start from ~/.config/fast-cu/policy.toml (or $FAST_CU_POLICY). No file means the
defaults below; a broken file refuses all input instead of silently falling back.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

from .capture import CACHE_DIR

# Set while a dialog is open, so a second fast-cu instance cannot click "Allow" for this one.
CONFIRM_LOCK = CACHE_DIR / "CONFIRM"

_ENTER = {"enter", "return", "kp_enter", "kpenter"}
_DEFAULT_BLOCK = ["keepassxc", "keepass", "bitwarden", "1password", "kwalletmanager", "ksshaskpass", "polkit"]
_DEFAULT_CONFIRM = [
    "konsole", "yakuake", "kitty", "alacritty", "foot", "wezterm", "ghostty", "terminal",
    "thunderbird", "kmail", "discord", "equibop", "vesktop", "telegram", "signal", "slack", "element", "whatsapp",
]
_RISKY_TEXT = (
    r"delete|remove|erase|trash|send|submit|publish|post|pay|buy|purchase|place\s+order|checkout|transfer|uninstall|"
    r"l[öo]sch\w*|entfern\w*|send(?:e|en|et)|abschick\w*|ver[öo]ffentlich\w*|bezahl\w*|zahlung\w*|kauf\w*|"
    r"bestell\w*|[üu]berweis\w*|deinstallier\w*|formatier\w*"
)


class Denied(BaseException):
    """Input refused by policy or by the user. BaseException so broad `except Exception` cannot swallow it."""


@dataclass
class Policy:
    allow_apps: list[str] = field(default_factory=list)  # empty = every app that is not blocked
    block_apps: list[str] = field(default_factory=lambda: list(_DEFAULT_BLOCK))
    allow_unguarded: bool = False
    confirm: bool = True
    confirm_apps: list[str] = field(default_factory=lambda: list(_DEFAULT_CONFIRM))
    confirm_words: list[str] = field(default_factory=list)  # extra words, on top of the built-in ones
    confirm_timeout_s: int = 60
    error: str = ""
    path: str = ""

    @staticmethod
    def default_path() -> Path:
        return Path(os.environ.get("FAST_CU_POLICY") or Path.home() / ".config" / "fast-cu" / "policy.toml")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Policy":
        path = path or cls.default_path()
        if not path.exists():
            return cls()
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            types = {f.name: type(getattr(cls(), f.name)) for f in fields(cls) if f.name not in ("error", "path")}
            for key, value in data.items():
                if key not in types or type(value) is not types[key]:
                    raise ValueError(f"unknown key or wrong type: {key}")
                if isinstance(value, list) and not all(isinstance(v, str) and v.strip() for v in value):
                    raise ValueError(f"{key} must be a list of non-empty strings")
            return cls(**data, path=str(path))
        except Exception as exc:
            return cls(error=f"{path}: {exc}", path=str(path))

    def blocked(self, app_id: str) -> Optional[str]:
        """Why input into this app is refused, or None."""
        if self.error:
            return f"policy file is broken, all input refused ({self.error})"
        app = app_id.lower()
        if hit := next((b for b in self.block_apps if b.lower() in app), None):
            return f"'{app_id}' is blocked by policy (block_apps: {hit})"
        if self.allow_apps and not any(a.lower() in app for a in self.allow_apps if app):
            return f"'{app_id or 'unknown window'}' is not in policy allow_apps"
        return None

    def confirm_app(self, app_id: str) -> bool:
        return any(a.lower() in app_id.lower() for a in self.confirm_apps)

    def key_risk(self, combo: str, app_id: str) -> Optional[str]:
        parts = {p.strip().lower() for p in combo.split("+")}
        if parts & _ENTER and ("ctrl" in parts or self.confirm_app(app_id)):
            return f"press {combo}"
        if "shift" in parts and parts & {"delete", "del"}:
            return f"press {combo} (permanent delete)"
        return None

    def text_risk(self, text: str) -> Optional[str]:
        words = "|".join([_RISKY_TEXT, *(re.escape(w) for w in self.confirm_words)])
        m = re.search(rf"\b({words})\b", text, re.IGNORECASE)
        return f"click on '{m.group(0)}'" if m else None


def ask_user(message: str, timeout_s: int) -> bool:
    """Modal yes/no dialog, "Deny" preselected. No dialog tool, timeout or any error means no."""
    zenity = shutil.which("zenity")
    if not zenity:
        return False
    try:
        return subprocess.run(
            [zenity, "--question", "--default-cancel", "--no-markup", "--title=fast-cu", "--width=420",
             "--ok-label=Allow", "--cancel-label=Deny", f"--timeout={int(timeout_s)}", f"--text={message}"],
            capture_output=True, timeout=timeout_s + 5, check=False,
        ).returncode == 0
    except Exception:
        return False


def confirm_pending_elsewhere() -> bool:
    try:
        pid = int(CONFIRM_LOCK.read_text())
        if pid == os.getpid():
            return False
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False
