"""User-owned limits the agent cannot switch off: app allow/block list and confirmation of risky input.

Read once at server start from ~/.config/fast-cu/policy.toml (or $FAST_CU_POLICY). No file means the
defaults below; a broken file refuses all input instead of silently falling back. What the user picks per app
in the settings window (settings.py) wins over these lists and applies at once.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from . import settings
from .capture import CACHE_DIR
from .input_ctrl import KEY_ALIASES, split_combo
from .quiet import ignored

# Set while a dialog is open, so a second fast-cu instance cannot click "Allow" for this one.
CONFIRM_LOCK = CACHE_DIR / "CONFIRM"

_ENTER = {"KEY_ENTER", "KEY_KPENTER"}
_CTRL = {"KEY_LEFTCTRL", "KEY_RIGHTCTRL"}
_SHIFT = {"KEY_LEFTSHIFT", "KEY_RIGHTSHIFT"}
_DELETE = {"KEY_DELETE", "KEY_KPDOT"}  # shift turns the keypad dot into Delete
MODIFIERS = _CTRL | _SHIFT
_BROWSERS = [
    "firefox",
    "librewolf",
    "waterfox",
    "floorp",
    "zen",
    "torbrowser",
    "chrom",
    "brave",
    "vivaldi",
    "opera",
    "edge",
    "falkon",
    "konqueror",
    "epiphany",
]
# Chat sites send on Enter without showing a "Send" text; matched against the window title.
_WEB_CHAT = r"whatsapp|telegram|discord|slack|messenger|microsoft\s+teams"
_DEFAULT_BLOCK = ["keepassxc", "keepass", "bitwarden", "1password", "kwalletmanager", "ksshaskpass", "polkit"]
_DEFAULT_CONFIRM = [
    "konsole",
    "yakuake",
    "kitty",
    "alacritty",
    "foot",
    "wezterm",
    "ghostty",
    "terminal",
    "thunderbird",
    "kmail",
    "discord",
    "equibop",
    "vesktop",
    "telegram",
    "signal",
    "slack",
    "element",
    "whatsapp",
]
_RISKY_BUTTON = (
    r"delete|erase|send|submit|publish|post|pay|buy|purchase(?!\s+order)|place\s+(?:your\s+|the\s+)?order|order\s+now|"
    r"(?:complete|confirm)\s+(?:your\s+|the\s+)?(?:order|purchase|booking)|book\s+now|transfer|uninstall|"
    r"l[öo]sch\w*|send(?:e|en|et)|absende\w*|abschick\w*|ver[öo]ffentlich\w*|bezahl\w*|zahlung\w*|kauf\w*|"
    r"bestell(?:en|ung\s+\w+)|(?:jetzt|verbindlich)\s+buchen|[üu]berweis\w*|deinstallier\w*|formatier\w*"
)
# Risky to click, but as text elsewhere on a page (cart, mail folder list) it says nothing about Enter.
_RISKY_TEXT = _RISKY_BUTTON + r"|remove|trash|checkout|entfern\w*|bestell\w*"
# Harmless enough for Enter, but a second one, or one in the wrong row, is hard to take back.
_ONE_ROW_ONLY = r"shar(?:e|ing)|restore|teilen|freigeben|wiederherstell\w*"
_BUTTON_MAX_WORDS = 4


def is_risky(text: str) -> bool:
    """True for words on buttons that delete, send, share, buy and the like."""
    return re.search(rf"\b(?:{_RISKY_TEXT}|{_ONE_ROW_ONLY})\b", text, re.IGNORECASE) is not None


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
    apps: dict[str, str] = field(default_factory=dict)  # from the settings window: exact name -> settings.LEVELS
    settings_error: str = ""

    @staticmethod
    def default_path() -> Path:
        return Path(os.environ.get("FAST_CU_POLICY") or Path.home() / ".config" / "fast-cu" / "policy.toml")

    @classmethod
    def load(cls, path: Path | None = None) -> Policy:
        path = path or cls.default_path()
        if not path.exists():
            return cls()
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            types = {f.name: type(getattr(cls(), f.name)) for f in fields(cls) if f.name not in ("error", "path", "apps", "settings_error")}
            for key, value in data.items():
                if key not in types or type(value) is not types[key]:
                    raise ValueError(f"unknown key or wrong type: {key}")
                if isinstance(value, list) and not all(isinstance(v, str) and v.strip() for v in value):
                    raise ValueError(f"{key} must be a list of non-empty strings")
            return cls(**data, path=str(path))
        except Exception as exc:
            return cls(error=f"{path}: {exc}", path=str(path))

    def refresh(self) -> None:
        """Take over what the user changed in the settings window meanwhile."""
        current = settings.load()
        self.apps, self.settings_error = current.apps, current.error

    def broken(self) -> str | None:
        """Why all input is refused, or None."""
        if self.error:
            return f"policy file is broken, all input refused ({self.error})"
        return f"all input refused: {self.settings_error}" if self.settings_error else None

    def _chosen(self, app_id: str, desktop: str = "") -> str | None:
        return self.apps.get(app_id.lower()) or self.apps.get(desktop.lower())

    def blocked(self, app_id: str, desktop: str = "") -> str | None:
        """Why input into this app is refused, or None. `desktop` is the name of its .desktop file, if known."""
        if why := self.broken():
            return why
        app = app_id.lower()
        if chosen := self._chosen(app_id, desktop):
            return (
                f"the user set '{app_id or desktop}' to never touch; only they can change that, in the fast-cu settings"
                if chosen == settings.NEVER
                else None
            )
        if hit := next((b for b in self.block_apps if b.lower() in app), None):
            return f"'{app_id}' is blocked by policy (block_apps: {hit})"
        if self.allow_apps and not any(a.lower() in app for a in self.allow_apps if app):
            return f"'{app_id or 'unknown window'}' is not in policy allow_apps"
        return None

    def asks(self, app_id: str, desktop: str = "") -> bool:
        """Is there any confirmation in this app?"""
        chosen = self._chosen(app_id, desktop)
        return chosen == settings.ASK or (self.confirm and chosen != settings.FREE)

    def confirm_app(self, app_id: str, desktop: str = "") -> bool:
        """Does every Enter in this app need a yes?"""
        return self._chosen(app_id, desktop) == settings.ASK or any(a.lower() in app_id.lower() for a in self.confirm_apps)

    def standard(self, app_id: str) -> str:
        """What applies to an app the user has not set: "never", "ask" (every Enter), "" (only risky steps) or "free"."""
        bare = replace(self, apps={}, settings_error="")
        if bare.blocked(app_id):
            return settings.NEVER
        if not self.confirm:
            return settings.FREE
        return settings.ASK if bare.confirm_app(app_id) else ""

    def key_risk(self, combo: str, app_id: str, held: Iterable[str] = (), desktop: str = "") -> str | None:
        """Judge the keys that are really pressed: "control", "leftctrl" and a ctrl held by key_down are all ctrl."""
        keys = key_names(combo) | set(held)
        if is_enter(combo) and (keys & _CTRL or self.confirm_app(app_id, desktop)):
            return f"press {combo}" + (" with ctrl held" if keys & _CTRL and not key_names(combo) & _CTRL else "")
        if keys & _SHIFT and key_names(combo) & _DELETE:
            return f"press shift+{split_combo(combo)[-1]} (permanent delete)"
        return None

    def _search(self, words: str, text: str) -> re.Match | None:
        words = "|".join([words, *(re.escape(w) for w in self.confirm_words)])
        return re.search(rf"\b({words})\b", text, re.IGNORECASE)

    def text_risk(self, text: str) -> str | None:
        m = self._search(_RISKY_TEXT, text)
        return f"click on '{m.group(0)}'" if m else None

    def page_risk(self, phrases: list[str], caption: str = "") -> str | None:
        """Why Enter on this web page needs a yes. Enter fires a form's default button, so look for risky ones."""
        if m := re.search(rf"\b({_WEB_CHAT})\b", caption, re.IGNORECASE):
            return f"press Enter in a chat ({m.group(0)})"
        if not phrases:
            return "press Enter on a page that could not be read"
        # a button is a few words standing alone; running text and headlines that mention "delete" are longer
        hit = next((p for p in phrases if len(re.findall(r"\w+", p)) <= _BUTTON_MAX_WORDS and self._search(_RISKY_BUTTON, p)), None)
        return f"press Enter on a page with '{hit}'" if hit else None


def key_names(combo: str) -> set[str]:
    return {KEY_ALIASES.get(p, f"KEY_{p.upper()}") for p in split_combo(combo)}


def is_enter(combo: str) -> bool:
    return bool(key_names(combo) & _ENTER)


def is_browser(app_id: str) -> bool:
    return any(b in app_id.lower() for b in _BROWSERS)


def ask_user(message: str, timeout_s: int) -> bool:
    """Modal yes/no dialog, "Deny" preselected. No dialog tool, timeout or any error means no."""
    zenity = shutil.which("zenity")
    if not zenity:
        return False
    try:
        return (
            subprocess.run(
                [
                    zenity,
                    "--question",
                    "--default-cancel",
                    "--no-markup",
                    "--title=fast-cu",
                    "--width=420",
                    "--ok-label=Allow",
                    "--cancel-label=Deny",
                    f"--timeout={int(timeout_s)}",
                    f"--text={message}",
                ],
                capture_output=True,
                timeout=timeout_s + 5,
                check=False,
            ).returncode
            == 0
        )
    except Exception:
        ignored("ask the user with zenity")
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
