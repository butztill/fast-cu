"""What the user sets in the settings window: a permission per app, and how long the agent waits for them.

Lies next to policy.toml, but takes effect at once: every reader looks at the file's date first. The file is signed
with a key that only the settings window uses. An agent that edits it with a shell or a text editor gets all its
input refused until the user has looked, instead of new permissions. (One that sets out to forge the signature can,
like any program running as the user.)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

NEVER, ASK, FREE = "never", "ask", "free"
LEVELS = (NEVER, ASK, FREE)
QUIET_S = 3.0
QUIET_RANGE = (1.0, 30.0)
_TAMPERED = "the settings were changed outside the settings window; the user has to open it from the fast-cu bar"


@dataclass
class Settings:
    apps: dict[str, str] = field(default_factory=dict)  # app_id or desktop file name, lower case -> level
    quiet_s: float = QUIET_S  # the user counts as active until mouse and keyboard were quiet this long
    controls: bool = False  # ask programs for their buttons and switches, see accessibility.py
    error: str = ""


def path() -> Path:
    return Path(os.environ.get("FAST_CU_SETTINGS") or Path.home() / ".config" / "fast-cu" / "settings.json")


def _key_path() -> Path:
    return path().with_suffix(".key")


def _sign(data: dict, key: bytes) -> str:
    return hmac.new(key, json.dumps(data, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def _stamp() -> tuple:
    out: list[tuple] = []
    for p in (path(), _key_path()):
        try:
            st = p.stat()
            out.append((str(p), st.st_ino, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            out.append((str(p), None))
        except OSError as exc:
            out.append((str(p), exc.errno))
    return tuple(out)


_cache: tuple[tuple, Settings] | None = None


def load() -> Settings:
    """The current settings; cheap enough to call before every input."""
    global _cache
    stamp = _stamp()
    if _cache is None or _cache[0] != stamp:
        _cache = (stamp, _read())
    return _cache[1]


def _read() -> Settings:
    if not path().exists() and not _key_path().exists():
        return Settings()
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
        signature = data.pop("signature")
        if not hmac.compare_digest(signature, _sign(data, _key_path().read_bytes())):
            return Settings(error=_TAMPERED)
        apps = {str(k).lower(): v for k, v in data["apps"].items()}
        if not all(k and v in LEVELS for k, v in apps.items()):
            raise ValueError("unknown permission")
        return Settings(apps, min(QUIET_RANGE[1], max(QUIET_RANGE[0], float(data["quiet_s"]))), data.get("controls") is True)
    except FileNotFoundError:
        return Settings(error=_TAMPERED)  # one of the two files was deleted
    except Exception as exc:
        return Settings(error=f"{_TAMPERED} ({path()}: {exc})")


def _write(p: Path, content: bytes) -> None:
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(content)
    tmp.replace(p)


def save(settings: Settings) -> None:
    """Only the settings window calls this."""
    path().parent.mkdir(parents=True, exist_ok=True)
    try:
        key = _key_path().read_bytes()
    except FileNotFoundError:
        key = b""
    if len(key) < 32:
        key = secrets.token_bytes(32)
        _write(_key_path(), key)
    data = {"apps": settings.apps, "quiet_s": settings.quiet_s, "controls": settings.controls}
    _write(path(), json.dumps({**data, "signature": _sign(data, key)}, indent=2, ensure_ascii=False).encode())
