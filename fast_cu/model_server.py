"""The local model server (`fast-cu-llama`): started by the first fast-cu server that needs it, stopped by the last one."""

from __future__ import annotations

import fcntl
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import IO
from urllib.parse import urlparse

_LAUNCHER = Path(__file__).resolve().parent.parent / "fast-cu-llama"
_STOP_S = 1.5


def _folder() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    return Path(base) / "fast-cu" if base else Path.home() / ".cache" / "fast-cu"


def _started(pid: int) -> str:
    """When a process started, "" if it has ended. Together with its id this tells it from a later one with the same id."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return ""
    return "" if fields[0] in ("Z", "X") else fields[19]


class ModelServer:
    """One fast-cu server's share in the model server. Shares are file locks, so a server that crashes gives its share back too."""

    def __init__(self) -> None:
        self._share: IO[str] | None = None
        self._note = Path()
        self._child: subprocess.Popen | None = None  # kept, so that it can be reaped

    def start(self) -> None:
        """Start the model server unless one is there. One that somebody else started is used, but never stopped."""
        if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() != "llama" or os.environ.get("FAST_CU_NO_AUTO_LLAMA") == "1":
            return
        if not _LAUNCHER.exists():
            return
        parsed = urlparse(os.environ.get("FAST_CU_VLM_URL", "http://127.0.0.1:11435/v1"))
        host, port = parsed.hostname or "127.0.0.1", parsed.port or 11435
        try:
            folder = _folder()
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._note = folder / f"llama-{port}.pid"
            share = open(folder / f"llama-{port}.lock", "w")  # noqa: SIM115  (the lock lasts as long as the file is open)
            with open(folder / f"llama-{port}.start", "w") as starting:
                fcntl.flock(starting, fcntl.LOCK_EX)  # two servers that start together must not both start a model
                fcntl.flock(share, fcntl.LOCK_SH)
                self._share = share
                if self._running() or _listening(host, port):
                    return
                env = {"FAST_CU_LLAMA_HOST": host, "FAST_CU_LLAMA_PORT": str(port), **os.environ}
                # Its own session: closing the terminal of this server must not end the model for the others.
                self._child = subprocess.Popen(
                    [str(_LAUNCHER)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
                self._note.write_text(f"{self._child.pid} {_started(self._child.pid)}")
        except OSError:
            pass  # cu_status says that there is no model

    def stop(self) -> None:
        """Give the share back, and stop the model server if nobody else has one."""
        if self._share is None:
            return
        share, self._share = self._share, None
        with share:
            try:
                fcntl.flock(share, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return  # still in use
            if pid := self._running():
                self._end(pid)
            self._note.unlink(missing_ok=True)

    def _running(self) -> int:
        """Process id of the model server that a fast-cu server started, 0 if there is none."""
        try:
            pid, started = self._note.read_text().split()
            return int(pid) if _started(int(pid)) == started else 0
        except (OSError, ValueError):
            return 0

    def _end(self, pid: int) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except OSError:
                return
            until = time.monotonic() + _STOP_S
            while time.monotonic() < until:
                if self._child is not None:
                    self._child.poll()
                if not self._running():
                    return
                time.sleep(0.02)


def _listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return True
    except OSError:
        return False
