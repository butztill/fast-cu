"""Errors that must not stop the work, but should not vanish either.

Many things fast-cu asks may fail at any time and are optional: a window that has just closed, a program that does not
answer, a missing library. Then the code goes on without the answer. FAST_CU_DEBUG=1 writes each of these errors to
stderr, where MCP clients keep the log of a server.
"""

from __future__ import annotations

import logging
import os
from types import TracebackType

log = logging.getLogger("fast_cu")


def debugging() -> bool:
    return os.environ.get("FAST_CU_DEBUG", "") not in ("", "0")


def setup_logging() -> None:
    """For the programs of fast-cu, not for those that import it."""
    if debugging():
        logging.basicConfig(format="%(asctime)s %(name)s: %(message)s")
        log.setLevel(logging.DEBUG)


def ignored(what: str) -> None:
    """Note the exception that is being handled. `what` names what did not work."""
    log.debug("ignored: could not %s", what, exc_info=True)


class quietly:
    """Reads like contextlib.suppress: `with quietly("read the title"):` goes on after the block if it raises one of `errors` (default: any Exception)."""

    def __init__(self, what: str, *errors: type[Exception]) -> None:
        self._what = what
        self._errors = errors or (Exception,)

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None) -> bool:
        if kind is None or not issubclass(kind, self._errors):
            return False
        log.debug("ignored: could not %s", self._what, exc_info=(kind, exc, trace) if exc is not None else None)
        return True
