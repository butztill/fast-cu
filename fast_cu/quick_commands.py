"""Clear commands such as "open Downloads" in the message field of the bar run at once, without the agent.

Only whole messages of the form "open ..." count, and only for a folder of the user, an installed program or a web
address. Everything else is a message to the agent, also if it merely starts like that ("open Downloads and sort them").
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .quiet import ignored, quietly

_POLITE = r"(?:(?:bitte|please|mal|mir|kurz)\s+)*"
_ASK = r"(?:(?:kannst|könntest)\s+du\s+|(?:can|could|would)\s+you\s+)?"
_END = r"(?:\s+(?:bitte|please))?"
_OPEN = [  # `only` marks the verbs that fit programs alone: "start the download" is not about the folder
    re.compile(rf"{_POLITE}{_ASK}{_POLITE}(?:(?P<only>launch|start|starte)|open(?:\s+up)?|öffne)\s+{_POLITE}(?P<what>.+?){_END}"),
    re.compile(rf"{_POLITE}{_ASK}{_POLITE}(?P<what>.+?)\s+(?:(?P<only>starten)|öffnen){_END}"),
    re.compile(rf"{_POLITE}mache?\s+{_POLITE}(?P<what>.+?)\s+auf{_END}"),
]
_ARTICLE = re.compile(r"(?:den|die|das|meinen|meine|mein|the|my)\s+")
_FOLDER_WORD = r"(?:ordner|verzeichnis|folder|directory)"
_PROGRAM_WORD = r"(?:programm|anwendung|app|application|program)"
_ADDRESS = re.compile(r"(?:https?://)?(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?P<end>[a-z]{2,})(?::\d+)?(?:/\S*)?")
_ENDINGS = {"com", "org", "net", "de", "at", "ch", "eu", "io", "dev", "tv", "info"}  # "readme.md" is a file, although .md exists
_SITES = {
    "youtube": "https://www.youtube.com/",
    "github": "https://github.com/",
    "gmail": "https://mail.google.com/",
    "google maps": "https://www.google.com/maps",
    "wikipedia": "https://www.wikipedia.org/",
    "reddit": "https://www.reddit.com/",
}
_FOLDERS = {  # names of GLib.UserDirectory
    "DOWNLOAD": ("downloads",),
    "DOCUMENTS": ("dokumente", "documents"),
    "PICTURES": ("bilder", "pictures"),
    "MUSIC": ("musik", "music"),
    "VIDEOS": ("videos",),
    "DESKTOP": ("schreibtisch", "desktop", "arbeitsfläche"),
}
_HOME = ("home", "persönlicher ordner", "persönlichen ordner")
_TRASH = ("papierkorb", "trash")


@dataclass(frozen=True)
class Command:
    """One thing to open: an address, or a program by the name of its .desktop file."""

    name: str
    uri: str = ""
    program: str = ""


@dataclass(frozen=True)
class Program:
    name: str
    desktop_id: str  # "org.kde.dolphin.desktop"


def understand(text: str, folders: Callable[[], dict[str, Path]], programs: Callable[[], list[Program]]) -> Command | None:
    """The command that the whole text is, None if it is a message to the agent or not clear."""
    said = " ".join(unicodedata.normalize("NFC", text).split()).rstrip(" .!?").lower()
    found = next((m for pattern in _OPEN if (m := pattern.fullmatch(said))), None)
    if found is None:
        return None
    what = _ARTICLE.sub("", found["what"], count=1) if _ARTICLE.match(found["what"]) else found["what"]
    if found.groupdict().get("only"):
        return _program(_without(_PROGRAM_WORD, what)[0], programs())
    if (name := _without(_FOLDER_WORD, what))[1]:
        return _folder(name[0], folders()) or _folder(f"{name[0]}s", folders())
    if (name := _without(_PROGRAM_WORD, what))[1]:
        return _program(name[0], programs())
    return _folder(what, folders()) or _program(what, programs()) or _site(what)


def _without(word: str, what: str) -> tuple[str, bool]:
    """ "downloads-ordner" and "ordner downloads" as ("downloads", True)."""
    short = re.sub(rf"^{word}\s+|[\s-]+{word}$", "", what, count=1)
    return short, short != what


def _folder(name: str, folders: dict[str, Path]) -> Command | None:
    if name in _TRASH:
        return Command("Papierkorb", uri="trash:///")
    path = folders.get(name)
    return Command(path.name, uri=path.as_uri()) if path is not None else None


def _program(name: str, programs: list[Program]) -> Command | None:
    """By its full name or the last part of its id. Two different ones with that name are not clear."""
    ids = {p.desktop_id: p.name for p in programs if name in (p.name.lower(), _short_id(p.desktop_id))}
    return Command(next(iter(ids.values())), program=next(iter(ids))) if len(ids) == 1 else None


def _short_id(desktop_id: str) -> str:
    return desktop_id.removesuffix(".desktop").rsplit(".", 1)[-1].lower()


def _site(what: str) -> Command | None:
    if what in _SITES:
        return Command(_SITES[what].split("/")[2].removeprefix("www."), uri=_SITES[what])
    address = _ADDRESS.fullmatch(what)
    if address is None or not (address["end"] in _ENDINGS or what.startswith(("http://", "https://", "www."))):
        return None
    return Command(what, uri=what if "://" in what else f"https://{what}")


# --- this desktop, only for the bar ---


def user_folders() -> dict[str, Path]:
    """The folders of the user by what they are called in German, in English and on the disk."""
    from gi.repository import GLib

    home = Path.home()
    folders = dict.fromkeys(_HOME, home)
    for kind, names in _FOLDERS.items():
        path = GLib.get_user_special_dir(getattr(GLib.UserDirectory, f"DIRECTORY_{kind}"))
        if path and Path(path) != home and Path(path).is_dir():
            folders.update(dict.fromkeys((*names, Path(path).name.lower()), Path(path)))
    return folders


def installed_programs() -> list[Program]:
    from gi.repository import Gio

    return [
        Program(name, str(a.get_id()))
        for a in Gio.AppInfo.get_all()
        if a.should_show() and a.get_id()
        for name in {a.get_name(), a.get_display_name()}
    ]


def run(command: Command, context: Any, failed: Callable[[], None]) -> None:
    """Open it like the start menu does. `context` is a Gio.AppLaunchContext; `failed` is called if that did not work."""
    from gi.repository import Gio

    for name in os.environ:  # these are for fast-cu, and PYTHONPATH would break programs written in Python
        if name == "PYTHONPATH" or name.startswith("FAST_CU_"):
            context.unsetenv(name)

    def done(finish: Callable[[Any], bool], result: Any) -> None:
        ok = False
        with quietly("open what the user asked for"):
            ok = finish(result)
        if not ok:
            failed()

    try:
        if command.uri:
            Gio.AppInfo.launch_default_for_uri_async(
                command.uri, context, None, lambda _source, result: done(Gio.AppInfo.launch_default_for_uri_finish, result)
            )
            return
        program = next(a for a in Gio.AppInfo.get_all() if a.get_id() == command.program)
        program.launch_uris_async([], context, None, lambda source, result: done(source.launch_uris_finish, result))
    except Exception:
        ignored("open what the user asked for")
        failed()
