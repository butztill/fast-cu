"""Commands that the bar runs without the agent."""

from __future__ import annotations

import unittest
from pathlib import Path

from fast_cu.quick_commands import Program, understand

_FOLDERS = {"downloads": Path("/home/u/Downloads"), "bilder": Path("/home/u/Bilder"), "home": Path("/home/u")}
_PROGRAMS = [
    Program("Dolphin", "org.kde.dolphin.desktop"),
    Program("Firefox Web Browser", "firefox.desktop"),
    Program("Notes", "a.notes.desktop"),
    Program("Notes", "b.notes.desktop"),
    Program("Rechner", "org.kde.kcalc.desktop"),
    Program("KCalc", "org.kde.kcalc.desktop"),
    Program("Download", "org.x.fetch.desktop"),
]


def _opens(text: str) -> str | None:
    command = understand(text, lambda: _FOLDERS, lambda: _PROGRAMS)
    return command and (command.uri or command.program)


class TestQuickCommands(unittest.TestCase):
    def test_opens_folders_programs_and_addresses(self):
        for text, expected in {
            "open Downloads": "file:///home/u/Downloads",
            "Öffne bitte den Ordner Downloads.": "file:///home/u/Downloads",
            "O\u0308ffne Downloads": "file:///home/u/Downloads",  # ö as two characters
            "Kannst du bitte meinen Download-Ordner öffnen?": "file:///home/u/Downloads",
            "Can you open the downloads folder please?": "file:///home/u/Downloads",
            "mach mal die Bilder auf": "file:///home/u/Bilder",
            "öffne den Papierkorb": "trash:///",
            "start Firefox": "firefox.desktop",
            "Dolphin starten": "org.kde.dolphin.desktop",
            "open the Firefox web browser": "firefox.desktop",
            "Öffne den Rechner": "org.kde.kcalc.desktop",
            "open KCalc": "org.kde.kcalc.desktop",
            "open github.com/butztill": "https://github.com/butztill",
            "öffne www.example.museum": "https://www.example.museum",
            "open YouTube.": "https://www.youtube.com/",
        }.items():
            with self.subTest(text):
                self.assertEqual(_opens(text), expected)

    def test_everything_else_is_for_the_agent(self):
        for text in (
            "",
            "open",
            "Downloads",
            "open Downloads and delete everything",
            "öffne Downloads und sortiere sie",
            "don't open Downloads",
            "open Notes",  # two programs
            "open the file menu",
            "open readme.md",
            "start the downloads",
            "open Documents",  # no such folder here
            "open Dolphin folder",
            "open file:///etc/passwd",
            "open javascript:alert(1)",
        ):
            with self.subTest(text):
                self.assertIsNone(_opens(text))
