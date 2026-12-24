"""Shortcuts press the key that carries the character on the user's layout."""

import ctypes
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from evdev import ecodes as e

from fast_cu import keymap
from fast_cu.input_ctrl import UInputController, split_combo
from fast_cu.policy import key_names


def xkb_text(layouts: str) -> bytes:
    """The keymap a compositor would send for these layouts."""

    class Names(ctypes.Structure):
        _fields_ = [(n, ctypes.c_char_p) for n in ("rules", "model", "layout", "variant", "options")]

    xkb = ctypes.CDLL("libxkbcommon.so.0")
    for name in ("xkb_context_new", "xkb_keymap_new_from_names", "xkb_keymap_get_as_string"):
        getattr(xkb, name).restype = ctypes.c_void_p
    context = ctypes.c_void_p(xkb.xkb_context_new(0))
    km = xkb.xkb_keymap_new_from_names(context, ctypes.byref(Names(b"evdev", b"pc105", layouts.encode(), b"", b"")), 0)
    if not km:
        raise OSError("no xkb data")
    return ctypes.string_at(xkb.xkb_keymap_get_as_string(ctypes.c_void_p(km), 1)) + b"\0"


def on_layout(layouts: str, active: int = 0):
    try:
        text = xkb_text(layouts)
    except OSError as exc:
        raise unittest.SkipTest(f"libxkbcommon or its data is missing: {exc}") from exc
    return patch.multiple(
        keymap, _read_keymap=lambda: text, _active_layout=lambda: active, _expires=0.0, _keymap=b"", _layouts=[], _active=0
    )


class Shortcuts(unittest.TestCase):
    def codes(self, combo: str) -> list[int]:
        ctrl = UInputController()
        ctrl._ecodes = e
        codes, error = ctrl._resolve_combo_codes(combo)
        self.assertIsNone(error)
        return codes

    def test_german(self):
        with on_layout("de"):
            for combo, codes in {
                "ctrl+plus": [e.KEY_LEFTCTRL, e.KEY_RIGHTBRACE],
                "ctrl++": [e.KEY_LEFTCTRL, e.KEY_RIGHTBRACE],
                "ctrl+minus": [e.KEY_LEFTCTRL, e.KEY_SLASH],
                "ctrl+-": [e.KEY_LEFTCTRL, e.KEY_SLASH],
                "ctrl+z": [e.KEY_LEFTCTRL, e.KEY_Y],
                "ctrl+shift+Z": [e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT, e.KEY_Y],
                "ctrl+y": [e.KEY_LEFTCTRL, e.KEY_Z],
                "ctrl+0": [e.KEY_LEFTCTRL, e.KEY_0],
                "ctrl+/": [e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT, e.KEY_7],
                "ctrl+shift+/": [e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT, e.KEY_7],
                "ctrl+[": [e.KEY_LEFTCTRL, e.KEY_RIGHTALT, e.KEY_8],
                "ö": [e.KEY_SEMICOLON],
                "ctrl+kpplus": [e.KEY_LEFTCTRL, e.KEY_KPPLUS],
                "alt+F4": [e.KEY_LEFTALT, e.KEY_F4],
            }.items():
                with self.subTest(combo):
                    self.assertEqual(self.codes(combo), codes)

    def test_us_and_french(self):
        with on_layout("us"):
            self.assertEqual(self.codes("ctrl+plus"), [e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT, e.KEY_EQUAL])
            self.assertEqual(self.codes("ctrl+z"), [e.KEY_LEFTCTRL, e.KEY_Z])
        with on_layout("fr"):
            self.assertEqual(self.codes("ctrl+a"), [e.KEY_LEFTCTRL, e.KEY_Q])
            self.assertEqual(self.codes("ctrl+1"), [e.KEY_LEFTCTRL, e.KEY_1], "a shifted digit must not become ctrl+shift+1")

    def test_active_layout_of_several(self):
        with on_layout("de,us", active=1):
            self.assertEqual(self.codes("ctrl+z"), [e.KEY_LEFTCTRL, e.KEY_Z])

    def test_layout_without_latin_letters(self):
        with on_layout("ru"):
            self.assertEqual(self.codes("ctrl+c"), [e.KEY_LEFTCTRL, e.KEY_C])

    def test_unreadable_layout(self):
        with patch.multiple(keymap, _read_keymap=lambda: 1 / 0, _expires=0.0, _keymap=b"", _layouts=[]):
            self.assertEqual(self.codes("ctrl+plus"), [e.KEY_LEFTCTRL, e.KEY_KPPLUS], "the keypad is the same everywhere")
            self.assertEqual(self.codes("ctrl+a"), [e.KEY_LEFTCTRL, e.KEY_A])

    def test_plus_sign_in_a_combo(self):
        self.assertEqual(split_combo("Ctrl++"), ["ctrl", "+"])
        self.assertEqual(split_combo("+"), ["+"])
        self.assertEqual(split_combo("ctrl + a"), ["ctrl", "a"])
        self.assertEqual(split_combo("ctrl+"), ["ctrl"])
        self.assertEqual(key_names("ctrl+enter"), {"KEY_LEFTCTRL", "KEY_ENTER"})


class ReadFromCompositor(unittest.TestCase):
    """A stand-in compositor that offers one seat."""

    def serve(self, capabilities: int, text: bytes) -> str:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        server = socket.socket(socket.AF_UNIX)
        self.addCleanup(server.close)
        server.bind(f"{folder.name}/wayland-9")
        server.listen()

        def message(obj: int, opcode: int, body: bytes) -> bytes:
            return struct.pack("=IHH", obj, opcode, 8 + len(body)) + body

        def run():
            client, _ = server.accept()
            with client, tempfile.TemporaryFile() as file:
                file.write(text)
                file.flush()
                client.recv(4096)
                other = message(2, 0, struct.pack("=II8sI", 1, 7, b"wl_shm\0\0", 1))
                offer = message(2, 0, struct.pack("=II8sI", 5, 8, b"wl_seat\0", 9))
                client.sendall(other + offer[:9])  # a message may arrive in pieces
                time.sleep(0.01)
                client.sendall(offer[9:])
                self.bound = client.recv(4096)
                client.sendall(message(3, 0, struct.pack("=I", capabilities)))
                self.asked = client.recv(4096)
                if self.asked:
                    socket.send_fds(client, [message(4, 0, struct.pack("=II", 1, len(text)))], [file.fileno()])
                    client.recv(4096)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        return folder.name

    def test_keymap(self):
        with patch.dict(os.environ, XDG_RUNTIME_DIR=self.serve(3, b"xkb_keymap {}\0"), WAYLAND_DISPLAY="wayland-9"):
            before = len(list(Path("/proc/self/fd").iterdir()))
            self.assertEqual(keymap._read_keymap(), b"xkb_keymap {}\0")
        self.assertEqual(self.bound, struct.pack("=IHHII8sII", 2, 0, 32, 5, 8, b"wl_seat\0", 1, 3))
        self.assertEqual(self.asked, struct.pack("=IHHI", 3, 1, 12, 4))
        self.assertLessEqual(len(list(Path("/proc/self/fd").iterdir())), before + 2, "the keymap's descriptor is closed")

    def test_no_keyboard_gives_up_in_time(self):
        with patch.dict(os.environ, XDG_RUNTIME_DIR=self.serve(1, b""), WAYLAND_DISPLAY="wayland-9"):
            started = time.monotonic()
            with self.assertRaises(OSError):
                keymap._read_keymap()
            self.assertLess(time.monotonic() - started, 1.0)


if __name__ == "__main__":
    unittest.main()
