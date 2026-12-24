"""Which key types which character on the user's keyboard layout.

Key events carry positions, not characters: the key right of "0" is "-" on a US keyboard and "ß" on a German one.
The compositor hands every Wayland client the keymap in use. It is read here with a few raw protocol messages, so that
no toolkit has to be loaded, and looked up with libxkbcommon.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import NamedTuple

from .quiet import ignored

_TTL_S = 2.0  # the user may switch layouts; asking again takes about a millisecond
_RETRY_S = 60.0  # nobody answered
_TIMEOUT_S = 0.3
_XKB_V1 = 1
_INVALID = 0xFFFFFFFF
_KEYPAD = {55, 96, 98, *range(71, 84)}  # evdev codes; shortcuts mean the main block


class Key(NamedTuple):
    code: int  # evdev
    shift: bool = False
    altgr: bool = False


_lock = threading.Lock()
_expires = 0.0
_keymap = b""  # what _layouts was made from
_layouts: list[dict[str, Key]] = []
_active = 0


def find(char: str) -> Key | None:
    """The key for this character, or None if the active layout has none or cannot be read."""
    global _expires, _keymap, _layouts, _active
    with _lock:
        if time.monotonic() >= _expires:
            try:
                keymap = _read_keymap()
                if keymap != _keymap:
                    _layouts, _keymap = parse(keymap), keymap
                _active = _active_layout() if len(_layouts) > 1 else 0
                _expires = time.monotonic() + _TTL_S
            except Exception:  # no Wayland, no libxkbcommon or an unexpected answer: the caller has a fallback
                ignored("read the keymap of the desktop")
                _layouts, _keymap, _expires = [], b"", time.monotonic() + _RETRY_S
        return _layouts[_active].get(char) if _active < len(_layouts) else None


def parse(keymap: bytes) -> list[dict[str, Key]]:
    """One table per layout in an XKB keymap text. A character on several keys gets the one that needs least."""
    xkb = ctypes.CDLL("libxkbcommon.so.0")
    ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
    for name, result, *args in (
        ("xkb_context_new", ptr, ctypes.c_int),
        ("xkb_context_unref", None, ptr),
        ("xkb_keymap_new_from_string", ptr, ptr, ctypes.c_char_p, ctypes.c_int, ctypes.c_int),
        ("xkb_keymap_unref", None, ptr),
        ("xkb_keymap_num_layouts", u32, ptr),
        ("xkb_keymap_mod_get_index", u32, ptr, ctypes.c_char_p),
        ("xkb_keymap_max_keycode", u32, ptr),
        ("xkb_state_new", ptr, ptr),
        ("xkb_state_unref", None, ptr),
        ("xkb_state_update_mask", ctypes.c_int, ptr, u32, u32, u32, u32, u32, u32),
        ("xkb_state_key_get_utf32", u32, ptr, u32),
    ):
        fn = getattr(xkb, name)
        fn.restype, fn.argtypes = result, args
    context = xkb.xkb_context_new(0)
    try:
        km = xkb.xkb_keymap_new_from_string(context, keymap.rstrip(b"\0"), _XKB_V1, 0)
        if not km:
            raise ValueError("libxkbcommon cannot read this keymap")
        try:
            shift, altgr = (xkb.xkb_keymap_mod_get_index(km, name) for name in (b"Shift", b"Mod5"))
            # evdev codes start at 8 in XKB; the virtual keyboards only have those below 256
            codes = [c for c in range(1, min(256, xkb.xkb_keymap_max_keycode(km) - 7)) if c not in _KEYPAD]
            layouts = []
            for layout in range(xkb.xkb_keymap_num_layouts(km)):
                table: dict[str, Key] = {}
                for mods in ((), (shift,), (altgr,), (shift, altgr)):
                    if _INVALID in mods:
                        continue
                    state = xkb.xkb_state_new(km)
                    xkb.xkb_state_update_mask(state, sum(1 << m for m in mods), 0, 0, 0, 0, layout)
                    for code in codes:
                        if (char := xkb.xkb_state_key_get_utf32(state, code + 8)) > 32 and char != 127:
                            table.setdefault(chr(char), Key(code, shift in mods, altgr in mods))
                    xkb.xkb_state_unref(state)
                layouts.append(table)
            return layouts
        finally:
            xkb.xkb_keymap_unref(km)
    finally:
        xkb.xkb_context_unref(context)


def _active_layout() -> int:
    """KDE's number of the layout in use. Wayland tells it only to the window that has the keyboard."""
    from .kwin_bridge import active_keyboard_layout

    try:
        return active_keyboard_layout()
    except Exception:  # not KDE: the first layout is the likeliest
        ignored("find the active keyboard layout")
        return 0


def _socket_path() -> str:
    # an absolute WAYLAND_DISPLAY replaces the directory
    return str(Path(os.environ["XDG_RUNTIME_DIR"]) / (os.environ.get("WAYLAND_DISPLAY") or "wayland-0"))


def _read_keymap() -> bytes:
    """Ask the compositor for a keyboard, as every client does; the keymap comes with it."""
    registry, seat, keyboard = 2, 3, 4  # our object ids; 1 is the display
    deadline = time.monotonic() + _TIMEOUT_S
    fds: list[int] = []

    def request(obj: int, opcode: int, payload: bytes) -> None:
        sock.sendall(struct.pack("=IHH", obj, opcode, 8 + len(payload)) + payload)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        try:
            sock.settimeout(_TIMEOUT_S)
            sock.connect(_socket_path())
            request(1, 1, struct.pack("=I", registry))  # wl_display.get_registry
            data, bound, asked = b"", False, False
            while True:
                sock.settimeout(max(0.001, deadline - time.monotonic()))
                chunk, new_fds, _flags, _addr = socket.recv_fds(sock, 65536, 8)
                fds += new_fds
                if not chunk:
                    raise ConnectionError("the compositor closed the connection")
                data += chunk
                while len(data) >= 8:
                    obj, opcode, size = struct.unpack_from("=IHH", data)
                    if size < 8:
                        raise ValueError("not a Wayland message")
                    if len(data) < size:
                        break
                    body, data = data[8:size], data[size:]
                    if (obj, opcode) == (registry, 0) and not bound:  # global: name, interface, version
                        length = struct.unpack_from("=I", body, 4)[0]
                        if body[8 : 8 + length] == b"wl_seat\0":
                            request(registry, 0, body[:4] + struct.pack("=I8sII", length, b"wl_seat", 1, seat))  # bind
                            bound = True
                    elif (obj, opcode) == (seat, 0) and not asked and struct.unpack("=I", body)[0] & 2:  # has a keyboard
                        request(seat, 1, struct.pack("=I", keyboard))  # get_keyboard
                        asked = True
                    elif (obj, opcode) == (keyboard, 0):  # keymap: format, (fd), size
                        kind, length = struct.unpack("=II", body)
                        if kind != _XKB_V1 or not fds:
                            raise ValueError("the compositor sent no XKB keymap")
                        with mmap.mmap(fds[0], length, mmap.MAP_PRIVATE, mmap.PROT_READ) as text:
                            return text[:]
        finally:
            for fd in fds:
                os.close(fd)
