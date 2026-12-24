"""Uses fast-cu's real screen capture and input connection with the stand-in portal, and prints what happened as JSON."""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, Gst  # noqa: E402

from fast_cu.capture import PipeWireFrameCache  # noqa: E402
from fast_cu.eis_input import EisPointer  # noqa: E402

TEST_PICTURE = "videotestsrc is-live=true ! video/x-raw,format=BGRx,width=322,height=200,framerate=30/1"


def use_test_picture():
    """There is no PipeWire here, so the stream comes from GStreamer itself. All that follows the source stays real."""
    real = Gst.parse_launch
    Gst.parse_launch = lambda text: real(re.sub(r"pipewiresrc path=\d+ do-timestamp=true", TEST_PICTURE, text))


def wait_for_portal():
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    for _ in range(100):
        names = bus.call_sync("org.freedesktop.DBus", "/", "org.freedesktop.DBus", "ListNames", None, None, 0, 1000, None).unpack()[0]
        if "org.freedesktop.portal.Desktop" in names:
            return
        time.sleep(0.05)
    raise RuntimeError("the stand-in portal did not start")


def try_capture(mode):
    capture = PipeWireFrameCache(target_fps=60)
    began = time.monotonic()
    result = {"started": capture.start(timeout_s=2.0), "seconds": time.monotonic() - began, "error": capture.last_error}
    if result["started"]:
        frame = capture.wait_for_next(3, 2.0)
        result |= {"size": [frame.width, frame.height], "pixel": frame.pixel_rgb(5, 5), "position": capture.stream_position}
        if mode == "close":
            time.sleep(0.8)
            result |= {"running_after_close": capture.is_running, "error_after_close": capture.last_error}
        capture.stop()
    time.sleep(0.2)
    return result | {"threads_left": [t.name for t in threading.enumerate() if "fast-cu" in t.name]}


class FakeEisLibrary:
    """Stands in for libfast_cu_eis.so, which takes over the socket that it is given."""

    def fc_eis_open_fd(self, fd, _ms):
        os.close(fd)  # fails if the portal gave no real file
        return 7

    def fc_eis_ready(self, _handle):
        return 1

    fc_eis_kbd_ready = fc_eis_close = fc_eis_ready


def try_input():
    pointer = EisPointer()
    pointer._lib = FakeEisLibrary()
    return {"started": pointer.start(timeout_s=1.0), "error": pointer._error}


def main():
    mode, log = sys.argv[1:]
    portal = subprocess.Popen([sys.executable, str(Path(__file__).with_name("fake_portal.py")), mode, log])
    try:
        wait_for_portal()
        use_test_picture()
        results = {"capture": try_capture(mode), "input": try_input()}
    finally:
        portal.kill()
    tokens = sorted((Path.home() / ".cache" / "fast-cu").glob("*token"))
    results["tokens"] = {t.name: [t.read_text(), oct(t.stat().st_mode & 0o777)] for t in tokens}
    print(json.dumps(results))


main()
