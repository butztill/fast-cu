"""Screen capture and the input connection, with a stand-in for the desktop portal on a private session bus."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).parent.parent
_NEEDS = "import cv2, gi; gi.require_version('Gst', '1.0'); from gi.repository import Gst; Gst.init(None)"
_NEEDS += "; assert Gst.ElementFactory.find('videotestsrc') and Gst.ElementFactory.find('appsink')"


def _environment(python: str) -> dict[str, str]:
    """gi often belongs to the system's Python, and the other packages to the one that runs the tests."""
    own_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    version = subprocess.run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True).stdout
    packages = [p for p in sys.path if p.endswith("site-packages")] if version.strip() == own_version else []
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(_REPO), *packages])}


@pytest.fixture(scope="module")
def python() -> str:
    """A Python that has everything the real capture needs."""
    if shutil.which("dbus-run-session"):
        for candidate in (sys.executable, *map(str, sorted(Path("/usr/bin").glob("python3.??")))):
            if subprocess.run([candidate, "-c", _NEEDS], env=_environment(candidate), capture_output=True).returncode == 0:
                return candidate
    pytest.skip("needs dbus-run-session, PyGObject and GStreamer")


@pytest.fixture
def talk(python: str, tmp_path: Path):
    """Start both connections with a portal in the given mode. Returns what happened, and the calls that the portal got."""

    def _talk(mode: str) -> tuple[dict, list]:
        runtime = tmp_path / "run"
        runtime.mkdir(mode=0o700)
        log = tmp_path / "calls.jsonl"
        env = {**_environment(python), "HOME": str(tmp_path), "XDG_RUNTIME_DIR": str(runtime)}
        command = ["dbus-run-session", "--", python, str(_REPO / "tests/portal/client.py"), mode, str(log)]
        run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=40)
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout.splitlines()[-1]), [json.loads(line) for line in log.read_text().splitlines()]

    return _talk


def test_a_yes_gives_pictures_and_an_input_connection(talk):
    result, calls = talk("yes")
    capture = result["capture"]
    assert capture["started"] and capture["error"] is None
    assert (capture["size"], capture["position"]) == ([322, 200], [1280, 0])
    assert min(capture["pixel"]) > 150  # the light bar at the left of the test picture
    assert capture["threads_left"] == []
    assert result["input"] == {"started": True, "error": None}
    private_token = ["token-1", "0o600"]
    assert result["tokens"] == {"eis_restore_token": private_token, "screencast_restore_token": private_token}
    assert [f"{interface}.{method}" for interface, method, _ in calls] == [
        "ScreenCast.CreateSession",
        "ScreenCast.SelectSources",
        "ScreenCast.Start",
        "Session.Close",
        "RemoteDesktop.CreateSession",
        "RemoteDesktop.SelectDevices",
        "RemoteDesktop.Start",
        "RemoteDesktop.ConnectToEIS",
    ]
    options = calls[1][2]
    assert (options["types"], options["cursor_mode"], options["persist_mode"]) == (3, 2, 2)


def test_the_desktop_can_end_the_stream(talk):
    capture = talk("close")[0]["capture"]
    assert not capture["running_after_close"]
    assert "closed by the desktop" in capture["error_after_close"]


@pytest.mark.parametrize(
    ("mode", "capture_error", "input_error"),
    [
        ("reject:Start", "ScreenCast Start rejected (code=1)", "RemoteDesktop Start rejected (code=1)"),
        ("fail:CreateSession", "Portal CreateSession failed: ", "Portal CreateSession failed: "),
        ("fail:Start", "Portal Start failed: ", "Portal Start failed: "),
    ],
)
def test_a_no_is_reported_at_once(talk, mode, capture_error, input_error):
    result = talk(mode)[0]
    assert not result["capture"]["started"] and not result["input"]["started"]
    assert capture_error in result["capture"]["error"]
    assert input_error in result["input"]["error"]
    assert result["capture"]["seconds"] < 1.5  # not only after the timeout
    assert result["capture"]["threads_left"] == []


def test_no_answer_ends_with_the_timeout_and_takes_the_question_back(talk):
    result, calls = talk("silent:Start")
    assert "Timed out waiting for ScreenCast portal" in result["capture"]["error"]
    assert result["input"]["error"] == "nobody answered RemoteDesktop Start"
    assert result["capture"]["threads_left"] == []
    assert [method for _, method, _ in calls].count("Close") == 2
