"""Optional speech input for the overlay: the microphone while the user speaks, and local speech recognition.

`python3 -m fast_cu.voice install` puts the recognizer (sherpa-onnx) and its model (NVIDIA Parakeet TDT 0.6B v3)
into VOICE_DIR; nothing else in fast-cu needs them. Recognition runs in a process of its own with that environment,
started when the user speaks and gone after IDLE_EXIT_S, so its memory is only in use around that time.
Audio stays in memory and on this machine. Only the overlay imports this module: no tool can reach it.
"""

from __future__ import annotations

import array
import hashlib
import json
import os
import queue
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from .quiet import ignored, setup_logging

VOICE_DIR = Path.home() / ".local" / "share" / "fast-cu" / "voice"
RATE = 16000
MAX_SPEECH_S = 60.0  # then the microphone goes off by itself
MIN_SPEECH_S = 0.3
TAIL_S = 0.2  # people press the button while the last word still sounds
ANSWER_TIMEOUT_S = 45.0
IDLE_EXIT_S = 300.0

ENGINE = "sherpa-onnx==2.0.4"
MODEL_URL = "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/47ae16ffe8296c615b38407145d645adf5f9e8c0/"
MODEL_FILES = {  # name: sha256
    "encoder.int8.onnx": "269c3819b33395c9a85b68afa6378d76cb52ccb2f38cb9e657285c23e0a1ebe8",
    "decoder.int8.onnx": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    "joiner.int8.onnx": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}


def _python() -> Path:
    return VOICE_DIR / "venv" / "bin" / "python"


def installed() -> bool:
    return (VOICE_DIR / "ready").exists()


class Microphone:
    """Records from the default input between open() and close(), and at no other time."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._chunks: list[bytes] = []

    def open(self) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        self._gst = Gst
        Gst.init(None)
        self._chunks = []
        self._pipeline = Gst.parse_launch(
            "pulsesrc client-name=fast-cu latency-time=20000 ! audioconvert ! audioresample "
            f"! audio/x-raw,format=S16LE,rate={RATE},channels=1 ! appsink name=out emit-signals=true sync=false"
        )
        self._pipeline.get_by_name("out").connect("new-sample", self._on_sample)
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.close()
            raise OSError("no microphone")

    def _on_sample(self, sink):
        buf = sink.emit("pull-sample").get_buffer()
        self._chunks.append(buf.extract_dup(0, buf.get_size()))
        return self._gst.FlowReturn.OK

    def failed(self) -> bool:
        return self._pipeline is not None and self._pipeline.get_bus().pop_filtered(self._gst.MessageType.ERROR) is not None

    def close(self) -> bytes:
        if self._pipeline is not None:
            self._pipeline.set_state(self._gst.State.NULL)
            self._pipeline = None
        audio, self._chunks = b"".join(self._chunks), []
        return audio


class Recognizer:
    """The recognition process. start() returns at once; the model loads while the user speaks."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()  # a cancelled recording may still be in work when the next one is done

    def start(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [str(_python()), str(Path(__file__).resolve()), "serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        return self._proc

    def transcribe(self, audio: bytes) -> str:
        """Blocks; raises OSError or ValueError if the process is broken or takes too long."""
        with self._lock:
            proc = self.start()
            assert proc.stdin is not None and proc.stdout is not None  # both are pipes
            watchdog = threading.Timer(ANSWER_TIMEOUT_S, proc.kill)
            watchdog.start()
            try:
                proc.stdin.write(struct.pack("<I", len(audio)) + audio)
                proc.stdin.flush()
                return str(json.loads(proc.stdout.readline())["text"])
            finally:
                watchdog.cancel()

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None


class VoiceInput:
    """idle -> recording -> recognizing -> idle. The overlay calls poll() regularly from its own thread."""

    def __init__(self, microphone=None, recognizer=None) -> None:
        self._mic = microphone or Microphone()
        self._recognizer = recognizer or Recognizer()
        self._results: queue.Queue = queue.Queue()
        self._take = 0  # answers to a cancelled recording are dropped
        self._started = 0.0
        self._closing_at = 0.0
        self.state = "idle"

    def seconds(self) -> int:
        return int(time.monotonic() - self._started)

    def start(self) -> bool:
        """Microphone on. False if there is none."""
        if self.state != "idle":
            return True
        try:
            self._mic.open()
            self._recognizer.start()
        except Exception:  # GStreamer and gi raise their own types
            ignored("open the microphone")
            self._mic.close()
            return False
        self._take += 1
        self._started = time.monotonic()
        self._closing_at = 0.0
        self.state = "recording"
        return True

    def finish(self) -> None:
        """The user has finished speaking: microphone off after a short tail, then recognition."""
        if self.state == "recording" and not self._closing_at:
            self._closing_at = time.monotonic() + TAIL_S

    def cancel(self) -> None:
        self._mic.close()
        self._take += 1
        self.state = "idle"

    def poll(self) -> tuple[str, str] | None:
        """("text", what was said) or ("error", why there is nothing), once per recording; otherwise None."""
        if self.state == "recording":
            now = time.monotonic()
            if self._mic.failed():
                self.cancel()
                return "error", "Mikrofon nicht verfügbar"
            if (self._closing_at and now >= self._closing_at) or now - self._started >= MAX_SPEECH_S:
                audio = self._mic.close()
                if len(audio) < MIN_SPEECH_S * RATE * 2:
                    self.cancel()
                    return "error", "nichts gehört"
                self.state = "recognizing"
                threading.Thread(target=self._recognize, args=(self._take, audio), daemon=True).start()
        while self.state == "recognizing" and not self._results.empty():
            take, kind, text = self._results.get()
            if take == self._take:
                self.state = "idle"
                return kind, text
        return None

    def _recognize(self, take: int, audio: bytes) -> None:
        try:
            text = self._recognizer.transcribe(audio).strip()
            self._results.put((take, "text", text) if text else (take, "error", "nichts verstanden"))
        except (OSError, ValueError, KeyError):
            self._results.put((take, "error", "Spracherkennung fehlgeschlagen"))

    def close(self) -> None:
        self.cancel()
        self._recognizer.stop()


# Below runs in the recognition process, with the Python from VOICE_DIR.


def _load():
    import sherpa_onnx

    model = VOICE_DIR / "model"
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model / "encoder.int8.onnx"),
        decoder=str(model / "decoder.int8.onnx"),
        joiner=str(model / "joiner.int8.onnx"),
        tokens=str(model / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=max(1, min(4, (os.cpu_count() or 2) // 2)),
    )


def _transcribe(recognizer, audio: bytes) -> str:
    samples = array.array("h", audio)
    stream = recognizer.create_stream()
    stream.accept_waveform(RATE, [s / 32768 for s in samples])
    recognizer.decode_stream(stream)
    return stream.result.text


def serve() -> None:
    """stdin: length (uint32) and 16-bit mono samples; stdout: one JSON line each. Ends when idle or the overlay is gone."""
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # the engine prints to stdout
    recognizer = _load()
    stdin = open(0, "rb", buffering=0, closefd=False)  # noqa: SIM115  (in use until the program ends)

    def read(n: int) -> bytes:
        data = b""
        while len(data) < n and (part := stdin.read(n - len(data))):
            data += part
        return data

    while select.select([stdin], [], [], IDLE_EXIT_S)[0] and len(head := read(4)) == 4:
        text = _transcribe(recognizer, read(struct.unpack("<I", head)[0]))
        out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        out.flush()


def _download(name: str, sha256: str) -> None:
    target = VOICE_DIR / "model" / name
    part = target.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(MODEL_URL + name, timeout=60) as src, open(part, "wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise SystemExit(f"{name}: the download is damaged or was changed; nothing installed")
    part.replace(target)


def install() -> None:
    print(f"Installing speech input into {VOICE_DIR} (about 700 MB download, 750 MB on disk).", flush=True)
    (VOICE_DIR / "model").mkdir(parents=True, exist_ok=True)
    (VOICE_DIR / "ready").unlink(missing_ok=True)
    subprocess.run([sys.executable, "-m", "venv", "--clear", str(VOICE_DIR / "venv")], check=True)
    subprocess.run([str(_python()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", ENGINE], check=True)
    for name, sha256 in MODEL_FILES.items():
        target = VOICE_DIR / "model" / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == sha256:
            continue
        print(f"Downloading {name} ...", flush=True)
        _download(name, sha256)
    subprocess.run([str(_python()), str(Path(__file__).resolve()), "check"], check=True)
    (VOICE_DIR / "ready").touch()
    print('Done. The fast-cu bar now shows "Sprechen"; ./fast-cu-toggle voice does the same from a shortcut.')


def main() -> None:
    setup_logging()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "install":
        install()
    elif cmd == "remove":
        shutil.rmtree(VOICE_DIR, ignore_errors=True)
        print("Speech input removed.")
    elif cmd == "serve":
        serve()
    elif cmd == "check":
        _transcribe(_load(), bytes(2 * RATE))
    else:
        sys.exit("usage: python3 -m fast_cu.voice install | remove")


if __name__ == "__main__":
    main()
