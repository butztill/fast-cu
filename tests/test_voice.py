"""Speaking instead of typing."""

from __future__ import annotations

import io
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import fast_cu.voice as voice


class TestVoiceInput(unittest.TestCase):
    def setUp(self):

        self.voice = voice
        p = patch.object(voice, "TAIL_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.mic = MagicMock()
        self.mic.failed.return_value = False
        self.mic.close.return_value = bytes(2 * voice.RATE)
        self.engine = MagicMock()
        self.v = voice.VoiceInput(self.mic, self.engine)

    def _poll(self):

        end = time.monotonic() + 3
        while (r := self.v.poll()) is None and time.monotonic() < end:
            time.sleep(0.01)
        return r

    def test_speak_and_get_the_text(self):
        self.engine.transcribe.return_value = " stop "
        self.assertTrue(self.v.start())
        self.assertIsNone(self.v.poll())
        self.mic.close.assert_not_called()
        self.v.finish()
        self.assertEqual(self._poll(), ("text", "stop"))
        self.mic.close.assert_called_once()
        self.assertEqual(self.v.state, "idle")

    def test_the_microphone_goes_off_by_itself(self):
        self.engine.transcribe.return_value = "x"
        with patch.object(self.voice, "MAX_SPEECH_S", 0.0):
            self.v.start()
            self.v.poll()
        self.mic.close.assert_called_once()

    def test_a_cancelled_recording_never_answers(self):
        go = threading.Event()
        self.engine.transcribe.side_effect = lambda _a: go.wait(3) and "old"
        self.v.start()
        self.v.finish()
        self.v.poll()
        self.assertEqual(self.v.state, "recognizing")
        self.v.cancel()
        self.engine.transcribe.side_effect = None
        self.engine.transcribe.return_value = "new"
        self.v.start()
        go.set()
        self.v.finish()
        self.assertEqual(self._poll(), ("text", "new"))
        self.assertIsNone(self.v.poll())

    def test_problems_are_reported(self):
        self.mic.open.side_effect = OSError
        self.assertFalse(self.v.start())
        self.mic.open.side_effect = None
        for audio, said in ((b"", None), (bytes(2 * self.voice.RATE), ""), (bytes(2 * self.voice.RATE), OSError())):
            self.mic.close.return_value = audio
            self.engine.transcribe.side_effect = [said]
            self.v.start()
            self.v.finish()
            self.assertEqual(self._poll()[0], "error")
            self.assertEqual(self.v.state, "idle")
        self.v.start()
        self.mic.failed.return_value = True
        self.assertEqual(self._poll()[0], "error")

    def test_a_changed_model_file_is_not_installed(self):
        tmp = Path(tempfile.mkdtemp(prefix="fast_cu_voice_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "model").mkdir()
        other = patch("urllib.request.urlopen", return_value=io.BytesIO(b"other"))
        with patch.object(self.voice, "VOICE_DIR", tmp), other, self.assertRaises(SystemExit):
            self.voice._download("tokens.txt", "0" * 64)
        self.assertEqual(list((tmp / "model").iterdir()), [])
