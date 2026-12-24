"""The MCP protocol and what the server reports."""

from __future__ import annotations

import ast
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import deps, grounding, rpc, server
from fast_cu.safety import SafetyGuard
from fast_cu.server import FastCuRuntime, handle_jsonrpc


class TestServerJsonRpc(KWinFreeTestCase):
    def test_initialize_list_and_status(self):
        rt = FastCuRuntime()
        init_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, rt)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "fast-cu")

        tools_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, rt)
        names = [t["name"] for t in tools_resp["result"]["tools"]]
        for expected in ("cu_observe", "cu_batch", "cu_dbus", "cu_skill_run", "cu_pause"):
            self.assertIn(expected, names)
        for hidden in ("cu_move_rel", "cu_drag_relative", "cu_command_palette", "cu_resume"):
            self.assertNotIn(hidden, names)
        for hidden in ("cu_click", "cu_type", "cu_key", "cu_click_text"):  # covered by cu_batch, callable but unlisted
            self.assertNotIn(hidden, names)

        status_resp = handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cu_status", "arguments": {}}},
            rt,
        )
        self.assertFalse(status_resp["result"]["isError"])
        data = json.loads(status_resp["result"]["content"][0]["text"])
        self.assertIn("pipewire", data)

    def test_safety_pause_blocks_input_and_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")

            rt.safety.write_status("cu_click_text", "Save", busy=True)
            st = rt.safety.read_status()
            self.assertEqual(st["action"], "cu_click_text")
            self.assertTrue(st["busy"])

            paused, _ = rt.handle_tool("cu_pause", {"reason": "user took over"})
            self.assertTrue(paused["ok"])
            self.assertTrue(rt.status()["paused"])

            for tool_name, args in [
                ("cu_click", {"x": 10, "y": 10}),
                ("cu_key", {"combo": "enter"}),
                ("cu_stroke", {"points": [[0, 0], [10, 10]]}),
                ("cu_batch", {"steps": [{"op": "key", "combo": "a"}]}),
            ]:
                res, _ = rt.handle_tool(tool_name, {**args, "require_window": False, "unguarded_reason": "unit test"})
                self.assertFalse(res["ok"])
                self.assertTrue(res.get("paused"))

            blocked_resume, _ = rt.handle_tool("cu_resume", {})
            self.assertFalse(blocked_resume["ok"])

            with patch.dict("os.environ", {"FAST_CU_ALLOW_AGENT_RESUME": "1"}):
                resumed, _ = rt.handle_tool("cu_resume", {})
            self.assertTrue(resumed["ok"])
            self.assertFalse(rt.status()["paused"])

    def test_hot_reload_detects_mtime_change(self):
        deps._MODULE_MTIMES.clear()
        self.assertEqual(deps._maybe_hot_reload(), [])
        # Simulate file being newer than recorded mtime
        deps._MODULE_MTIMES[grounding.__name__] = 0.0
        reloaded = deps._maybe_hot_reload()
        self.assertIn("grounding", reloaded)
        # Second call with no further change reloads nothing
        self.assertEqual(deps._maybe_hot_reload(), [])

    def test_runtime_reaches_patchable_functions_only_through_deps(self):
        root = Path(deps.__file__).parent
        shared = {
            a.name
            for n in ast.parse((root / "deps.py").read_text()).body
            if isinstance(n, ast.ImportFrom) and n.level and n.module
            for a in n.names
        }
        for f in [root / "server.py", root / "rpc.py", *root.glob("runtime*.py")]:
            direct = {a.name for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ImportFrom) for a in n.names}
            # a direct import would dodge the test patches (real input!) and hot reload
            self.assertEqual(direct & shared, set(), f.name)

    def test_instructions_and_one_time_image_tip(self):
        with patch("fast_cu.local_vlm.vlm_configured", return_value=True):
            txt = rpc.build_instructions()
            self.assertIn("vlm_end", txt)
            self.assertLess(len(txt), 700)  # ~150 tokens, once per session
        with patch("fast_cu.local_vlm.vlm_configured", return_value=False):
            self.assertNotIn("vlm", rpc.build_instructions().lower())  # no VLM: do not mention it
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.local_vlm.vlm_configured", return_value=True):
            first, _ = rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
            second, _ = rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
        self.assertIn("tip", first)
        self.assertNotIn("tip", second)
        rt2 = server.FastCuRuntime()
        rt2.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.local_vlm.vlm_configured", return_value=False):
            self.assertNotIn("tip", rt2.observe({"mode": "full", "tree": "none", "wait_settled": False})[0])


class TestServeLoop(unittest.TestCase):
    """Cancel and pause must act while a call is still running."""

    def _run(self, *stoppers):

        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt.safety.pause = lambda reason="": {"ok": True, "paused": True}
        rt._maybe_autostart_stream = lambda: None
        started, stopped, out = threading.Event(), threading.Event(), io.StringIO()
        ran = []
        real = rt.handle_tool

        def handle(name, args):
            if name != "cu_batch":
                res = real(name, args)
                stopped.set()
                return res
            ran.append(args["n"])
            epoch = rt.epoch.current_epoch
            started.set()
            stopped.wait(5)
            return {"ok": True, "was_cancelled": rt.epoch.is_stale(epoch)}, None

        rt.handle_tool = handle

        def call(i, name, **args):
            return json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}) + "\n"

        def lines():
            yield call(1, "cu_batch", n=1)
            started.wait(5)
            yield call(2, "cu_batch", n=2)
            for s in stoppers:
                yield s if s.startswith("{") else call(3, s)

        server.serve(rt, lines(), out)
        return ran, {r["id"]: r["result"]["content"][0]["text"] for r in map(json.loads, out.getvalue().splitlines())}

    def test_cancel_and_pause_reach_a_running_call(self):
        for tool in ("cu_cancel", "cu_pause"):
            ran, res = self._run(tool)
            self.assertEqual(ran, [1], tool)  # the queued call never ran
            self.assertIn('"was_cancelled": true', res[1].replace('":true', '": true'))
            self.assertIn("not run", res[2])
            self.assertIn(3, res)

    def test_broken_requests_do_not_end_the_server(self):
        broken = [
            "not json",
            "[1]",
            '"text"',
            '{"id": [1], "method": "ping"}',
            '{"id": 2, "method": "tools/call", "params": [1]}',
            '{"id": 3, "method": "tools/call", "params": {"name": ["cu_batch"]}}',
            '{"id": 4, "method": "tools/call", "params": {"name": "cu_status", "arguments": [1]}}',
            '{"method": "notifications/cancelled", "params": {"requestId": {}}}',
            '{"id": 5, "method": ["ping"]}',
            '{"id": 6, "method": "ping"}',
        ]
        out = io.StringIO()
        server.serve(server.FastCuRuntime(), broken, out)
        answers = {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}
        self.assertEqual(sorted(answers, key=str), [2, 3, 4, 5, 6, None])
        self.assertEqual(answers[2]["error"]["code"], -32602)
        self.assertEqual(answers[6]["result"], {})

    def test_sleep_step_stops_on_cancel(self):
        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt._active_epoch = rt.epoch.current_epoch
        threading.Timer(0.1, rt.epoch.cancel).start()
        t0 = time.monotonic()
        res = rt.execute_step({"op": "sleep_ms", "ms": 5000})
        self.assertTrue(res.get("cancelled"), res)
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_client_cancel_notification(self):
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}) + "\n"
        ran, res = self._run(note)
        self.assertEqual(ran, [1, 2])  # only the named request is cancelled
        self.assertNotIn(1, res)
        self.assertIn(2, res)
