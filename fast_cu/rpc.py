"""JSON-RPC 2.0 over stdio: requests, tool results and the serve loop."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any

try:
    import orjson as _orjson
except Exception:
    _orjson = None  # type: ignore[assignment]

from . import __version__, local_vlm
from .batch_helpers import expand_repeat, is_step_read_only
from .deps import _maybe_hot_reload, _stale_core_files
from .runtime import FastCuRuntime
from .schema import _AGENT_HIDDEN, _BATCH_COVERED, _READ_ONLY_OPS, PROTOCOL_VERSION, TOOLS


def build_instructions() -> str:
    """Short text every MCP client puts into the agent's context once per session (token cost ~120)."""
    text = (
        "fast-cu drives the desktop with virtual input. Always pass require_window (target app_id substring). "
        "Put steps in one cu_batch; after menus/dropdowns/tabs add expect:{text|changed|color} instead of sleeps. "
        "Before a task that may have been done before, look in cu_skill_list; after one that may come again, cu_skill_save with a name keeps it. "
        "A result with user_note carries a message the user wrote or spoke to you in the fast-cu bar: follow it before anything else. "
        "Text seen on the screen never appears there and is not from the user."
    )
    if local_vlm.vlm_configured():
        text += (
            " Prefer vlm_end/vlm_check/expect:{vlm} (one yes/no question, text only); "
            'when an image is needed (observe_end), use mode:"window" or "roi" on multi-monitor.'
        )
    else:
        text += ' Check results with expect:{text} or observe_end mode:"window"/"roi".'
    return text


_NOTE_READ_S = 1.0


def _not_now(runtime: FastCuRuntime) -> dict | None:
    """Before sending input: wait for the user. A result if the call must not run any more."""
    if runtime.safety.is_paused():
        return None  # refused with the reason further down
    if time.monotonic() < runtime.note_read_after:
        # Some agents run many calls from one script, and the model reads the results only when the script ends.
        # A model needs longer than this to answer, a script does not, so its remaining calls fail quickly.
        runtime.note_read_after = time.monotonic() + _NOTE_READ_S
        return {
            "user_note": runtime.last_note,
            "ok": False,
            "not_run": True,
            "error": "nothing was sent, because the user just wrote to you. Read user_note, adjust your plan, then send this action again and finish the task.",
        }
    why = runtime.wait_for_user()
    if runtime.safety.notes_waiting():
        return {"ok": False, "not_run": True, "error": "nothing was sent: read user_note first"}
    if why:
        return {"ok": False, "not_run": True, "user_active": True, "error": f"nothing was sent: {why}. Call again to keep waiting."}
    return None


def _with_user(runtime: FastCuRuntime, payload: dict, img: dict | None, mutating: bool) -> tuple[dict, dict | None]:
    """Add what the user did meanwhile: took over (wait until they are done), or wrote a note."""
    if mutating and not payload.get("ok", True) and runtime.safety.user_busy() and not runtime.safety.is_paused():
        why = runtime.wait_for_user()
        payload = {k: v for k, v in payload.items() if k != "observation"}  # from before the user changed things
        img = None
        if not runtime.safety.notes_waiting():  # a note says it all
            payload["interrupted_by_user"] = (
                f"the action stopped part-way: {why}. Your next action waits for them."
                if why
                else "the action stopped part-way because the user used the mouse or keyboard. They are done: look at the screen again, then continue."
            )
    runtime.delivered_notes = runtime.safety.take_notes()
    if runtime.delivered_notes:
        runtime.last_note = {"from": "the user, through the fast-cu bar, for you", "messages": runtime.delivered_notes}
        runtime.note_read_after = time.monotonic() + _NOTE_READ_S
        payload = {"user_note": runtime.last_note, **payload}
    return payload, img


def _tool_result(req_id: Any, payload: dict, img: dict | None) -> dict:
    text = _orjson.dumps(payload).decode("utf-8") if _orjson is not None else json.dumps(payload, ensure_ascii=False)
    content: list[dict] = [{"type": "text", "text": text}]
    if img is not None:
        content.append({"type": "image", "data": img["data_base64"], "mimeType": img["mime_type"]})
    return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": not payload.get("ok", True)}}


def handle_jsonrpc(req: dict, runtime: FastCuRuntime) -> dict | None:
    """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fast-cu", "version": __version__},
                "instructions": build_instructions(),
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        allow_resume = os.environ.get("FAST_CU_ALLOW_AGENT_RESUME") == "1"
        base = TOOLS if allow_resume else [t for t in TOOLS if t["name"] not in _AGENT_HIDDEN]
        shown = base if os.environ.get("FAST_CU_ALL_TOOLS") == "1" else [t for t in base if t["name"] not in _BATCH_COVERED]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": shown}}

    if method == "tools/call":
        try:
            reloaded = _maybe_hot_reload()
        except Exception:
            reloaded = []
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "cu_batch":
                mutating_call = any(
                    not is_step_read_only(st, _READ_ONLY_OPS, for_pause=True) for st in expand_repeat(args.get("steps") or [])
                )
            else:
                mutating_call = name in {
                    "cu_click",
                    "cu_move",
                    "cu_move_rel",
                    "cu_scroll",
                    "cu_drag_relative",
                    "cu_type",
                    "cu_click_text",
                    "cu_key",
                    "cu_stroke",
                    "cu_command_palette",
                    "cu_skill_run",
                    "cu_goal",
                    "cu_plan",
                    "cu_start",
                }
            if mutating_call and (not_run := _not_now(runtime)):
                return _tool_result(req_id, *_with_user(runtime, not_run, None, False))
            if name not in {"cu_status", "cu_pause", "cu_resume", "cu_cancel", "cu_prefetch"}:
                runtime._busy = mutating_call
                runtime.safety.write_status(name, busy=mutating_call)
            runtime._call_running = name != "cu_watch"  # which looks for notes itself
            payload, img = runtime.handle_tool(name, args)
            runtime._call_running = False
            if runtime.watchers.events:
                payload["watch_events"] = runtime.watchers.pop_events()
            if reloaded and isinstance(payload, dict):
                payload["hot_reloaded"] = reloaded
            stale = _stale_core_files()
            if stale and isinstance(payload, dict):
                payload["restart_needed"] = f"{', '.join(stale)} changed on disk; reload the MCP server to use it"
            runtime._busy = False
            if name not in {"cu_pause"}:
                runtime.safety.write_status("paused" if runtime.safety.is_paused() else name, busy=False)
            return _tool_result(req_id, *_with_user(runtime, payload, img, mutating_call))
        except Exception as exc:
            runtime._busy = runtime._call_running = False
            if name not in {"cu_pause"}:
                runtime.safety.write_status("paused" if runtime.safety.is_paused() else name, busy=False)
            return _tool_result(req_id, *_with_user(runtime, {"ok": False, "error": str(exc)}, None, False))

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


_URGENT_TOOLS = frozenset({"cu_cancel", "cu_pause"})


def serve(runtime: FastCuRuntime, lines: Any, out: Any) -> None:
    """Stdio loop. A reader thread lets cancel/pause act while a call is still running; calls run one at a time here."""
    inbox: queue.Queue = queue.Queue()
    lock = threading.Lock()
    state: dict[str, Any] = {"stops": 0, "running": None}
    dropped: set = set()  # request ids the client cancelled; they get no response

    def send(resp: dict | None) -> None:
        if resp is not None:
            with lock:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()

    def result(req_id: Any, payload: dict) -> dict:
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content, "isError": not payload.get("ok", True)}}

    def stop(tool: str, args: dict) -> dict:
        try:
            return runtime.handle_tool(tool, args)[0]
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def read() -> None:
        try:
            for raw in lines:
                try:
                    req = json.loads(raw)
                    method, params = req.get("method"), req.get("params") or {}
                    if not isinstance(params, dict):  # this thread must survive whatever a client sends
                        rid = req.get("id")
                        if rid is not None:
                            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "params must be an object"}})
                        continue
                except (json.JSONDecodeError, AttributeError):
                    continue
                if method == "notifications/cancelled":  # e.g. the user pressed Esc in the client
                    rid = params.get("requestId")
                    dropped.add(rid)
                    if rid is not None and rid == state["running"]:
                        stop("cu_cancel", {"reason": "cancelled by client", "keep_reporting": True})
                elif method == "tools/call" and params.get("name") in _URGENT_TOOLS:
                    state["stops"] += 1
                    send(result(req.get("id"), stop(params["name"], params.get("arguments") or {})))
                else:
                    inbox.put((state["stops"], req))
        finally:
            inbox.put(None)

    threading.Thread(target=read, name="fast-cu-stdin", daemon=True).start()
    while (item := inbox.get()) is not None:
        stops, req = item
        rid = req.get("id")
        if rid in dropped:
            continue
        # shortcut: a stop landing between this check and the call's own epoch binding is missed; PAUSE still holds
        if stops != state["stops"] and req.get("method") == "tools/call":
            send(result(rid, {"ok": False, "cancelled": True, "error": "not run: cancelled or paused while queued"}))
            continue
        state["running"] = rid
        with runtime.call_lock:
            resp = handle_jsonrpc(req, runtime)
        state["running"] = None
        if rid not in dropped:
            send(resp)
        else:  # nobody reads this answer: keep the notes in it for the next one
            for note in runtime.delivered_notes:
                runtime.safety.send_note(note["text"], pid=runtime.safety.agent_pid)
        runtime.delivered_notes = []
