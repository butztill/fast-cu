"""MCP tool schemas, read-only op classification, and window-guard metadata."""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = "2024-11-05"

_READ_ONLY_OPS: frozenset[str] = frozenset(
    {
        "sleep_ms",
        "wait_settled",
        "wait_for_text",
        "wait_for_dirty",
        "wait_change",
        "dbus",
        "locate_text",
        "locate_icon",
        "locate_any",
        "save_icon",
        "assert_text",
        "assert_changed",
        "list_windows",
        "active_window",
        "assert_window",
        "focus_window",
        "recall_ui",
        "if_text",
        "wait_any",
        "read_text",
        "sample_pixel",
        "find_color",
        "vlm_query",
        "vlm_check",
        "vlm_compare",
        "repeat_until",
        "highlight",
        "cu_highlight",
    }
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "cu_status",
        "description": "Report live PipeWire cache, /dev/uinput, AT-SPI2, OCR grounding, and skill readiness.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cu_start_stream",
        "description": "Start the persistent PipeWire ScreenCast RAM cache (one-time KDE consent saved via restore_token; keeps all desktop animations).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_s": {"type": "number", "default": 20.0},
            },
        },
    },
    {
        "name": "cu_observe",
        "description": "Fetch the latest cached RAM frame (with optional wait_settled for KDE animations), dirty-rect ROI crop, active-window crop, explicit ROI with optional coordinate grid, or Set-of-Mark overlay, plus optional AT-SPI2 tree diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["dirty", "full", "window", "roi", "som", "none"],
                    "default": "dirty",
                    "description": "dirty=changed region, window=active window crop (sharp on multi-monitor), roi=explicit roi, full=whole capture (respects roi if passed).",
                },
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "grid": {"type": "boolean", "default": False},
                "grid_step": {"type": "integer", "default": 100},
                "tree": {"type": "string", "enum": ["diff", "minimal", "full", "none"], "default": "diff"},
                "app_filter": {
                    "type": "string",
                    "description": 'AT-SPI app name substring; default = the focused app only, "*" = whole desktop.',
                },
                "wait_settled": {"type": "boolean", "default": True},
                "stable_ms": {"type": "integer", "default": 100},
                "timeout_ms": {"type": "integer", "default": 1200},
                "quality": {"type": "integer", "default": 70},
                "max_width": {"type": "integer", "default": 1280},
            },
        },
    },
    {
        "name": "cu_click",
        "description": "Click by Set-of-Mark id, AT-SPI element_index, semantic text, absolute x/y, or zero-math crop-relative rx/ry from the last observation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mark": {"type": "integer"},
                "element_index": {"type": "integer"},
                "text": {"type": "string"},
                "role": {"type": "string"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "rx": {"type": "integer"},
                "ry": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "count": {"type": "integer", "default": 1},
                "hold_ms": {
                    "type": "integer",
                    "default": 0,
                    "description": "Keep the button down this long; with x/y, rx/ry or mark, or alone at the pointer.",
                },
                "delivery": {"type": "string", "enum": ["pointer", "pen"], "default": "pointer"},
                "observe_after": {"type": "string", "enum": ["none", "dirty", "full", "window", "roi", "som"], "default": "none"},
                "tree_after": {"type": "string", "enum": ["none", "diff", "minimal"], "default": "none"},
                "wait_settled": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "cu_move",
        "description": "Move pointer without clicking (hover or Blender modal g/r/s). Supports absolute x/y or crop-relative rx/ry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "rx": {"type": "integer"},
                "ry": {"type": "integer"},
            },
        },
    },
    {
        "name": "cu_scroll",
        "description": "Scroll wheel vertically (dy) or horizontally (dx) via the dedicated relative mouse device.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dy": {"type": "integer", "default": 0},
                "dx": {"type": "integer", "default": 0},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "rx": {"type": "integer"},
                "ry": {"type": "integer"},
            },
        },
    },
    {
        "name": "cu_move_rel",
        "description": "Emit bare relative EV_REL deltas without holding a button (3D camera look in pointer-locked games like Minecraft or Blender fly mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dx": {"type": "integer"},
                "dy": {"type": "integer"},
                "steps": {"type": "integer", "default": 12},
                "step_delay_ms": {"type": "number", "default": 4.0},
            },
            "required": ["dx", "dy"],
        },
    },
    {
        "name": "cu_drag_relative",
        "description": "Hold a mouse button and drag by dx,dy screen pixels, corrected against the real cursor position (`moved` in the result). When an app locks the pointer, plain relative deltas are sent instead (solves Blender number-field scrubbing, 3D orbit, and Wayland pointer locks).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dx": {"type": "integer"},
                "dy": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "steps": {"type": "integer", "default": 12},
                "start_x": {"type": "integer"},
                "start_y": {"type": "integer"},
                "step_delay_ms": {"type": "number", "default": 4.0},
            },
            "required": ["dx", "dy"],
        },
    },
    {
        "name": "cu_type",
        "description": "Type text layout-independently via clipboard save/paste/restore (handles äöüß, . - /) or layout-identical numpad scancodes for numbers and Blender modals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "method": {"type": "string", "enum": ["auto", "clipboard", "numpad"], "default": "auto"},
                "clear": {"type": "boolean", "default": False},
                "submit": {"type": "boolean", "default": False},
                "paste_combo": {"type": "string", "default": "ctrl+v"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "cu_click_text",
        "description": "Locate text locally (active window first, then the rest of the screen) via AT-SPI2 first, then dark-UI-aware Tesseract OCR + fuzzy match on the cached RAM frame (with optional ROI & dx/dy label offset), and click it with 0 cloud vision tokens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "count": {"type": "integer", "default": 1},
                "min_score": {"type": "number", "default": 0.65},
                "lang": {"type": "string", "default": "auto"},
                "app_filter": {"type": "string"},
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "dx": {"type": "integer", "default": 0},
                "dy": {"type": "integer", "default": 0},
            },
            "required": ["text"],
        },
    },
    {
        "name": "cu_key",
        "description": "Press (or hold with hold_ms) a key combo (e.g. 'ctrl+alt+i', 'w', 'space', 'shift') through persistent /dev/uinput.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "combo": {"type": "string"},
                "hold_ms": {"type": "integer", "default": 0},
            },
            "required": ["combo"],
        },
    },
    {
        "name": "cu_stroke",
        "description": "Draw a smooth continuous polyline stroke (list of [x, y] points) through persistent /dev/uinput.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                },
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "delivery": {"type": "string", "enum": ["pointer", "pen"], "default": "pointer"},
                "step_delay_ms": {"type": "number", "default": 1.5},
                "interpolate_px": {"type": "number", "default": 0.0},
                "corner_dwell_ms": {"type": "number", "default": 0.0},
                "end_dwell_ms": {"type": "number", "default": 15.0},
                "post_release_ms": {"type": "number", "default": 40.0},
            },
            "required": ["points"],
        },
    },
    {
        "name": "cu_command_palette",
        "description": "Open an app's command palette/shortcut (kde, krunner, vscode, browser, browser_tabs, find, ...) in 1 step instead of multiple menu clicks.",
        "inputSchema": {
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
        },
    },
    {
        "name": "cu_batch",
        "description": "Execute a reactive micro-batch in a single turn. Ops: smart_click, set_fields, click, click_text, click_color, click_ui, remember_ui, recall_ui, click_vlm, move, move_rel, mouse_hold, scroll, drag_relative, servo_drag, servo_scroll_to, servo_hold_until, stroke, type, key, key_hold, key_down, key_up, command_palette, locate_text, locate_icon, locate_any, read_text, sample_pixel, find_color, vlm_query, vlm_check, vlm_compare, repeat_until, save_icon, click_icon, wait_settled, wait_for_text, wait_for_dirty, wait_any, if_text, assert_text, assert_changed, list_windows, active_window, focus_window, dbus, sleep_ms. Supports profile='fast'|'balanced'|'safe', timing=true, wait_settled=false, settle_end=true for 3D games and auto release_all() on exit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": 'Each step is {"op": ..., params}. click/move/scroll: x,y (or rx,ry), count, button. Window-relative alternative for any step: wx,wy (and wroi instead of roi) in pixels from the active window top-left, negative = from its right/bottom edge, so saved skills survive a moved window. key: combo ("ctrl+a", "Tab"). type: text (\\t and \\n become Tab/Enter; digits go via numpad). set_fields: (fail_on_no_change:true aborts when no_visible_change triggers; check_change:false skips the up-to-80ms no_visible_change poll; default env FAST_CU_SET_FIELDS_CHECK=1; check_values:true reads the numbers back by OCR and reports verified:"n/m" plus unverified:[indices]; OCR misses rows, so it informs and never aborts; fixed x,y drift when the layout changes: prefer label, or add expect:{text:<last value>, roi} to verify) values:[..] plus either x,y (or rx,ry) or label (+ optional dx=130, dy=0, roi, min_score=0.85, count=2) -> click, then ctrl+a/type/Tab per value, Enter at the end. click_text: text. repeat: {steps:[template using "$name"], each:[{name:value},..]} expands the template once per entry (saves resending identical blocks). sleep_ms: ms. wait_for_text: text. wait_any: {cases:[{name, text|gone|vlm|changed|color|window, roi, then:[steps]}], timeout_ms<=60000} waits for whichever comes first; without roi it looks at the active window only. Any step may carry expect:{text|gone|vlm:"yes/no question the local VLM must answer yes"|changed|color:{x,y,hex,tol}|window, roi|wroi, within_ms=1500}: the step then waits for that state and fails with the reason if it does not occur (use instead of fixed sleeps); effect:true adds what changed on screen.',
                },
                "verbose": {
                    "type": "boolean",
                    "default": False,
                    "description": "Return every step result; default returns only failures and data ops.",
                },
                "timing": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include per-step elapsed ms, total_ms, and top-3 slowest steps.",
                },
                "profile": {
                    "type": "string",
                    "enum": ["fast", "balanced", "safe"],
                    "default": "fast",
                    "description": "Timing profile (default fast: ~3x faster set_fields, verified in Blender). Use balanced/safe if an app drops input or for games.",
                },
                "effects": {
                    "type": "boolean",
                    "default": False,
                    "description": "Add an `effect` (changed, ratio, bbox) to every step: what changed on screen after it.",
                },
                "timing_scale": {
                    "type": "number",
                    "description": "Multiply every input pause of the profile (e.g. 0.5 = twice as fast); for measuring how low a target app tolerates.",
                },
                "stop_on_error": {"type": "boolean", "default": True},
                "epoch": {
                    "type": "integer",
                    "description": "Optional monotone epoch ID; aborts immediately if superseded by newer input or cu_cancel.",
                },
                "optimistic": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow only read-only steps, highlight, scroll, move, focus_window and navigation keys; blocks all clicks, typing and other input.",
                },
                "vlm_end": {
                    "type": "string",
                    "description": "PREFERRED way to see the result: a question about the screen (or roi) answered by the local VLM after the batch, returned as text (no image tokens, no paid vision). Use observe_end images only when this is unavailable or unclear.",
                },
                "observe_end": {
                    "type": "string",
                    "enum": ["none", "dirty", "full", "window", "roi", "som"],
                    "default": "none",
                    "description": "Returns an image (costs vision tokens): use only when vlm_end / expect.vlm / vlm_check cannot answer; prefer window or roi on multi-monitor.",
                },
                "tree_end": {"type": "string", "enum": ["none", "diff", "minimal"], "default": "none"},
                "wait_settled": {"type": "boolean", "default": True},
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "grid": {"type": "boolean", "default": False},
                "grid_step": {"type": "integer", "default": 100},
                "quality": {"type": "integer", "default": 70},
                "max_width": {"type": "integer", "default": 1280},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "cu_dbus",
        "description": "Safe allowlisted KDE D-Bus helpers (clipboard_get returns only the length, never the content; clipboard_set, kwin_support_info, mpris_list, palettes) for instant zero-vision routing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "cu_skill_save",
        "description": "Save the task you just finished under a name, so that cu_skill_run can repeat it without you. Leave out steps: fast-cu remembers what it did (in memory only) and returns the saved steps for you to check. Typed text that never showed on the screen (passwords) is not stored, it becomes a param. Or pass your own steps with {param} placeholders.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string", "default": ""},
                "params": {
                    "type": "object",
                    "description": 'What differs next time, as {name: value as used now}, e.g. {"city": "Berlin"}.',
                },
                "check": {
                    "type": "object",
                    "description": "How the finished task looks: text, gone, window, color or vlm as in `expect`. Must hold now; tested after every run.",
                },
                "drop": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Numbers of recorded steps to leave out; also works on the skill just saved.",
                },
                "steps": {"type": "array", "items": {"type": "object"}, "description": "Only for a skill you write yourself."},
                "triggers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional lowercase trigger phrases for Stage-0 hot-path matching in cu_start.",
                },
                "keep": {
                    "type": "boolean",
                    "default": False,
                    "description": "Pin the skill; otherwise it is deleted after 30 days without use (FAST_CU_SKILL_TTL_DAYS).",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "cu_skill_run",
        "description": "Repeat a saved task locally, without model calls. A recorded one looks for each place on the screen first and stops with the reason if something is different; repair that step, then go on with from_step. It needs no require_window: each step is tied to its window.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "params": {"type": "object"},
                "from_step": {"type": "integer", "default": 0, "description": "Recorded skills only."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "cu_skill_list",
        "description": "List saved skills with their params (also removes skills unused for 30 days unless pinned).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cu_skill_delete",
        "description": "Delete a saved skill that is no longer needed.",
        "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
    {
        "name": "cu_goal",
        "description": "Run a universal multi-step goal locally using the configured OpenAI-compatible VLM (e.g. Qwen3-VL / Qwen4) with zero cloud roundtrips per step. Returns compact trace when done, stuck, paused, or max_steps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Natural-language goal to accomplish inside the target window."},
                "max_steps": {"type": "integer", "default": 12},
                "max_side": {"type": "integer", "default": 1288},
                "thinking": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable reasoning tokens (slower, smarter) for complex goals.",
                },
                "verify_done": {
                    "type": "boolean",
                    "default": True,
                    "description": "Independently verify 'done' claims with a strict pixel YES/NO check.",
                },
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "settle_timeout_ms": {"type": "integer", "default": 250},
                "timeout_s": {"type": "number", "default": 20.0},
                "epoch": {"type": "integer", "description": "Optional monotone epoch ID; aborts immediately if superseded."},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "cu_plan",
        "description": "Plan-once local executor: ask the local VLM once for a cu_batch JSON step array (no per-step vision prefill), validate ops, and execute locally at full speed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Goal to compile into a cu_batch plan and execute locally."},
                "execute": {"type": "boolean", "default": True},
                "include_image": {"type": "boolean", "default": True},
                "thinking": {"type": "boolean", "default": False},
                "profile": {"type": "string", "enum": ["fast", "balanced", "safe"], "default": "fast"},
                "max_side": {"type": "integer", "default": 896},
                "max_tokens": {"type": "integer", "default": 1024},
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "timeout_s": {"type": "number", "default": 30.0},
                "epoch": {"type": "integer", "description": "Optional monotone epoch ID; aborts immediately if superseded."},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "cu_prefetch",
        "description": "Speculative read-only pre-grounding: warm active window, AT-SPI snapshot, and OCR cache in the background for the current or new epoch. Never sends mutating input.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hint": {"type": "string", "default": "", "description": "Partial user input / interim STT text."},
                "app_hint": {"type": "string", "default": ""},
                "new_input": {
                    "type": "boolean",
                    "default": False,
                    "description": "Advance epoch and cancel stale in-flight work before prefetching.",
                },
                "epoch": {"type": "integer"},
                "warm_ocr": {"type": "boolean", "default": True},
                "warm_atspi": {"type": "boolean", "default": True},
                "sync": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "cu_cancel",
        "description": "Advance the monotone epoch and immediately cancel all in-flight cu_batch, cu_goal, cu_plan, repeat_until, and servo_* loops (also releases held keys/buttons).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "default": "cancelled by user/new input"},
            },
        },
    },
    {
        "name": "cu_start",
        "description": "Two-speed immediate start (no TTS): advances epoch, consumes/starts read-only prefetch, Stage 0 runs a matching hot-path cu_skill or cu_highlight locally, Stage 1 optionally runs cu_plan after epoch check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": {"type": "string", "description": "User request or interim transcript."},
                "goal": {"type": "string", "description": "Optional planner goal for Stage 1 (cu_plan)."},
                "run_skill": {"type": "boolean", "default": True},
                "plan": {"type": "boolean", "default": False},
                "optimistic": {
                    "type": "boolean",
                    "default": True,
                    "description": "Apply the optimistic guard (no clicks or typing) to the skill and the plan.",
                },
                "highlight_roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "epoch": {"type": "integer"},
                "profile": {"type": "string", "enum": ["fast", "balanced", "safe"], "default": "fast"},
            },
            "required": ["input"],
        },
    },
    {
        "name": "cu_pause",
        "description": "Emergency pause / kill-switch: immediately block all mutating fast-cu input (same flag file as ./fast-cu-toggle).",
        "inputSchema": {
            "type": "object",
            "properties": {"reason": {"type": "string", "default": "paused by user"}},
        },
    },
    {
        "name": "cu_watch",
        "description": "Watchers run locally between tool calls: when `when` comes true in require_window, `then` runs as a guarded cu_batch. To react yourself, call action:wait in a loop: it returns as soon as a watcher reports (other calls queue meanwhile). Otherwise results arrive as watch_events on your next tool result. Without `then` a watcher only reports and also works while the user is in another window, as long as the watched part is visible on screen (list/wait show its `state`, e.g. covered or minimized); with `then` it acts only while its window is active. cu_cancel/cu_pause remove all watchers, and the user can stop them too (event stopped_by_user: do not add them again unasked).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "wait", "remove", "list"], "default": "add"},
                "name": {"type": "string"},
                "require_window": {"type": "string"},
                "when": {
                    "type": "object",
                    "description": "one or more of text, gone, vlm, changed, color, window (all must hold); optional roi/wroi (for `changed` leave out the title bar, it changes when the window is activated), min_score (default 0.65: letters may differ, numbers must match exactly)",
                },
                "then": {"type": "array", "items": {"type": "object"}, "description": "cu_batch steps; empty = only report"},
                "timeout_s": {
                    "type": "number",
                    "default": 25,
                    "description": "wait only, max 300; keep it below your client's tool timeout",
                },
                "ttl_s": {"type": "number", "default": 60, "description": "seconds; 0 = until removed or the server ends"},
                "max_fires": {"type": "integer", "default": 1, "description": "with `then` at most 10; without, 0 = no limit"},
            },
        },
    },
    {
        "name": "cu_resume",
        "description": "Resume fast-cu automation after clearing the emergency pause flag.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

# Every tool that sends input must name its target window (or opt out explicitly, with a reason).
_GUARDED_TOOLS: frozenset[str] = frozenset(
    {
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
        "cu_batch",
        "cu_skill_run",
        "cu_goal",
        "cu_plan",
        "cu_start",
    }
)
# Single-action tools that cu_batch covers fully: still callable, but not listed (saves ~2.4k tokens per turn).
_BATCH_COVERED: frozenset[str] = frozenset(
    {
        "cu_click",
        "cu_move",
        "cu_move_rel",
        "cu_scroll",
        "cu_drag_relative",
        "cu_type",
        "cu_key",
        "cu_click_text",
        "cu_stroke",
        "cu_command_palette",
    }
)
# Human kill-switch recovery: hidden from agents unless FAST_CU_ALLOW_AGENT_RESUME=1.
_AGENT_HIDDEN: frozenset[str] = frozenset({"cu_resume"})

for _t in TOOLS:
    if _t["name"] in _GUARDED_TOOLS:
        _props = _t["inputSchema"].setdefault("properties", {})
        _props["require_window"] = {
            "type": ["string", "boolean"],
            "description": 'REQUIRED: target window app_id substring ("blender"; "title:x" = caption). false needs unguarded_reason.',
        }
        _props["unguarded_reason"] = {"type": "string"}
