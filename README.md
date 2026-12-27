# fast-cu

Fast, token-efficient, universal live computer-use MCP server for **KDE Plasma 6 (Wayland)** — zero desktop or KWin C++ plugin changes required (animations, scaling, and Plasma settings stay untouched).

## Key Features

- **Persistent PipeWire ScreenCast RAM cache** (`fast_cu/capture.py`): Keeps live frames in RAM via `xdg-desktop-portal` (`persist_mode=2`, saved `restore_token`) + GStreamer `appsink` with isolated `GLib.MainContext`, zero-copy `crop_rgb()` / `proxy_gray()` views, and **0 cloud tokens while idle**.
- **Event-driven pacing & dirty-rect crops** (`fast_cu/vision.py`, `fast_cu/steps.py`, `fast_cu/runtime_text.py`): `wait_until_settled`, `wait_for_dirty` (focus-aware threshold after `focus_window`), dynamic event-driven `click_wait` in `set_fields`, and compact JPEG ROI crops (`mode="window"`, `mode="dirty"`, `mode="som"`).
- **Wayland EIS (`libei-1.0`) + `/dev/uinput` backend** (`fast_cu/eis_input.py`, `fast_cu/eis_shim.c`, `fast_cu/input_ctrl.py`): Set `FAST_CU_INPUT=eis` for `<0.1 ms` absolute multi-monitor pointer moves and discrete scrolling via `org.freedesktop.portal.RemoteDesktop`, with transparent fallback to `/dev/uinput`.
- **Closed-loop System-0 engine (0 VRAM)** (`fast_cu/servo.py`): `CausalCorrelator`, thread-local `DISOpticalFlow` (`servo_drag` with dead-time compensation and `mask_hud`, `servo_scroll_to` with end-of-scroll detection, `servo_hold_until` with `mode="flow"` particle/rain deadband).
- **In-process OCR (`deu+eng` default) + AT-SPI2 grounding** (`fast_cu/grounding.py`, `fast_cu/tess_ffi.py`, `fast_cu/atspi_tree.py`): `cu_click_text` / `read_text` use AT-SPI first, then `libtesseract` with dark-UI preprocessing, LRU frame-hash caching, and dirty-rect patching. `set_fields` caches resolved label anchors with automatic TTL, `win_rect`, and `no_visible_change` invalidation.
- **Optional local VLM System-1 reflex & agent loop** (`fast_cu/local_vlm.py`, `fast_cu/agent_loop.py`): OpenAI-compatible hook supporting `logprobs` `YES`/`NO` predicates (`vlm_check`, `vlm_end`), 2-pass zoom-in grounding, dual-model routing (`FAST_CU_VLM_FAST_URL`), `cu_goal` (short text commands, acts first and checks its work when stuck, fail-closed `verify_done`, a `wait` action for slow programs), and `cu_plan` (recursive `repeat` allowlist validation).
- **Standalone GIL-free safety watchdog** (`fast_cu/safety_watchdog.py`, `fast_cu/safety.py`): Separate process monitoring physical `evdev` mice (with 2 s hotplug rescan). Mouse movement, a click or (where your account may read the keyboard) a key press on a physical device while the agent acts triggers `SIGUSR1`: the action stops, keys and buttons are released, and the agent waits until you are done. It never looks at which key was pressed.
- **Mandatory window & cursor guards** (`fast_cu/runtime_tools.py`, `fast_cu/runtime_click.py`, `fast_cu/batch_helpers.py`): Mutating `cu_batch`, `cu_goal`, `cu_plan`, and `cu_start` require `require_window` (matched strictly on KWin `app_id`, or `title:` prefix) plus pre-click cursor-in-window verification. For `cu_start`, `_window_guard` runs **before** skill matching and Stage-0 execution whenever `run_skill=true` or `plan=true` (so a mismatched window aborts immediately with `window_mismatch: true` and 0 actions; only pure read-only `run_skill=false, plan=false` calls skip `require_window`).
- **Your policy, not the agent's** (`fast_cu/policy.py`, since 1.6.0): limits in `~/.config/fast-cu/policy.toml` that no tool argument can switch off, and a confirmation dialog for risky input. See [Policy and confirmation](#policy-and-confirmation).
- **Waiting and watching** (`fast_cu/watch.py`): conditions without a `roi` are read in the target window only (measured on a 3968x1152 desktop: about 50 ms per OCR check instead of 2.6 s). `changed` compares pixels, so without a `roi`/`wroi` a title bar that changes colour when you activate the window counts as a change. The `wait_any` batch step returns on the first of several conditions; `cu_watch` registers "when this appears in that window, run these steps", checked locally without the model. Watchers run only between tool calls and report as `watch_events` on the next tool result. One without steps only reports: it also watches while you work in another window, as long as the watched part is visible (nothing covers it, not minimized, on the current desktop; `state` says why it is not watching). One with steps acts only while its window is active. They end after `ttl_s` (`0` = until removed) or `max_fires` (`0` = no limit, report-only), and you can end them all with the button in the overlay or `./fast-cu-toggle stop-rules`. An agent that should react itself calls `cu_watch` with `action: "wait"`: the call returns as soon as a watcher reports, or after `timeout_s` (default 25, max 300; keep it below your client's tool timeout), and is then repeated. This is a plain tool call, so it works in any MCP client; other calls queue while it waits, except `cu_cancel` and `cu_pause`.
- **Immediate-start orchestration (`v1.5.0`)** (`fast_cu/fast_start.py`, `fast_cu/skills.py`): Monotone `epoch` IDs with instant `cu_cancel` abort across `cu_batch`, `cu_goal`, `cu_plan`, `repeat_until`, and `servo_*` loops (also triggered on `SIGUSR1` physical-mouse takeover and `cu_resume`); strictly read-only speculative `cu_prefetch` validated by `epoch` + `app_id` + `win_rect` + `frame_sig` content hash (`15 s` TTL); two-speed `cu_start` (local hot-path skill triggers + `highlight`); and an opt-in `optimistic` guard (see below).
- **Save and replay** (`fast_cu/recorder.py`, `fast_cu/runtime_replay.py`, `fast_cu/look.py`, `fast_cu/landmark.py`): `cu_skill_save` with only a name keeps the task that was just done, `cu_skill_run` repeats it locally, with a look at the screen before each click. See [Save and replay a task](#save-and-replay-a-task).
- **`optimistic` guard** (`optimistic: true` in `cu_batch`, on by default in `cu_start`): allows read-only ops, `highlight`, `scroll`, `servo_scroll_to`, `move`, `focus_window` and navigation keys, after expanding `repeat` templates. Everything else is blocked, including every click, because the guard cannot verify what is under the pointer. It is not a sandbox: `cu_batch` runs without it unless requested, the agent can set `optimistic: false`, `scroll` can change a slider or combo box, and `esc` can discard a dialog.
- **Token-lean MCP server** (`fast_cu/rpc.py`, `fast_cu/runtime_batch.py`, `fast_cu/schema.py`): Filters `27` internal tools down to `16` visible tools (`15.9 KiB` JSON) and omits successful `sleep_ms` / `wait_for_dirty` / `wait_settled` / `wait_for_text` entries from non-verbose `cu_batch` responses.

## Requirements

- Linux with **KDE Plasma 6 (Wayland)** and `xdg-desktop-portal-kde`
- Python `3.11+` with system bindings: `PyGObject` (`gi`, `GLib`, `Gio`, `Gst`, optional `GstVideo`), `numpy`, `opencv-python` (`cv2`), `Pillow`, `evdev`
- `tesseract` + `tessdata` (`deu`, `eng`)
- Optional for `FAST_CU_INPUT=eis`: `gcc`, `pkg-config`, `libei-1.0` and `xkbcommon` headers (to build `fast_cu/libfast_cu_eis.so`)
- Optional: `wl-clipboard`, so that a copied image is still there after fast-cu typed something by paste
- Optional for fast JSON serialization: `orjson`
- Optional for local VLM: `llama-server` (`llama.cpp` with Vulkan/ROCm/CUDA) + a compact VLM such as `GUI-Owl-1.5-4B-Instruct` (`i1-Q4_K_M` + `mmproj-Q8_0`)

## Optional: Build the Wayland EIS Shim

```bash
gcc -O2 -Wall -Wextra -shared -fPIC fast_cu/eis_shim.c \
  $(pkg-config --cflags --libs libei-1.0 xkbcommon) \
  -o fast_cu/libfast_cu_eis.so
```

## Install and self-test

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install .
```

```bash
.venv/bin/fast-cu-doctor
```

`--system-site-packages` makes the system `PyGObject` visible. The doctor lists what is missing and how to fix it.

## Quick Start with an AI Agent

Paste this into your AI coding agent (Antigravity, Claude Code, Codex, etc.):

> Set up `fast-cu` from this repository as an MCP server on my KDE Plasma 6 Wayland system. Check the required Python/system dependencies, optionally compile `fast_cu/libfast_cu_eis.so` if `libei-1.0` is available, run `python3 -m pytest -q tests` and the `cu_status` stdio smoke test, and register `fast-cu` in my MCP config (preserving existing servers). Do not change any desktop/Plasma settings. Remind me to bind `./fast-cu-toggle` to a global shortcut and call `cu_start_stream` once after reloading.

## Quick Start & MCP Configuration

Add `fast-cu` to your MCP client config (see [`.mcp.json`](.mcp.json)):

```json
{
  "mcpServers": {
    "fast-cu": {
      "command": "python3",
      "args": ["-m", "fast_cu.server"],
      "env": {
        "PYTHONPATH": "/path/to/fast-cu",
        "FAST_CU_INPUT": "eis",
        "FAST_CU_VLM_BACKEND": "llama",
        "FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1",
        "FAST_CU_VLM_MODEL": "GUI-Owl-1.5-4B-Instruct"
      }
    }
  }
}
```

On first run, call `cu_start_stream` once. KDE Plasma displays a single ScreenCast (and, with `FAST_CU_INPUT=eis`, RemoteDesktop) permission dialog. Tokens are persisted in `~/.cache/fast-cu/` with `0600` permissions so subsequent sessions connect silently.

## Policy and confirmation

### Settings window

The menu button in the overlay (or `./fast-cu-toggle settings`) opens a window with a permission for each app. Changes apply from the agent's next input on, without a restart:

| Permission | Clicks and keys in this app |
|---|---|
| Standard | as described under [Policy file](#policy-file); the window shows what that means for the app |
| Immer nachfragen (always ask) | like Standard, plus a question before every Enter |
| Frei (free) | no questions, not even before delete, send or pay |
| Nie anfassen (never touch) | refused |

The same window sets how long the agent waits after you used the mouse (3 seconds by default). A permission set there wins over the lists in `policy.toml`.

What counts is the window where a click, scroll, or the start or end of a drag lands, not only the active one: a visible password manager next to the browser is out of reach. A menu or dialog belongs to the window that opened it. Accessibility actions and bringing a window to the front are covered too. Moving the pointer across a window is not refused, and the agent can still see never-touch apps in screenshots.

**Knöpfe und Schalter der Programme lesen** (off by default) lets `cu_goal` see the real buttons and switches of a program instead of guessing from the picture: it hits them more reliably and knows what is already switched on. For this it turns on accessibility for all programs of your session (`org.a11y.Status IsEnabled`), as a screen reader would, and again after each login once `cu_goal` runs.

The agent cannot use the overlay or the settings window, and it holds still while you are in there. The window closes after 2 minutes without use. The settings lie in `~/.config/fast-cu/settings.json` (or `$FAST_CU_SETTINGS`) with a signature. If anything else edits or deletes that file, all input is refused until you open the settings and reset them. This stops an agent that edits the file with a shell or a text editor; it cannot stop a program that runs as you and forges the signature on purpose.

### Policy file

`~/.config/fast-cu/policy.toml` (or `$FAST_CU_POLICY`) is read when the server starts. Every key is optional; these are the defaults, lists shortened:

```toml
allow_apps = []            # non-empty: input only into these apps (substring of app_id)
block_apps = ["keepassxc", "bitwarden", "1password", "kwalletmanager", "polkit"]  # also keepass, ksshaskpass
allow_unguarded = false    # true lets the agent pass require_window:false
confirm = true             # ask you before risky input
confirm_apps = ["konsole", "kitty", "thunderbird", "discord", "telegram"]  # and other terminals, mail and chat apps
confirm_words = []         # extra words next to the built-in delete/send/pay list (English and German)
confirm_timeout_s = 60     # no answer means no
```

A list you set replaces the default list. A file that cannot be parsed or has an unknown key refuses all input.

A `zenity` dialog with "Deny" preselected appears for: Enter (or typing that submits) in a `confirm_apps` app, Enter in a browser when the page looks risky, `ctrl+enter` and `shift+delete` anywhere, and left clicks, with or without coordinates, where the text under the pointer matches the word list. A drag or stroke so short that it may be a click counts as one. Without `zenity` these actions are refused.

**Enter in a browser** goes through unasked when the address bar or a search field has just been focused (`ctrl+l`, `ctrl+t`, `ctrl+k`, `ctrl+f`, or a click on a field that reads "Search"). Otherwise fast-cu reads the window and asks if it shows an order, pay, send, publish, transfer or delete button, if the title names a chat site (WhatsApp, Discord, ...), or if nothing can be read, for example because the screen stream is not running. To be asked on every Enter, set the browser to "Immer nachfragen" in the settings window.

Reading the text under the pointer takes up to about 80 ms where the picture changes with every click, as in games; "Frei" skips it.

Limits: icon-only buttons are not recognised, nor are risky buttons scrolled out of view, Space on a focused button, or Enter in other apps outside `confirm_apps`. This governs fast-cu only: an agent that also has a shell can edit the file or send input by other means.

## Save and replay a task

When a task is done, the agent calls `cu_skill_save` with a name. fast-cu remembered the steps, so nothing has to be written down:

```json
{"name": "new contact", "params": {"city": "Berlin"}, "check": {"text": "Contact saved"}}
```

`cu_skill_run` with `{"name": "new contact", "params": {"city": "Paris"}}` then repeats it without asking a model.

- **It looks before it clicks.** The place has to look as recorded, including what is written there. fast-cu waits up to 6 seconds for it and finds it again if the window or the button moved. If two places look alike, or something else is written there, it sends nothing and reports the step. The agent repairs that step, continues with `from_step`, and saves under the same name again.
- **It checks whether the click did something**, by how much of the window changed. That is a guess, so give `check` a text that only the finished task shows; saving without it warns about the last step.
- **It knows which field it is.** Empty fields, checkboxes and buttons that appear several times look the same, so the text next to them decides: the label, or the row they are in. If that text moved, fast-cu follows it; if it is gone, it stops.
- **What it cannot check:** where the keyboard is. Text typed without a click first, for example after Tab, is only sent if the text next to that field is where it was. If fast-cu could not see which field it went to, saving warns about it and a replay stops there. Keys go to the window they were recorded in, after the previous step had an effect; `move`, `scroll`, `stroke` and the positions in `set_fields` with a `label` are not compared with a picture. Games and other pictures that never look the same twice cannot be replayed.
- **Passwords are not stored.** Typed text is kept only if fast-cu could read it on the screen afterwards. Everything else becomes a parameter that each run has to supply. A password that the program shows in plain text counts as readable, and so do clicks on an on-screen keypad.
- **Your limits apply every time**: permissions per app, questions before risky actions, pause and cancel. An earlier "yes" is not remembered. A question closes an open menu, so a risky entry in a menu is not clicked even after a yes; use a button or a key for it.
- **Where it is kept:** the recording is in memory only and starts over after a save, a `cu_start` or 15 minutes without a step. Saved tasks are in `~/.local/share/fast-cu/skills/`, readable only by you. They contain small pictures and nearby texts of the places that were clicked, and expire after 30 days without use unless saved with `keep`.

## Environment Variables

| Variable | Purpose |
|---|---|
| `FAST_CU_INPUT` | `eis` for Wayland `libei` (falls back to `/dev/uinput`) |
| `FAST_CU_VLM_URL` | OpenAI-compatible local VLM base URL (disabled when unset) |
| `FAST_CU_VLM_MODEL` | Model name (e.g. `GUI-Owl-1.5-4B-Instruct`, or `auto`) |
| `FAST_CU_VLM_BACKEND` | `llama` (auto-spawns `./fast-cu-llama`, enables `cache_prompt`) or `ollama` |
| `FAST_CU_VLM_FAST_URL` / `FAST_CU_VLM_FAST_MODEL` | Optional dedicated fast model endpoint for `vlm_check` |
| `FAST_CU_GOAL_THINKING` | Set `1` to enable thinking in `cu_goal` when `thinking` arg is omitted |
| `FAST_CU_GOAL_OCR` | Words read by OCR in the `cu_goal` prompt: by default only after a missed `click_text`, `1` at every step (slower), `0` never |
| `FAST_CU_OCR_LANG` | Override default `deu+eng` OCR language |
| `FAST_CU_ALL_TOOLS` | Set `1` to expose all 26 agent tools in `tools/list` |
| `FAST_CU_ALLOW_AGENT_RESUME` | Set `1` to expose `cu_resume` to agents (hidden by default) |
| `FAST_CU_ALLOW_CLIPBOARD_READ` | Set `1` to allow `clipboard_get` to return clipboard text (length-only by default) |
| `FAST_CU_NO_OVERLAY` / `FAST_CU_NO_TAKEOVER` / `FAST_CU_NO_AUTO_LLAMA` | Disable overlay pill / evdev watchdog / automatic `llama-server` spawn |
| `FAST_CU_POLICY` / `FAST_CU_SETTINGS` | Other places for `policy.toml` and `settings.json` |
| `FAST_CU_MONITOR_ALL` | Set `1` to watch virtual mice in addition to physical `evdev` mice |
| `FAST_CU_DEBUG` | Set `1` to write the errors that fast-cu works around (a window that has just closed, a missing library) to stderr, where MCP clients keep the log |
| `FAST_CU_EVAL_DIR` | Screenshot directory for `bench/vlm_eval.py` |

## Emergency Pause & Live Overlay

- **Desktop overlay pill:** Starts automatically with the server (or run `./fast-cu-overlay` standalone). Click to toggle pause/resume.
- **KDE global shortcut:** Bind `./fast-cu-toggle` in *System Settings → Shortcuts* (e.g. `Pause` or `Ctrl+Alt+P`).
- **Physical takeover:** Using your mouse or keyboard while the agent acts stops the action. Once you have been quiet for 3 seconds (adjustable in the settings window), the agent is told to look at the screen again and carries on by itself. To stop it for good, use the pause button or shortcut. The mouse is usually readable; most systems do not let your account read the keyboard, and then typing alone does not stop the agent. Adding yourself to the `input` group changes that, but lets every program you run read all your keystrokes. If you stay active, a call returns after about 20 seconds and the agent has to call again.
- **Message to the agent:** Click "Nachricht" in the overlay, or bind `./fast-cu-toggle note` to a shortcut. The agent holds still while you type; Enter sends, Esc closes. A running action stops and its result carries your text as `user_note`; otherwise it comes with the agent's next fast-cu call (the overlay says "noch ungelesen" until then, because an MCP server cannot wake an agent). It goes to the agent that used fast-cu last. Text on the screen cannot end up in `user_note`, and a message never answers a confirmation dialog. For a second after a message, further input is refused, so that agents which run many calls from one script stop and read it. Such an agent (seen with Codex) may end its turn there; tell it to continue.
- **Point and ask:** Put the mouse on something, press the shortcut for `./fast-cu-toggle point`, and write or say "what does this do?" or "make this red". Without a shortcut, click "Zeigen" and move the mouse there within 3 seconds. The place counts at that moment, so you can move on while you write; the overlay says what it recognised. The agent gets your message together with `pointed_at` (window, position, the text there and, with accessibility on, the button) and a picture of the surroundings with a ring around the place.
- **Commands that need no agent:** A message that only says to open something runs at once, also while no agent is connected: "öffne Downloads", "open Firefox", "open github.com". It works for your own folders, installed programs, web addresses and a few well-known sites, in German and English. The overlay shows it before you press Enter; Ctrl+Enter sends the text to the agent instead. If you speak such a command and no agent has worked in the last 15 seconds, it runs without Enter. Everything else, such as "open Downloads and sort them", goes to the agent.
- **Speaking to the agent (optional):** `python3 -m fast_cu.voice install`, then click "Sprechen" in the overlay or bind `./fast-cu-toggle voice` to a shortcut. Press once to speak, again when done, and a third time (or Enter) to send. The recognised text appears in the message field first, where you can correct it; Esc throws it away. The microphone is on only between the first and second press, for 60 seconds at most, and the overlay says "MIKROFON AN" in red. German, English and 23 other European languages are recognised without a setting.
  - *Local:* recognition runs on your CPU (sherpa-onnx with NVIDIA Parakeet TDT 0.6B v3, CC-BY-4.0). No audio is stored or leaves the machine; only the text you send reaches the agent. It needs about 750 MB on disk, and up to 1.2 GB of memory from the first word until 5 minutes after the last. A short sentence takes about 0.2 s on a 4-core server CPU. `python3 -m fast_cu.voice remove` deletes it all.
  - *Not for the agent:* there is no tool for it, and fast-cu refuses the agent's clicks on its bar and ignores the shortcut within a second of a key from the agent. An agent with a shell of its own could still start it, just as it could record with any other program; the overlay shows it.
- **MCP tools:** `cu_pause` (and `cu_resume` when explicitly enabled).

## Development

```bash
pip install -e ".[dev]"
ruff format . && ruff check .     # code format and linter; functions with more than 15 branches are refused
mypy                              # types
python3 -m pytest -q -n auto      # tests: never touch the desktop, uinput or the real PAUSE file
```

GitHub runs the same four for every pull request. `tests/test_portal.py` runs the real screen capture against a stand-in for the desktop portal; it is skipped without PyGObject and GStreamer. What only KWin can show (window order, focus, pointer speed) has to be tried on a Plasma session.

| Files in `fast_cu/` | What they do |
|---|---|
| `server.py`, `rpc.py`, `schema.py` | start the server, speak MCP, describe the tools |
| `runtime.py`, `runtime_*.py` | run the tools; each file is one part of `FastCuRuntime`, and `runtime_base.py` holds what they share |
| `runtime_gate.py`, `policy.py`, `settings.py`, `safety.py`, `safety_watchdog.py` | decide whether an action may happen, and stop when the user takes over |
| `steps.py`, `batch_helpers.py`, `watch.py`, `fast_start.py` | steps of a batch, rules that watch the screen, preparing the first step while the agent still thinks |
| `deps.py`, `doctor.py` | reload changed files without a restart (tests replace desktop functions here), check the installation |
| `agent_loop.py`, `goal_*.py`, `agent_plan.py`, `local_vlm.py`, `model_server.py` | `cu_goal` and `cu_plan` with a local model |
| `capture.py`, `portal.py`, `vision.py`, `grounding.py`, `tess_ffi.py`, `look.py`, `icons.py` | get the picture of the screen, compare it, find text and icons in it |
| `input_ctrl.py`, `eis_input.py`, `keymap.py`, `timing.py`, `servo.py` | mouse and keyboard |
| `kwin_bridge.py`, `atspi_tree.py`, `accessibility.py`, `controls.py`, `hybrid.py` | windows, buttons and other help from the desktop |
| `recorder.py`, `runtime_replay.py`, `replay_search.py`, `landmark.py`, `skills.py`, `ui_map.py` | save a finished task and repeat it |
| `overlay.py`, `settings_window.py`, `voice.py`, `quick_commands.py`, `pointing.py` | the bar, the settings window, speech input, commands that need no agent, and what the user points at |

An optional thing that fails (a window that has just closed, a missing library) must not stop the work, but it must not vanish either: use `quietly("read the title")` or `ignored("read the title")` from `quiet.py`, which `FAST_CU_DEBUG=1` shows.

### More checks

```bash
# Smoke-test MCP stdio server
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"cu_status","arguments":{}}}\n' \
  | python3 -m fast_cu.server

# Local VLM evaluation suite (honesty, grounding, latency, VRAM)
FAST_CU_EVAL_DIR=/path/to/eval_cases python3 bench/vlm_eval.py \
  --url http://127.0.0.1:11435/v1 --model GUI-Owl-1.5-4B-Instruct
```

## Security Disclaimer

> **Use at your own risk.**
>
> This project controls your real mouse, keyboard, clipboard, and desktop applications. I tried to make it as safe as possible (window/cursor guards, an opt-in no-click mode, epoch cancellation, physical-mouse takeover watchdog, emergency `PAUSE` kill-switch), **but there is a high likelihood that bugs, edge cases, or security issues exist that I did not catch.**
>
> - **Use with caution** — supervise it while running, keep `./fast-cu-toggle` bound to a global shortcut, and consider running untrusted workflows in a separate user session or VM.
> - **No warranty / no liability** — I take no responsibility for any unintended clicks, data loss, actions taken in apps/websites, or other damage resulting from using this software.
> - **Written with AI** — This codebase was largely written and iterated with AI assistance. Review the code yourself before relying on it in sensitive environments.

## Hobby Project & Contributions

This is a **hobby project** — you are very welcome to fork it, experiment with it, and keep building on it! If you publish something based on `fast-cu` or reuse parts of it, I would genuinely appreciate a brief mention/credit back to this repo.

## License

MIT — see [LICENSE](LICENSE). See [RULES.md](RULES.md) for agent usage guidelines and [CHANGELOG.md](CHANGELOG.md) for release history.
