# Changelog

## Unreleased

- **Point and ask**: put the mouse on something, press the shortcut for `./fast-cu-toggle point` (or click "Zeigen" and move there within 3 seconds) and write or say "what does this do?". The agent gets the message together with `pointed_at`: the window, the position, the text or button there, and a picture with a ring around the place.
- **"Open Downloads" runs without the agent**: a message that only says to open one of your folders, an installed program or a web address runs at once, in German and English. The overlay shows it before you press Enter, and Ctrl+Enter sends the text to the agent instead. A spoken command runs without Enter if no agent has worked in the last 15 seconds.
- **Answers at once when screen sharing is refused**: if the desktop refused the first question, `cu_start_stream` waited out the full 20 seconds and then spoke of a timeout. It now names the reason right away. The same goes for the input permission with `FAST_CU_INPUT=eis`, and a question that nobody answers is taken back instead of staying on the screen.
- **Buttons of a dialog are found behind a big window**: with accessibility on, a program with more than 400 elements could use up the limit before its dialog was read. The active window and its dialogs now come first.
- **Crashes fixed**: `cu_goal` when the screen stream ended while it opened a file, a background rule when KWin stopped answering, an action at a place outside the screen, a damaged picture in a saved task (now reported as such), and a request with an `id` or tool name of the wrong type, which ended the server's reader.
- **`FAST_CU_DEBUG=1`** writes the errors that fast-cu works around to stderr, where MCP clients keep the log. Before, about 130 places dropped them without a trace.
- **Inside**: the longest function had 826 lines and is now a class in four modules; no function has more than 15 branches. All code has one format and checked types. GitHub checks format, linter, types and tests for every change. The tests are sorted by topic, and the real screen capture is tested against a stand-in for the desktop portal.

## 1.10.2 — Shortcuts press the right key on every keyboard layout, and small numbers are read

- **Shortcuts follow your keyboard layout**: fast-cu pressed the keys where a US keyboard has them. On a German layout `ctrl+plus` and `ctrl+minus` therefore did not zoom, and `ctrl+z` and `ctrl+y` were swapped, so undo became redo. It now asks the desktop which key carries the character, also after you switch layouts. If the layout cannot be read, plus and minus use the number pad, which is the same everywhere.
- **`ctrl++` and signs such as `ctrl+/` work**: `ctrl++` pressed only Ctrl and still reported success, and most signs were refused as unknown keys.
- **`list_windows` names the minimized programs it leaves out** (`minimized: ["firefox"]`), so that a minimized window no longer looks closed. `all: true` still lists them in full.
- **`read_text` finds single digits that stand alone**, such as a count in its own table cell. Tesseract drops single characters as specks. Each is now read again in up to three ways and only reported if they do not contradict each other, so an unclear digit is left out instead of guessed. Digits on coloured badges are still missed, and a lone `l`, `I` or `Z` can look like a digit in some fonts.
- **`read_text` reads small gray text on light pages**, for example dates under a title. Light pages are now enlarged first, as dark ones already were; reading a whole light screen takes about half as long again.

## 1.10.1 — Clicks by name hit the right control, and `cu_goal` opens and renames files

- **Clicks by name press only what is visible**: with accessibility on, `click_text` and `smart_click` could press an entry of a closed menu ("Save As..." for "Save") or a button in another window of the same program. Something scrolled out of view must now be scrolled to first.
- **Clicks by name find the real controls of more programs**: with accessibility on, `click_text` and `smart_click` now recognise a program by its process, because names such as `org.kde.dolphin` and `dolphin` did not match and the text was searched on the screen instead. Calculator keys are found by their sign, although accessibility calls them "Eight" or "Multiplizieren".
- **`cu_goal` opens and renames files where one click only selects them**: if the goal is to open the clicked entry it presses Enter, and to rename it, F2 followed by the new name. It stops as soon as the window title names what it was asked to open. When a text is typed and only Enter is missing, it no longer types the text again.
- **`cu_goal` finds calculator keys**: `click 8` means the key with the 8, and a click just beside the only sign the goal names goes to that sign. Longer sums still often fail, because the small model aims at the wrong digits.
- **`cu_goal` stops at the text the goal waits for**: for goals such as "until the result 56 is shown" it looks for that number or quoted text after each change.
- **The local model keeps running for the other agents**: with several fast-cu servers, the one that had started `llama-server` stopped it when it closed. Now the last one does.

## 1.10.0 — Save a finished task and repeat it, and a more reliable `cu_goal`

- **Save a finished task and repeat it**: `cu_skill_save` with only a name keeps what was just done, and `cu_skill_run` repeats it without the model. Before each click it compares the place on the screen with the recorded picture: it waits for slow programs, finds buttons and windows that moved, and stops if a button says something else. Empty fields, checkboxes and repeated buttons are recognised by the text next to them. A step that no longer fits is reported with its number; after repairing it, continue with `from_step` and save again under the same name. `params` names what differs next time, `check` how the finished task looks, `drop` leaves out steps. Works with any MCP client.
  - **Passwords are not stored.** Typed text goes into the file only if it could be read on the screen afterwards; anything else becomes a parameter. Until you save, the recording exists in memory only.
  - **Your limits apply to every replay**: app permissions, questions before risky actions, pause and cancel work as for any other action, and an earlier "yes" is not remembered.
- **Questions before risky clicks also on framed buttons**: for a click by position, text inside a button's frame was often not recognised, so a click on "Delete" could pass without a question. The question now also comes when the pointer already covers the text of the button. After a yes, nothing is clicked if the place looks different, for example because the question closed a menu.
- **Reading text no longer stalls while the computer is busy**: Tesseract split its work over 4 threads that blocked each other when all cores were in use, so one read could take more than 25 seconds instead of one. It now uses one thread: as fast on an idle machine, with about a third of the CPU time.
- **`cu_goal` waits for slow programs**: it gave a program 250 ms to react, told the model not to repeat the action, and gave up after three tries, before many programs open a window. The model can now answer `wait` (ends at the first change on the screen, after 2 seconds at most) and is told how long ago its last action was. Repeating an action that shows no effect yet is held back for up to 1.5 seconds, because a second press often undoes the first. If nothing happens at all, `cu_goal` still stops as `stuck`, now after about 5 seconds instead of 1, plus the model's own time.
- **`cu_goal` decides sooner**: it read the whole window with OCR before every decision, which took up to 0.8 seconds on a new page and did not help the model. It now does so only after a `click_text` that found nothing (`FAST_CU_GOAL_OCR=1` brings the old way back). The model answers with short commands such as `click 47 150` instead of JSON, half as long; JSON is still understood.
- **`cu_goal` sees a sharper picture**: 1288 instead of 672 pixels on the longer side (`max_side`). With the smaller picture the model often missed small buttons.
- **`cu_goal` remembers what it did**: the model reads which control it clicked, what stands beside it, and which text appeared or disappeared, for example "new on the screen: Cart: Lamp". Ticked boxes and other small changes count as changes. It is told when an input field is ready for text and when a click or typed text missed.
- **`cu_goal` notices when it is finished**: after a change, before repeating an action, and when nothing works any more, it asks the model how sure it is that the goal is reached.
- **`cu_goal` does not repeat delete, send, buy and similar clicks**: once such a click has worked, the same one again, or the same button in a row the goal does not name, ends the run with a reason instead of hitting the next item. Share and restore count too. If the goal gives a name in quotes or a file name, such a button in another row is not clicked; the model is told to look for the right row or to scroll.
- **`cu_goal` acts first and checks afterwards**: when it is stuck, goes in circles, keeps waiting or says "done" too early, it looks at the screen again, works out what is missing and carries on, up to 3 times. Before, it gave up.
- **`click_text` misses less**: after a small change only the changed lines are read, which could miss words that are plainly there, and every retry failed too. Before giving up, everything is read once more.
- **`cu_goal` uses the real buttons and switches** of programs that share them through accessibility: a click just beside a button goes to the button, the model is told which switches are on or off, and a switch that is right already is left alone. Off by default, because it needs accessibility for all programs: turn on "Knöpfe und Schalter der Programme lesen" in the settings window. Other programs work as before.
- `bench/goal_bench.py` runs whole `cu_goal` tasks in a hidden browser, `bench/goal_judge.py` compares ways to ask whether a goal is reached.

## 1.9.0 — Talk to the agent while it works, and a permission for each app

- **Settings window with a permission per app**: the menu button in the overlay (or `./fast-cu-toggle settings`) sets each app to never touch, always ask, free, or the standard rules, and how long the agent waits after you used the mouse. Changes apply at once. The agent cannot reach that window or the overlay, and a settings file changed by anything else refuses all input.
- **Blocked apps are out of reach even when another window is active**: clicks, scrolls and both ends of a drag are now judged by the window they land in. Before, a click into a visible password manager went through while the browser was active. Menus and dialogs count as the window that opened them; accessibility actions and `focus_window` are covered too.
- **Clicks without coordinates ask like clicks with them**: `cu_click` with only a button, held clicks, and strokes or drags short enough to be a click used to press "Delete" or "Send" without a question.
- **Fewer needless questions on the `/dev/uinput` path**: a click on a browser's search field was forgotten at once, so the next Enter asked although it should not.
- **Messages to the agent while it works**: a text field in the overlay (button "Nachricht", or `./fast-cu-toggle note` on a shortcut). A running action or `cu_watch` wait ends, and its result carries the text as `user_note`. Works with any MCP client.
- **Speaking to the agent** (optional): `python3 -m fast_cu.voice install`, then the button "Sprechen" or `./fast-cu-toggle voice`. Speech is recognised on your own CPU, and you see the text before it is sent.
- With several fast-cu servers there is one overlay, not one per server on top of each other.
- **Waiting instead of pausing**: when you use the mouse while the agent acts, it stops, waits until you have been quiet for 3 seconds and carries on. Before, everything stayed paused until "Weiter". Mouse buttons count now too, and the keyboard where your account may read it (most systems do not allow that), and `cu_start` is covered. The pause button and shortcut work as before.
- **Steps with `expect` stop at once** on cancel, pause, takeover or a message; they used to run to their `within_ms` limit.
- With several fast-cu servers, a takeover only stops the one that is acting.
- **Text clicks prefer the active window**: `click_text`, `smart_click` and `locate_text` search it first, then right around it for menus, then the whole screen, so the same word in another window is no longer picked by accident. Words of up to three letters must stand alone ("OK" no longer matches "Bookmarks").
- **Positions that drifted or were out of date**: `smart_click` with `dx`/`dy` added the offset twice from the third use on, `set_fields` reused label positions after the panel had scrolled, and `servo_scroll_to` could report a position from the middle of smooth scrolling. It now searches only when the page stands still.
- **Small dark text in a light menu on a dark screen** is found more reliably: the light areas are read once more by themselves.
- **Batches and skills say what already ran** when a step fails or is refused; a refusal always ends the batch. `repeat` works in saved skills, and `highlight` works with `text`.
- **Cancel ends a held `cu_click` without coordinates.**
- **Faster**: `find_color` and picture comparisons take a fraction of the time, one OCR pass serves searching, reading and `cu_prefetch`, and a local model timeout is no longer doubled by a retry.
- **Clicks on accessibility elements land where the element is**: Wayland programs do not know where their window is, so `element_index`, marks and the fallback of `click_text` missed in every window away from the top left of the screen. Positions now come from KWin's window table; GTK 4 programs give none and are read by OCR.
- **`require_window` also covers where the pointer acts**: a click, scroll, or the start of a drag that lands in another app's visible window is refused. Menus, panels and dialogs of the window still work.
- **Several monitors of the same size**: the desktop's own position of the captured monitor decides; before, clicks could go to the other one. `cu_status` warns if the desktop gives none.
- **Searching for a text that is not on the screen is several times faster** on light pages, and `servo_scroll_to` reads only the window under the pointer.
- `cu_click` with a position and `hold_ms` holds the button; before, it clicked at once.
- Typing by paste puts a copied image back (needs `wl-clipboard`).
- **No crash when KDE's accessibility service cannot be reached**: its library ends the whole program then, so the server stopped at the first click on a text. The connection is now tried first; without it, texts are found by OCR, and `cu_status` shows `atspi_error`.
- `focus_window` says when a window did not come to the front, regions beyond the edge of the screen are cut instead of moved, the screen-share session is closed on every stop, and malformed `params` no longer end the server's reader.

## 1.8.0 — Watching in the background, for as long as wanted

- **Watchers in the background**: a `cu_watch` rule without `then` steps keeps watching its window while another one is active, for example on a second monitor. It pauses while the watched part is covered, minimized or on another virtual desktop, and `state` in `list` and `wait` says so. Rules with steps still act only while their window is active.
- **Watchers as long as wanted**: `ttl_s: 0` runs until removed (before: 600 s at most), `max_fires: 0` reports without a limit (report-only rules). Rules running longer than 10 minutes spend at most a quarter of the time reading the screen.
- **Stopping rules**: the overlay shows how many rules run, with a button that ends them all; `./fast-cu-toggle stop-rules` does the same. A client that gives up on one call (timeout, Esc) now only removes rules with steps; `cu_cancel` and `cu_pause` still remove all.
- **`changed` rules fire more than once**: with `max_fires` above 1 they stopped reporting after the first change. They now report every change, at most once a second. When a window comes back into view, moves or slides in with its virtual desktop, they wait until the picture stands still.
- **Less CPU while watching**: a rule skips pictures it has already seen and no longer converts the whole desktop picture just to see that nothing changed.
- More than 20 unread events are no longer dropped silently; `dropped_older_events` says how many are missing.

## 1.7.0 — Waiting for screen events, fresh screen reads, exact numbers and drags

- **`cu_watch` `action: "wait"`**: blocks until a watcher reports something, so an agent can react to the screen in any MCP client, without polling or a client-specific push feature. Events carry `ago_s`.
- **Outdated text after small changes**: a change made of thin strokes only (for example `118` to `119` in 11-16 px text) counted as "nothing changed". `read_text`, `expect: {text}` and watchers then kept returning the old text until something larger changed there, `cu_observe` reported no change, and the local VLM could be sent the previous picture. These comparisons are exact now.
- **Ended screen stream**: when the stream fails or the desktop closes it, the last picture is dropped instead of being served as current, and the stream is restarted with the saved permission. `cu_observe` reports `frame_age_ms`; a stream that hangs without an error is still only visible there.
- **Numbers must match exactly** when text is searched (rules, `expect`, `wait_any`, `click_text`, labels, AT-SPI names): "Status 119" no longer matches "Status 118", and "Item 1" no longer matches "Item 10", whatever `min_score` says. Letters may still differ. If OCR misreads a digit, the text now counts as missing instead of as a match.
- **`drag_relative` lands where asked**: pointer acceleration stretched drags (200 x 100 became about 369 x 185 pixels). The drag is now corrected against the real cursor position and reports `moved`. When an app locks the pointer, plain deltas are sent as before.

## 1.6.0 — User policy and confirmation, `wait_any` and watchers, instant cancel, `server.py` split

- **`wait_any` batch step**: waits for whichever of several conditions comes first (`text`, `gone`, `vlm`, `changed`, `color`, `window`) and runs that case's `then` steps.
- **Watchers (`cu_watch`)**: "when this appears, run these steps", checked locally between tool calls. Window-bound, time-limited, through the same policy and confirmation as any input; removed by `cu_cancel`/`cu_pause`.
- **Cancel and pause act during a running call**: stdin is read on its own thread, so `cu_cancel`, `cu_pause` and the client's `notifications/cancelled` (Esc) no longer wait for the current call to finish. Calls queued before a stop are not run. One-shot holds, drags and strokes stop on cancel too.
- **User policy** (`fast_cu/policy.py`): `~/.config/fast-cu/policy.toml` with `allow_apps`, `block_apps` (password managers by default) and `allow_unguarded`. **Breaking:** `require_window: false` is refused unless `allow_unguarded = true`.
- **Confirmation dialog** for risky input (Enter in terminals, mail and chat; `ctrl+enter`; `shift+delete`; clicks on delete/send/pay text). Needs `zenity`.
- **Enter in a browser asks when the page looks risky** (order, pay, send, publish, transfer or delete button in view, chat sites, or an unreadable page). Address bar and search fields stay unasked.
- **Window crop before the first click**: on several monitors the browser check and the local VLM read the wrong part of the desktop, and `wx`/`wy` pointed to the wrong place, until a click had detected the monitor layout. The check for stale window geometry now also works after that.
- **Closed confirmation bypass**: `control+enter`, `leftctrl+enter`, `rightctrl+enter`, `leftshift+delete`, and a modifier held with `key_down` are now judged like `ctrl+enter` and `shift+delete`.
- **Install and self-test**: `pyproject.toml`, `fast-cu` and `fast-cu-doctor` commands.
- **Breaking: `optimistic` mode no longer clicks**: `click` and `click_text` are blocked, `reversible: true` is ignored (an agent could vouch for itself, and the danger word list missed words such as "Löschung"; the list is gone). Hot-path skills that click need `optimistic: false`.
- **Closed guard bypasses**: `key` is judged by the same `combo`/`keys`/`key` order that is pressed; `cu_start` applies the guard to the Stage-1 plan too; nested `if_text`/`repeat_until` input steps re-check `require_window` each time.
- **Fox scripts** moved to `examples/`; `draw_fox.py` takes desktop size and canvas centre as arguments.
- **Split `server.py`** (2493 to 187 lines, tools behave the same): `server.py` starts the process, `rpc.py` speaks JSON-RPC, `runtime.py` holds state and the input gate, `runtime_*.py` hold the tools, `deps.py` holds the functions that hot reload and tests replace. **Breaking for scripts:** most names are no longer importable from `fast_cu.server`; `FastCuRuntime`, `handle_jsonrpc` and `main` still are.
- **Tests**: the EIS shim test is skipped when `libfast_cu_eis.so` is not built; two tests no longer read the real desktop.

## 1.5.1 — Hardening (`repeat` substitution, `frame_sig` prefetch, takeover `SIGUSR1` epoch cancel)

- **Closed `repeat` `$var` bypass in `optimistic` mode (`fast_cu/fast_start.py`)**: `check_batch_optimistic()` now runs `expand_repeat(steps)` before validating steps and expanded `_DANGEROUS_TEXT_RE` with indirect DE/EN destructive terms (`verwerfen`/`discard`, `widerrufen`/`revoke`, `kündigen`, `deaktivieren`, `archivieren`, `sign out`, etc.).
- **Content-verified `cu_prefetch` (`fast_cu/fast_start.py`, `fast_cu/server.py`)**: `PrefetchManager` stores a fast `blake2b` signature of the strided grayscale ROI (`compute_frame_sig()`) and invalidates cached entries on `win_rect` move or `frame_sig` change (reporting `last_prefetch_status`: `hit`, `no_entry`, `ttl_expired`, `epoch_mismatch`, `win_rect_changed`, `frame_sig_changed`). `cu_batch` only queries `win_rect`/`frame_sig` when a prefetch entry exists (`has_entry()`).
- **Takeover & resume epoch discipline (`fast_cu/server.py`)**: `SIGUSR1` (`_release_worker`), in-process takeover `on_pause`, and `cu_resume` now all call `epoch.cancel()` and `prefetch.clear()`, preventing any pre-pause epoch/prefetch from firing after resume.
- **Docs & tests (`README.md`, `tests/test_core.py`)**: Documented that `cu_start`'s `_window_guard` runs **before** skill matching whenever `run_skill=true` or `plan=true`. Added `test_fast_start_audit_hardening_repeat_framesig_and_takeover_resume` (`84 passed, 1 skipped`).

## 1.5.0 — Immediate start (`epoch`/cancel, read-only prefetch, two-speed `cu_start`, optimistic guard)

- **Epoch & cancel discipline (`fast_cu/fast_start.py`, `fast_cu/server.py`, `fast_cu/agent_loop.py`, `fast_cu/steps.py`)**: Thread-safe monotone `epoch` IDs with per-epoch `threading.Event`. `cu_cancel` (and `cu_pause`) immediately cancels in-flight `cu_batch`, `cu_goal`, `cu_plan`, `repeat_until`, `wait_for_*`, `sleep_ms`, and `servo_*` loops and releases held keys/buttons. `cu_goal`/`cu_plan` verify `epoch` both before starting and immediately after the VLM response so stale plans never click.
- **Speculative read-only pre-grounding (`cu_prefetch`)**: Warms active window (`_sync_screen_size()` + single-window ROI), AT-SPI snapshot, and OCR cache in the background with zero mutating input. Tagged by `epoch` with a `15 s` TTL; invalidated on epoch change (`prefetch_discarded_stale`).
- **Two-speed start & hot-path skills (`cu_start`, `fast_cu/skills.py`)**: `cu_skill_save` accepts optional `triggers: [...]`; `cu_start` runs matching reversible skills or `highlight` locally in Stage 0 (0 LLM tokens) and optionally invokes `cu_plan` in Stage 1 after an `epoch` check.
- **Strict optimistic guard (`optimistic: true`)**: Allowlists read-only ops, `highlight`, `scroll`, `servo_scroll_to`, `move`, `focus_window`, safe navigation keys, and explicitly `reversible: true` clicks without danger keywords; hard-blocks `type`, `set_fields`, `stroke`, `servo_drag`, `delete`/`enter`/`ctrl+s`/`ctrl+w`, `dbus clipboard_set`, and DE/EN danger keywords (`löschen`/`delete`, `senden`/`send`, `bestätigen`/`confirm`, `bezahlen`/`pay`, `überschreiben`/`overwrite`, etc.). `require_window` and fail-closed `verify_done` remain mandatory.
- **Telemetry & tests (`tests/test_core.py`)**: `cu_status` exposes `fast_start` telemetry (`prefetch_hits`, `epoch_aborted_batches`, `epoch_aborted_servos`, `interruption_misclicks`, `optimistic_blocked`, `stage0_skill_hits`, `stage0_highlights`). Added tests for stale-epoch races, `servo_*` abort, optimistic guard blocks, and prefetch hit/invalidation (`83 passed, 1 skipped`).
- **Docs (`README.md`)**: Added Security Disclaimer (use at own risk, AI-written, no liability) and Hobby Project / attribution note.

## 1.4.7 — Closed-loop servo, `GUI-Owl-1.5-4B`, watchdog, audit polish (`9.3/10`)

- **Closed-loop System-0 (`fast_cu/servo.py`)**: `CausalCorrelator`, thread-local `DISOpticalFlow` with `proxy_gray` + dynamic `max_dim=320` stride, dead-time-aware `servo_drag` (`mask_hud`, sign check, `t_frame` latency measurement), `servo_scroll_to` (error abort, `seq_before` advance, `cancel_check`), and `servo_hold_until(mode="flow")` (0.4 px/frame deadband, keyframe preservation).
- **Standalone safety watchdog (`fast_cu/safety_watchdog.py`)**: GIL-free `evdev` selector process with 2 s hotplug rescan, 20 ms status throttling, atomic `PAUSE` writes, and async-signal-safe `SIGUSR1` release via helper thread.
- **Local VLM & agent loop (`fast_cu/local_vlm.py`, `fast_cu/agent_loop.py`)**: `GUI-Owl-1.5-4B-Instruct` default (`fast-cu-llama` with `-fa on -c 4096 -ctk q8_0 -ctv q8_0`), 2-pass zoom-in grounding, per-endpoint HTTP keep-alive locks, `reasoning_effort: "none"` guard, SentencePiece logprob normalization, `cu_goal` (fail-closed `verify_done`, `<think>` stripping, anti-repeat auto-`stuck`), `cu_plan` (recursive `repeat` validation, `each` bounds, `expand_repeat` depth/length caps), and dual-model `FAST_CU_VLM_FAST_URL` routing.
- **Capture & EIS hardening (`fast_cu/capture.py`, `fast_cu/eis_input.py`, `fast_cu/eis_shim.c`)**: Isolated per-thread `GLib.MainContext`, `_starting` guard in `try/finally`, `fd_lock` timeout FD-leak protection, hoisted `GstVideo` stride lookup, frame snapshots in `crop_rgb`/`proxy_gray`/`pixel_rgb`/`image`, and removed double-close in `eis_shim.c`.
- **OCR, pacing & token savings (`fast_cu/grounding.py`, `fast_cu/server.py`, `fast_cu/steps.py`)**: `lang="auto"` defaulting to `deu+eng`, `set_fields` OCR label anchor cache (TTL + `win_rect` + `no_visible_change` invalidation), dynamic event-driven `click_wait` in `set_fields`, focus-aware `wait_for_dirty` threshold (`0.04` for 0.8 s after `focus_window`), and omitting successful `wait_for_dirty`/`wait_settled`/`wait_for_text` entries from non-verbose `cu_batch` responses.
- **Tests & bench (`tests/test_core.py`, `bench/vlm_eval.py`)**: `80 passed, 1 skipped` (isolated `PAUSE_FILE` + `STATUS_FILE`, behavior tests for `servo_drag`, `servo_scroll_to`, `grounding`, `safety_watchdog`, `cu_batch` `expand_repeat` limit, `cu_goal` thinking env). Portable `FAST_CU_EVAL_DIR` / `bench/eval_cases` default in `bench/vlm_eval.py`.

## 0.9.0 — Wayland EIS (`libei-1.0`), `mode: "window"`, modular core, Neon reviews

Measured live on KDE Plasma 6 Wayland (dual-monitor `3968×1152`, Blender 5.3.1, 15-part 3D fox):
- **`move` (`1000 px`)**: `150–163 ms` (`EV_REL` closed-loop) → **`46.9–73.0 ms`** (adaptive `EV_REL`) → **`0.01–0.06 ms`** (**Wayland EIS `eis_abs`**)
- **`set_fields` (9 values)**: `380–388 ms` → **`221–223 ms`**
- **15-part 3D fox build**: `22.24 s` (`v0.7.1`, `116` steps) → `9.05 s` (`v0.8.0`, `89` steps) → **`7.02 s`** (`100` steps incl. reset, `70 ms/step`, `0` errors)
- **`focus_window` (already active)**: `353 ms` → **`0.9–1.2 ms`**

### New
- **Wayland EIS (`libei-1.0`) absolute pointer & scroll backend** (`fast_cu/eis_shim.c`, `fast_cu/eis_input.py`): enable with `FAST_CU_INPUT=eis` (one-time KDE RemoteDesktop consent persisted via `0600` `restore_token`). Falls back transparently to `/dev/uinput`.
- **`cu_observe` / `observe_end` `mode: "window"`**: automatically crops the active window for sharp multi-monitor observations at the same token cost; `mode: "full"` now also honors `roi` and `grid`.
- **Modularized `server.py`**: `2764 → ~1700` lines (`-40%`), split cleanly into `schema.py`, `batch_helpers.py`, and `steps.py` (`STEP_HANDLERS` dispatch table).
- **Speed & token cuts**: `orjson` JSON-RPC output, `CachedFrame.pixel_rgb()`/`crop_rgb()` directly on raw `BGRx`, RAM icon template cache, `600 ms` guard TTL, `cursor_seq` race fix, adaptive `EV_REL` fallback gain (`600 px`, `0.85`), `set_fields` `select_all_on_tab: false`, `vlm_end` yes/no fast-path (`max_side=392`), optional `allow_tophat=false` for OCR polling, and 10 lean tools in `tools/list` (`cu_move_rel`, `cu_drag_relative`, `cu_command_palette` moved to `_BATCH_COVERED`).

### Safety & Reliability (2× Neon whole-project review)
- Recursive `is_step_read_only()` blocks unguarded mutations hidden inside `if_text`, `vlm_check`, `vlm_compare`, `repeat_until`, and `repeat`; `focus_window` and `dbus clipboard_set` respect `PAUSE`.
- `cu_resume` hidden from agents by default (`FAST_CU_ALLOW_AGENT_RESUME=1` opts in).
- `cu_skill_run` calls `release_all()` in `finally` and triggers stream autostart.
- `expect` ROI clamping (`vision.clamp_roi()`), strict `wroi` errors, `_resolve_vlm_roi`, `expect.color` bounds/shorthand hex, and `vlm_end` frame settle wait.
- `no_visible_change` warnings preserved in compact `cu_batch` output with a tighter field band and `min_diff_ratio = 0.0005`.
- `evdev` unplug guard (drops dead fds instead of 100% CPU spin); `grounding._INCR_STATE` keyed by `roi_key` with LRU cap and reading-order sorting; `capture` frees `_raw` after RGB conversion and uses `threading.Condition` + unique portal tokens; `kwin_bridge` `force=True` refocus and `json.dumps` escaping.

## 0.8.0 (since 0.7.2) — status and handoff

State: 68 tests green (`python3 -m pytest -q tests`; the process segfaults at interpreter exit, harmless and old).
`server.py`, `input_ctrl.py`, `skills.py`, `timing.py`, `safety.py` need an MCP reload; the other modules hot-reload.

### New
- **Step checks:** `expect:{text|gone|vlm|changed|color:{x,y,hex,tol}|window, roi|wroi, within_ms}` on any step; `effect`/`effects` report what changed; `repeat` step (`{"op":"repeat","steps":[template with "$name"],"each":[{...}]}`); `set_fields check_values:true` (OCR read-back, report only).
- **Local VLM first:** batch `vlm_end:"question"` returns the answer as text; `expect.vlm`; server `instructions` (sent once at connect, VLM sentence only if a VLM is configured); a one-time tip on the first image. Rule: ask one narrow yes/no question per check, a 4B model hallucinates and misses proportions; use one small image per design round for shape/looks and for exact numbers.
- **Default profile of `cu_batch` is `fast`** (set_fields, 9 fields: 1120 ms -> 353 ms in Blender; 10 runs correct). Pass `balanced`/`safe` for apps that drop input, drawing apps, games. Single calls outside a batch stay balanced.
- **Tokens:** tool list ~4200 -> ~2300 tokens (7 single-action tools hidden, `FAST_CU_ALL_TOOLS=1` lists them); tree defaults to the focused app (`app_filter:"*"` = all); a successful `sleep_ms` is not listed in the batch result.
- **Cold start:** uinput devices are opened in a background thread at startup (4.2 s -> 39 ms).

### Safety / privacy
- `require_window` is mandatory (0.7.2); the guard asks KWin for the live active window, retries the raise up to 3x.
- `cu_dbus clipboard_get` returns only the length (`FAST_CU_ALLOW_CLIPBOARD_READ=1` opts in). The saved clipboard stays in process memory.
- Focus restore after a batch is off (opt in with `FAST_CU_RESTORE_FOCUS=1`).
- Mouse-takeover pause watches only mice with a physical path; virtual mice are ignored (`FAST_CU_MONITOR_ALL=1` watches all). Never resume (`cu_resume`) without the user saying so.
- Tests must never touch the real desktop: `tests/test_core.py` `setUpModule` fakes uinput and focus. Keep it.

### Fixed
- KWin watcher script name is per process (a shared name made every other fast-cu process unload the server's watcher: stale active window, 545 ms pointer fallback).

### Known weak spots / ideas
- Pointer jump to a screen corner (old, ignored on purpose).
- `check_values` OCR reads small Blender text only 7/9; better: ask the VLM for one field, or read the edit-mode text.
- `server.py` is 2.7k lines; `_execute_step_core` is a 764-line `if op ==` chain. No dead code found. A split is risky (no hot reload) and brings no new behavior.
- Never click list rows (outliner) by remembered coordinates; see RULES.md 12.
- Not measured: A/B benchmark 0.7.1 vs now on the same task; `fast` outside Blender; how other agents react to the server instructions.
- Live-unverified: `expect.color/window/vlm`, `vlm_end`, the takeover change with the real mouse.

### Blender GUI facts (5.3.1, right monitor 1920,0, absolute coords)
Add menu (2187,66) -> Mesh (2218,89) -> Plane (2384,90), Cube (2384,110), UV Sphere (2400,168), Cylinder (2392,209), Cone (2386,229). Object menu (2229,66) -> Shade Auto Smooth (2290,541). Object tab, Transform expanded: Location X at (3841,363) takes 9 values (loc, rot, scale). Viewport Display colour swatch (3855,831) -> hex field (3860,808): ctrl+a, type hex, Return, then click empty viewport (3000,850) to close the popup. Home over the viewport frames all.
