"""Step handlers dispatched from FastCuRuntime._execute_step_core.

Handlers receive (rt, step, deps); deps is the fast_cu.deps module, so tests patching functions there
intercept every external dependency without circular imports.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np


def _no_frame(msg: str = "no PipeWire frame cached") -> dict:
    return {"ok": False, "error": msg}


def _run_vlm_branch(rt: Any, step: dict, vr: dict, matched: bool, expect: bool) -> dict:
    if "then" in step or "else" in step:
        branch = step.get("then") if matched else step.get("else")
        sub_results = []
        if isinstance(branch, list):
            for sub in branch:
                sr = rt.execute_step(sub)
                sub_results.append(sr)
                if not sr.get("ok", False):
                    return {"ok": False, "matched": matched, "vlm": vr, "branch_results": sub_results}
        return {"ok": True, "matched": matched, "vlm": vr, "branch_results": sub_results}
    return {**vr, "ok": matched, "matched": matched, "expect": expect}


# --- Input actions ---

def _op_click(rt: Any, step: dict, deps: Any) -> dict:
    res, _ = rt.click(step)
    return res


def _op_mouse_hold(rt: Any, step: dict, deps: Any) -> dict:
    guard_win = str(step.get("require_window") or getattr(rt, "_batch_require_window", "") or "").strip()
    if (cerr := rt._check_cursor_in_window(guard_win)) is not None:
        return cerr
    rt._sync_screen_size()
    return rt.uinput.rel_button(
        button=str(step.get("button", "right")),
        count=int(step.get("count", 1)),
        hold_ms=int(step.get("hold_ms", 0)),
        cancel_check=rt._cancel_check() if hasattr(rt, "_cancel_check") else rt.safety.is_paused,
    )


def _op_click_text(rt: Any, step: dict, deps: Any) -> dict:
    return rt.click_text(step)


def _op_key_hold(rt: Any, step: dict, deps: Any) -> dict:
    return rt.uinput.hold_keys(
        rt._combo_of(step),
        duration_ms=int(step.get("hold_ms", step.get("ms", 0))),
        cancel_check=rt._cancel_check() if hasattr(rt, "_cancel_check") else rt.safety.is_paused,
    )


def _op_key_down(rt: Any, step: dict, deps: Any) -> dict:
    return rt.uinput.key_down(rt._combo_of(step))


def _op_key_up(rt: Any, step: dict, deps: Any) -> dict:
    return rt.uinput.key_up(rt._combo_of(step))


def _op_move_rel(rt: Any, step: dict, deps: Any) -> dict:
    rt._sync_screen_size()
    return rt.uinput.move_relative(
        dx=int(step.get("dx", 0)),
        dy=int(step.get("dy", 0)),
        steps=int(step.get("steps", 12)),
        step_delay_ms=float(step.get("step_delay_ms", 4.0)),
        cancel_check=rt._cancel_check() if hasattr(rt, "_cancel_check") else rt.safety.is_paused,
    )


def _op_type(rt: Any, step: dict, deps: Any) -> dict:
    return rt.type_text(step)


def _op_set_fields(rt: Any, step: dict, deps: Any) -> dict:
    return rt.set_fields(step)


def _op_move(rt: Any, step: dict, deps: Any) -> dict:
    pt = rt._resolve_point(step)
    if pt is None:
        return {"ok": False, "error": "provide x+y or rx+ry"}
    rt._sync_screen_size()
    return rt.uinput.move_to(pt[0], pt[1])


def _op_scroll(rt: Any, step: dict, deps: Any) -> dict:
    pt = rt._resolve_point(step)
    if pt is None:
        guard_win = str(step.get("require_window") or getattr(rt, "_batch_require_window", "") or "").strip()
        if (cerr := rt._check_cursor_in_window(guard_win)) is not None:
            return cerr
    rt._sync_screen_size()
    dy = int(step.get("dy", 0))
    dx = int(step.get("dx", 0))
    if dy == 0 and dx == 0:
        direction = str(step.get("direction") or step.get("button") or "").strip().lower()
        count = max(1, int(step.get("count", 1)))
        if direction == "up":
            dy = count
        elif direction == "down":
            dy = -count
        elif direction == "right":
            dx = count
        elif direction == "left":
            dx = -count
    return rt.uinput.scroll(
        dy=dy,
        dx=dx,
        x=pt[0] if pt else None,
        y=pt[1] if pt else None,
    )


def _op_drag_relative(rt: Any, step: dict, deps: Any) -> dict:
    if step.get("start_x") is None or step.get("start_y") is None:
        guard_win = str(step.get("require_window") or getattr(rt, "_batch_require_window", "") or "").strip()
        if (cerr := rt._check_cursor_in_window(guard_win)) is not None:
            return cerr
    rt._sync_screen_size()
    return rt.uinput.drag_relative(
        dx=int(step.get("dx", 0)),
        dy=int(step.get("dy", 0)),
        button=str(step.get("button", "left")),
        steps=int(step.get("steps", 12)),
        start_x=int(step["start_x"]) if step.get("start_x") is not None else None,
        start_y=int(step["start_y"]) if step.get("start_y") is not None else None,
        step_delay_ms=float(step.get("step_delay_ms", 4.0)),
        cancel_check=rt._cancel_check() if hasattr(rt, "_cancel_check") else rt.safety.is_paused,
    )


def _op_stroke(rt: Any, step: dict, deps: Any) -> dict:
    rt._sync_screen_size()
    prof = str(getattr(rt, "_batch_profile", "balanced") or "balanced").lower()
    def_step_delay = 0.8 if prof == "fast" else (2.5 if prof == "safe" else 1.5)
    def_end_dwell = 16.0 if prof == "fast" else (25.0 if prof == "safe" else 15.0)
    def_post_release = 18.0 if prof == "fast" else (60.0 if prof == "safe" else 40.0)
    raw_pts = step.get("points") or []
    pts = [(int(p[0]), int(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
    stroke_kw = dict(
        step_delay_ms=float(step.get("step_delay_ms", def_step_delay)),
        interpolate_px=float(step.get("interpolate_px", 0.0)),
        corner_dwell_ms=float(step.get("corner_dwell_ms", 0.0)),
        end_dwell_ms=float(step.get("end_dwell_ms", def_end_dwell)),
        post_release_ms=float(step.get("post_release_ms", def_post_release)),
        cancel_check=rt._cancel_check() if hasattr(rt, "_cancel_check") else rt.safety.is_paused,
    )
    if str(step.get("delivery", "pointer")).lower() == "pen":
        return rt.uinput.pen_stroke(pts, **stroke_kw)
    return rt.uinput.stroke(pts, button=str(step.get("button", "left")), **stroke_kw)


def _op_command_palette(rt: Any, step: dict, deps: Any) -> dict:
    return rt.command_palette(str(step.get("target", "kde")))


# --- Vision / OCR / Color / Icon actions ---

def _op_read_text(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    roi = step.get("roi")
    if bool(step.get("dirty_only", False)) and roi is None:
        prev = getattr(rt, "_prev_action_frame", None)
        if prev is not None:
            drect = deps.compute_dirty_rect(prev.image, cached.image) or deps.changed_rect(prev.image, cached.image)
            if drect is None:
                return {"ok": True, "text": "", "dirty_rect": None, "skipped_unchanged": True}
            roi = [drect.x, drect.y, drect.w, drect.h]
    lang = str(step.get("lang", "auto"))
    min_conf = float(step.get("min_conf", 45.0))
    out = deps.grounding.ocr_read_text(cached.image, roi=roi, lang=lang, min_conf=min_conf)
    if roi is not None and bool(step.get("dirty_only", False)):
        out["dirty_rect"] = roi
    if step.get("patterns") or step.get("parse_kv"):
        kv = deps.grounding.extract_key_values(out["text"], patterns=step.get("patterns"))
        out["fields"] = kv["fields"]
    pattern = step.get("regex")
    if pattern:
        m = re.search(str(pattern), out["text"])
        out["match"] = m.group(0) if m else None
        out["groups"] = list(m.groups()) if m else []
    return out


def _op_sample_pixel(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    pt = rt._resolve_point(step)
    if pt is None:
        return {"ok": False, "error": "sample_pixel needs x+y or rx+ry"}
    if hasattr(cached, "pixel_rgb") and hasattr(cached, "width") and hasattr(cached, "height"):
        px = max(0, min(cached.width - 1, int(pt[0])))
        py = max(0, min(cached.height - 1, int(pt[1])))
        rgb = cached.pixel_rgb(px, py)
    else:
        ih, iw = cached.image.shape[:2]
        px = max(0, min(iw - 1, int(pt[0])))
        py = max(0, min(ih - 1, int(pt[1])))
        rgb = [int(c) for c in cached.image[py, px, :3]]
    return {"ok": True, "x": px, "y": py, "rgb": rgb, "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"}


def _op_find_color(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    hex_str = str(step.get("hex", step.get("color", ""))).strip().lstrip("#")
    if len(hex_str) != 6:
        return {"ok": False, "error": "find_color needs hex '#RRGGBB'"}
    try:
        tr, tg, tb = int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16)
    except ValueError:
        return {"ok": False, "error": f"invalid hex color: '{hex_str}'"}
    tol = max(0, int(step.get("tol", 16)))
    img = cached.image[:, :, :3]
    ox, oy = 0, 0
    roi = step.get("roi")
    if roi and len(roi) == 4:
        rx, ry, rw, rh = [int(v) for v in roi]
        ih, iw = img.shape[:2]
        ox = max(0, min(iw - 1, rx))
        oy = max(0, min(ih - 1, ry))
        x1 = max(ox + 1, min(iw, ox + max(1, rw)))
        y1 = max(oy + 1, min(ih, oy + max(1, rh)))
        img = img[oy:y1, ox:x1]
    import cv2 as _cv2

    mask = _cv2.inRange(img, tuple(max(0, c - tol) for c in (tr, tg, tb)), tuple(min(255, c + tol) for c in (tr, tg, tb)))
    count_all = int(np.count_nonzero(mask))
    if count_all == 0:
        return {"ok": False, "count": 0, "hex": f"#{hex_str.lower()}", "error": "color not found"}
    # Select largest connected blob so two separate swatches never average into empty space.
    num_labels, _labels, stats, centroids = _cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        best_lbl = 1 + int(np.argmax(stats[1:, _cv2.CC_STAT_AREA]))
        bx = int(stats[best_lbl, _cv2.CC_STAT_LEFT]) + ox
        by = int(stats[best_lbl, _cv2.CC_STAT_TOP]) + oy
        bw = int(stats[best_lbl, _cv2.CC_STAT_WIDTH])
        bh = int(stats[best_lbl, _cv2.CC_STAT_HEIGHT])
        area = int(stats[best_lbl, _cv2.CC_STAT_AREA])
        cx = int(round(float(centroids[best_lbl][0]))) + ox
        cy = int(round(float(centroids[best_lbl][1]))) + oy
    else:
        ys, xs = np.where(mask > 0)
        bx, by = int(xs.min()) + ox, int(ys.min()) + oy
        bw, bh = int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1
        area = count_all
        cx = int(round(float(xs.mean()))) + ox
        cy = int(round(float(ys.mean()))) + oy
    return {
        "ok": True,
        "hex": f"#{hex_str.lower()}",
        "count": area,
        "total_count": count_all,
        "cx": cx,
        "cy": cy,
        "box": [bx, by, bw, bh],
    }


def _op_click_color(rt: Any, step: dict, deps: Any) -> dict:
    res = rt.execute_step({**step, "op": "find_color"})
    if not res.get("ok"):
        return res
    click_res = rt._click_at(
        int(res["cx"]),
        int(res["cy"]),
        button=str(step.get("button", "left")),
        count=int(step.get("count", 1)),
    )
    return {**click_res, "color": res["hex"], "cx": res["cx"], "cy": res["cy"], "count": res["count"]}


def _op_save_icon(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    for req in ("x", "y", "app", "name"):
        if step.get(req) is None:
            return {"ok": False, "error": f"save_icon requires '{req}'"}
    return rt.icons.save_patch(
        cached.image,
        int(step["x"]),
        int(step["y"]),
        str(step["app"]),
        str(step["name"]),
        size=int(step.get("size", 32)),
    )


def _op_locate_icon(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    if not step.get("app") or not step.get("name"):
        return {"ok": False, "error": "locate_icon requires 'app' and 'name'"}
    res = rt.icons.match(
        cached.image,
        str(step["app"]),
        str(step["name"]),
        roi=step.get("roi"),
        min_score=float(step.get("min_score", 0.72)),
        use_color=bool(step.get("use_color", False)),
    )
    if res.get("ok") and step.get("anchor"):
        rt._anchors[str(step["anchor"])] = (res["cx"], res["cy"])
    return res


def _op_click_icon(rt: Any, step: dict, deps: Any) -> dict:
    res = _op_locate_icon(rt, step, deps)
    if not res.get("ok"):
        return res
    click_res = rt._click_at(
        res["cx"],
        res["cy"],
        button=str(step.get("button", "left")),
        count=int(step.get("count", 1)),
    )
    return {**click_res, "grounding": "icon_template", "score": res["score"]}


def _op_locate_text(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame("no PipeWire frame cached for locate_text")
    query = str(step.get("text", "")).strip()
    anchor_name = str(step.get("anchor", query)).strip()
    matches, roi_fallback = rt._find_text_with_roi_fallback(
        cached.image,
        query,
        lang=str(step.get("lang", "auto")),
        min_score=float(step.get("min_score", 0.65)),
        roi=step.get("roi"),
    )
    if not matches:
        return {"ok": False, "error": f"locate_text failed: '{query}' not found"}
    best = matches[0]
    rt._anchors[anchor_name] = best.center
    out = {"ok": True, "anchor": anchor_name, "center": list(best.center), "matched": best.to_dict()}
    if roi_fallback:
        out["roi_fallback"] = roi_fallback
    return out


def _op_assert_text(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame("no PipeWire frame cached for assert_text")
    query = str(step.get("text", "")).strip()
    matches = deps.find_text_in_image(
        cached.image,
        query,
        lang=str(step.get("lang", "auto")),
        min_score=float(step.get("min_score", 0.65)),
        roi=step.get("roi"),
    )
    if not matches:
        return {"ok": False, "error": f"assert_text failed: '{query}' not found"}
    return {"ok": True, "matched": matches[0].to_dict()}


def _op_assert_changed(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None or rt._last_sent_frame is None:
        return {"ok": False, "error": "missing baseline or current frame for assert_changed"}
    thresh = float(step.get("threshold", 0.002))
    ratio = deps.compute_frame_diff_ratio(rt._last_sent_frame, cached.image)
    return {
        "ok": ratio >= thresh,
        "diff_ratio": round(ratio, 5),
        "threshold": thresh,
        **({} if ratio >= thresh else {"error": f"screen did not change enough ({ratio:.5f} < {thresh})"}),
    }


def _op_locate_any(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    query = str(step.get("text", "")).strip()
    app = str(step.get("app", "")).strip()
    icon_name = str(step.get("icon", "")).strip()
    roi = step.get("roi")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_text = pool.submit(deps.find_text_in_image, cached.image, query, roi=roi) if query else None
        fut_icon = pool.submit(rt.icons.match, cached.image, app, icon_name, roi=roi) if (app and icon_name) else None
        if fut_text is not None:
            hits = fut_text.result()
            if hits:
                best = hits[0]
                if step.get("anchor"):
                    rt._anchors[str(step["anchor"])] = best.center
                return {"ok": True, "source": "ocr", "center": list(best.center), "matched": best.to_dict()}
        if fut_icon is not None:
            ires = fut_icon.result()
            if ires.get("ok"):
                if step.get("anchor"):
                    rt._anchors[str(step["anchor"])] = (ires["cx"], ires["cy"])
                return {"ok": True, "source": "icon", "center": [ires["cx"], ires["cy"]], "matched": ires}
    if query:
        vlm_roi = rt._resolve_vlm_roi(step, cached.image)
        vres = deps.ground_with_local_vlm(cached.image, query, roi=vlm_roi, zoom_pass=bool(step.get("zoom_pass", True)))
        if vres.get("ok"):
            if step.get("anchor"):
                rt._anchors[str(step["anchor"])] = (vres["cx"], vres["cy"])
            return {"ok": True, "source": "local_vlm", "center": [vres["cx"], vres["cy"]], "matched": vres}
    return {"ok": False, "error": f"locate_any found no match for text='{query}' icon='{app}/{icon_name}'"}


def _op_if_text(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    query = str(step.get("text", "")).strip()
    hits = deps.find_text_in_image(
        cached.image,
        query,
        lang=str(step.get("lang", "auto")),
        min_score=float(step.get("min_score", 0.65)),
        roi=step.get("roi"),
    )
    branch = step.get("then", []) if hits else step.get("else", [])
    sub_results = []
    all_ok = True
    for sub in branch:
        r = rt.execute_step(sub)
        sub_results.append({"op": sub.get("op"), "result": r})
        if not r.get("ok", False):
            all_ok = False
            break
    return {"ok": all_ok, "matched": bool(hits), "branch": "then" if hits else "else", "results": sub_results}


def _op_wait_any(rt: Any, step: dict, deps: Any) -> dict:
    """Wait for whichever of several conditions comes true first, then run that case's `then` steps."""
    from .watch import CONDITION_KEYS

    cases = step.get("cases")
    if not isinstance(cases, list) or not 0 < len(cases) <= 8 or not all(
        isinstance(c, dict) and any(c.get(k) for k in CONDITION_KEYS) for c in cases
    ):
        return {"ok": False, "error": f"wait_any needs 1-8 cases, each with one of {', '.join(CONDITION_KEYS)}"}
    timeout_ms = max(100, min(60000, int(step.get("timeout_ms", 10000))))
    base = frame = rt.capture.get_latest()
    if base is None:
        return _no_frame()
    t0 = time.monotonic()
    last_img = None
    while True:
        if rt._cancel_check()():
            return {"ok": False, "cancelled": True, "aborted": True, "error": "wait_any cancelled"}
        same = last_img is not None and deps.same_pixels(last_img, frame.image)
        last_img = frame.image
        for i, case in enumerate(cases):
            if same and not case.get("window"):
                continue  # unchanged pixels cannot change the answer; the active window can
            guarded = bool(getattr(rt, "_batch_require_window", ""))
            if not rt._expect_met(rt._in_window(case) if guarded else case, base, frame)[0]:
                continue
            res: dict[str, Any] = {"ok": True, "matched": case.get("name", i), "ms": round((time.monotonic() - t0) * 1000.0, 1)}
            results = []
            for sub in case.get("then") or []:
                r = rt.execute_step(sub)
                results.append({"op": sub.get("op"), "result": r})
                if not r.get("ok", False):
                    res["ok"] = False
                    break
            if results:
                res["results"] = results
            return res
        if time.monotonic() - t0 >= timeout_ms / 1000.0:
            return {"ok": False, "matched": None, "error": f"wait_any: nothing matched within {timeout_ms} ms"}
        frame = rt.capture.wait_for_next(frame.seq, timeout_s=0.1) or frame


# --- UI Map & Smart Click ---

def _op_remember_ui(rt: Any, step: dict, deps: Any) -> dict:
    app_id, win_rect = rt._active_app_and_rect(step)
    key = str(step.get("key") or step.get("name") or "").strip()
    pt = rt._resolve_point(step)
    if pt is None:
        return {"ok": False, "error": "remember_ui requires x,y (or rx,ry / anchor)"}
    cached = rt.capture.get_latest()
    img = cached.image if cached is not None else None
    return rt.ui_map.remember(
        app_id,
        key,
        pt[0],
        pt[1],
        win_rect=win_rect,
        image=img,
        meta=step.get("meta"),
        context=step.get("context"),
    )


def _op_recall_ui(rt: Any, step: dict, deps: Any) -> dict:
    app_id, win_rect = rt._active_app_and_rect(step)
    key = str(step.get("key") or step.get("name") or "").strip()
    cached = rt.capture.get_latest()
    img = cached.image if cached is not None else None
    hit = rt._ui_map_lookup(app_id, key, win_rect, img, step)
    if not hit:
        return {"ok": False, "error": f"ui_map miss for '{app_id}/{key}'"}
    anchor_name = str(step.get("anchor", "")).strip()
    if anchor_name:
        rt._anchors[anchor_name] = (hit["cx"], hit["cy"])
    return hit


def _op_click_ui(rt: Any, step: dict, deps: Any) -> dict:
    app_id, win_rect = rt._active_app_and_rect(step)
    key = str(step.get("key") or step.get("name") or step.get("text") or "").strip()
    cached = rt.capture.get_latest()
    img = cached.image if cached is not None else None
    hit = rt._ui_map_lookup(app_id, key, win_rect, img, step)
    if hit:
        cres = rt._click_at(
            int(hit["cx"]),
            int(hit["cy"]),
            button=str(step.get("button", "left")),
            count=int(step.get("count", 1)),
        )
        return {**cres, "source": "ui_map", "key": key, "cx": hit["cx"], "cy": hit["cy"], "coord_mode": hit["coord_mode"]}
    fb = None
    cx = cy = None
    if step.get("text"):
        fb = rt.click_text(step)
        pt = fb.get("match", {}).get("box")
        cx = fb.get("x") if fb.get("x") is not None else (int(pt[0] + pt[2] // 2) if pt else None)
        cy = fb.get("y") if fb.get("y") is not None else (int(pt[1] + pt[3] // 2) if pt else None)
    elif step.get("hex") or step.get("color"):
        fb = rt.execute_step({**step, "op": "click_color"})
        cx, cy = fb.get("cx"), fb.get("cy")
    else:
        return {"ok": False, "error": f"click_ui miss for '{app_id}/{key}' and no text/hex fallback given"}
    if fb.get("ok") and cx is not None and cy is not None:
        saved = rt.ui_map.remember(
            app_id,
            key,
            int(cx),
            int(cy),
            win_rect=win_rect,
            image=img,
            context=step.get("context"),
        )
        src = "fallback_stable" if saved.get("status") == "stable" else "fallback_provisional"
        return {**fb, "source": src, "status": saved.get("status"), "key": key}
    return fb


def _op_smart_click(rt: Any, step: dict, deps: Any) -> dict:
    return rt._smart_click(step)


# --- Waits & Control Flow ---

def _op_sleep_ms(rt: Any, step: dict, deps: Any) -> dict:
    ms = max(0, min(5000, int(step.get("ms", 50))))
    if bool(step.get("until_dirty", False)) and ms > 0:
        cached = rt.capture.get_latest()
        if cached is not None:
            baseline = cached.image
            last_seq = cached.seq
            thresh = float(step.get("threshold", 0.002))
            t0 = time.monotonic()
            deadline = t0 + ms / 1000.0
            while time.monotonic() < deadline:
                if hasattr(rt, "_cancel_check") and rt._cancel_check()():
                    return {"ok": False, "cancelled": True, "aborted": True, "error": "sleep_ms cancelled"}
                rem = max(0.005, min(0.03, deadline - time.monotonic()))
                curr = rt.capture.wait_for_next(after_seq=last_seq, timeout_s=rem)
                if curr is not None and curr.seq != last_seq:
                    last_seq = curr.seq
                    if deps.compute_frame_diff_ratio(baseline, curr.image) >= thresh:
                        return {"ok": True, "slept_ms": round((time.monotonic() - t0) * 1000.0, 1), "woke_dirty": True}
            return {"ok": True, "slept_ms": ms, "woke_dirty": False}
    deadline = time.monotonic() + ms / 1000.0
    while (rem := deadline - time.monotonic()) > 0:
        if hasattr(rt, "_cancel_check") and rt._cancel_check()():
            return {"ok": False, "cancelled": True, "aborted": True, "error": "sleep_ms cancelled"}
        time.sleep(min(0.03, rem))
    return {"ok": True, "slept_ms": ms}


def _op_wait_settled(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    st = deps.wait_until_settled(
        get_frame=lambda: (f.image if (f := rt.capture.get_latest()) else None),
        stable_ms=int(step.get("stable_ms", 100)),
        timeout_ms=int(step.get("timeout_ms", 1200)),
    )
    return {"ok": st["settled"], "elapsed_ms": st["elapsed_ms"], "changed": st["changed"]}


def _op_wait_for_text(rt: Any, step: dict, deps: Any) -> dict:
    query = str(step.get("text", "")).strip()
    timeout_ms = int(step.get("timeout_ms", 2000))
    poll_ms = max(25, int(step.get("poll_ms", 60)))
    deadline = time.monotonic() + max(0.05, timeout_ms / 1000.0)
    read = None  # the last frame searched; nothing new can be on it
    while time.monotonic() < deadline:
        if hasattr(rt, "_cancel_check") and rt._cancel_check()():
            return {"ok": False, "cancelled": True, "aborted": True, "error": f"wait_for_text cancelled for '{query}'"}
        cached = rt.capture.get_latest()
        if cached is not None and cached is not read:
            read = cached
            hits = deps.find_text_in_image(
                cached.image,
                query,
                lang=str(step.get("lang", "auto")),
                min_score=float(step.get("min_score", 0.65)),
                roi=step.get("roi"),
                allow_tophat=bool(step.get("allow_tophat", True)),
            )
            if hits:
                best = hits[0]
                anchor_name = str(step.get("anchor", "")).strip()
                if anchor_name:
                    rt._anchors[anchor_name] = best.center
                return {"ok": True, "matched": best.to_dict()}
        time.sleep(poll_ms / 1000.0)
    return {"ok": False, "error": f"wait_for_text timed out for '{query}'"}


def _op_wait_for_dirty(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    baseline = cached.image
    last_seq = cached.seq
    timeout_ms = int(step.get("timeout_ms", 1500))
    if "threshold" in step:
        thresh = float(step["threshold"])
    elif "min_diff_ratio" in step:
        thresh = float(step["min_diff_ratio"])
    elif (time.monotonic() - float(getattr(rt, "_last_focus_ts", 0.0) or 0.0)) < 0.8:
        # Ignore tiny taskbar/highlight ripples immediately after focus_window.
        thresh = 0.04
    else:
        thresh = 0.002
    t0 = time.monotonic()
    deadline = t0 + max(0.05, timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        if hasattr(rt, "_cancel_check") and rt._cancel_check()():
            return {"ok": False, "cancelled": True, "aborted": True, "error": "wait_for_dirty cancelled"}
        rem = max(0.01, min(0.05, deadline - time.monotonic()))
        curr = rt.capture.wait_for_next(after_seq=last_seq, timeout_s=rem)
        if curr is not None and curr.seq != last_seq:
            last_seq = curr.seq
            ratio = deps.compute_frame_diff_ratio(baseline, curr.image)
            if ratio >= thresh:
                drect = deps.compute_dirty_rect(baseline, curr.image)
                return {
                    "ok": True,
                    "diff_ratio": round(ratio, 5),
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "dirty_rect": [drect.x, drect.y, drect.w, drect.h] if drect else None,
                }
    return {"ok": False, "error": "wait_for_dirty timed out"}


def _op_repeat_until(rt: Any, step: dict, deps: Any) -> dict:
    if bool(getattr(rt, "_in_repeat_until", False)):
        return {"ok": False, "error": "nested repeat_until is not allowed"}
    until = step.get("until")
    body = step.get("do") or []
    if not isinstance(until, dict) or not isinstance(body, list):
        return {"ok": False, "error": "repeat_until requires 'until' dict and 'do' list"}
    max_steps = max(1, min(25, int(step.get("max_steps", 10))))
    interval_s = max(0.0, min(2000.0, float(step.get("interval_ms", 50)))) / 1000.0
    timeout_s = max(0.1, min(15.0, float(step.get("timeout_ms", 4000)) / 1000.0))
    check_first = bool(step.get("check_first", True))
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    prev_frame = f.image if (f := rt.capture.get_latest()) else None
    last_check: dict[str, Any] = {}
    rt._in_repeat_until = True
    iters_done = 0
    try:
        if check_first:
            last_check = rt._eval_predicate(until, prev_img=prev_frame)
            if last_check.get("matched"):
                return {
                    "ok": True,
                    "matched": True,
                    "iterations": 0,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "last_check": last_check,
                }
        for it in range(1, max_steps + 1):
            if time.monotonic() >= deadline:
                break
            iters_done = it
            blocked = rt.safety.check()
            if blocked is not None:
                return {**blocked, "matched": False, "iterations": it - 1, "last_check": last_check}
            if hasattr(rt, "_check_active_epoch"):
                e_err = rt._check_active_epoch(kind="step", detail="repeat_until")
                if e_err is not None:
                    return {**e_err, "matched": False, "iterations": it - 1, "last_check": last_check}
            for sub in body:
                if hasattr(rt, "_check_active_epoch"):
                    e_err = rt._check_active_epoch(kind="step", detail="repeat_until.body")
                    if e_err is not None:
                        return {**e_err, "matched": False, "iterations": it, "last_check": last_check}
                sr = rt.execute_step(sub)
                if not sr.get("ok", False):
                    return {
                        **sr,
                        "matched": False,
                        "iterations": it,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        "last_check": last_check,
                    }
            if interval_s > 0:
                time.sleep(interval_s)
            last_check = rt._eval_predicate(until, prev_img=prev_frame)
            prev_frame = f.image if (f := rt.capture.get_latest()) else prev_frame
            if last_check.get("matched"):
                return {
                    "ok": True,
                    "matched": True,
                    "iterations": it,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "last_check": last_check,
                }
        return {
            "ok": False,
            "matched": False,
            "iterations": iters_done,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "last_check": last_check,
            "error": "repeat_until did not match before max_steps/timeout",
        }
    finally:
        rt._in_repeat_until = False


# --- Local VLM ---

def _op_vlm_query(rt: Any, step: dict, deps: Any) -> dict:
    cached = getattr(rt, "_vlm_batch_frame", None) or rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    rt._vlm_batch_frame = cached
    prompt = str(step.get("prompt", "")).strip()
    if not prompt:
        return {"ok": False, "error": "vlm_query requires 'prompt'"}
    roi = rt._resolve_vlm_roi(step, cached.image)
    return deps.query_local_vlm(
        cached.image,
        prompt,
        roi=roi,
        max_tokens=int(step.get("max_tokens", 64)),
        timeout_s=float(step.get("timeout_s", 12.0)),
    )


def _op_vlm_check(rt: Any, step: dict, deps: Any) -> dict:
    cached = getattr(rt, "_vlm_batch_frame", None) or rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    rt._vlm_batch_frame = cached
    question = str(step.get("question", "")).strip()
    if not question:
        return {"ok": False, "error": "vlm_check requires 'question'"}
    roi = rt._resolve_vlm_roi(step, cached.image)
    expect = bool(step.get("expect", True))
    vr = deps.check_with_local_vlm(
        cached.image,
        question,
        roi=roi,
        max_side=int(step["max_side"]) if step.get("max_side") is not None else None,
        timeout_s=float(step.get("timeout_s", 4.0)),
    )
    matched = bool(vr.get("ok")) and (bool(vr.get("passed")) == expect)
    return _run_vlm_branch(rt, step, vr, matched, expect)


def _op_vlm_compare(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    prev = getattr(rt, "_prev_action_frame", None)
    if prev is None and hasattr(rt.capture, "get_recent_frames"):
        recent = rt.capture.get_recent_frames(0)
        if len(recent) >= 2:
            prev = recent[0]
    if prev is None:
        return {"ok": False, "error": "vlm_compare has no baseline BEFORE frame"}
    question = str(step.get("question", "")).strip()
    if not question:
        return {"ok": False, "error": "vlm_compare requires 'question'"}
    roi = rt._resolve_vlm_roi(step, cached.image)
    expect = bool(step.get("expect", True))
    vr = deps.compare_with_local_vlm(
        prev.image,
        cached.image,
        question,
        roi=roi,
        timeout_s=float(step.get("timeout_s", 6.0)),
    )
    matched = bool(vr.get("ok")) and (bool(vr.get("passed")) == expect)
    return _run_vlm_branch(rt, step, vr, matched, expect)


def _op_click_vlm(rt: Any, step: dict, deps: Any) -> dict:
    cached = rt.capture.get_latest()
    if cached is None:
        return _no_frame()
    query = str(step.get("query", step.get("text", ""))).strip()
    if not query:
        return {"ok": False, "error": "click_vlm requires 'query'"}
    roi = rt._resolve_vlm_roi(step, cached.image)
    vres = deps.ground_with_local_vlm(
        cached.image,
        query,
        roi=roi,
        normalized_1000=step.get("normalized_1000"),
        zoom_pass=bool(step.get("zoom_pass", True)),
        timeout_s=float(step.get("timeout_s", 8.0)),
    )
    if not vres.get("ok"):
        return vres
    cx = int(vres["cx"]) + int(step.get("dx", 0))
    cy = int(vres["cy"]) + int(step.get("dy", 0))
    if step.get("anchor"):
        rt._anchors[str(step["anchor"])] = (cx, cy)
    cres = rt._click_at(cx, cy, button=str(step.get("button", "left")), count=int(step.get("count", 1)))
    return {**cres, "vlm": vres}


# --- Windows & D-Bus ---

def _op_list_windows(rt: Any, step: dict, deps: Any) -> dict:
    wins = deps.list_windows_kwin()
    if not step.get("all", False):  # minimized windows and fast-cu's own overlay pills are noise
        wins = [
            w for w in wins
            if not w.get("minimized")
            and not (str(w.get("app_id", "")).startswith("python") and not w.get("caption"))
        ]
    limit = int(step.get("max_title", 60))
    wins = [{**w, "caption": str(w.get("caption", ""))[:limit]} for w in wins]
    return {"ok": True, "windows": wins}


def _op_active_window(rt: Any, step: dict, deps: Any) -> dict:
    w = deps.active_window_kwin()
    return {"ok": w is not None, "window": w}


def _op_focus_window(rt: Any, step: dict, deps: Any) -> dict:
    from .batch_helpers import window_hit

    blocked = rt.safety.check()
    if blocked is not None:
        return blocked
    target = str(
        step.get("window")
        or step.get("app_id")
        or step.get("query")
        or step.get("caption")
        or step.get("title")
        or ""
    ).strip()
    if not target:
        return {"ok": False, "error": 'focus_window needs window (or app_id/query/caption/title), e.g. {"op":"focus_window","window":"blender"}'}
    req_win = str(getattr(rt, "_batch_require_window", "") or "").strip()
    is_title = target.lower().startswith("title:")
    match_target = target[6:].strip() if is_title else target
    if not match_target:
        return {"ok": False, "error": 'focus_window target must not be empty'}
    rt._refuse_raising(target)
    if req_win:
        req_is_title = req_win.lower().startswith("title:")
        req_val = req_win[6:].strip() if req_is_title else req_win
        fake_win = {"caption": match_target, "app_id": ""} if is_title else {"app_id": match_target, "caption": ""}
        if req_is_title != is_title or not window_hit(req_win, fake_win):
            if req_val.lower() not in match_target.lower() or (not req_is_title and is_title):
                return {
                    "ok": False,
                    "window_mismatch": True,
                    "error": f"window guard blocked focus_window('{target}') while require_window='{req_win}'",
                }
        res = deps.focus_window_kwin(match_target, class_only=not req_is_title)
    elif is_title:
        res = deps.focus_window_kwin(match_target)
    else:
        res = deps.focus_window_kwin(match_target)
    if isinstance(res, dict) and res.get("ok"):
        rt._last_focus_ts = time.monotonic()
    return res


def _op_assert_window(rt: Any, step: dict, deps: Any) -> dict:
    from .batch_helpers import window_hit

    expected = str(
        step.get("window")
        or step.get("app_id")
        or step.get("query")
        or step.get("caption")
        or step.get("title")
        or ""
    ).strip()
    w = deps.active_window_kwin()
    if not expected:
        return {"ok": False, "error": "assert_window requires window/app_id/query"}
    if not w:
        return {"ok": False, "window_mismatch": True, "error": f"assert_window failed: no active window (expected '{expected}')"}
    if not window_hit(expected, w):
        return {
            "ok": False,
            "window_mismatch": True,
            "active": w,
            "error": f"assert_window failed: expected '{expected}', active is '{w.get('app_id')}' ({w.get('caption')})",
        }
    return {"ok": True, "window": w}


def _op_highlight(rt: Any, step: dict, deps: Any) -> dict:
    from .fast_start import write_highlight

    rect = step.get("roi") or step.get("rect")
    label = str(step.get("label") or step.get("text") or "")
    ttl_ms = int(step.get("ttl_ms", 1200))
    if rect is None and step.get("text"):
        cached = rt.capture.get_latest()
        if cached is not None:
            hits = deps.find_text_in_image(cached.image, str(step["text"]), lang=str(step.get("lang", "auto")))
            if hits:
                rect = [hits[0].x, hits[0].y, hits[0].w, hits[0].h]
    if hasattr(rt, "epoch"):
        rt.epoch.record_stage0("highlight")
    return write_highlight(rect, label=label, ttl_ms=ttl_ms)


def _op_dbus(rt: Any, step: dict, deps: Any) -> dict:
    action = str(step.get("action", ""))
    if action.strip().lower() == "clipboard_set":
        blocked = rt.safety.check()
        if blocked is not None:
            return blocked
    return deps.dbus_action(action, step.get("value"))


StepHandler = Callable[[Any, dict, Any], dict]

def _op_servo_drag(rt: Any, step: dict, deps: Any) -> dict:
    guard_win = str(step.get("require_window") or getattr(rt, "_batch_require_window", "") or "").strip()
    if (cerr := rt._check_cursor_in_window(guard_win)) is not None:
        return cerr
    rt._sync_screen_size()
    return rt.servo_drag(
        dx=int(step.get("dx", 0)),
        dy=int(step.get("dy", 0)),
        button=str(step.get("button", "left")),
        roi=step.get("roi"),
        steps=int(step.get("steps", 8)),
        min_flow_px=float(step.get("min_flow_px", 0.75)),
        max_stuck=int(step.get("max_stuck", 3)),
        settle_ms=float(step.get("settle_ms", 18.0)),
        mask_hud=bool(step.get("mask_hud", False)),
        target_flow_x=step.get("target_flow_x"),
        target_flow_y=step.get("target_flow_y"),
    )


def _op_servo_scroll_to(rt: Any, step: dict, deps: Any) -> dict:
    guard_win = str(step.get("require_window") or getattr(rt, "_batch_require_window", "") or "").strip()
    if (cerr := rt._check_cursor_in_window(guard_win)) is not None:
        return cerr
    rt._sync_screen_size()
    return rt.servo_scroll_to(
        text=str(step.get("text", "")),
        direction=str(step.get("direction", "down")),
        step_notches=int(step.get("step_notches", 3)),
        max_scrolls=int(step.get("max_scrolls", 12)),
        roi=step.get("roi"),
        lang=str(step.get("lang", "auto")),
        min_score=float(step.get("min_score", 0.65)),
        settle_ms=float(step.get("settle_ms", 250.0)),
        min_diff_ratio=float(step.get("min_diff_ratio", 0.001)),
    )


def _op_servo_hold_until(rt: Any, step: dict, deps: Any) -> dict:
    rt._sync_screen_size()
    return rt.servo_hold_until(
        combo=rt._combo_of(step),
        max_ms=int(step.get("max_ms", step.get("hold_ms", 1200))),
        min_diff_ratio=float(step.get("min_diff_ratio", 0.01)),
        mode=str(step.get("mode", "diff")),
        min_flow_px=float(step.get("min_flow_px", 2.0)),
        mask_hud=bool(step.get("mask_hud", True)),
        roi=step.get("roi"),
        poll_ms=float(step.get("poll_ms", 8.0)),
    )


STEP_HANDLERS: dict[str, StepHandler] = {
    "click": _op_click,
    "mouse_hold": _op_mouse_hold,
    "click_text": _op_click_text,
    "servo_drag": _op_servo_drag,
    "servo_scroll_to": _op_servo_scroll_to,
    "servo_hold_until": _op_servo_hold_until,
    "key": _op_key_hold,
    "key_hold": _op_key_hold,
    "key_down": _op_key_down,
    "key_up": _op_key_up,
    "move_rel": _op_move_rel,
    "read_text": _op_read_text,
    "type": _op_type,
    "set_fields": _op_set_fields,
    "move": _op_move,
    "scroll": _op_scroll,
    "drag_relative": _op_drag_relative,
    "sample_pixel": _op_sample_pixel,
    "find_color": _op_find_color,
    "remember_ui": _op_remember_ui,
    "recall_ui": _op_recall_ui,
    "click_ui": _op_click_ui,
    "smart_click": _op_smart_click,
    "click_color": _op_click_color,
    "stroke": _op_stroke,
    "command_palette": _op_command_palette,
    "sleep_ms": _op_sleep_ms,
    "wait_settled": _op_wait_settled,
    "wait_for_text": _op_wait_for_text,
    "wait_for_dirty": _op_wait_for_dirty,
    "wait_change": _op_wait_for_dirty,
    "if_text": _op_if_text,
    "wait_any": _op_wait_any,
    "save_icon": _op_save_icon,
    "locate_any": _op_locate_any,
    "vlm_query": _op_vlm_query,
    "vlm_check": _op_vlm_check,
    "vlm_compare": _op_vlm_compare,
    "click_vlm": _op_click_vlm,
    "repeat_until": _op_repeat_until,
    "locate_icon": _op_locate_icon,
    "click_icon": _op_click_icon,
    "list_windows": _op_list_windows,
    "active_window": _op_active_window,
    "focus_window": _op_focus_window,
    "assert_window": _op_assert_window,
    "locate_text": _op_locate_text,
    "assert_text": _op_assert_text,
    "assert_changed": _op_assert_changed,
    "highlight": _op_highlight,
    "cu_highlight": _op_highlight,
    "dbus": _op_dbus,
}


def dispatch_step(rt: Any, op: str, step: dict, deps: Any) -> dict:
    handler = STEP_HANDLERS.get(op)
    if handler is None:
        return {"ok": False, "error": f"unsupported step op '{op}'"}
    return handler(rt, step, deps)
