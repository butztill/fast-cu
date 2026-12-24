"""Skills: saved workflows. Written by the agent (run here), or recorded (`recorded`, see recorder.py and runtime_replay.py).

Stores parameterized workflows built from semantic AT-SPI selectors and action
steps. Runs locally in milliseconds with 0 LLM tokens; if any step or verify
check fails due to UI changes, returns exact structured diagnostics so the LLM
can adapt live and update the skill.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .batch_helpers import expand_repeat
from .policy import Denied
from .quiet import ignored

SKILLS_DIR = Path.home() / ".local" / "share" / "fast-cu" / "skills"
# Unused skills expire so one-off workflows do not pile up; pin with keep=true.
SKILL_TTL_DAYS = float(os.environ.get("FAST_CU_SKILL_TTL_DAYS", "30"))


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    if not cleaned:
        raise ValueError("skill name must contain alphanumeric characters")
    return cleaned


def _substitute(value: Any, params: dict[str, Any]) -> Any:
    if isinstance(value, str):
        out = value
        for k, v in params.items():
            out = out.replace("{" + k + "}", str(v))
        return out
    if isinstance(value, dict):
        return {k: _substitute(v, params) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, params) for v in value]
    return value


class SkillStore:
    """File-backed store and runner for semantic computer-use skills."""

    def __init__(self, directory: Path | None = None) -> None:
        self._dir = directory or SKILLS_DIR

    def _path_for(self, name: str) -> Path:
        return self._dir / f"{_safe_name(name)}.json"

    def save(
        self,
        name: str,
        steps: list[dict],
        description: str = "",
        keep: bool = False,
        triggers: list[str] | None = None,
        recorded: dict | None = None,
    ) -> dict:
        if not isinstance(steps, list) or not steps:
            return {"ok": False, "error": "steps must be a non-empty list"}
        safe = _safe_name(name)
        clean_triggers = [str(t).strip().lower() for t in (triggers or []) if str(t).strip()]
        payload = {
            "name": safe,
            "description": description.strip(),
            "triggers": clean_triggers,
            "steps": steps,
            "keep": bool(keep),
            "last_used": time.time(),  # saving counts as use, so a fresh skill gets the full TTL
            "uses": 0,
            **({"recorded": True, **recorded} if recorded is not None else {}),
        }
        path = self._write(safe, payload)
        return {"ok": True, "name": safe, "step_count": len(steps), "triggers": clean_triggers, "path": str(path)}

    def _write(self, safe: str, payload: dict) -> Path:
        """Only the user may read it (a recorded skill contains small pictures of their screen); never half a file."""
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self._dir / f"{safe}.json"
        tmp = self._dir / f".{safe}.{os.getpid()}.tmp"
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    def mark_used(self, name: str) -> None:
        if (skill := self.load(name)) is not None:
            self._write(_safe_name(name), {**skill, "last_used": time.time(), "uses": int(skill.get("uses", 0)) + 1})

    def match_trigger(self, text: str, app_id: str = "") -> dict | None:
        """Return the best matching saved skill for an incoming input/context trigger (0 LLM tokens)."""
        needle = str(text or "").strip().lower()
        app_low = str(app_id or "").strip().lower()
        if not needle or not self._dir.exists():
            return None
        best_score = 0
        best_skill: dict | None = None
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ignored("read a saved skill")
                continue
            score = 0
            for trig in data.get("triggers") or []:
                tl = str(trig).strip().lower()
                if tl and tl in needle:
                    score = max(score, 100 + len(tl))
            sname = str(data.get("name", path.stem)).replace("_", " ").lower()
            if sname and len(sname) >= 3 and sname in needle:
                score = max(score, 60 + len(sname))
            if score > 0 and app_low:
                desc_low = str(data.get("description", "")).lower()
                if app_low in desc_low or app_low in sname:
                    score += 20
            if score > best_score:
                best_score = score
                best_skill = data
        return best_skill

    def load(self, name: str) -> dict | None:
        path = self._path_for(name)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def delete(self, name: str) -> dict:
        path = self._path_for(name)
        if not path.exists():
            return {"ok": False, "error": f"skill '{name}' not found"}
        path.unlink()
        return {"ok": True, "deleted": path.stem}

    def expire(self, ttl_days: float | None = None) -> list[str]:
        """Delete skills unused for ttl_days (pinned ones and files without a timestamp are kept)."""
        ttl = SKILL_TTL_DAYS if ttl_days is None else ttl_days
        removed: list[str] = []
        if ttl <= 0 or not self._dir.exists():
            return removed
        cutoff = time.time() - ttl * 86400
        for path in self._dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ignored("read a saved skill")
                continue
            last = data.get("last_used")
            if not data.get("keep") and isinstance(last, (int, float)) and last < cutoff:
                path.unlink(missing_ok=True)
                removed.append(path.stem)
        return removed

    def list_skills(self) -> list[dict]:
        if not self._dir.exists():
            return []
        items: list[dict] = []
        for path in sorted(self._dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    {
                        "name": data.get("name", path.stem),
                        "description": data.get("description", ""),
                        "step_count": len(data.get("steps", [])),
                        "uses": data.get("uses", 0),
                        "keep": bool(data.get("keep", False)),
                        **({"params": data["params"]} if data.get("params") else {}),
                    }
                )
            except Exception:
                ignored("read a saved skill")
                continue
        return items

    def run(
        self,
        name: str,
        params: dict[str, Any] | None,
        execute_step: Callable[[dict], dict],
    ) -> dict:
        """Execute a saved skill step-by-step with immediate structured fallback on failure."""
        skill = self.load(name)
        if skill is None:
            return {"ok": False, "error": f"skill '{name}' not found"}
        p = params or {}
        results: list[dict] = []
        for idx, step in enumerate(expand_repeat(_substitute(skill.get("steps", []), p))):
            try:
                res = execute_step(step)
            except Denied as exc:
                res = {"ok": False, "denied": True, "error": str(exc)}
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            results.append({"step": idx, "op": step.get("op"), "result": res})
            if not res.get("ok", False):
                return {
                    "ok": False,
                    "skill": skill["name"],
                    "failed_step": idx,
                    "step_def": step,
                    **({"denied": True} if res.get("denied") else {}),
                    "error": res.get("error", "step failed"),
                    "completed": results[:-1],
                    "hint": "UI state diverged; observe current state, adapt live, and re-save updated skill if needed.",
                }
        self.mark_used(name)
        return {
            "ok": True,
            "skill": skill["name"],
            "completed_steps": len(results),
            "results": results,
        }
