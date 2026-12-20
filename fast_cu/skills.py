"""Self-healing semantic skill compiler & runner.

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
from pathlib import Path
from typing import Any, Callable, Optional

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

    def __init__(self, directory: Optional[Path] = None) -> None:
        self._dir = directory or SKILLS_DIR

    def _path_for(self, name: str) -> Path:
        return self._dir / f"{_safe_name(name)}.json"

    def save(self, name: str, steps: list[dict], description: str = "", keep: bool = False) -> dict:
        if not isinstance(steps, list) or not steps:
            return {"ok": False, "error": "steps must be a non-empty list"}
        safe = _safe_name(name)
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": safe,
            "description": description.strip(),
            "steps": steps,
            "keep": bool(keep),
            "last_used": time.time(),  # saving counts as use, so a fresh skill gets the full TTL
            "uses": 0,
        }
        path = self._dir / f"{safe}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "name": safe, "step_count": len(steps), "path": str(path)}

    def load(self, name: str) -> Optional[dict]:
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

    def expire(self, ttl_days: Optional[float] = None) -> list[str]:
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
                    }
                )
            except Exception:
                continue
        return items

    def run(
        self,
        name: str,
        params: Optional[dict[str, Any]],
        execute_step: Callable[[dict], dict],
    ) -> dict:
        """Execute a saved skill step-by-step with immediate structured fallback on failure."""
        skill = self.load(name)
        if skill is None:
            return {"ok": False, "error": f"skill '{name}' not found"}
        p = params or {}
        results: list[dict] = []
        for idx, raw_step in enumerate(skill.get("steps", [])):
            step = _substitute(raw_step, p)
            res = execute_step(step)
            results.append({"step": idx, "op": step.get("op"), "result": res})
            if not res.get("ok", False):
                return {
                    "ok": False,
                    "skill": skill["name"],
                    "failed_step": idx,
                    "step_def": step,
                    "error": res.get("error", "step failed"),
                    "completed": results[:-1],
                    "hint": "UI state diverged; observe current state, adapt live, and re-save updated skill if needed.",
                }
        skill["last_used"] = time.time()
        skill["uses"] = int(skill.get("uses", 0)) + 1
        self._path_for(name).write_text(json.dumps(skill, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "ok": True,
            "skill": skill["name"],
            "completed_steps": len(results),
            "results": results,
        }
