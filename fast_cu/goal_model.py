"""The questions that `cu_goal` asks the local model, and what its answers are worth."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from . import local_vlm
from .goal_commands import SYSTEM_PROMPT
from .goal_screen import differs
from .quiet import ignored

# Small models say no too often. Measured with bench/goal_judge.py, GUI-Owl-1.5-4B: at most 0.28 for all but one of 117 unfinished states.
DONE_IF_CLAIMED = 0.2  # enough if the model says itself that it is done
LIKELY_DONE = 0.3  # enough when nothing works any more, or an action is about to be repeated
CLEARLY_DONE = 0.8  # enough to stop although the model has not said that it is done
_MUST_FLIP = 0.68  # GUI-Owl-1.5-4B, 86 cases: at least 0.74 where a switch had to change, at most 0.62 where not

_DONE_QUESTION = (
    "Do not act now. Goal: {goal}\nActions so far:\n{done}\n"
    "Be strictly honest. If the goal is completely reached, reply YES. If any action is still missing, "
    "for example a button that must be pressed, reply NO. Reply ONLY YES or NO:"
)
_REACHED_QUESTION = (
    "Do not act now. Be strictly honest and judge ONLY from pixels visible in this screenshot. "
    "Is this goal genuinely and visibly completed? Goal: {goal}\n"
    "Reply ONLY YES or NO:"
)
_FLIP_QUESTION = (
    'Goal: {goal}\nThe switch "{name}" is {state} now. To reach the goal, does it have to be turned {other}? Reply ONLY YES or NO:'
)
_REVIEW_QUESTION = (
    "Goal: {goal}\nActions so far:\n{done}\nProblem: {why}\n"
    "Do not act now. Check the screenshot against the goal and find out what is still missing. "
    "Common causes: the goal is already reached, a dialog or banner in front must be closed first, "
    "a box must be ticked or a field filled first, or the click missed the control. "
    'Reply with ONLY this JSON object: {{"seen":"what the screen shows now","done":false,'
    '"next":"the one next step, different from what failed, naming the exact control"}}'
)

ChatFn = Callable[..., tuple[dict, float]]


def chat_payload(model: str, system: str, content: list[dict], max_tokens: int, thinking: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
    }
    if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() == "llama":
        payload["cache_prompt"] = True
    if not thinking:
        payload["reasoning_effort"] = "none"
    return payload


def picture_content(jpeg_b64: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}}


def answer_text(choice: dict) -> str:
    message = choice["message"]
    return str(message.get("content") or message.get("reasoning_content") or "").strip()


class GoalModel:
    """The model, the goal it works for, and its last answers: each yes/no question is asked once per picture."""

    def __init__(self, goal: str, base_url: str, timeout_s: float, thinking: bool, chat_fn: ChatFn | None = None) -> None:
        self.goal = goal
        self.thinking = thinking
        self._base_url = base_url
        self._model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
        self._timeout_s = timeout_s
        self._chat = chat_fn or local_vlm._post_chat
        self._reached: tuple[np.ndarray, bool] | None = None
        self._sure_of_done: tuple[np.ndarray, float] | None = None

    def _ask(self, text: str, jpeg_b64: str, max_tokens: int, limit_s: float, thinking: bool, **extra: Any) -> tuple[str, float, dict]:
        """One question about a picture. All start alike, so a server with a prompt cache reads each picture only once."""
        content = [picture_content(jpeg_b64), {"type": "text", "text": text}]
        payload = {**extra, **chat_payload(self._model, SYSTEM_PROMPT, content, max_tokens, thinking)}
        data, ms = self._chat(self._base_url, payload, timeout_s=limit_s)
        choice = data["choices"][0]
        return answer_text(choice), ms, choice

    def _p_yes(self, question: str, jpeg_b64: str) -> float:
        """How sure the model is of a yes: 0 to 1, or just 0 and 1 if the server tells no probabilities. Anything unclear is 0."""
        try:
            answer, _ms, choice = self._ask(question, jpeg_b64, 8, min(self._timeout_s, 10.0), False, logprobs=True, top_logprobs=20)
        except Exception:
            ignored("ask the model whether the goal is reached")
            return 0.0
        if (p := local_vlm._extract_p_yes(choice, 1.0)) is not None:
            return p
        answer = answer.lower()
        return float(re.search(r"\b(yes|ja|true)\b", answer) is not None and re.search(r"\b(no|nein|false)\b", answer) is None)

    def next_command(self, prompt: str, jpeg_b64: str) -> tuple[str, float]:
        """The reply and how long it took. Raises whatever the connection raises."""
        raw, ms, _ = self._ask(prompt, jpeg_b64, 512 if self.thinking else 64, self._timeout_s, self.thinking)
        return raw, ms

    def review(self, why: str, done: str, jpeg_b64: str) -> tuple[str, float]:
        """The model's look back at its own work, for parse_review. Raises whatever the connection raises."""
        question = _REVIEW_QUESTION.format(goal=self.goal, done=done, why=why)
        raw, ms, _ = self._ask(question, jpeg_b64, 512 if self.thinking else 160, self._timeout_s, self.thinking)
        return raw, ms

    def sure_of_done(self, picture: np.ndarray, jpeg_b64: str, done: Callable[[], str]) -> float:
        """How sure the model is that nothing is left to do.

        Nobody claimed to be done here, so the question names what is easily forgotten, and the actions help to answer it.
        """
        if self._sure_of_done is None or differs(self._sure_of_done[0], picture):
            self._sure_of_done = (picture, self._p_yes(_DONE_QUESTION.format(goal=self.goal, done=done()), jpeg_b64))
        return self._sure_of_done[1]

    def sees_goal_reached(self, picture: np.ndarray, jpeg_b64: str) -> bool:
        """Strict yes/no question about the goal; anything unclear is a no."""
        if self._reached is None or differs(self._reached[0], picture):
            self._reached = (picture, self._p_yes(_REACHED_QUESTION.format(goal=self.goal), jpeg_b64) >= 0.5)
        return self._reached[1]

    def wants_flip(self, name: str, on: bool, jpeg_b64: str) -> bool:
        """Whether the goal needs a switch changed. The model often clicks a switch that is right already, but knows it when asked."""
        state, other = on_off(on)
        question = _FLIP_QUESTION.format(goal=self.goal, name=name.replace('"', "'"), state=state, other=other)
        return self._p_yes(question, jpeg_b64) >= _MUST_FLIP


def on_off(on: bool) -> tuple[str, str]:
    """How a switch is, and how it would be after a click."""
    return ("on", "off") if on else ("off", "on")
