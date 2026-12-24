"""FastCuRuntime: all parts of the runtime put together. Each part lives in its own runtime_* module."""

from __future__ import annotations

from .runtime_batch import BatchMixin
from .runtime_click import ClickMixin
from .runtime_gate import GateMixin
from .runtime_observe import ObserveMixin
from .runtime_replay import ReplayMixin
from .runtime_steps import StepMixin
from .runtime_text import TextMixin
from .runtime_tools import ToolMixin


class FastCuRuntime(ObserveMixin, ClickMixin, TextMixin, StepMixin, ToolMixin, BatchMixin, ReplayMixin, GateMixin):
    """What the MCP server runs on: one per process."""
