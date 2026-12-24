"""What the parts of the runtime promise each other."""

from __future__ import annotations

import ast
import unittest
from itertools import combinations
from pathlib import Path

import fast_cu
from fast_cu.runtime import FastCuRuntime
from fast_cu.runtime_base import RuntimeBase
from fast_cu.schema import TOOLS

_ANY_ERROR = ("Exception", "BaseException", "'all'")


class TestRuntimeParts(unittest.TestCase):
    def test_no_part_overrides_a_method_of_another(self):
        parts = [RuntimeBase, *FastCuRuntime.__bases__]
        self.assertGreater(len(parts), 5)
        for a, b in combinations(parts, 2):
            shared = {n for n in vars(a).keys() & vars(b).keys() if not n.startswith("__")}
            self.assertEqual(shared, set(), f"{a.__name__} and {b.__name__}")

    def test_every_tool_in_the_schema_is_there(self):
        handled = FastCuRuntime._TOOLS.keys() | FastCuRuntime._TOOLS_WITH_PICTURE.keys()
        self.assertEqual({t["name"] for t in TOOLS}, set(handled))

    def test_unexpected_errors_leave_a_trace(self):
        """`except Exception` has to use the error, raise it or note it with ignored(). FAST_CU_DEBUG=1 shows those."""
        silent = []
        for file in sorted(Path(fast_cu.__file__).parent.glob("*.py")):
            for handler in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if not isinstance(handler, ast.ExceptHandler) or ast.unparse(handler.type or ast.Constant("all")) not in _ANY_ERROR:
                    continue
                inside = [n for statement in handler.body for n in ast.walk(statement)]
                names = {n.id for n in inside if isinstance(n, ast.Name)}
                if not ({handler.name, "ignored"} & names or any(isinstance(n, ast.Raise) for n in inside)):
                    silent.append(f"{file.name}:{handler.lineno}")
        self.assertEqual(silent, [])


if __name__ == "__main__":
    unittest.main()
