"""What the parts of the runtime promise each other."""

from __future__ import annotations

import unittest
from itertools import combinations

from fast_cu.runtime import FastCuRuntime
from fast_cu.runtime_base import RuntimeBase
from fast_cu.schema import TOOLS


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


if __name__ == "__main__":
    unittest.main()
