"""Differences between accessibility trees."""

from __future__ import annotations

import unittest

from fast_cu.atspi_tree import TreeNode, compute_tree_diff, nodes_to_marks


class TestAtSpiDiff(unittest.TestCase):
    def test_tree_diff_and_marks(self):
        n1 = TreeNode(key="0.0:push button:OK", index=0, role="push button", name="OK", states=["enabled"], bounds=(10, 10, 60, 24))
        n2 = TreeNode(
            key="0.1:entry:Search", index=1, role="entry", name="Search", states=["enabled", "editable"], bounds=(10, 50, 180, 28)
        )
        n2_changed = TreeNode(
            key="0.1:entry:Search",
            index=1,
            role="entry",
            name="Search",
            text="hello",
            states=["enabled", "editable", "focused"],
            bounds=(10, 50, 180, 28),
        )
        n3 = TreeNode(key="0.2:push button:Cancel", index=2, role="push button", name="Cancel", states=["enabled"], bounds=(80, 10, 70, 24))

        diff = compute_tree_diff([n1, n2], [n2_changed, n3])
        self.assertEqual(len(diff["added"]), 1)
        self.assertEqual(diff["added"][0]["n"], "Cancel")
        self.assertEqual(len(diff["changed"]), 1)
        self.assertEqual(diff["changed"][0]["n"], "Search")
        self.assertEqual(len(diff["removed"]), 1)
        self.assertIn("OK", diff["removed"][0])

        marks = nodes_to_marks([n1, n2])
        self.assertEqual(len(marks), 2)
        self.assertEqual(marks[0].id, 1)
