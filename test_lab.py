import unittest
import run


class Checks(unittest.TestCase):
    def test_conflicts(self):
        self.assertEqual(run.parse("News@positive\n news @negative"), [])

    def test_duplicate(self):
        self.assertEqual(len(run.parse("hello@neutral\nHELLO@neutral")), 1)

    def test_macro(self):
        self.assertEqual(run.score([0, 1, 2], [0, 1, 2]), 1)
