import unittest

from roadmap import ROADMAP, format_roadmap, get_stage


class TestRoadmap(unittest.TestCase):
    def test_stage_order_is_sequential(self):
        self.assertEqual([s.order for s in ROADMAP], list(range(1, 11)))

    def test_get_stage_returns_expected_entry(self):
        self.assertEqual(get_stage(3).name, "Tool Calling")
        self.assertEqual(get_stage(10).name, "Production")

    def test_get_stage_invalid_raises(self):
        with self.assertRaises(ValueError):
            get_stage(99)

    def test_format_roadmap_includes_all_stages(self):
        text = format_roadmap()
        for stage in ROADMAP:
            self.assertIn(stage.name, text)


if __name__ == "__main__":
    unittest.main()
