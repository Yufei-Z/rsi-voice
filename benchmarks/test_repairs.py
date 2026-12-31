"""Diagnostic classification and invariants for the synthetic text suite."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from benchmarks.tasks import PIN as AUDIO_PIN

try:
    from benchmarks.repairs import change_type, compare, propose_output, text_controls
    from benchmarks.spoken_repairs import cases, summarize
except ImportError as error:
    if error.name not in {"opencc", "numpy", "scipy", "requests"}:
        raise
    cases = None


@unittest.skipIf(cases is None, "Install benchmark dependencies for diagnostic scores")
class Repairs(unittest.TestCase):
    def test_single_cut_reference_and_group_sizes(self):
        rows = cases()
        self.assertEqual(len({item["id"] for item in rows}), 96)
        self.assertEqual(
            Counter(x["group"] for x in rows),
            {
                "repair": 24,
                "restart": 12,
                "keep": 15,
                "risk": 15,
                "quote": 15,
                "question": 15,
            },
        )
        for item in rows:
            a, b = item["text"], item["expected"]
            if item["group"] not in ("repair", "restart"):
                self.assertEqual(a, b)
                continue
            n = len(a) - len(b)
            self.assertGreater(n, 0)
            self.assertTrue(any(a[:i] + a[i + n :] == b for i in range(len(b) + 1)))

    def test_adversarial_controls_cannot_be_written_even_if_classifier_approves(self):
        result = text_controls(cases(), lambda pair: "1")
        for group in ("quote", "risk", "keep", "question"):
            self.assertEqual(result[group]["incorrect_change"], 0)
        for group in ("repair", "restart"):
            self.assertEqual(result[group]["incorrect_change"], 0)
        with self.assertRaises(ValueError):
            text_controls(cases() * 2, lambda pair: "0")

    def test_diagnostic_is_exclusive_and_does_not_relax_scores(self):
        for a, b, expected in [
            ("已经三十岁", "已经30岁", "integer_spelling"),
            ("452", "453", "other_numeric"),
            ("星空很美", "星空美", "deletion"),
            ("今天", "在今天", "insertion"),
            ("河畔", "山顶", "mixed"),
            ("相同", "相同", "same"),
        ]:
            self.assertEqual(change_type(a, b), expected)
        rows = [
            {"audio": "1", "oral": "已满三十岁", "clean": "已满30岁"},
            {"audio": "2", "oral": "山上", "clean": "山上"},
        ]
        samples = {
            "1": {
                "original": "已满三十岁",
                "repaired": "已满三十岁",
                "draft": "已满30岁",
                "action": "skipped",
            },
            "2": {
                "original": "山上",
                "repaired": "山上",
                "draft": "",
                "action": "skipped",
            },
        }
        out = compare("fleurs", rows, samples)
        self.assertEqual(out["baseline_errors"], 0)
        self.assertEqual(out["preview_missing"], 1)
        self.assertEqual(
            out["draft"]["change_types"]["integer_spelling"]["exact_lost"], 1
        )
        self.assertEqual(out["draft"]["edits_added"], 2)
        self.assertEqual(out["draft"]["edits_saved"], 0)
        self.assertEqual(out["repaired"]["errors"], 0)

    def test_unaffected_input_never_requests_the_model(self):
        engine = Mock()
        self.assertEqual(
            propose_output("这个安排可以吗", "这个安排可以吗？", engine),
            ("这个安排可以吗？", "skipped"),
        )
        engine.request.assert_not_called()

    def test_exact_spoken_controls_use_content(self):
        result = summarize(
            [{"group": "keep", "expected": "这样吗？"}],
            lambda _: ("这样吗", "这样吗？", "skipped"),
        )
        self.assertEqual(result["keep"]["tie"], 1)
        self.assertEqual(result["keep"]["before_exact"], 1)

    def test_product_summary_only(self):
        artifact = Path(__file__).parent / "results/repair-agent.json"
        if not artifact.is_file():
            self.skipTest("No current product report")
        data = json.loads(artifact.read_text())
        self.assertEqual(data["sha256"], AUDIO_PIN)
        self.assertEqual(data["transport"], "direct-cocoa")
        self.assertEqual(set(data["systems"]), {"qwen", "qwen-original"})
        for stats in data["systems"].values():
            self.assertEqual(stats["all"]["n"], 30)
            self.assertEqual(stats["all"]["landed"], 30)
            self.assertNotIn("trials", stats)
