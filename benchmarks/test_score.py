"""No checkpoints, private journals or network required for these tests."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_DEPS = all(importlib.util.find_spec(x) for x in ("scipy", "requests"))
if HAVE_DEPS:
    import numpy as np
    from scipy.io import wavfile

    from benchmarks import evaluate, refiner, score


@unittest.skipUnless(
    HAVE_DEPS, "Install requirements-benchmarks.txt for benchmark tests"
)
class ReplayTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(score.normalize(" 變化，Ａbc Ｚ２! "), "变化abcz2")
        self.assertEqual(score.normalize(" 變化，Ａbc Ｚ２! ", True), "变化,abcz2!")
        self.assertEqual(score.distance("一二三", "一三"), 1)
        self.assertEqual(score.distance("屋顶", ""), 2)
        self.assertEqual(score.distance("", "abc"), 3)
        self.assertEqual(score.distance("上车", "下车"), 1)

    def test_latin_terms_do_not_leak_across_clips(self):
        target = ["这里用 MySQL 和 API", "先用 Redis"]
        decoded = ["这里用 mysql、API、API 和 Redis", "先检查"]
        m = score.latin_terms(target, decoded)
        self.assertEqual((m["reference"], m["hypothesis"], m["matched"]), (3, 4, 1))
        self.assertEqual(
            score.latin_terms(target, decoded, case_sensitive=False)["matched"], 2
        )
        self.assertIsNone(score.latin_terms(["今天"], ["明天"])["f1_pct"])

    def test_aggregate_and_paired_timing(self):
        rows = [
            {"audio": "a", "clean": "甲乙丙！", "oral": "甲乙丙喔"},
            {"audio": "b", "clean": "杯。", "oral": "杯"},
        ]
        predictions = {}
        for name, first, second in (("a", "甲乙丙", "甲乙丙喔"), ("b", "杯", "")):
            predictions[name] = {
                "seconds": 0.5,
                "qwen": {"text": first, "ms": 50},
                "whisper": {"text": second, "ms": 80},
                "qwen_auto": {"text": first, "ms": 20},
            }
        out = score.compare(rows, predictions, "aasr", ["qwen", "whisper", "qwen_auto"])
        self.assertEqual(out["systems"]["whisper"]["edit_pct"], 50)
        self.assertEqual(out["systems"]["whisper"]["empty"], 1)
        self.assertEqual(out["systems"]["qwen"]["edit_pct"], 0)
        self.assertEqual(out["systems"]["qwen"]["with_punctuation_pct"], 33.3333)
        self.assertEqual(out["systems"]["qwen_auto"]["latency"]["p50_ms"], 70)
        self.assertEqual(out["systems"]["qwen_auto"]["latency"]["rtf"], 0.14)
        self.assertEqual(out["paired"]["qwen_vs_whisper"]["content"]["better"], 2)
        self.assertNotIn("甲乙丙", json.dumps(out, ensure_ascii=False))

    def test_no_cherrypicking_or_duplicate_rows(self):
        rows = [{"audio": "one"}, {"audio": "two"}]
        with self.assertRaises(ValueError):
            score.check_ids(rows, {"one": None})
        with self.assertRaises(ValueError):
            score.check_ids(rows, {"one": None, "three": None})
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "result.jsonl"
            evaluate.export(p, {"signature": "code", "id": "one"})
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(ValueError):
                evaluate.results(p, "other")
            evaluate.export(p, {"signature": "code", "id": "one"})
            with self.assertRaises(ValueError):
                evaluate.results(p, "code")

    def test_audio_guardrails(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "input.wav"
            wavfile.write(p, 24000, np.zeros(2400, np.int16))
            self.assertEqual(evaluate.pcm16(p).shape, (1600,))
            with self.assertRaises(ValueError):
                evaluate.pcm16(p, 2399)
            wavfile.write(p, 16000, np.zeros((1600, 2), np.int16))
            with self.assertRaises(ValueError):
                evaluate.pcm16(p)
            wavfile.write(p, 16000, np.array([np.nan], np.float32))
            with self.assertRaises(ValueError):
                evaluate.pcm16(p)

    def test_tag_and_strip(self):
        self.assertEqual(refiner.cleanup("  点一壶茶。<KEY>[茶]"), "点一壶茶。")
        item = {
            "id": "a",
            "signature": "sig",
            "qwen": {"text": "前"},
            "whisper": {"text": "后"},
        }
        before = refiner.source_hash(item)
        item["whisper"]["text"] = "迟"
        self.assertNotEqual(before, refiner.source_hash(item))


if __name__ == "__main__":
    unittest.main()
