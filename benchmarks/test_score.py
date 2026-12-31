"""No checkpoints, private journals or network required for these tests."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from benchmarks import figure

HAVE_DEPS = all(importlib.util.find_spec(x) for x in ("scipy", "requests"))
if HAVE_DEPS:
    import numpy as np
    from scipy.io import wavfile

    from benchmarks import evaluate, refiner, score


class ReadmeFigureTests(unittest.TestCase):
    def test_public_figure_matches_published_aggregates(self):
        chart = figure.figure()
        self.assertEqual(chart, figure.OUTPUT.read_text(encoding="utf8"))
        root = ElementTree.fromstring(chart)
        self.assertEqual(len(root.findall("{*}rect")), 1 + 6 * 2)


@unittest.skipUnless(
    HAVE_DEPS, "Install requirements-benchmarks.txt for benchmark tests"
)
class ReplayTests(unittest.TestCase):
    def test_preview_without_warnings_is_not_a_correctness_check(self):
        from benchmarks.review import summarize

        base = ["明天下午开会。", "我喜欢兰花。", "记得，记得放好。", "完整。"]
        desired = base[:2] + ["记得放好。", "完整。"]
        proposed = ["明天开会。", "我喜欢梅花。", desired[2], ""]
        rows = [
            {"audio": str(i), "oral": orig, "clean": target}
            for i, (orig, target) in enumerate(zip(base, desired, strict=True))
        ]
        samples = {
            str(i): {"original": a, "draft": b}
            for i, (a, b) in enumerate(zip(base, proposed, strict=True))
        }
        out = summarize("aasr", rows, samples)
        self.assertEqual(
            (out["warnings"], out["unavailable"], out["unchanged"]), (1, 1, 0)
        )
        self.assertEqual(out["body"]["preview"]["paired"]["worse"], 2)
        self.assertEqual(out["body"]["quiet_only"]["paired"]["worse"], 1)
        self.assertEqual(out["body"]["quiet_only"]["paired"]["better"], 1)
        self.assertNotIn("梅花", json.dumps(out, ensure_ascii=False))
        rows[1]["oral"] = rows[0]["oral"]
        out = summarize("fleurs", rows, samples)
        self.assertEqual(out["body"]["preview"]["paired"]["prompt_clusters"], 3)
        samples.pop("3")
        with self.assertRaises(ValueError):
            summarize("aasr", rows, samples)

    def test_markers_track_new_false_mentions_separately(self):
        from benchmarks.checks import critical_counts

        target = ["请留出1325个座位。", "下午见。", "请关闭灯。", "请不要开门。"]
        proposed = ["请留出1250个座位。", "见。", "请打开灯。", "请开2扇门。"]
        s = critical_counts(target, target, proposed)
        self.assertEqual(s["numbers"]["reference_present"], 1)
        self.assertEqual(s["numbers"]["lost_match"], 2)
        self.assertEqual(s["numbers"]["lost_present"], 1)
        self.assertEqual(s["numbers"]["new_unexpected"], 1)
        self.assertEqual(s["daypart"]["lost_all_mentions"], 1)
        self.assertEqual(s["direction"]["lost_present"], 1)
        self.assertEqual(s["negation"]["lost_present"], 1)
        with self.assertRaises(ValueError):
            critical_counts(target, [], proposed)

    def test_number_diagnostics_keep_leading_zeros_and_denominators(self):
        from benchmarks.checks import number_check

        metrics = number_check(
            ["编号是0025。", "人数是1500人。", "周一见。"],
            ["编号是零零二五。", "人数是1500人。", "周一见。"],
        )
        self.assertEqual(metrics["with_digits"], 2)
        self.assertEqual(metrics["match_before"], 1)
        self.assertEqual(metrics["match_after"], 2)
        self.assertEqual(metrics["unexpected_after"], 0)
        forms = number_check(
            ["三十人。", "三十人。", "周一见。", "十九人。"],
            ["三十人。", "三十一人。", "周一见。", "19人。"],
        )
        self.assertEqual(forms["unexpected_before"], 1)
        self.assertEqual(forms["unexpected_after"], 3)
        self.assertEqual(forms["new_digit_form"], 2)
        self.assertEqual(forms["new_form_matches_formatted_reference"], 1)

    def test_normalization(self):
        self.assertEqual(score.normalize(" 變化，Ａbc Ｚ２! "), "变化abcz2")
        self.assertEqual(score.normalize(" 變化，Ａbc Ｚ２! ", True), "变化,abcz2!")
        self.assertEqual(score.distance("一二三", "一三"), 1)
        self.assertEqual(score.distance("屋顶", ""), 2)
        self.assertEqual(score.distance("", "abc"), 3)
        self.assertEqual(score.distance("上车", "下车"), 1)

    def test_repeated_readings_move_together(self):
        group = score.paired([0, 2], [2, 0], [4, 4], clusters=["same", "same"])
        self.assertEqual(group["ci95_pp"], [0, 0])
        self.assertEqual(group["prompt_clusters"], 1)
        self.assertEqual((group["better"], group["worse"]), (1, 1))
        self.assertEqual(group["exact_lost"], 1)
        with self.assertRaises(ValueError):
            score.paired([0, 2], [2, 0], [4, 4], clusters=["missing"])

    def test_read_speech_uses_original_punctuation(self):
        fixtures = [
            {"audio": "a", "oral": "早 上 好", "clean": "早上好。", "frames": 16000}
        ]
        sample = {"ms": 10, "text": "早上好。"}
        predicted = {"a": {"seconds": 1, "qwen": sample, "whisper": sample}}
        outcome = score.compare(fixtures, predicted, "fleurs", ["qwen", "whisper"])
        for model in outcome["systems"].values():
            self.assertEqual(model["edits"], 0)
            self.assertEqual(model["edits_with_punctuation"], 0)

    def test_written_digits_and_final_marks_are_only_surface_checks(self):
        report = score.writing_forms(
            ["第１２个。", "用 1 2 吧", "楼上。", "今天 3 点。", "一百"],
            ["“第12个。”", "用 12 吧", "楼上！", "今天三点", "100"],
        )
        self.assertEqual(report["reference_terminal"], 3)
        self.assertEqual(report["output_terminal"], 2)
        self.assertEqual(report["reference_has_digits"], 3)
        self.assertEqual(report["same_digit_runs"], 1)
        self.assertEqual(report["no_digits_when_expected"], 1)
        self.assertEqual(report["digits_when_absent"], 1)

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
