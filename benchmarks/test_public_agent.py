"""Fixed sampling and aggregate-only exports for the public product replay."""

import importlib.util
import json
import unittest
from base64 import b64encode
from itertools import product
from pathlib import Path
from unittest.mock import patch

DEPS = all(importlib.util.find_spec(x) for x in ("requests", "scipy"))
if DEPS:
    from benchmarks import preview_cost
    from benchmarks import public_agent as pa
    from benchmarks.agent_report import FLAGS, TIMES


@unittest.skipUnless(DEPS, "Install benchmark dependencies")
class PublicTrialTests(unittest.TestCase):
    def test_cost_balancing_and_model_call_boundaries(self):
        import voice
        from inference import QASR, Engine
        from streaming import Stream

        for name, i in product(preview_cost.MODES, range(3)):
            self.assertEqual(sum(order[i] == name for order in preview_cost.ORDERS), 2)
        original = voice.preview_policy
        with patch.object(Engine, "request", return_value="test"):
            with preview_cost.account("probe") as work:
                self.assertEqual(voice.preview_policy(), "probe")
                stream = Stream(16000, QASR, [], mode=voice.preview_policy())
                stream.append_pcm(b"\x40\x03" * 27200)
                self.assertIsNotNone(stream.next_preview())
                stream.busy = False
                stream.append_pcm(b"\x40\x03" * 80000)
                self.assertIsNone(stream.next_preview())
                engine = Engine()
                engine.request(model=QASR, warm=True)
                engine.request(model=QASR, pcm=b64encode(bytes(16000)))
                engine.request(model="other", text="test")
            self.assertEqual(work["calls"], 1)
            self.assertEqual(work["samples"], 8000)
            with preview_cost.account("whole"):
                self.assertEqual(voice.preview_policy(), "whole")
        self.assertIs(original, voice.preview_policy)

    def test_preview_summary_reports_only_aggregates(self):
        entry = self.fixture()[1]["trials"][0]
        entry.update(
            calls=1,
            changed=False,
            asr_ms=200,
            format_ms=100,
            with_marks=0,
            first_preview_ms=None,
        )
        row = {
            "samples": 16000,
            "length": 2,
            "marked_length": 3,
            "whole": entry,
            "probe": dict(entry, calls=2),
            "rolling": dict(entry, calls=4),
        }
        result = preview_cost.summarize_group([row])
        self.assertEqual(result["rolling"]["asr_calls"], 4)
        self.assertNotIn("private_note", json.dumps(result))
        row["whole"]["samples"] += 123
        with self.assertRaises(ValueError):
            preview_cost.summarize_group([row])

    def test_selection_is_deterministic_and_deduplicated(self):
        rows = [
            {"scene": s, "audio": f"{s}{i}.wav", "clean": str(i % 3)}
            for s in ("first", "second")
            for i in range(6)
        ]
        selected = pa.selection(rows, 3)
        self.assertEqual(selected, pa.selection(rows[::-1], 3))
        self.assertEqual(len({(x["scene"], x["clean"]) for x in selected}), 6)
        with self.assertRaises(ValueError):
            pa.selection(rows, 4)

    def fixture(self):
        selected = [
            (ds, ds + "-01", {"oral": "原句", "clean": "成稿。"}, bytes(32000))
            for ds in pa.DATASETS
        ]
        row = dict.fromkeys(FLAGS, True)
        row.update(dict.fromkeys(TIMES, 50))
        row.update(
            fallback=False,
            duplicate_end=False,
            edits=0,
            characters=3,
            body=0,
            length=2,
            surface_edits=0,
            surface_length=3,
            samples=16000,
            private_note="not for export",
        )
        report = {
            "suite": pa.VERSION,
            "sha256": pa.PIN,
            "system": "qwen",
            "trials": [dict(row, id=r[1]) for r in selected],
        }
        return selected, report

    def test_summary_is_paired_with_separate_data_sources(self):
        selected, base = self.fixture()
        other = self.fixture()[1]
        other["system"] = "whisper"
        other["trials"][0]["body"] = 1
        summary = pa.summary([base, other], selected)
        a, f = (summary["datasets"][ds]["systems"]["whisper"] for ds in pa.DATASETS)
        self.assertEqual((a["body_edit_pct"], f["body_edit_pct"]), (50, 0))
        self.assertEqual(a["vs_qwen"]["worse"], 1)
        body = json.dumps(summary, ensure_ascii=False)
        for forbidden in ("not for export", "成稿", "原句", "trials", "fleurs-01"):
            self.assertNotIn(forbidden, body)

    def test_incomplete_wrong_inputs_and_unexpected_fallback_rejected(self):
        for key, value in (
            ("id", "unknown"),
            ("samples", 24),
            ("fallback", True),
            ("length", 3),
            ("body", "1"),
        ):
            selected, run = self.fixture()
            run["trials"][0][key] = value
            with self.assertRaises(ValueError):
                pa.summary([run], selected)
        selected, run = self.fixture()
        with self.assertRaises(ValueError):
            pa.summary([run, run], selected)
        run["trials"].pop()
        with self.assertRaises(ValueError):
            pa.summary([run], selected)

    def test_stage_times_are_bound_to_the_right_trial(self):
        selected, report = self.fixture()
        rec = {
            "audio_seconds": 1,
            "stop_to_result_ms": 52,
            "asr_seconds": 0.01,
            "format_seconds": 0.02,
            "queue_ms": 4,
            "reused_segments": 1,
            "transcript": "Do not include in reports",
        }
        rows = report["trials"]
        self.assertFalse(pa.attach_times(rows, [rec, rec]))
        self.assertFalse(pa.attach_times(rows, [{}, rec, dict(rec, audio_seconds=4)]))
        self.assertNotIn("queue_ms", rows[0])
        self.assertTrue(pa.attach_times(rows, [{}, rec, rec]))
        self.assertNotIn("transcript", rows[0])
        result = pa.summary([report], selected)["datasets"]["fleurs"]["systems"]["qwen"]
        self.assertEqual(result["clips_reusing_segments"], 1)
        self.assertEqual(
            result["stage_median_ms"], {"asr": 10, "format": 20, "queue": 4}
        )
        self.assertEqual(result["clip_totals_s"]["queue"], 0.004)

    def test_whole_clip_comparison_uses_matching_targets(self):
        from benchmarks.refiner import source_hash

        selected, _ = self.fixture()
        for _, key, row, _ in selected:
            row["audio"] = key
        original = {
            "id": "aasr-01",
            "signature": "batch",
            "qwen": {"text": "原句"},
            "whisper": {"text": "原句"},
            "qwen_auto": {"text": "成稿。"},
        }
        refined = {
            "input_hash": source_hash(original),
            "qwen_refiner": {"text": "成文。"},
        }
        batch = [{"aasr-01": original}, {"fleurs-01": original}, {"aasr-01": refined}]
        with patch("benchmarks.evaluate.results", side_effect=batch):
            counts = pa.batch_edits(
                Path("unused"), selected, ["qwen", "qwen-full", "qwen-refiner"]
            )
        self.assertEqual(
            counts,
            {
                ("aasr", "qwen"): [0],
                ("aasr", "qwen-full"): [1],
                ("fleurs", "qwen"): [0],
            },
        )
        refined["input_hash"] = "different"
        with (
            patch("benchmarks.evaluate.results", side_effect=batch),
            self.assertRaises(ValueError),
        ):
            pa.batch_edits(Path("unused"), selected, ["qwen-full"])
