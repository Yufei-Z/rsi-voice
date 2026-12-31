"""The public trial bundle contains only the exact reviewed synthetic suite."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from benchmarks.pack import render
from benchmarks.tasks import (
    PAGE,
    PIN,
    aggregate,
    as_pcm,
    cases,
    content,
    load,
    parts,
    score,
    suite_id,
    summarize,
)
from layout import AUTO, REFINER, format_text
from refinement import options, restricted


class Bundle(unittest.TestCase):
    def test_exact_bundle(self):
        audio = load()
        self.assertEqual(PIN, suite_id(audio))
        self.assertEqual(sum(len(as_pcm(x)) for x in audio.values()), 2685440)
        self.assertEqual(PAGE.read_text(encoding="utf8"), render(audio))
        page = PAGE.read_text(encoding="utf8")
        for word in (
            "getUserMedia",
            "/Users/",
            "file:///",
            "fetch(",
            "localStorage",
            "XMLHttpRequest",
            "WebSocket",
            "document.cookie",
        ):
            self.assertNotIn(word, page)
        self.assertIn("connect-src 'none'", page)
        self.assertIn("media-src data:", page)
        self.assertIn("script-src 'sha256-", page)
        with self.assertRaises(ValueError):
            render(dict(audio, unexpected=b"foo"))
        with self.assertRaises(ValueError):
            as_pcm(audio["n03"][:-1])

    def test_strict_full_field(self):
        t = next(x for x in cases() if x["id"] == "b04")
        l, old, r = parts(t)
        self.assertTrue(score(t, l + t["expected"] + r)["exact"])
        self.assertFalse(score(t, l + old + r)["landed"])
        self.assertFalse(score(t, l + old + t["expected"] + r)["landed"])
        self.assertFalse(score(t, l + t["expected"])["intact"])
        duplicate = score(t, l + t["expected"] + "。" + r)
        self.assertTrue(duplicate["content"])
        self.assertFalse(duplicate["surface"])
        self.assertFalse(duplicate["optional_stop"])
        self.assertTrue(duplicate["duplicate_end"])
        self.assertNotEqual(content("disable"), content("enable"))
        self.assertNotEqual(content("GUI"), content("gui"))
        self.assertNotEqual(content("024"), content("24"))
        self.assertNotEqual(content("01"), content("零一"))

    def test_only_one_terminal_full_stop_may_be_missing(self):
        t = {"expected": "请关闭 API，再重启。"}
        plain = score(t, "请关闭API，再重启")
        self.assertTrue(plain["optional_stop"])
        self.assertFalse(plain["surface"])
        self.assertEqual(plain["edits"], 1)
        for value in (
            "请关闭 API再重启",
            "请关闭API，再重启！",
            "",
            "请关闭API，再重启。。",
        ):
            self.assertFalse(score(t, value)["optional_stop"])
        self.assertFalse(score({"expected": "开吗？"}, "开吗")["optional_stop"])
        self.assertFalse(
            score({"expected": "试试。", "after": "好"}, "试试好")["optional_stop"]
        )
        yes = score(t, t["expected"])
        self.assertEqual(summarize([yes, plain])["optional_stop"], 2)
        del plain["optional_stop"]  # Legacy results do not encode this distinction.
        self.assertNotIn("optional_stop", summarize([yes, plain]))

    def test_failures_stay_in_denominator(self):
        rows = [dict(id=t["id"], **score(t, "".join(parts(t)))) for t in cases()]
        self.assertEqual(aggregate(rows)["all"]["edit_pct"], 100.0)
        self.assertEqual(aggregate(rows)["all"]["landed"], 0)
        with self.assertRaises(ValueError):
            aggregate(rows[1:])
        with self.assertRaises(ValueError):
            aggregate(rows[1:] + rows[1:2])
        t = cases()[0]
        one = score(t, t["expected"])
        one["paste_ms"] = 135
        self.assertEqual(
            summarize([*rows, one])["paste_ms"], {"n": 1, "p50": 135, "p95": 135}
        )

    def test_public_metrics_have_no_editor_data(self):
        result = Path(__file__).parent / "results/agent.json"
        if not result.is_file():
            self.skipTest("No published run")
        doc = json.loads(result.read_text())
        self.assertEqual(doc["sha256"], PIN)
        for run in doc["systems"].values():
            self.assertEqual(run["all"]["n"], 30)
            self.assertEqual(sum(g["n"] for g in run["groups"].values()), 30)
            for k in ("text", "audio", "reference", "prompt", "transcript", "trials"):
                self.assertNotIn(k, run)


class Restricted(unittest.TestCase):
    def test_literal_splice_only(self):
        source = "我们在东门见，啊，不对，在西门见。"
        result = "我们在西门见。"
        self.assertEqual(options(source), {result})
        self.assertEqual(restricted(source, lambda s: result), (result, "accepted"))
        for wrong in [
            "我们在东门见。",
            "我们在北门见。",
            "我们不在西门见。",
            "在西门见。",
            None,
            "",
        ]:
            self.assertEqual(
                restricted(source, lambda _, answer=wrong: answer), (source, "vetoed")
            )
        self.assertEqual(
            restricted(source, Mock(side_effect=RuntimeError())),
            (source, "unavailable"),
        )
        m = Mock()
        m.request.return_value = result
        audit = {}
        self.assertEqual(
            format_text(source, REFINER, m, following="。测试下文", audit=audit), result
        )
        m.request.assert_called_once_with(model=REFINER, text=source)
        self.assertEqual(audit, {"refinement": "accepted"})
        self.assertEqual(format_text(source, REFINER, m, cleanup=False), source)
        self.assertEqual(format_text(source, AUTO, m, repair=False), source)
        self.assertEqual(m.request.call_count, 1)
        # The default repair step accepts a label only, never generated prose.
        self.assertEqual(format_text(source, AUTO, m), source)
        self.assertEqual(m.request.call_count, 2)
        self.assertIn("repair", m.request.call_args.kwargs)

    def test_uncertainty_skips_local_model(self):
        generate = Mock()
        for s in [
            "请准备三张票，哦，不是两张票。",
            "请 disable 缓存，不对，enable 缓存。",
            "请保留文件，不对，删除文件。",
            "他说“我们在东门见，不对，在西门见”。",
            "先等我。我们在东门见，不对，在西门见。",
            "我不要在东门见，不对，在西门见。",
            "操作不对，需要重新做。",
            "我想订周二的车票，说错了，是周三的车票。",
        ]:
            self.assertEqual(restricted(s, generate), (s, "skipped"))
        generate.assert_not_called()
