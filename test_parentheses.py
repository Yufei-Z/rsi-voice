"""Synthetic text only. No global clipboard, microphone or desktop interaction."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import feedback
import journal
from parentheses import in_parentheses


class ParenthesisRules(unittest.TestCase):
    def test_only_remove_a_stop_without_adding_or_swallowing_any_bracket(self):
        for text, expected in [
            ("周五。", "周五"),
            ("周五", "周五"),
            ("周五。请提前确认。", "周五。请提前确认"),
            ("也许吧……", "也许吧……"),
            ("也许吧...", "也许吧..."),
            ("延期？", "延期？"),
            ("好！", "好！"),
            ("右侧是3.14", "右侧是3.14"),
            ("Status OK.", "Status OK"),
            ("U.S.", "U.S."),
            ("说明（分两步）。", "说明（分两步）"),
            ("完成）", "完成）"),
            ("完成）。", "完成）。"),
            ("完成），下一项。", "完成），下一项。"),
            ("两行。\n例子。", "两行。\n例子。"),
            ("。", "。"),
        ]:
            for left in ("正文（", "补充( ", "甲（括号（例）", "甲（另加("):
                for right in ("", "）。", "），后文", "下一句话", " )", "后文（示例）"):
                    with self.subTest(text=text, left=left, right=right):
                        self.assertEqual(in_parentheses(text, left, right), expected)

    def test_outside_or_ambiguous(self):
        for left in ("正文", "甲（说明）", "甲（\n下一行", "上文（原文）"):
            self.assertIsNone(in_parentheses("正文。", left, "）"))
        self.assertIsNone(in_parentheses("正文。", "甲（", "", tail_known=False))
        for text in ("插入（此处。", "插入）此处。", "保留（成对)。"):
            self.assertEqual(in_parentheses(text, "甲（", ""), text)

    def test_auto_and_model_rewrites_respect_the_caret(self):
        from unittest.mock import Mock

        from layout import AUTO, QWEN, format_text, messages

        engine = Mock()
        original = "记得带上雨伞。"
        self.assertEqual(
            format_text(original, AUTO, engine, "备注（", following="后文"),
            "记得带上雨伞",
        )
        engine.request.assert_not_called()
        # Even a model trying to close the bracket cannot append it.
        engine.request.return_value = "记得带上雨伞）。"
        self.assertEqual(
            format_text(original, QWEN, engine, "备注（", following="）。"),
            "记得带上雨伞",
        )
        self.assertIn("不要补写圆括号", messages(original, "备注（")[0]["content"])
        self.assertNotIn(
            "不要补写圆括号", messages(original, "注（已好）")[0]["content"]
        )
        self.assertEqual(
            format_text(original, AUTO, engine, "备注（", defer_boundary=True), original
        )
        self.assertEqual(format_text(original, AUTO, engine, "备注（已好）"), original)

    def test_handwritten_brackets_are_formatting(self):
        from edit_intent import FORMAT, classify_edit
        from learning import stage

        self.assertEqual(stage("备注。", "备注。", "备注）"), "标点与格式")
        self.assertEqual(stage("备注", "备注", "备注）。"), "标点与格式")
        self.assertEqual(classify_edit("备注。", (2, 3, "）"), None), FORMAT)
        self.assertEqual(stage("备注。", "备注。", "他处）"), "识别原文")

    def test_endings_are_reversible_without_any_surrounding_text(self):
        for original, inserted in [
            ("好。", "好"),
            ("好", "好"),
            ("好？", "好？"),
            ("好。", "好。"),
            ("完成（初版）。", "完成（初版）"),
        ]:
            with self.subTest(original=original, inserted=inserted):
                meta = journal.insertion_metadata(original, inserted)
                self.assertNotIn("boundary_close", meta)
                self.assertEqual(
                    journal.standalone_text(dict(text=inserted, **meta)), original
                )
                self.assertNotIn("好", str(meta))
        self.assertFalse(journal.insertion_metadata("正文不能泄漏", "正文）"))
        self.assertEqual(
            journal.standalone_text(
                {"text": "好）", "boundary_close": True, "standalone_end": "不可采纳"}
            ),
            "好）",
        )

    def test_restart_and_feedback_after_repeating_in_different_positions(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            key = "录音/2026-01-01/010203-123456.wav"
            path = root / key
            row = {
                "text": "测试）",
                "audio": key,
                "boundary_close": True,
                "standalone_end": "。",
            }
            log = root / "2026-01-01.jsonl"
            log.write_text(json.dumps(row) + "\n")
            with (
                patch.object(journal, "DIRECTORY", root),
                patch.object(feedback, "DIRECTORY", root),
            ):
                originals = {}
                self.assertEqual(
                    journal.recent_results([path], originals=originals)[path], "测试）"
                )
                self.assertEqual(originals[path], "测试。")
                self.assertEqual(feedback.journal_text(key), "测试）")
                for candidate in ("测试", "测试。", "测试）", "测试)"):
                    self.assertEqual(
                        feedback.journal_text(key, feedback.digest(candidate)),
                        candidate,
                    )
                with self.assertRaises(ValueError):
                    feedback.journal_text(key, feedback.digest("相邻内容测试）"))
                log.write_text(
                    json.dumps({"text": "测试", "standalone_end": "。", "audio": key})
                    + "\n"
                )
                self.assertEqual(
                    feedback.journal_text(key, feedback.digest("测试。")), "测试。"
                )
                with self.assertRaises(ValueError):
                    feedback.journal_text(key, feedback.digest("测试）"))
