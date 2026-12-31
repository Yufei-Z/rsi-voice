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
    def test_stops_and_literal_marks(self):
        for text, expected in [
            ("周五。", "周五）"),
            ("周五", "周五）"),
            ("周五。请提前确认。", "周五。请提前确认）"),
            ("也许吧……", "也许吧……）"),
            ("也许吧...", "也许吧...）"),
            ("延期？", "延期？）"),
            ("好！", "好！）"),
            ("右侧是3.14", "右侧是3.14）"),
            ("Status OK.", "Status OK）"),
            ("U.S.", "U.S.）"),
            ("说明（分两步）。", "说明（分两步））"),
            ("说明（分两步）", "说明（分两步））"),
            ("完成）", "完成）"),
            ("完成）。", "完成）"),
            ("完成。）", "完成）"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(
                    in_parentheses(text, "正文（", "", tail_known=True), expected
                )
                self.assertEqual(
                    in_parentheses(text, "正文（", "）。", tail_known=True),
                    expected[:-1],
                )

    def test_decline_ambiguous_or_unreadable_boundaries(self):
        for text, left, right, known in [
            ("新词。", "", "）", True),
            ("新词。", "上文（原文）", "）", True),
            ("新词。", "甲（", "", False),
            ("新词。", "甲（", "，后面", False),
            ("新词。", "甲（", "还在句中", True),
            ("新词。", "甲（", ".pdf", True),
            ("新词。", "甲（", ".1", True),
            ("插入（此处。", "甲（", "", True),
            ("插入）此处。", "甲（", "", True),
            ("保留（成对)。", "甲（", "", True),
            ("两行。\n例子。", "甲（", "", True),
            ("。", "甲（", "", True),
            ("", "甲（", "", True),
        ]:
            with self.subTest(text=text, left=left, right=right):
                self.assertIsNone(in_parentheses(text, left, right, tail_known=known))

    def test_existing_closer_or_nested_brackets(self):
        for left, right, known, expected in [
            ("甲（", "）", False, "新"),
            ("甲（", " )后文", True, "新"),
            ("甲（", "已有词（例）在后面）", True, "新"),
            ("甲（", "，后文（注）", True, "新）"),
            ("甲（括号（例）", "", True, "新）"),
            ("甲（另加(", " ", True, "新)"),
            ("甲（", "\n下一行", False, "新）"),
        ]:
            self.assertEqual(
                in_parentheses("新。", left, right, tail_known=known), expected
            )

    def test_endings_are_reversible_without_any_surrounding_text(self):
        for original, inserted in [
            ("好。", "好）"),
            ("好。", "好)"),
            ("好", "好）"),
            ("好。", "好"),
            ("好？", "好？）"),
            ("好。", "好。"),
            ("好）。", "好"),
            ("好）", "好"),
            ("完成（初版）。", "完成（初版））"),
        ]:
            with self.subTest(original=original, inserted=inserted):
                meta = journal.insertion_metadata(original, inserted)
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
                log.write_text(json.dumps({"text": "测试。", "audio": key}) + "\n")
                for candidate in ("测试）", "测试)"):
                    self.assertEqual(
                        feedback.journal_text(key, feedback.digest(candidate)),
                        candidate,
                    )
