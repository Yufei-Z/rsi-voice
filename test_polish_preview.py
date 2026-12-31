import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import polish_preview as preview


class ReviewTests(unittest.TestCase):
    def test_risks_and_formatting(self):
        self.assertEqual(preview.warnings("请看第 2 页。", "请看第2页"), [])
        self.assertEqual(
            preview.warnings("请 disable 自动更新", "请 enable 自动更新"),
            ["开关或方向"],
        )
        self.assertIn("时间", preview.warnings("周五下午发布", "周五发布"))
        self.assertIn("数字", preview.warnings("新的编号是 1325", "新的编号是 1250"))
        self.assertIn("否定词", preview.warnings("请不要删掉", "请删掉"))
        self.assertIn(
            "大段删减", preview.warnings("先检查这个数字，再决定要不要提交。", "提交。")
        )

    def test_diff_keeps_whole_words_and_utf16_offsets(self):
        self.assertEqual(
            preview.differences("🍎 disable 1325", "🍎 enable 1250"),
            ([(3, 7), (11, 4)], [(3, 6), (10, 4)]),
        )
        self.assertEqual(preview.differences("明天", "明天。"), ([], [(2, 1)]))
        self.assertEqual(preview.differences("明天。", "明天"), ([(2, 1)], []))

    def test_unit_sign_and_term_changes_are_visible(self):
        for a, b in (
            ("买三张票", "买两张票"),
            ("温度是−5度", "温度是5度"),
            ("调至负三", "调至三"),
            ("长度是10米", "长度是10厘米"),
        ):
            self.assertIn("数字", preview.warnings(a, b))
        self.assertIn("英文词", preview.warnings("用 Skill 配置", "用 Scale 配置"))
        self.assertEqual(preview.warnings("用 SSD，留 ３ GB", "用SSD，留3GB。"), [])

    @patch.object(preview, "Engine")
    def test_cancel_after_one_chunk_or_exception_releases_engine(self, factory):
        stop = threading.Event()
        engine = factory.return_value

        def cancel(**kwargs):
            stop.set()
            self.assertEqual(set(kwargs), {"model", "text"})
            return "片段"

        engine.request.side_effect = cancel
        self.assertEqual(preview.propose("春天到了。" * 130, stop), "")
        engine.request.assert_called_once()
        engine.close.assert_called_once()
        stop.clear()
        engine.request.side_effect = RuntimeError
        with self.assertRaises(RuntimeError):
            preview.propose("测试", stop)
        self.assertEqual(engine.close.call_count, 2)

    @patch.object(preview, "Engine")
    def test_no_partial_result(self, factory):
        factory.return_value.request.side_effect = ["第一段", ""]
        self.assertEqual(preview.propose("测试。" * 150, threading.Event()), "")
        factory.return_value.close.assert_called_once()

    @patch.object(preview, "present")
    @patch("delivery.copy_text")
    def test_cancel_stale_job_and_only_copy_on_request(self, copy, present):
        draft = preview.Preview.alloc().init()
        draft.source = "预计下午到"
        draft.candidate = ""
        draft.path = "entry"
        draft.owner = SimpleNamespace(
            last=draft.source, last_path="entry", stream=None, manual=None, pending=0
        )
        draft.note, draft.copy_button, draft.left, draft.right = (
            Mock(),
            Mock(),
            Mock(),
            Mock(),
        )
        draft.job = threading.Event()
        draft.finish(threading.Event(), "无效")
        present.assert_not_called()
        draft.finish(draft.job, "预计到")
        self.assertEqual(draft.candidate, "预计到")
        copy.assert_not_called()
        draft.owner.pending = 1
        draft.copyDraft_(None)
        draft.owner.pending = 0
        draft.owner.last_path = "another"
        draft.copyDraft_(None)
        copy.assert_not_called()
        draft.owner.last_path = draft.path
        draft.copyDraft_(None)
        copy.assert_called_once_with("预计到")
        self.assertEqual(draft.owner.last, "预计下午到")
        job = draft.job
        draft.windowWillClose_(None)
        draft.finish(job, "延迟结果")
        draft.copyDraft_(None)
        self.assertTrue(job.is_set())
        self.assertEqual((draft.source, draft.candidate), ("", ""))
        copy.assert_called_once()
