import unittest
from unittest.mock import patch

import delivery
from delivery import Paste, Target
from layout import basic, restore, sentences


class Formatting(unittest.TestCase):
    def test_list(self):
        expected = "今天有三件事：\n第一，检查麦克风。\n第二，测试输入框。\n第三，整理会议记录。"
        for raw in ("今天有三件事：第一，检查麦克风；第二，测试输入框；第三，整理会议记录。",
                    "今天有三件事第一检查麦克风第二测试输入框第三整理会议记录", expected):
            self.assertEqual(sentences(basic(raw)), expected)

    def test_ordinals(self):
        for text in ("第一季度和第二季度", "我的第一台电脑和第二台电脑", "第一点五和第二点五"):
            self.assertEqual(basic(text), text)

    def test_no_rewrite(self):
        raw = "版本3.5请不要发送会议记录等我确认"
        self.assertEqual(restore(raw, "版本3.5，请发送会议记录，等我确认。").replace("，", "").rstrip("。"), raw)


class Delivery(unittest.TestCase):
    def setUp(self):
        self.target = Target(7, "window", "field", "chat", "AXTextArea")
        self.paste = Paste(self.target, "测试。")

    def test_missing(self):
        self.assertIn("未找到", Paste(None, "测试").poll())

    @patch.object(delivery, "copy_text")
    @patch.object(delivery.Q, "CGEventSourceFlagsState", return_value=0)
    def test_focus_changed(self, flags, copy):
        for change in ({"title": "other"}, {"pid": 8}, {"field": "other"}, {"window": "other"}):
            target = Target(**{**vars(self.target), **change})
            with patch.object(Target, "capture", return_value=target):
                self.assertIsNone(self.paste.poll())
        self.paste.start -= 2
        self.assertIn("焦点", self.paste.poll())
        copy.assert_not_called()

    @patch.object(delivery, "copy_text")
    @patch.object(delivery.Q, "CGEventSourceFlagsState", return_value=delivery.Q.kCGEventFlagMaskCommand)
    def test_wait_for_release(self, flags, copy):
        self.assertIsNone(self.paste.poll())
        copy.assert_not_called()

    @patch.object(delivery, "attr", return_value="旧文字")
    def test_do_not_resend(self, attr):
        self.paste.before = "旧文字"
        self.paste.sent = self.paste.start - 1
        self.assertIn("未能核实", self.paste.poll())

    @patch.object(delivery, "attr", return_value="旧文字\n测试。")
    def test_readback(self, attr):
        self.paste.before = "旧文字"
        self.paste.sent = self.paste.start
        self.assertEqual("已输入", self.paste.poll())


class Storage(unittest.TestCase):
    def test_retention(self):
        from tempfile import TemporaryDirectory
        from datetime import datetime, timedelta
        from pathlib import Path
        import journal
        today = datetime(2026, 12, 20, 13)
        with TemporaryDirectory() as tmp, patch.object(journal, "AUDIO", Path(tmp)):
            paths = [journal.save_audio(today-timedelta(days=d), bytes(320)) for d in (0,1,31)]
            (paths[0].parent/"other.wav").write_bytes(bytes(320))
            self.assertEqual(journal.recent_audio(),paths)
            self.assertEqual(list(journal.cleanup_candidates(paths,today)),paths[-1:])
            self.assertEqual(list(journal.cleanup_candidates(paths,today,byte_limit=400)),paths[1:])
            self.assertEqual(list(journal.cleanup_candidates(paths,today,protected=paths)),[])

    def test_retention_disabled(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import menu
        with TemporaryDirectory() as tmp, patch.object(menu, "RETENTION", Path(tmp)/"off"), patch.object(menu,"recordings") as files:
            menu.maintain_audio()
            files.assert_not_called()


if __name__ == "__main__":
    unittest.main()
