"""Regression coverage for live decoding and focus recovery. No system clipboard use."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import delivery
from delivery import Target, recover_target
from streaming import FRAME, Stream, stitch


class PreviewPolicy(unittest.TestCase):
    def test_persistent_choice_and_legacy_state(self):
        import menu

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        whole, probe = root / "whole-only", root / "preview-once"
        with patch.object(menu, "WHOLE_ONLY", whole), patch.object(menu, "PREVIEW_ONCE", probe):
            self.assertEqual(menu.preview_policy(), "rolling")
            whole.touch()
            self.assertEqual(menu.preview_policy(), "whole")
            for mode in ("probe", "whole", "rolling", "probe", "rolling"):
                menu.save_preview_policy(mode)
                self.assertEqual(menu.preview_policy(), mode)
                self.assertEqual(whole.exists(), mode == "whole")
                self.assertEqual(probe.exists(), mode == "probe")
            with self.assertRaises(ValueError):
                menu.save_preview_policy("other")
            probe.symlink_to(root / "never-touch")
            with self.assertRaises(ValueError):
                menu.save_preview_policy("probe")
            self.assertFalse((root / "never-touch").exists())


class Segments(unittest.TestCase):
    def setUp(self):
        self.s = Stream(16000, 'asr', [])

    def add(self, count, value=1800):
        self.s.append_pcm(np.full(count*FRAME, value, dtype='<i2').tobytes())

    def test_single_probe_after_silence_never_seals_audio(self):
        for text in ("第一段", "", None):
            self.s = Stream(16000, "asr", [], mode="probe")
            self.add(115, 0)
            self.assertIsNone(self.s.next_preview())
            self.add(100)
            part = self.s.next_preview()
            self.assertIsNotNone(part)
            self.assertFalse(part.seal)
            self.s.accept(part, text)
            self.add(680)
            self.add(30, 0)
            self.add(145)
            self.add(20, 0)
            self.assertIsNone(self.s.next_preview())
            self.assertEqual(self.s.offset, 0)
            self.assertIsNone(self.s.finish(None))
            self.assertEqual(self.s.preview_text, text or "")

    def test_delayed_first_probe_and_whole_mode(self):
        for mode in ("probe", "whole"):
            self.s = Stream(16000, "asr", [], mode=mode)
            self.add(680)
            self.add(30, 0)
            self.add(145)
            self.add(20, 0)
            part = self.s.next_preview()
            if mode == "whole":
                self.assertIsNone(part)
            else:
                self.assertFalse(part.seal)
                self.s.accept(part, "预览")
                self.assertTrue(self.s.probed)
            self.assertEqual(self.s.offset, 0)
            self.assertIsNone(self.s.finish(None))
        with self.assertRaises(ValueError):
            Stream(16000, "asr", [], mode="other")

    def test_preview_is_replaced_not_appended(self):
        self.add(79)
        self.assertIsNone(self.s.next_preview())
        self.add(1)
        part = self.s.next_preview()
        self.assertFalse(part.seal)
        self.add(80)
        self.assertIsNone(self.s.next_preview())
        self.s.accept(part, '新闻')
        self.assertIsNone(self.s.next_preview())
        self.add(120)
        self.s.accept(self.s.next_preview(), '新问题')
        self.assertEqual('新问题', self.s.preview_text)
        self.assertIsNone(self.s.finish(None))

    def test_thinking_pause_does_not_commit(self):
        self.add(680)
        self.add(210, 0)
        part = self.s.next_preview()
        if part:
            self.assertFalse(part.seal)
            self.s.accept(part, "你可以。")
        self.assertEqual(self.s.offset, 0)
        self.add(95)
        self.assertIsNone(self.s.finish(None))

    def overlap(self):
        self.add(680)
        self.add(30, 0)
        self.add(145)
        self.add(20, 0)
        part = self.s.next_preview()
        self.assertTrue(part.seal)
        self.assertGreater(part.end - part.overlap_start, 90)
        self.s.accept(part, "周日打算绕着湖边骑车。")
        return part

    def test_right_context_replaces_artificial_stop(self):
        part = self.overlap()
        self.add(100)
        engine = Mock()
        engine.request.return_value = "绕着湖边骑车看花。"
        self.assertEqual(self.s.finish(engine), "周日打算绕着湖边骑车看花。")
        import base64
        tail = base64.b64decode(engine.request.call_args.kwargs['pcm'])
        self.assertEqual(tail, self.s.pcm[part.overlap_start*FRAME*2:])

    def test_ambiguous_or_conflicting_overlap_falls_back(self):
        self.overlap()
        engine = Mock()
        engine.request.return_value = "不一样的文字。"
        self.assertIsNone(self.s.finish(engine))
        for left, right in [("重复片段重复片段。","重复片段接着说。"), ("不确定", "确定一下"),
                            ("看到这个文件", "完全不同的文字")]:
            self.assertIsNone(stitch(left, right))

    def test_stitch_preserves_complete_sentences(self):
        self.assertEqual(stitch("先说第一件事。之后有时间。", "之后有时间的话再说。"),
                         "先说第一件事。之后有时间的话再说。")
        self.assertEqual(stitch("I think we need time.", "we need time to think."),
                         "I think we need time to think.")

    def test_late_result_is_never_inserted(self):
        self.add(320)
        self.add(23, 0)
        part = self.s.next_preview()
        self.s.closed = True
        self.s.accept(part, '迟到')
        self.assertEqual(self.s.preview_text, '')
        self.assertIsNone(self.s.finish(None))
        self.assertIsNone(self.s.next_preview())

    def test_silence_and_no_pause(self):
        self.add(400, 0)
        self.assertIsNone(self.s.next_preview())
        self.add(850)
        part = self.s.next_preview()
        self.assertFalse(part.seal)
        self.assertEqual(len(part.pcm), 3*16000*2)
        self.s.accept(part,'可见的尾部')
        self.assertIsNone(self.s.finish(None))

    def test_empty_sealed_result_does_not_discard_audio(self):
        self.add(680)
        self.add(30, 0)
        self.add(145)
        self.add(20, 0)
        part = self.s.next_preview()
        self.assertTrue(part.seal)
        self.s.accept(part, '')
        self.assertFalse(self.s.busy)
        self.assertEqual(self.s.offset, 0)

    def test_resampling_continuity(self):
        for rate in (44100, 48000):
            x = np.linspace(-.3, .3, 85731, dtype=np.float32)
            one = Stream(rate, 'a', [])
            multi = Stream(rate, 'a', [])
            one.feed(x)
            for chunk in np.array_split(x, 67):
                multi.feed(chunk)
            self.assertEqual(one.pcm, multi.pcm)
            self.assertEqual(one.levels, multi.levels)


class Focus(unittest.TestCase):
    @patch.object(delivery, 'recovery_anchor', return_value=(10, 42, None))
    def test_missing_initial_focus_only_recovers_same_window(self, anchor):
        t = Target(10, 'w', 'field', None, 'AXTextArea')
        self.assertIs(recover_target((10,42,None), t),t)
        self.assertIsNone(recover_target(None, t))
        self.assertIsNone(recover_target((10,41,None), t))
        self.assertIsNone(recover_target((10,42,25), t))
        anchor.return_value = (10,42,25)
        self.assertIsNone(recover_target((10,42,25), t))
        pop = Target(25, 'panel', 'field', None, 'AXTextArea', panel=True)
        self.assertIs(recover_target((10,42,25), pop),pop)

    @patch.object(delivery.A, 'NSRunningApplication')
    @patch.object(delivery.Q, 'CGWindowListCopyWindowInfo')
    def test_notification_center_does_not_hide_a_real_popup(self, windows, apps):
        bounds = {'Height':1000,'Width':1728}
        def win(pid):
            return {'kCGWindowOwnerPID':pid, 'kCGWindowLayer':delivery.Q.kCGStatusWindowLevel,
                    'kCGWindowBounds':bounds}
        def resolve(pid):
            app = Mock()
            app.bundleIdentifier.return_value = 'com.apple.notificationcenterui' if pid==8 else 'popup'
            return app
        apps.runningApplicationWithProcessIdentifier_.side_effect = resolve
        windows.return_value = [win(8)]
        self.assertEqual(delivery.panel_owner(), (None,None))
        windows.return_value.append(win(9))
        self.assertEqual(delivery.panel_owner(), (9,bounds))
