import unittest
from unittest.mock import patch
import delivery
from delivery import Paste, Target


class PanelFocusTests(unittest.TestCase):
    def setUp(self):
        self.host = 21
        self.popover = 42
        self.focus = {(0,"FocusedUIElement"):None, (0,"FocusedApplication"):None}
        for pid in (self.host, self.popover):
            self.focus[(pid,"FocusedUIElement")] = pid
            self.focus[(pid,"Window")] = pid
            self.focus[(pid,"Focused")] = True
            self.focus[(pid,"Role")] = "AXTextArea"
            self.focus[(pid,"Frontmost")] = True
        def stub(obj, key, **kwargs):
            mocked = patch.object(obj, key, **kwargs)
            self.addCleanup(mocked.stop)
            return mocked.start()
        stub(delivery.AX,"AXIsProcessTrusted",return_value=True)
        stub(delivery.AX,"AXUIElementCreateSystemWide",return_value=0)
        stub(delivery.AX,"AXUIElementSetMessagingTimeout")
        stub(delivery.A,"NSWorkspace").sharedWorkspace().frontmostApplication().processIdentifier.return_value=self.host
        stub(delivery,"app_root",side_effect=lambda pid:pid)
        stub(delivery,"owner",side_effect=lambda e:e)
        stub(delivery,"attr",side_effect=lambda e,k:self.focus.get((e,k)))
        self.visible = stub(delivery,"panel_owner",return_value=(self.popover,{}))
        self.bounds = stub(delivery,"same_bounds",return_value=True)
        stub(delivery.Q,"CGEventSourceFlagsState",return_value=0)
        self.keys = stub(delivery.Q,"CGEventPostToPid")
        self.clip = stub(delivery,"copy_text")
        self.supports = stub(delivery.AX,"AXUIElementIsAttributeSettable",return_value=(0,True))
        self.edit = stub(delivery.AX,"AXUIElementSetAttributeValue",return_value=0)

    def test_popup_over_active_editor(self):
        self.focus[(0,"FocusedUIElement")] = self.popover
        target = Target.capture()
        self.assertEqual(target.pid,self.popover)
        p = Paste(target,"一段听写")
        self.assertIsNone(p.poll())
        self.edit.assert_called_once_with(self.popover,"AXSelectedText","一段听写")
        self.focus[(self.popover,"Value")] = "一段听写"
        self.assertEqual(p.poll(),"已输入")
        self.keys.assert_not_called()
        self.clip.assert_not_called()

    def test_unavailable_system_query(self):
        self.assertEqual(Target.capture().pid,self.popover)
        self.bounds.return_value=False
        self.assertIsNone(Target.capture())

    def test_conflict_or_stale_window(self):
        self.focus[(0,"FocusedUIElement")] = self.host
        self.assertIsNone(Target.capture())
        self.visible.return_value = (None,None)
        self.assertEqual(Target.capture().pid,self.host)

    def test_switch_blocks_both_directions(self):
        dot = Target.capture()
        self.visible.return_value = (None,None)
        codex = Target.capture()
        self.assertIsNone(Paste(dot,"test").poll())
        self.visible.return_value = (self.popover,{})
        self.assertIsNone(Paste(codex,"test").poll())
        self.keys.assert_not_called()
        self.edit.assert_not_called()
        self.clip.assert_not_called()

    def test_popup_write_failure_never_posts_keys(self):
        self.edit.return_value = -25204
        self.assertIn("已保留",Paste(Target.capture(),"test").poll())
        self.supports.return_value = (0,False)
        self.assertIn("已保留",Paste(Target.capture(),"test").poll())
        self.keys.assert_not_called()

    def test_secure_popup(self):
        self.focus[(self.popover,"Subrole")]="AXSecureTextField"
        self.assertIsNone(Target.capture())

    def generic_system_focus(self):
        self.visible.return_value = (None, None)
        self.enterContext(patch.object(delivery, "owner", side_effect=lambda e: self.host if e else None))
        self.focus.update({
            (0, "FocusedUIElement"): "group",
            ("group", "Role"): "AXGroup",
            ("group", "Window"): "window",
            (self.host, "FocusedWindow"): "window",
            (self.host, "FocusedUIElement"): "input",
            ("input", "Role"): "AXTextArea",
            ("input", "Focused"): True,
            ("input", "Window"): "window",
            ("input", "Parent"): "group",
        })

    def test_focused_editor_inside_reported_group(self):
        self.generic_system_focus()
        initial = Target.capture(allow_web_context=True)
        self.assertEqual(initial.focus_source, "confirmed-descendant")
        self.assertEqual(initial.field, "input")
        self.assertTrue(initial.matches(Target.capture()))
        self.focus[0, "FocusedUIElement"] = "input"
        self.assertTrue(initial.matches(Target.capture()))
        self.keys.assert_not_called()
        self.clip.assert_not_called()

    def test_recovery_cannot_cross_a_window_or_use_a_stale_edit(self):
        self.generic_system_focus()
        for key, value in [
            (("input", "Window"), "other"),
            ((self.host, "FocusedWindow"), "other"),
            (("input", "Focused"), False),
            (("input", "Parent"), "other"),
            (("input", "Parent"), "input"),
            (("input", "Subrole"), "AXSecureTextField"),
            (("input", "ProtectedContent"), True),
            (("input", "Enabled"), False),
            (("group", "ProtectedContent"), True),
            (("input", "Role"), "AXButton"),
        ]:
            with self.subTest(key=key), patch.dict(self.focus, {key: value}):
                self.assertIsNone(Target.capture())
        self.keys.assert_not_called()
        self.clip.assert_not_called()

    def test_focused_editor_beats_conflicting_app_focus(self):
        self.generic_system_focus()
        self.focus["group", "Role"] = "AXTextField"
        self.focus["group", "Focused"] = True
        self.assertEqual(Target.capture().field, "group")

    def test_moving_focus_invalidates_secondary_lookup(self):
        self.generic_system_focus()
        sequence = iter(("input", "other"))
        def lookup(obj, key):
            if (obj, key) == (self.host, "FocusedUIElement"):
                return next(sequence)
            return self.focus.get((obj, key))
        with patch.object(delivery, "attr", side_effect=lookup):
            self.assertIsNone(Target.capture())

    def test_delayed_editor_from_cold_window(self):
        self.visible.return_value = (None,None)
        self.focus[(self.host,"FocusedUIElement")] = None
        self.focus[(self.host,"FocusedWindow")] = self.host
        initial = Target.capture(allow_web_context=True)
        self.assertEqual(initial.role, "waiting")
        self.assertIsNone(Target.capture())
        self.focus[(self.host,"FocusedUIElement")] = self.host
        ready = Target.capture()
        self.assertIs(initial.at_stop(ready),ready)
        self.assertIsNone(initial.at_stop(Target(self.host, "other", 12, None, "AXTextArea")))
        self.assertIsNone(initial.at_stop(Target(9, self.host, 12, None, "AXTextArea")))

    @patch.object(delivery, "front_window_id", return_value=87)
    def test_recovery_requires_original_native_window(self, window_id):
        self.visible.return_value = (None,None)
        self.focus[(self.host,"FocusedUIElement")] = None
        initial = Target.capture(allow_web_context=True)
        self.assertEqual(initial.window_id,87)
        self.focus[(self.host,"FocusedUIElement")] = self.host
        ready = Target.capture()
        self.assertIs(initial.at_stop(ready),ready)
        window_id.return_value = 94
        self.assertIsNone(initial.at_stop(ready))

    def test_secure_input_is_not_pending(self):
        self.visible.return_value = (None,None)
        self.focus[(self.host,"Subrole")] = "AXSecureTextField"
        self.assertIsNone(Target.capture(allow_web_context=True))

    def wechat(self):
        self.visible.return_value = (None, None)
        app = delivery.A.NSWorkspace.sharedWorkspace().frontmostApplication()
        app.bundleIdentifier.return_value = "com.tencent.xinWeChat"
        self.focus[(self.host, "FocusedUIElement")] = None
        self.focus[(self.host, "FocusedWindow")] = "main"
        self.focus[("main", "Title")] = "微信"
        window = patch.object(delivery, "wechat_window_id", return_value=87)
        stamp = patch.object(delivery, "interaction_stamp", return_value=(1, 2, 3, 4))
        self.addCleanup(window.stop)
        self.addCleanup(stamp.stop)
        return window.start(), stamp.start()

    @patch.object(delivery.AX, "AXUIElementPerformAction", return_value=0)
    @patch.object(delivery, "TemporaryClipboard")
    @patch.object(delivery, "wechat_paste_item", return_value="paste")
    def test_wechat_uses_one_menu_action_and_restores(self, menu, clip, press):
        self.wechat()
        target = Target.capture(allow_web_context=True)
        self.assertTrue(target.has_destination)
        job = Paste(target.at_stop(Target.capture()), "微信输入测试")
        self.assertIsNone(job.poll())
        clip.return_value.write.assert_called_once_with("微信输入测试")
        clip.return_value.restore.assert_not_called()
        job.sent -= .6
        self.assertEqual(job.poll(), delivery.WECHAT_PASTE)
        press.assert_called_once_with("paste", "AXPress")
        self.keys.assert_not_called()
        clip.return_value.restore.assert_called_once()

    @patch.object(delivery.AX, "AXUIElementPerformAction")
    @patch.object(delivery, "TemporaryClipboard")
    def test_wechat_rechecks_before_pasting(self, clip, press):
        window, stamp = self.wechat()
        target = Target.capture()
        window.return_value = 92
        self.assertIsNone(target.at_stop(Target.capture()))
        window.return_value = 87
        self.focus[("main", "Title")] = "other"
        self.assertFalse(target.matches(Target.capture()))
        self.focus[("main", "Title")] = "微信"
        job = Paste(target, "test")
        stamp.return_value = (2, 2, 3, 4)
        self.assertIsNone(target.at_stop(Target.capture()))
        self.assertIsNone(job.poll())
        clip.assert_not_called()
        stamp.return_value = (1, 2, 3, 4)
        def change_focus(root):
            stamp.return_value = (1, 2, 3, 5)
            return "paste"
        with patch.object(delivery, "wechat_paste_item", side_effect=change_focus):
            self.assertIn("已保留", job.poll())
        clip.return_value.restore.assert_called_once()
        press.assert_not_called()
        self.keys.assert_not_called()

    @patch.object(delivery, "TemporaryClipboard")
    @patch.object(delivery, "wechat_paste_item", return_value=None)
    def test_wechat_requires_enabled_paste_and_valid_window(self, menu, clip):
        window, _ = self.wechat()
        job = Paste(Target.capture(), "test")
        self.assertIn("已保留", job.poll())
        clip.return_value.restore.assert_called_once()
        self.keys.assert_not_called()
        window.return_value = None
        self.assertIsNone(Target.capture(allow_web_context=True))

    @patch.object(delivery.AX, "AXUIElementPerformAction", return_value=0)
    def test_wechat_menu_with_initially_empty_pasteboard(self, press):
        self.wechat()
        board = delivery.A.NSPasteboard.pasteboardWithUniqueName()
        self.addCleanup(board.releaseGlobally)
        temp = delivery.TemporaryClipboard(board)
        self.assertFalse(board.types())
        def menu(root):
            if board.stringForType_(delivery.A.NSPasteboardTypeString) == "测试":
                return "paste"
        with patch.object(delivery, "TemporaryClipboard", return_value=temp), \
                patch.object(delivery, "wechat_paste_item", side_effect=menu):
            job = Paste(Target.capture(), "测试")
            self.assertIsNone(job.poll())
            press.assert_called_once_with("paste", "AXPress")
            job.sent -= .6
            self.assertEqual(job.poll(), delivery.WECHAT_PASTE)
            self.assertFalse(board.types())
