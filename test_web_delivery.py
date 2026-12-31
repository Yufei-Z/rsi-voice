"""Delivery tests use a private pasteboard, never the user's system clipboard."""
import unittest
from unittest.mock import patch

import AppKit as A
import delivery
from clipboard import TemporaryClipboard
from delivery import Paste, Target


class ClipboardTests(unittest.TestCase):
    def setUp(self):
        self.board = A.NSPasteboard.pasteboardWithUniqueName()
        self.addCleanup(self.board.releaseGlobally)
        self.board.clearContents()

    def write(self, value):
        self.board.clearContents()
        self.assertTrue(self.board.setString_forType_(value,A.NSPasteboardTypeString))

    def text(self):
        return self.board.stringForType_(A.NSPasteboardTypeString)

    def test_multiformat_round_trip(self):
        items = []
        for text in ["原有内容","another entry"]:
            item = A.NSPasteboardItem.alloc().init()
            item.setString_forType_(text,A.NSPasteboardTypeString)
            item.setString_forType_("<b>"+text+"</b>",A.NSPasteboardTypeHTML)
            binary = A.NSData.dataWithBytes_length_(b"\0\x01\x02",3)
            item.setData_forType_(binary,"com.test.binary")
            items.append(item)
        self.assertTrue(self.board.writeObjects_(items))
        def contents():
            return [{t:bytes(i.dataForType_(t)) for t in i.types()} for i in self.board.pasteboardItems()]
        original = contents()
        temp = TemporaryClipboard(self.board)
        self.assertTrue(temp.snapshot())
        self.assertTrue(temp.write("听写"))
        self.assertEqual(self.text(),"听写")
        temp.restore()
        self.assertEqual(contents(),original)
        self.assertFalse(temp.saved)

    def test_do_not_overwrite_new_copy(self):
        self.write("A")
        temp = TemporaryClipboard(self.board)
        self.assertTrue(temp.snapshot())
        self.assertTrue(temp.write("B"))
        self.write("C")
        temp.restore()
        self.assertEqual(self.text(),"C")

    def test_do_not_steal_before_write(self):
        self.write("A")
        temp = TemporaryClipboard(self.board)
        self.assertTrue(temp.snapshot())
        self.write("new")
        self.assertFalse(temp.write("B"))
        temp.restore()
        self.assertEqual(self.text(),"new")

    def test_sensitive_or_promised_data(self):
        for kind in ("org.nspasteboard.ConcealedType","com.apple.filepromise"):
            self.board.clearContents()
            self.board.setString_forType_("secret",kind)
            self.assertFalse(TemporaryClipboard(self.board).snapshot())
            self.assertEqual(self.board.stringForType_(kind),"secret")

    def test_empty(self):
        temp = TemporaryClipboard(self.board)
        self.assertTrue(temp.snapshot())
        self.assertTrue(temp.write("B"))
        temp.restore()
        self.assertFalse(self.board.pasteboardItems())

    def test_paste_success_timeout_and_exception(self):
        target = Target(2,"window","field","title","AXTextArea")
        with patch.object(delivery.Q,"CGEventSourceFlagsState",return_value=0), \
             patch.object(Target,"capture",return_value=target), \
             patch.object(delivery,"TemporaryClipboard",side_effect=lambda:TemporaryClipboard(self.board)), \
             patch.object(delivery.Q,"CGEventPostToPid") as post, \
             patch.object(delivery,"attr",return_value="左右") as read:
            self.write("原来复制的东西")
            p = Paste(target,"听写")
            self.assertIsNone(p.poll())
            self.assertEqual(self.text(),"听写")
            read.return_value="左听写右"
            self.assertEqual(p.poll(),"已输入")
            self.assertEqual(self.text(),"原来复制的东西")
            p = Paste(target,"未确认")
            self.assertIsNone(p.poll())
            p.sent -= 2
            self.assertIn("未能核实",p.poll())
            self.assertEqual(self.text(),"原来复制的东西")
            post.side_effect = RuntimeError("test failure")
            with self.assertRaises(RuntimeError):
                Paste(target,"失败").poll()
            self.assertEqual(self.text(),"原来复制的东西")


class WebFocusTests(unittest.TestCase):
    def test_web_caret_follows_until_stop_only(self):
        a=Target(2,"window","subject","page","AXTextField",False,("doc",12))
        b=Target(2,"window","body","new title","AXTextArea",False,("doc",12))
        self.assertIs(a.at_stop(b),b)
        self.assertFalse(a.matches(b))
        self.assertTrue(b.matches(Target(**{**vars(b),"title":"草稿"})))
        for change in ({"document":("doc",13)},{"window":"other"},{"panel":True},{"pid":3}):
            other=Target(**{**vars(b),**change})
            self.assertIs(a.at_stop(other),a)
            self.assertFalse(b.matches(other))

    def test_ordinary_paragraph_has_selection_but_is_not_an_editor(self):
        attrs={"Role":"AXGroup","SelectedTextRange":object()}
        with patch.object(delivery,"attr",side_effect=lambda e,k:attrs.get(k)), \
             patch.object(delivery.AX,"AXUIElementIsAttributeSettable",return_value=(0,False)):
            self.assertIsNone(delivery.editor("paragraph"))

    def test_web_editable_ancestor(self):
        lookup={("span","EditableAncestor"):"editor",("editor","Role"):"AXTextArea"}
        with patch.object(delivery,"attr",side_effect=lambda e,k:lookup.get((e,k))):
            self.assertEqual(delivery.editor("span"),"editor")
            lookup["editor","Subrole"]="AXSecureTextField"
            self.assertIsNone(delivery.editor("span"))
