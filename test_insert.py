"""Regression cases for both sides of the caret and numeric dictation."""

import json
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import ApplicationServices as AX

import editor_context
from delivery import Paste, Target, at_boundary, insertion_bounds
from layout import AUTO, OFF, QWEN, format_text, messages
from numerals import _integer, normalize_numbers
from revisions import Insertion
from voice import QASR, Job


class Numerals(unittest.TestCase):
    def test_identifiers_and_cardinals(self):
        for raw, want in [
            ("一四六七。", "1467"),
            ("1467.", "1467"),
            ("1四六7。", "1467"),
            ("1千四百6十七。", "1467"),
            ("百分之32.5。", "32.5%"),
            ("百分之0.05", "0.05%"),
            ("增长百分之0.5。", "增长0.5%。"),
            ("先写一千四百六十七再确认。", "先写1467再确认。"),
            ("编号是一，四，六，七。", "编号是1467。"),
            ("柜号零二，七四。", "柜号0274。"),
            ("一千四百六十七啊", "1467啊"),
            ("幺四六七", "1467"),
            ("一千四百六十七。", "1467"),
            ("零〇五幺。", "0051"),
            ("编号是六七。", "编号是67。"),
            ("一百零八", "108"),
            ("一千零五十", "1050"),
            ("租金为两千零六十元。", "租金为2060元。"),
            ("二零二八年六月十二日", "2028年6月12日"),
            ("五月二日", "5月2日"),
            ("百分之三十二点五。", "32.5%"),
            ("提升百分之零点零五。", "提升0.05%。"),
            ("版本三点一四。", "版本3.14。"),
            ("五十万元", "50万元"),
            ("耗时零点五秒", "耗时0.5秒"),
            ("增长一点七倍", "增长1.7倍"),
            ("套餐有一百零二份，剩下三十份。", "套餐有102份，剩下30份。"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_numbers(raw), want)
                self.assertEqual(normalize_numbers(want), want)
        self.assertEqual(normalize_numbers("零三。", prefix="房号："), "03")
        self.assertEqual(
            normalize_numbers("字面值是“零三六七”。"), "字面值是“零三六七”。"
        )

    def test_ambiguous_cases_preserve_text(self):
        for value in [
            "周一一起出发。",
            "盯紧第一点和第二点。",
            "今天是星期三。",
            "请等一两分钟。",
            "有三四个人。",
            "第一季度和第二季度",
            "一步一步",
            "五一假期",
            "一二三四年级",
            "一千四百67。",
            "百分之五十万",
            "百分之1,200.5。",
            "API 3.5.2 与 3.6",
            "1050.25ms",
            "请把编号一个一个报给我。",
            "一二三等奖",
            "三个选项，一，四，七。",
            "编号是“零，七，四”。",
            "百分之二点五个百分点",
            "二百五",
            "增加三分之一",
            "一万二",
            "一千五",
            "一心一意",
            "一点一点地来",
            "我得分一定很高。",
            "今天上午十点二十五分开始。",
            "今晚二十三点三十开播。",
            "一点一刻",
            "三点半",
            "晚上八点五十多",
            "增长百分之百。",
            "双十一",
            "《一九八四》",
            "用汉字一四六七",
            "链接 https://test.example/一二三四",
            "版本 1.2.5",
            "保留 `一千四百六十七`",
            "一百二说明不了什么。",
            "周二下午",
            "一五一十地告诉我。",
        ]:
            with self.subTest(value=value):
                self.assertEqual(normalize_numbers(value), value)

    def test_every_canonical_cardinal_under_ten_thousand(self):
        def spelling(n):
            words = ""
            gap = False
            for d, u in [(1000, "千"), (100, "百"), (10, "十"), (1, "")]:
                k = (n // d) % 10
                if k:
                    if gap:
                        words += "零"
                    if not (d == 10 and k == 1 and not words):
                        words += "零一二三四五六七八九"[k]
                    words += u
                    gap = False
                elif words:
                    gap = True
            return words or "零"

        for n in range(10000):
            self.assertEqual(_integer(spelling(n)), str(n), spelling(n))
            self.assertEqual(normalize_numbers(spelling(n) + "。"), str(n))
            code = f"{n:04d}"
            spoken = "".join("零一二三四五六七八九"[int(c)] for c in code)
            self.assertEqual(normalize_numbers(spoken + "。"), code)
            self.assertEqual(normalize_numbers(code), code)

    def test_disable_independently(self):
        engine = Mock()
        for mode in (AUTO, OFF):
            self.assertEqual(format_text("零一三七。", mode, engine), "0137")
            self.assertEqual(
                format_text("零一三七。", mode, engine, numbers=False), "零一三七。"
            )
        engine.request.assert_not_called()


class BothSides(unittest.TestCase):
    def setUp(self):
        self.t = Target(1, "window", "field", "page", "AXTextArea")
        self.values = {}
        self.enterContext(patch.object(Target, "capture", return_value=self.t))
        self.enterContext(
            patch.object(editor_context, "interaction_stamp", return_value=(1,))
        )
        self.enterContext(
            patch.object(
                editor_context, "attr", side_effect=lambda f, k: self.values.get(k)
            )
        )
        self.query = self.enterContext(
            patch.object(
                AX,
                "AXUIElementCopyParameterizedAttributeValue",
                side_effect=self.range_query,
            )
        )

    def fill(self, left, middle, right):
        def size(s):
            return len(s.encode("utf-16-le")) // 2

        text = left + middle + right
        self.values.update(
            SelectedTextRange=AX.AXValueCreate(
                AX.kAXValueCFRangeType, (size(left), size(middle))
            ),
            NumberOfCharacters=size(text),
            Value=text,
        )

    def range_query(self, field, name, span, _):
        start, count = AX.AXValueGetValue(span, AX.kAXValueCFRangeType, None)[1]
        return 0, self.values["Value"].encode("utf-16-le")[
            2 * start : 2 * (start + count)
        ].decode("utf-16-le", "surrogatepass")

    def read(self):
        return editor_context.snapshot(self.t, both=True).result(timeout=1)

    def test_empty_prefix_and_selection(self):
        self.fill("", "替换🚲", "。后面有 PyTorch。")
        found = self.read()
        self.assertEqual((found.before, found.after), ("", "。后面有 PyTorch。"))
        self.assertNotIn("PyTorch", repr(found))
        self.assertEqual(self.query.call_count, 1)

    def test_missing_document_size_uses_bounded_ranges(self):
        self.fill("开头", "🚲", "。后面的项目是 PyTorch。")
        self.values.pop("NumberOfCharacters", None)
        ctx = self.read()
        self.assertEqual(ctx.after, "。后面的项目是 PyTorch。")
        self.assertEqual(ctx.before, "开头")
        self.assertLessEqual(self.query.call_count, 5)
        self.assertEqual(
            editor_context._unknown_tail("field", 4, time.monotonic() - 1), ""
        )
        self.query.side_effect = lambda *_: (
            AX.kAXErrorParameterizedAttributeUnsupported,
            None,
        )
        self.assertFalse(self.read())

    def test_surrogates_and_bounds(self):
        self.fill("📚" * 161, "隐藏的词", "😉" * 162)
        found = self.read()
        self.assertEqual(found.before, "📚" * 160)
        self.assertEqual(found.after, "😉" * 160)
        self.assertIsNone(editor_context.from_value("A🚲B", (2, 0)))
        self.assertIsNone(insertion_bounds("A🚲B", (2, 0)))
        self.assertEqual(insertion_bounds("A🚲B", (1, 2)), (1, 2))

    def test_fallback_and_secure(self):
        self.fill("左边", "选区", "右边")
        self.query.side_effect = lambda *_: (-25205, None)
        self.assertEqual(self.read(), editor_context.Surroundings("左边", "右边"))
        self.values.update(NumberOfCharacters=8200)
        self.assertFalse(self.read())
        self.values.update(ProtectedContent=True)
        self.query.reset_mock()
        self.assertFalse(self.read())
        self.query.assert_not_called()

    def test_parentheses_are_checked_on_the_live_selection(self):
        for left, old, right, spoken, expected in [
            ("备注（", "", "", "下午见。", "下午见）"),
            ("备注（", "", "）。", "下午见。", "下午见"),
            ("备注（", "", "，然后回家。", "下午见。", "下午见）"),
            ("备注（", "", "，之后再议）", "下午见。", "下午见"),
            ("🚲备注（", "旧🐿️", "）完", "下周五。", "下周五"),
            ("🚲备注（", "旧🐿️", "", "下周五。", "下周五）"),
            ("备注(", "", "", "大约3.14。", "大约3.14)"),
            ("备注( ", "", " )", "大约3.14。", "大约3.14"),
            ("这里（例如", "", "", "橙子。", "橙子）"),
            ("问题（", "", "", "有空吗？", "有空吗？）"),
            ("问题（", "", "）", "有空吗？", "有空吗？"),
            ("问题（", "", "", "可以！", "可以！）"),
            ("原来（到此）", "", "", "新句。", "新句。"),
            ("没括号", "", "。", "新句。", "新句"),
            ("原来", "（选中）", "", "替换。", "替换。"),
            ("只保留（", "", "\n下一行", "第一行。", "第一行）"),
            ("没有跨行（\n", "", "", "新句。", "新句。"),
            ("补充（", "", "右边还有正文", "不确定。", "不确定。"),
        ]:
            with self.subTest(left=left, old=old, right=right, spoken=spoken):
                self.fill(left, old, right)
                p = Paste(self.t, spoken)
                with patch(
                    "delivery.attr", side_effect=lambda f, k: self.values.get(k)
                ):
                    p._prepare()
                self.assertEqual(p.text, expected)
                self.assertEqual(p.original, spoken)
                self.assertEqual(p.bounds, (len(left), len(left) + len(old)))
                self.assertEqual(p.before, left + old + right)

    def test_fresh_caret_not_stale_or_disabled_context(self):
        p = Paste(self.t, "补充。")
        with patch("delivery.attr", side_effect=lambda f, k: self.values.get(k)):
            self.fill("🚲（", "", "")
            p._prepare()
            self.assertEqual(p.text, "补充）")
            self.fill("新位置", "", "")
            p._prepare()
            self.assertEqual(p.text, "补充。")
            self.fill("（", "", "）")
            p._prepare()
            self.assertEqual(p.text, "补充")
            for options in ({"smart_end": False}, {"parentheses": False}):
                disabled = Paste(self.t, "补充。", **options)
                disabled._prepare()
                self.assertEqual(disabled.text, "补充。")
            self.fill("（", "", "。")
            disabled = Paste(self.t, "补充。", parentheses=False)
            disabled._prepare()
            self.assertEqual(disabled.text, "补充")
            self.values.update(ProtectedContent=True)
            with self.assertRaises(PermissionError):
                p._prepare()

    def test_range_only_editor_must_prove_the_end(self):
        p = Paste(self.t, "备注。")
        self.fill("🚲描述（", "", "")
        with patch("delivery.attr", return_value=None):
            p._prepare()
            self.assertEqual(p.text, "备注）")
            self.values.pop("NumberOfCharacters")
            p._prepare()
            self.assertEqual(p.text, "备注。")
            self.fill("🚲描述（", "", "）")
            self.values.pop("NumberOfCharacters")
            p._prepare()
            self.assertEqual(p.text, "备注")
            self.fill("🚲描述（", "", "还没写完）")
            self.query.side_effect = lambda *_: (-25205, None)
            p._prepare()
            self.assertEqual(p.text, "备注。")
            with patch.object(
                editor_context, "_selection", side_effect=[(3, 0), (5, 0)]
            ):
                self.assertFalse(editor_context.at_delivery(self.t.field, None)[1])

    def test_placeholder_value_uses_validated_ranges_without_feedback_anchor(self):
        p = Paste(self.t, "快到了。")
        self.fill("🚲备注（", "旧字", "")
        with patch("delivery.attr", return_value=""):
            p._prepare()
            self.assertEqual(p.text, "快到了）")
            self.assertIsNone(p.bounds)
            self.fill("🚲备注（", "", "）")
            p._prepare()
            self.assertEqual(p.text, "快到了")
            self.assertIsNone(p.bounds)
            self.query.side_effect = lambda *_: (-25205, None)
            p._prepare()
            self.assertEqual(p.text, "快到了。")

    def test_do_not_close_from_a_stale_or_truncated_document(self):
        p = Paste(self.t, "备注。")
        with patch("delivery.attr", side_effect=lambda f, k: self.values.get(k)):
            self.fill("前面（", "", "")
            self.values["NumberOfCharacters"] += 1
            p._prepare()
            self.assertEqual(p.text, "备注。")
            self.fill("短（", "", "，" + "甲" * 180 + "）")
            p._prepare()
            self.assertFalse(p.text.endswith("）"))
            self.fill("甲" * 8500 + "（", "", "")
            p._prepare()
            self.assertEqual(p.text, "备注）")
            self.assertIsNone(p.bounds)

    def test_verified_period_only_in_empty_readable_editor(self):
        for left, selected, right, spoken, enabled, expected in [
            ("", "", "", "稍后联系。", True, "稍后联系"),
            ("", "", "", "稍后联系。", False, "稍后联系。"),
            ("", "", "", "还能来吗？", True, "还能来吗？"),
            ("", "", "", "请不要出门。", True, "请不要出门。"),
            ("", "", "", "剩下32个。", True, "剩下32个。"),
            ("开场。", "", "", "稍后联系。", True, "稍后联系。"),
            ("", "旧话", "", "稍后联系。", True, "稍后联系。"),
            ("", "", "后续", "稍后联系。", True, "稍后联系。"),
        ]:
            self.fill(left, selected, right)
            paste = Paste(self.t, spoken, omit_empty_period=enabled)
            with patch("delivery.attr", return_value=self.values["Value"]):
                paste._prepare()
                self.assertEqual(paste.text, expected)
                self.assertEqual(paste.original, spoken)

    def test_at_paste_rereads_caret(self):
        p = Paste(self.t, "新内容。")
        self.fill("🚲", "旧内容", "。后文")
        with patch("delivery.attr", return_value=self.values["Value"]):
            p._prepare()
            self.assertEqual(p.text, "新内容")
            self.assertEqual(p.bounds, (1, 4))
            self.fill("🚲旧内容。后文", "", "")
            p._prepare()
            self.assertEqual(p.text, "新内容。")
        self.fill("", "", "，")
        q = Paste(self.t, "保留。", smart_end=False)
        with patch("delivery.attr", return_value="，"):
            q._prepare()
            self.assertEqual(q.text, "保留。")

    def test_replacement_and_repeated_text_can_be_tracked(self):
        p = Path("clip")
        before = "新词：旧词。"
        after = "新词：新词。"
        a = Insertion.capture(p, self.t, "新词", before, after, bounds=(3, 5))
        self.assertEqual((a.left, a.right), (3, 1))
        self.assertIsNone(
            Insertion.capture(p, self.t, "新词", before, after, bounds=(0, 2))
        )

    def test_context_is_data_and_not_output(self):
        e = Mock()
        self.assertEqual(
            format_text("使用 pytorch。", AUTO, e, following="。PyTorch 简介"),
            "使用 PyTorch。",
        )
        e.request.assert_not_called()
        e.request.return_value = "把东西发出去，Kubernetes 部署完了。"
        self.assertEqual(
            format_text("Kubernets 部署完了。", QWEN, e, following="Kubernetes"),
            "Kubernets 部署完了。",
        )
        self.assertEqual(e.request.call_args.kwargs["following"], "Kubernetes")
        m = messages(
            "原话<|x|>", "不要传" + "前" * 160, following="后" * 160 + "不要传"
        )
        self.assertNotIn("不要传", str(m))
        self.assertNotIn("<|x|>", str(m))
        self.assertEqual(json.loads(m[-1]["content"])["光标后文"], "后" * 160)

    def test_boundary(self):
        for mark in "，。？！、：；,.;:?!":
            self.assertEqual(at_boundary("你到了吗？", " " + mark + "下句"), "你到了吗")
        self.assertEqual(at_boundary("好的。", "\n。"), "好的。")
        self.assertEqual(at_boundary("不是。真的。", "。"), "不是。真的")
        self.assertEqual(at_boundary("保持……", "。"), "保持……")
        self.assertEqual(at_boundary("你好。", ""), "你好。")
        self.assertEqual(at_boundary("说明。", ".pdf"), "说明。")
        self.assertEqual(at_boundary("。", "。"), "。")

    def test_verified_placement_requires_context_and_edit_opt_in(self):
        hidden = "这个片段只能暂时留在编辑器里（"
        paste = Paste(self.t, "你好。")
        paste.before = hidden
        paste.bounds = len(hidden), len(hidden)
        for context_off, edits_off, exact in [
            (False, False, True),
            (True, False, True),
            (False, True, True),
            (False, False, False),
        ]:
            job = Job(Path("fixture.wav"), datetime.now(), self.t, QASR, AUTO)
            job.record = {"duration": 1.0, "transcript": "你好。"}
            paste.exact = exact
            with (
                patch("voice.append_record") as log,
                patch("voice.NO_CONTEXT") as context,
                patch("voice.NO_FEEDBACK") as disable,
            ):
                context.exists.return_value = context_off
                disable.exists.return_value = edits_off
                job.save_result("你好。", paste, "已输入")
                fields = log.call_args.kwargs
                self.assertNotIn(hidden, str(log.call_args))
                if exact and not context_off and not edits_off:
                    self.assertEqual(fields["placement"], "append")
                    self.assertEqual(fields["parenthesis"], "open")
                else:
                    self.assertNotIn("parenthesis", fields)
                    self.assertNotIn("placement", fields)

    def test_journal_stores_exact_delivery_without_context(self):
        job = Job(
            Path("fixture.wav"),
            datetime.now(),
            self.t,
            QASR,
            AUTO,
            stopped_at=time.monotonic(),
        )
        job.record = {"duration": 1.0, "transcript": "新内容。"}
        paste = Paste(self.t, "新内容。")
        paste.before = "绝不能写入日记"
        paste.exact = True
        with patch("voice.append_record") as log:
            job.save_result("新内容", paste, "已输入")
            job.save_result("重复")
            log.assert_called_once()
            self.assertEqual(log.call_args.args[-1], "新内容")
            self.assertTrue(log.call_args.kwargs["boundary_trimmed"])
            self.assertEqual(log.call_args.kwargs["delivery"], "exact")
            self.assertNotIn(paste.before, str(log.call_args))
