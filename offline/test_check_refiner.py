import importlib.util
import json
import unittest
from difflib import SequenceMatcher
from unittest.mock import Mock

from edit_intent import STYLE
from offline.check_refiner import locate, locate_content, paired_evidence, review


class Followups(unittest.TestCase):
    def test_paired_only_counts_changes_that_are_comparable(self):
        old, new, absent = "匹配原稿", "匹配修改后", "无法定位"
        left = [
            (old, old),
            (new, new),
            (new, None),
            (old, old),
            (absent, old),
            (new, new),
            (absent, absent),
        ]
        right = [
            (new, new),
            (old, old),
            (new, None),
            (old, old),
            (old, old),
            (absent, new),
            (absent, absent),
        ]
        report = paired_evidence(left, right)
        exact = report["原样匹配"]
        self.assertEqual(exact["总修改"], 7)
        self.assertEqual(exact["共同可定位"], 4)
        for key in (
            "仅候选匹配改稿",
            "仅基线匹配改稿",
            "同为原稿",
            "同为改稿",
            "仅候选可定位",
            "仅基线可定位",
            "都无法定位",
        ):
            self.assertEqual(exact[key], 1)
        relaxed = report["忽略周围空白和句读"]
        self.assertEqual(relaxed["总修改"], 6)
        self.assertEqual(relaxed["共同可定位"], 5)
        with self.assertRaises(ValueError):
            paired_evidence(left, right[:-1])
        with self.assertRaises(ValueError):
            paired_evidence([(new, None)], [(new, new)])

    def test_punctuation_and_unchanged_side(self):
        old = "今天坐地铁吗。"
        new = "今天坐地铁吗？"
        op = SequenceMatcher(None, old, new, autojunk=False).get_opcodes()[-1]
        self.assertEqual(locate(old, old, new, op), "匹配原稿")
        self.assertEqual(locate(new, old, new, op), "匹配修改后")
        self.assertEqual(locate("坐公交。", old, new, op), "无法定位")
        self.assertEqual(locate(new + new, old, new, op), "无法定位")

    def test_content_check_only_ignores_layout(self):
        a = "请先运行，随后开始。"
        b = "请先测试，随后开始。"
        op = next(
            x for x in SequenceMatcher(None, a, b).get_opcodes() if x[0] != "equal"
        )
        self.assertEqual(locate_content("请先 测试随后开始", a, b, op), "匹配修改后")
        self.assertEqual(locate_content("请先执行随后开始", a, b, op), "无法定位")
        self.assertIsNone(
            locate_content("继续", "继续。", "继续？", ("replace", 2, 3, 2, 3))
        )
        self.assertNotEqual(
            locate_content(
                "折扣变成25%", "折扣变成2.5%", "折扣变成2.6%", ("replace", 6, 7, 6, 7)
            ),
            "匹配原稿",
        )

    @unittest.skipUnless(
        all(importlib.util.find_spec(x) for x in ("requests", "scipy")),
        "Install benchmark dependencies",
    )
    def test_model_only_sees_safe_raw_text(self):
        raw = "我们走东门"
        before = "我们走东门。"
        after = "我们走西门。"
        gen = Mock(return_value=after)
        data = [
            (raw, before, after, [STYLE]),
            ("me@example.com", before, after, [STYLE]),
        ]
        verdicts = []
        report = review(data, gen, confirmed=False, evidence=verdicts)
        self.assertEqual(verdicts, [("匹配修改后", "匹配修改后")])
        gen.assert_called_once_with(raw)
        self.assertEqual(report["合计"]["匹配修改后"], 1)
        self.assertEqual(report["跳过空白、敏感或过长文本"], 1)
        self.assertNotIn("我们", json.dumps(report, ensure_ascii=False))
        self.assertNotIn("更接近确认稿", report["合计"])
        self.assertEqual(review(data, gen, confirmed=True)["合计"]["更接近确认稿"], 1)


if __name__ == "__main__":
    unittest.main()
