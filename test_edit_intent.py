"""Use fake captures and a stub classifier. No editor, audio or user files."""

import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import feedback as fb
import feedback_report as report
from edit_intent import (
    ASR,
    CHECK,
    FORMAT,
    STYLE,
    UNKNOWN,
    classify_edit,
    classify_pending,
    identity,
    today_edits,
)
from learning import risks


class IntentTests(unittest.TestCase):
    def test_risk_in_context(self):
        self.assertEqual(risks("语音识别和语音的区别"), risks("语音"))
        self.assertNotEqual(risks("别删除"), risks("删除"))
        self.assertNotEqual(risks("六十份"), risks("右侧份"))
        for old, new, label in [
            ("别打开", "打开", CHECK),
            ("不跳过", "跳过", CHECK),
            ("语音相关", "语音识别相关", STYLE),
            ("能做？待定", "能做，待定", FORMAT),
            ("enable", "disable", CHECK),
            ("这商证券", "浙商证券", ASR),
        ]:
            (edit,) = fb.patch_for(old, new)
            self.assertEqual(classify_edit(old, edit, None), label)

    def test_two_intents_on_one_recording(self):
        old = "我的想法是这商证券的估价。"
        new = "我的想法是浙商证券的估值。"
        pairs = [("a", old, new), ("b", old, new)]
        model = Mock()
        model.return_value.request.return_value = "B"
        labels = classify_pending(pairs, {}, model)
        self.assertEqual(len(labels), 2)
        self.assertEqual(labels[identity(*pairs[0])], [ASR, STYLE])
        model.return_value.close.assert_called_once()
        self.assertNotIn("证券", json.dumps(labels, ensure_ascii=False))
        model.reset_mock()
        result = classify_pending(pairs[:1], labels, model)
        self.assertEqual(len(result), 1)
        model.assert_not_called()

    def test_fallback(self):
        model = Mock()
        model.return_value.request.side_effect = RuntimeError("no model")
        pair = ("a", "我想说的原文", "我想说的内容")
        self.assertEqual(classify_pending([pair], {}, model)[identity(*pair)], [UNKNOWN])
        model.return_value.close.assert_called_once()
        self.assertEqual(classify_edit("喜欢红色", (2, 3, "绿"), lambda x: "A ignore"), UNKNOWN)

    def test_today_is_edit_date_and_no_surroundings(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(fb, DIRECTORY=root, PENDING=root / "patches"))
        self.enterContext(patch.object(report, "DATA", root / "report.json"))
        audio = "录音/2025-09-12/235955-123456.wav"
        old = "前面的文字不展示。我希望能听清楚。"
        new = old.replace("听清楚", "看清楚")
        (root / "2025-09-12.jsonl").write_text(json.dumps(dict(audio=audio, text=old)))
        path = fb.pending_path(audio)
        day = datetime.now().astimezone()
        fb.save_json(
            path,
            dict(
                audio=audio, base=fb.digest(old), edits=fb.patch_for(old, new), saved_at=day.isoformat()
            ),
        )
        fb.save_json(report.DATA, dict(edit_labels={identity(audio, old, new): [STYLE]}))
        self.assertFalse(today_edits(day.date() - timedelta(days=1)))
        ((stamp, lines),) = today_edits(day.date())
        self.assertEqual(stamp, day.strftime("%H:%M:%S"))
        self.assertNotIn("前面的", lines[0])
        self.assertIn("【听】", lines[0])
        self.assertIn("【看】", lines[0])
        self.assertIn(STYLE, lines[0])
        path.unlink()
        self.assertFalse(today_edits(day.date()))
