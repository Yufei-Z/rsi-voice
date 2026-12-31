import unittest
from unittest.mock import Mock
from layout import clean_hesitations, format_text, AUTO, OFF, QWEN


class Hesitations(unittest.TestCase):
    def test_fused_with_words_or_broken_punctuation(self):
        cases = {
            "这是一个嗯，磨砂玻璃杯。": "这是一个磨砂玻璃杯。",
            "我觉得嗯应该先看看。": "我觉得应该先看看。",
            "然后去做呃明天的甜点。": "然后去做明天的甜点。",
            "要改哪里？呃，我再想想。": "要改哪里？我再想想。",
            "第一，嗯，对一些专有名词进行校对。": "第一，对一些专有名词进行校对。",
            "用的是呃 outdoor 的灯泡。": "用的是 outdoor 的灯泡。",
            "怎么测？嗯，这个办法不错。": "怎么测？这个办法不错。",
            "我想要一个呃测试版本。": "我想要一个测试版本。",
            "我们把呃这几个都收起来。": "我们把这几个都收起来。",
            "就这样，嗯。": "就这样。",
            "这个方案。呃。": "这个方案。",
            "然后，呃嗯，继续。": "然后，继续。",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(clean_hesitations(raw), expected)

    def test_restarts(self):
        for raw, expected in [
            ("这个这个功能怎么样？","这个功能怎么样？"),
            ("我们这个，呃，先试试。","我们先试试。"),
            ("那个，嗯，我想问一下价格。","我想问一下价格。"),
            ("这些，嗯，这些数据都保留。","这些数据都保留。"),
            ("我觉得这个三个杯子可以收起来。","我觉得这三个杯子可以收起来。"),
            ("把这个几个文件发过来。","把这几个文件发过来。"),
            ("把这个，呃，这些文件收起来。","把这些文件收起来。"),
            ("我们重视价值呃价值观。","我们重视价值观。"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(clean_hesitations(raw), expected)

    def test_referents_and_replies(self):
        for text in [
            "这个先记一下。","这个，我觉得不错。","这个，那个，我都要。",
            "我们要这个，给别人。","给我这个，先放这里。","你要这个还是那个？",
            "你看这个，这个也要留。","这些是证据。","看一下这些数据。","这些和那些有什么区别？",
            "别删这个。","那个视频有点短。","我觉得这个问题很重要。","这是一个一个核对的。",
            "我说嗯，他说呃。","我打了个呃。","请把嗯改成好。","呃逆是什么意思？",
            "讨论口头禅，比如说呃嗯。","嗯。","嗯，好的。","嗯，对。","嗯，我同意。",
            "你说的是嗯还是呃？","他嗯了一声。","请保留“这个这个问题”和「呃，嗯」。",
            "额度不够。","金额多大？","不要不要动。","我们一帧一帧看。",
            "这个三个月的项目结束了。","嗯。好的。","这个，我想问一下价格。",
        ]:
            with self.subTest(text=text):
                self.assertEqual(clean_hesitations(text), text)

    def test_before_model_and_switch(self):
        engine = Mock()
        raw = "这个这个版本嗯有问题。"
        clean = "这个版本有问题。"
        self.assertEqual(format_text(raw, AUTO, engine), clean)
        self.assertEqual(format_text(raw, AUTO, engine, cleanup=False), raw)
        self.assertEqual(format_text(raw, OFF, engine), raw)
        engine.request.assert_not_called()
        engine.request.return_value = clean
        self.assertEqual(format_text(raw, QWEN, engine), clean)
        engine.request.assert_called_once_with(model=QWEN,text=clean)

    def test_restored_boundary(self):
        engine = Mock()
        engine.request.return_value = "这个功能怎么用？我们这个，先试试可以吗？"
        raw = "这个这个功能怎么用我们这个，呃，先试试可以吗"
        self.assertEqual(format_text(raw,QWEN,engine),"这个功能怎么用？我们先试试可以吗？")
