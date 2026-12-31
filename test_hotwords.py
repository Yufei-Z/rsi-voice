import unittest
from unittest.mock import Mock
from layout import clean_hesitations, format_text, sentences, OFF, AUTO, QWEN
from hotwords import apply_aliases, prompts, echoes_prompt
from revisions import checked_terms


class HotwordTests(unittest.TestCase):
    terms = ["LLM = 幺幺M", "Rubric = Rubrick", "热词 = 乐词", "ASR"]

    def test_model_receives_only_standard_terms(self):
        self.assertEqual(prompts(self.terms), ["LLM", "Rubric", "热词", "ASR"])
        self.assertEqual(prompts([]), [])

    def test_aliases_are_scoped_and_editable(self):
        self.assertEqual(apply_aliases("ASR 条目里有 幺幺 M 和 Rubrick。", self.terms),
                         "ASR 条目里有 LLM 和 Rubric。")
        for text in ["乐词的历史", "ASR 的例子是“幺幺M”", "ASR 和 RubrickTools。",
                     "幺幺M，" + "哈"*61 + "ASR"]:
            self.assertEqual(apply_aliases(text,self.terms), text)
        self.assertEqual(apply_aliases("ASR 幺幺M", ["LLM","ASR"]), "ASR 幺幺M")

    def test_editor_rejects_invalid_terms_without_eviction(self):
        self.assertEqual(checked_terms(" A, A，B\nC = D"), ["A", "B", "C = D"])
        self.assertEqual(checked_terms(""), [])
        for text in ["test =", "= term","<token>", "word"*10, ",".join(map(str,range(33)))]:
            with self.assertRaises(ValueError):
                checked_terms(text)

    def test_prompt_echo(self):
        terms = prompts(self.terms)
        self.assertTrue(echoes_prompt("LLM, Rubric, 热词，ASR。",terms))
        self.assertFalse(echoes_prompt("测试 ASR 和 LLM，今天讨论热词。",terms))
        self.assertFalse(echoes_prompt("LLM",["LLM"]))


class DictationCleanup(unittest.TestCase):
    def test_pause_and_literal_mentions(self):
        self.assertEqual(clean_hesitations("嗯。计算量是多少？然后，呃，看看。嗯。"),
                         "计算量是多少？然后，看看。")
        for text in ["嗯。", "嗯，我同意。", "嗯？你说什么？", "他回答，嗯。", "呃这个字怎么读？",
                     "听到“呃”和“嗯”了。", "这句话是「嗯。你好」。",
                     "我打了个呃。", "请把嗯和呃都写下。"]:
            self.assertEqual(clean_hesitations(text), text)

    def test_connectives_at_chunk_edges(self):
        self.assertEqual(sentences("请送到东门，而不是。就放在路口。"),
                         "请送到东门，而不是就放在路口。")
        self.assertEqual(sentences("今天的任务包括。测试。"), "今天的任务包括测试。")
        self.assertEqual(sentences("没问题。明天见。"), "没问题。明天见。")
        self.assertEqual(sentences("例子是“而不是。就”。"), "例子是“而不是。就”。")
        self.assertEqual(sentences("比如说。测试。"),"比如说测试。")

    def test_thinking_pause_inside_long_clause(self):
        text = ("因为我们要在处理完上一批数据之后，确认每一项的格式和来源是不是都符合之前的约定，"
                "才能决定是否可以进入下一阶段。")
        engine = Mock()
        self.assertEqual(format_text(text, AUTO, engine), text)
        self.assertEqual(sentences(text), text)
        engine.request.assert_not_called()
        engine.request.return_value = "我们还需要核对每一份记录。" * 8
        format_text("我们还需要核对每一份记录" * 8, AUTO, engine)
        engine.request.assert_called_once()

    def test_layout_modes(self):
        engine = Mock()
        engine.request.return_value = "今天开会。"
        for mode in (AUTO,QWEN):
            self.assertEqual(format_text("呃，今天开会。",mode,engine),"今天开会。")
        self.assertEqual(format_text("呃，今天开会。",OFF,engine),"呃，今天开会。")
