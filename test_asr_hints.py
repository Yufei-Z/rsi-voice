import unittest
from unittest.mock import Mock
import numpy as np

from asr_hints import bias_table, has_speech
from hotwords import echoes_prompt
from streaming import decode


class ASRHints(unittest.TestCase):
    def test_quiet_speech_and_noise(self):
        rng = np.random.default_rng(9)
        levels = np.tile([.00022]*12+[.002]*7+[.005]*6, 4)
        speech = (np.repeat(levels,320) * rng.normal(size=32000)).astype("float32")
        self.assertLess(np.sqrt(np.mean(speech.reshape(-1,320)**2,axis=1)).max(),.01)
        self.assertTrue(has_speech(speech))
        self.assertTrue(has_speech(speech * 12))
        self.assertFalse(has_speech(.02*rng.normal(size=32000)))
        self.assertFalse(has_speech(np.zeros(32000)))
        click = np.zeros(32000)
        click[16000:17000] = .35
        self.assertFalse(has_speech(click))
        self.assertFalse(has_speech(np.zeros(20)))

    def test_english_alternatives_only(self):
        vocab = {key:i for i,key in enumerate(["今天", "。", "Skill", "Ġskill", "Scale",
                                               "Ġscale", "Agent", "as", "Rub", "ric", "<|im_end|>"])}
        lookup, ids, groups = bias_table(vocab, ["Skill", "Rubric", "子Agent"])
        self.assertEqual(ids,[2,3])
        self.assertEqual(lookup[4],groups[0])
        self.assertEqual(lookup[5],groups[1])
        for i in [0,1,2,3,6,7,8,9,10]:
            self.assertEqual(lookup[i],0)
        # No competition if both spellings were explicitly configured.
        lookup, _, _ = bias_table(vocab,["Skill","Scale"])
        self.assertFalse(lookup.any())
        self.assertIsNone(bias_table(vocab, ["子Agent","Rubric"]))

    def test_three_spoken_hotwords_are_not_a_long_prompt_echo(self):
        terms = ["子Agent","Rubric","Skill","LLM","ASR","Token","DeepSeek","热词"]
        self.assertFalse(echoes_prompt("我在用子 Agent、rubric、Skill。", terms))
        self.assertTrue(echoes_prompt("、".join(terms), terms))

    def test_preview_transmits_canonical_spellings(self):
        engine = Mock()
        decode(engine,"asr",b"\0"*640,["子Agent","Rubric = Rubrick","Skill"])
        self.assertEqual(engine.request.call_args.kwargs["hotwords"],["子Agent","Rubric","Skill"])
