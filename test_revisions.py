from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from delivery import Target
from revisions import Insertion
import revisions as rev
from benchmark_revisions import score


class Revisions(unittest.TestCase):
    def test_anchors(self):
        target = Target(52, "window", "field", "title", "AXTextArea")
        ins = Insertion.capture("a",target,"测试一下千位","上下","上测试一下千位下")
        self.assertEqual(ins.extract(target,"上测试一下千问下"),"测试一下千问")
        self.assertIsNone(ins.extract(target,"甲测试一下千问下"))
        self.assertIsNone(ins.extract(target,"上测试一下千位外加下"))
        self.assertIsNone(ins.extract(target,""))
        self.assertIsNone(ins.extract(None,"上测试一下千问下"))
        ins.timestamp -= 601
        self.assertIsNone(ins.extract(target,"上测试一下千问下"))
        self.assertIsNone(Insertion.capture("a",target,"测试","测试","测试测试"))

    def test_references(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.multiple(rev,DIRECTORY=root,FOLDER=root/"修订",VOCAB=root/"修订"/"词.txt"):
                wav = root/"录音/2025-09-20/123456-123456.wav"
                self.assertFalse(rev.save_revision(wav,"测试甲","测试甲"))
                self.assertTrue(rev.save_revision(wav,"测试甲","测试乙"))
                self.assertTrue(rev.save_revision(wav,"测试甲","测试丙"))
                self.assertEqual(len(rev.references()),1)
                self.assertEqual(rev.references()[wav]["corrected"],"测试丙")
                rev.set_terms(rev.parse_terms("Qwen, 千问，Qwen\nCommand V"))
                self.assertEqual(rev.vocabulary(),["Qwen","千问","Command V"])
                self.assertEqual(len(rev.parse_terms(",".join(map(str,range(50))))),32)

    def test_metrics(self):
        self.assertEqual(score([("千位？","千问？")]),{"字符编辑率":.5,"标点F1":1.})
        self.assertEqual(score([("ok!","OK！")]),{"字符编辑率":0.,"标点F1":1.})
