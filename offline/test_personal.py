import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from feedback import digest, journal_text
from offline.personal import (
    COUNT,
    INDEX,
    freeze,
    labels,
    paired,
    read_manifest,
    review_page,
)


class Holdout(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "优化/个人评测"
        self.rows = {}
        for i in range(52):
            key = f"录音/2026-01-01/0000{i:02d}-000000.wav"
            path = self.root / key
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(f"synthetic{i}".encode())
            self.rows[key] = {"text": f"draft{i}", "audio_seconds": 2.4}
        self.spec = freeze(self.rows, self.folder, self.root)

    def test_frozen_personal_review(self):
        self.assertEqual(len(self.spec["clips"]), COUNT)
        self.assertEqual(len({r["id"] for r in self.spec["clips"]}), COUNT)
        self.assertEqual(freeze({}, self.folder, self.root), self.spec)
        self.assertEqual((self.folder / INDEX).stat().st_mode & 0o777, 0o600)
        page = review_page(self.spec)
        for word in (
            "draft",
            "/Users/",
            "<iframe",
            "fetch(",
            "getUserMedia",
            "http://",
            "https://",
            "localStorage",
        ):
            self.assertNotIn(word, page)
        self.assertIn("connect-src 'none'", page)
        self.assertNotIn("sha256", page)
        self.assertNotIn("baseline", page)
        bad = json.loads((self.folder / INDEX).read_text())
        bad["clips"][2]["audio"] = "../private.wav"
        (self.folder / INDEX).write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            read_manifest(self.folder / INDEX)

    def test_pairing(self):
        sample = self.spec["clips"][0]
        answer = {"id": sample["id"], "text": "写正确。"}
        doc = {
            "cohort": self.spec["cohort"],
            "answers": [answer, {"id": "02", "text": None}],
        }
        accepted = labels(self.spec, doc)
        report = paired(
            self.spec, self.rows, accepted, lambda path: {"new": "写正确。"}, self.root
        )
        self.assertEqual(report["标注"], 1)
        self.assertEqual(report["跳过"], 1)
        self.assertEqual(report["未处理"], COUNT - 2)
        self.assertEqual(report["成稿对比"]["new"]["exact"], 1)
        self.assertNotIn("写正确", str(report))
        for changed in (
            dict(doc, cohort="wrong"),
            dict(doc, answers=[answer, answer]),
            dict(doc, answers=[{"id": "99", "text": "行"}]),
            dict(doc, answers=[{"id": "01", "text": ""}]),
        ):
            with self.assertRaises(ValueError):
                labels(self.spec, changed)
        (self.root / sample["audio"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            paired(self.spec, self.rows, accepted, lambda _: {}, self.root)

    def test_checked_digest_recovers_only_generated_suffix(self):
        key = self.spec["clips"][0]["audio"]
        path = self.root / "2026-01-01.jsonl"
        for row in (
            {"audio": key, "text": "在这里。"},
            {"audio": key, "text": "在这里", "standalone_end": "。"},
        ):
            path.write_text(json.dumps(row) + "\n")
            with patch("feedback.DIRECTORY", self.root):
                for memo in ({}, None):
                    self.assertEqual(journal_text(key, journals=memo), row["text"])
                    for v in ("在这里。", "在这里"):
                        self.assertEqual(journal_text(key, digest(v), journals=memo), v)
                    with self.assertRaises((ValueError, KeyError)):
                        journal_text(key, digest("在这里？"), journals=memo)
