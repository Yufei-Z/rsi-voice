import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from feedback import digest, journal_text
from offline.personal import (
    COUNT,
    INDEX,
    EditorResult,
    freeze,
    labels,
    paired,
    read_labels,
    read_manifest,
    recent_counts,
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

    def test_history_skips_malformed_entries_without_losing_valid_retries(self):
        from eval_feedback import history

        key = self.spec["clips"][0]["audio"]
        valid = {
            "audio": key,
            "text": "draft",
            "transcript": "raw",
            "audio_seconds": 1.2,
        }
        rows = [
            {k: v for k, v in valid.items() if k != missing}
            for missing in ("audio", "text", "transcript", "audio_seconds")
        ]
        rows.extend(
            dict(valid, audio_seconds=v) for v in (0, -1, True, "1", float("nan"))
        )
        rows.extend((dict(valid, text=[]), dict(valid, transcript=10), valid))
        file = self.root / "2026-01-01.jsonl"
        file.write_bytes(b"\xff\n" + b"\n".join(json.dumps(r).encode() for r in rows))
        fake = self.root / "extra"
        fake.write_text(json.dumps(dict(valid, text="ignored")))
        (self.root / "2025-12-31.jsonl").symlink_to(fake)
        self.assertEqual(history(self.root, require_duration=True), {key: valid})
        self.assertNotIn("audio_seconds", history(self.root)[key])
        with patch("feedback.DIRECTORY", self.root):
            self.assertEqual(journal_text(key, digest("draft")), "draft")

    def test_local_counts_separate_holdout_and_expired_clips(self):
        held = {c["audio"] for c in self.spec["clips"]}
        ordinary, missing = sorted(set(self.rows) - held)[:2]
        (self.root / missing).unlink()
        edits = [
            (key, "raw", "请在东门等我。", "请在西门等我。", tags)
            for key, tags in (
                (min(held), []),
                (ordinary, ["标点或格式"]),
                (ordinary, ["duplicate"]),
                (missing, ["private-data"]),
            )
        ]
        original = (self.folder / INDEX).read_bytes()
        result = recent_counts(
            self.rows,
            edits,
            2,
            today=date(2026, 1, 2),
            root=self.root,
            folder=self.folder,
        )
        self.assertEqual(result["每日"]["2026-01-02"]["有修改"], 0)
        self.assertEqual(
            result["合计"],
            {
                "听写": 52,
                "仍有录音": 51,
                "有修改": 3,
                "修改处数": 3,
                "可回放且未留作盲听": 1,
                "对应修改处数": 1,
            },
        )
        self.assertEqual(result["修改初判"], {"未分类": 2, "标点或格式": 1})
        for text in ("duplicate", "private-data", "东门", "西门", "wav"):
            self.assertNotIn(text, str(result))
        self.assertEqual((self.folder / INDEX).read_bytes(), original)
        with self.assertRaises(ValueError):
            recent_counts(self.rows, edits, 0)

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
        self.assertEqual(report["成稿对比"]["new"]["optional_stop"], 1)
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

    def test_editor_scores_final_text_only_and_counts_a_miss(self):
        def editor(path):
            first = path == self.root / self.spec["clips"][0]["audio"]
            return {
                "qwen": EditorResult(
                    "答案。" if first else "",
                    {
                        "landed": first,
                        "edits": 999,
                        "text": "private metadata",
                        "paste_ms": 88 if first else 7,
                        "matched_readback": first,
                        "clipboard_restored": True,
                        "single_event": first,
                        "fallback": False,
                    },
                )
            }

        answers = {"01": "答案。", "02": "错过。", "03": None}
        result = paired(self.spec, self.rows, answers, editor, self.root)
        group = result["成稿对比"]["qwen"]
        self.assertEqual((group["n"], group["surface"], group["landed"]), (2, 1, 1))
        self.assertEqual((group["edits"], group["characters"]), (3, 6))
        self.assertEqual(group["paste_ms"], {"n": 1, "p50": 88, "p95": 88})
        self.assertEqual(group["clipboard_restored"], 2)
        self.assertEqual(group["matched_readback"], 1)
        for word in ("答案", "错过", "private metadata", "draft", ".wav"):
            self.assertNotIn(word, str(result))
        with self.assertRaises(ValueError):
            paired(
                self.spec,
                self.rows,
                answers,
                lambda _: {"qwen": EditorResult("", {"landed": True})},
                self.root,
            )

    def test_editor_preflight_does_not_replay_an_incomplete_pair(self):
        exported = self.root / "blind.json"
        exported.write_text(
            json.dumps(
                {
                    "cohort": self.spec["cohort"],
                    "answers": [{"id": k, "text": "x"} for k in ("01", "02")],
                }
            )
        )
        answers = read_labels(self.spec, exported)
        link = self.root / "link.json"
        link.symlink_to(exported)
        with self.assertRaises(ValueError):
            read_labels(self.spec, link)
        (self.root / self.spec["clips"][1]["audio"]).unlink()
        with self.assertRaisesRegex(ValueError, "expired"):
            paired(self.spec, self.rows, answers, lambda _: self.fail("ran"), self.root)
