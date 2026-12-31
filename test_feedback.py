import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import feedback as fb
import revisions
from delivery import Target
from edit_watch import EditWatch, read_edit
from eval_feedback import measure, promote
from feedback import EditSession, apply_patch, patch_for
from feedback_runner import Evaluator
from learning import (
    active_terms,
    candidate_terms,
    categories,
    early_speech,
    hypotheses,
    risk_alert,
    signature,
)
from revisions import Insertion


class LocalFeedback(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(fb, DIRECTORY=self.root, PENDING=self.root / "修订/待确认"))
        self.enterContext(patch.multiple(revisions, DIRECTORY=self.root, FOLDER=self.root / "修订"))
        self.path = self.root / "录音/2025-09-15/101112-123456.wav"
        self.target = Target(4, "a", "editor", "document", "AXTextArea")
        self.base = "Enable夜间模式，明天去店里检查灯光。"
        self.edited = self.base.replace("Enable", "disable")
        self.wrap = lambda s: "左侧隐私🚀" + s + "右侧隐私"
        self.anchor = Insertion.capture(
            self.path, self.target, self.base, self.wrap(""), self.wrap(self.base)
        )
        self.session = EditSession(self.anchor)
        self.start = self.anchor.timestamp
        self.journal = {
            "audio": str(self.path.relative_to(self.root)),
            "text": self.base,
            "transcript": self.base,
        }
        (self.root / "2025-09-15.jsonl").write_text(json.dumps(self.journal))

    def sample(self, value, when):
        return self.session.sample(self.target, self.wrap(value), self.start + when)

    def test_stable_diff_undo(self):
        self.assertFalse(self.sample(self.edited, 0.1))
        self.assertFalse(self.sample(self.edited, 0.4))
        self.assertFalse(fb.pending_files())
        self.assertTrue(self.sample(self.edited, 0.9))
        self.assertFalse(self.sample(self.edited, 1.5))
        (item,) = fb.pending_files()
        self.assertEqual(item.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("隐私", item.read_text())
        self.assertNotIn("明天", item.read_text())
        self.assertEqual(fb.read_pending(item), (self.path, self.base, self.edited))
        self.assertFalse(revisions.references())
        self.sample(self.base, 1.6)
        self.assertTrue(self.sample(self.base, 2.5))
        self.assertEqual(fb.pending_files(), [])

    def test_reject_wrong_target_or_bounds(self):
        for current, value, t in [
            (None, self.wrap(self.edited), 1),
            (self.target, self.wrap(self.edited), 121),
            (self.target, "new" + self.wrap(self.edited), 1),
            (self.target, "", 1),
        ]:
            s = EditSession(self.anchor)
            self.assertFalse(s.sample(current, value, self.start + t))
            self.assertTrue(s.ended)
        self.assertFalse(fb.pending_files())

    def test_diffs(self):
        for text in [
            self.base + "再写一段",
            "新开头" + self.base,
            "完全替换",
            self.base.replace("明天", "123456789"),
            self.base.replace("明天", "密码：abc"),
            self.base.replace("明天", "me@example.com"),
        ]:
            self.assertIsNone(patch_for(self.base, text))
        self.assertEqual(apply_patch(self.base, patch_for(self.base, self.edited)), self.edited)
        with self.assertRaises(ValueError):
            fb.pending_path("../outside.wav")

    def test_edits_replace_and_expire(self):
        self.sample(self.edited, 1)
        self.sample(self.edited, 2)
        final = self.edited.replace("明天", "后天")
        self.sample(final, 3)
        self.sample(final, 4)
        (p,) = fb.pending_files()
        self.assertEqual(fb.read_pending(p)[2], final)
        os.utime(p, (1, 1))
        fb.prune_pending()
        self.assertFalse(p.exists())

    def test_retention_uses_last_edit_and_keeps_more_than_fifty(self):
        import time

        now = time.time()
        for i in range(65):
            file = fb.pending_path(f"录音/2025-09-15/101112-{i:06d}.wav")
            fb.save_json(file, {})
            os.utime(file, (now - i, now - i))
        fb.prune_pending()
        self.assertEqual(len(fb.pending_files()), 65)
        os.utime(file, (now + 1, now + 1))
        with patch.object(fb, "MAX_PENDING", 2):
            fb.prune_pending()
        self.assertEqual(fb.pending_files(), [
            file, fb.pending_path("录音/2025-09-15/101112-000000.wav")
        ])

    def test_daily_counts_use_the_edit_date_with_no_content(self):
        import eval_feedback as lab

        self.sample(self.edited, .1)
        self.sample(self.edited, .9)
        (p,) = fb.pending_files()
        patch_row = json.loads(p.read_text())
        patch_row["saved_at"] = "2025-09-16T09:05:30"
        fb.save_json(p, patch_row)
        counts = {}
        with patch.object(lab, "DIRECTORY", self.root):
            self.assertEqual(len(list(lab.pending_pairs(counts))), 1)
        self.assertEqual(counts, {"2025-09-16": {"clips": 1, "changes": len(patch_row["edits"])}})

    def test_missing_model_never_resolves_to_a_remote_name(self):
        from inference import local_model, offline_environment

        self.assertEqual(offline_environment()["HF_HUB_OFFLINE"], "1")
        self.assertEqual(offline_environment()["HF_HUB_DISABLE_TELEMETRY"], "1")
        (self.root / "config.json").write_text("{}")
        with self.assertRaises(FileNotFoundError):
            local_model(self.root)
        (self.root / "model.safetensors").touch()
        self.assertEqual(local_model(self.root), str(self.root))

    def test_protected_or_unverified_never_read(self):
        self.enterContext(patch("edit_watch.Q.CGSessionCopyCurrentDictionary", return_value={}))
        with (
            patch.object(Target, "capture", return_value=self.target),
            patch("edit_watch.attr", return_value="AXSecureTextField") as attr,
        ):
            self.assertEqual(read_edit(self.anchor), (None, None))
            attr.assert_called_once_with("editor", "Subrole")
        with patch.object(Target, "capture", return_value=None), patch("edit_watch.attr") as attr:
            self.assertEqual(read_edit(self.anchor), (None, None))
            attr.assert_not_called()

    def test_locked_screen(self):
        with (
            patch(
                "edit_watch.Q.CGSessionCopyCurrentDictionary",
                return_value={"CGSSessionScreenIsLocked": True},
            ),
            patch.object(Target, "capture") as cap,
        ):
            self.assertEqual(read_edit(self.anchor), (None, None))
            cap.assert_not_called()

    def test_reviewed_style_separate(self):
        revisions.save_revision(self.path, self.base, self.edited, kind="style")
        self.assertEqual(revisions.references(), {})
        self.assertEqual(revisions.references(include_style=True)[self.path]["kind"], "style")
        revisions.save_revision(self.path, self.base, self.edited, source="reviewed")
        r = revisions.references()[self.path]
        self.assertEqual(r["source"], "reviewed")
        self.assertEqual(r["transcript"], self.base)

    def test_replay_yields_to_recording(self):
        with (
            patch("feedback_runner.REQUEST", self.root / ".pending"),
            patch("feedback_runner.REPORTS", self.root),
            patch("feedback_runner.subprocess.Popen") as spawn,
            patch("feedback_runner.os.killpg") as signal,
        ):
            ev = Evaluator()
            ev.request(2)
            ev.tick(ev.due + 1, True)
            spawn.assert_not_called()
            ev.tick(ev.due + 1, False)
            spawn.assert_called_once()
            spawn.return_value.poll.return_value = None
            ev.interrupt()
            signal.assert_called_once()
            self.assertEqual(ev.level, 2)
            spawn.return_value.poll.return_value = -15
            ev.tick(0, True)
            self.assertIsNone(ev.proc)

    def test_short_technical_term(self):
        with patch("revisions.vocabulary", return_value=["Skill", "千问"]):
            for orig, word in [("scale", "skill"), ("千分", "千问")]:
                item = Insertion.capture(self.path, self.target, orig, "", orig)
                self.assertEqual(item.extract(self.target, word), word)
                self.assertEqual(apply_patch(orig, patch_for(orig, word)), word)
            item = Insertion.capture(self.path, self.target, "scale", "", "scale")
            self.assertIsNone(item.extract(self.target, "skunk"))

    def test_live_edit_during_partly_typed_short_word(self):
        s = EditSession(Insertion.capture(self.path, self.target, "scale", "", "scale"))
        with patch("revisions.vocabulary", return_value=["Skill"]):
            s.sample(self.target, "s", self.start + 0.1)
            self.assertFalse(s.ended)
            self.assertFalse(s.sample(self.target, "skill", self.start + 0.4))
            self.assertTrue(s.sample(self.target, "skill", self.start + 1.1))

    def test_consecutive_verified_drafts(self):
        from concurrent.futures import Future

        watcher = EditWatch()
        with patch("edit_watch.interaction_stamp", return_value=(1,)):
            watcher.start(self.anchor)
            p = self.path.with_name("091922-123456.wav")
            second = "此外别忘了计时。"
            before = self.wrap(self.base)
            after = before + second
            anchor2 = Insertion.capture(p, self.target, second, before, after)
            watcher.start(anchor2, before, after)
            self.assertEqual(len(watcher.prior), 1)
            for when in (0.3, 1.1):
                value = self.wrap(self.edited) + second
                watcher.future = Future()
                watcher.future.set_result((self.target, value))
                watcher.tick(self.start + when)
            (item,) = fb.pending_files()
            self.assertEqual(fb.read_pending(item), (self.path, self.base, self.edited))
        watcher.stop()

    def test_correct_original_can_be_control(self):
        self.assertTrue(revisions.save_revision(self.path, self.base, self.base, kind="accepted"))
        self.assertFalse(revisions.save_revision(self.path, self.base, self.edited, kind="accepted"))
        self.assertEqual(revisions.references()[self.path]["kind"], "accepted")

    def test_original_audit_and_retry_are_distinct(self):
        retry = dict(self.journal, text=self.edited)
        with (self.root / "2025-09-15.jsonl").open("a") as out:
            out.write("\n" + json.dumps(retry))
        key = retry["audio"]
        self.assertEqual(fb.journal_text(key), self.base)
        self.assertEqual(fb.journal_text(key, fb.digest(self.edited)), self.edited)

        journals = {}
        self.assertEqual(fb.journal_text(key, fb.digest(self.edited), journals=journals), self.edited)
        self.assertEqual(fb.journal_text(key, journals=journals), self.base)
        self.assertEqual(fb.journal_text(key, fb.digest(self.base), journals=journals), self.base)
        self.assertEqual(len(journals), 1)

    def test_local_profile_learns_and_withdraws_from_confirmed_style_only(self):
        import eval_feedback as lab
        import feedback_report as report
        import learning

        folder = self.root / "优化"
        profile = folder / "profile.json"
        self.enterContext(
            patch.multiple(
                lab,
                DIRECTORY=self.root,
                REPORTS=folder,
                PROFILE=profile,
                LABELS=folder / "labels.json",
                CACHE=folder / "cache.json",
            )
        )
        self.enterContext(
            patch.multiple(report, DATA=folder / "report.json", PAGE=folder / "index.html")
        )
        self.enterContext(patch.object(learning, "PROFILE", profile))
        self.enterContext(patch.object(revisions, "VOCAB", self.root / "words.txt"))
        model = self.enterContext(patch.object(lab, "Engine"))
        revisions.FOLDER.mkdir()
        path = revisions.FOLDER / "2025-09-15.jsonl"

        def add(n, original, corrected):
            day = f"2025-09-{n:02d}"
            row = dict(
                audio=f"录音/{day}/101010-123456.wav",
                saved_at=day + "T11:00:00+08:00",
                original=original,
                corrected=corrected,
                kind="style",
            )
            with path.open("a") as fp:
                fp.write(json.dumps(row) + "\n")

        self.sample(self.edited, 0.1)
        self.sample(self.edited, 1)
        for n in (1, 2, 3):
            add(n, "我的ASR模型", "我的 ASR 模型")
        result = lab.build_report()
        self.assertEqual((result["pending"], result["style"], result["verified"]), (1, 3, 0))
        self.assertEqual(result["pending_stages"], {"识别原文": 1})
        self.assertNotIn("明天", report.PAGE.read_text())
        self.assertNotIn("我的 ASR 模型", report.DATA.read_text())
        self.assertEqual(learning.apply_preferences("测试ASR效果"), "测试ASR效果")
        add(4, "我的ASR模型", "我的 ASR 模型")
        lab.build_report()
        self.assertEqual(learning.apply_preferences("测试ASR效果"), "测试 ASR 效果")
        add(5, "我的 ASR 模型", "我的ASR模型")
        lab.build_report()
        self.assertEqual(learning.apply_preferences("测试ASR效果"), "测试ASR效果")
        model.assert_not_called()

    def test_audit_selection(self):
        import voice
        from feedback_report import review_queue

        file = self.root / "report.json"
        obj = voice.Voice.__new__(voice.Voice)
        self.enterContext(patch("voice.DIRECTORY", self.root))
        self.enterContext(patch("feedback_report.DATA", file))
        self.path.parent.mkdir(parents=True)
        self.path.touch()
        item = {"audio": self.journal["audio"], "reason": "核对"}
        fb.save_json(file, dict(overview=dict(review=[item, dict(item, audio="../bad.wav")])))
        self.assertEqual(review_queue(), [(item["audio"], "核对")])
        self.assertEqual(obj.audit_items(), review_queue())
        self.assertEqual(obj.cycle_items([1, 2, 3], 1), [2, 3, 1])
        revisions.save_revision(self.path, self.base, self.base, kind="accepted")
        self.assertEqual(obj.audit_items(), [])

    def test_playback_only_on_demand(self):
        from edit_panel import ReviewPlayback

        with patch("edit_panel.subprocess.Popen") as run:
            player = ReviewPlayback.alloc().init()
            player.path = self.path
            run.assert_not_called()
            player.toggle_(None)
            self.assertEqual(run.call_args.args[0], ["/usr/bin/afplay", str(self.path)])
            run.return_value.poll.return_value = None
            player.stop()
            run.return_value.terminate.assert_called_once()


class Optimization(unittest.TestCase):
    def test_risk(self):
        self.assertIn("方向词", categories("enable 夜间模式", "disable 夜间模式"))
        self.assertIn("否定", categories("发送", "不要发送"))
        self.assertIn("数字", categories("3.6", "3.5"))
        self.assertIn("标点与格式", categories("好的。", "好的？"))
        self.assertIn("口头停顿", categories("呃，好的。", "好的。"))
        self.assertTrue(risk_alert("Enable夜间模式", True))
        self.assertFalse(risk_alert("Enable夜间模式", False))
        self.assertFalse(risk_alert("请区分一下 enable 和 disable", True))
        self.assertFalse(risk_alert("enabled 标志位", True))
        self.assertEqual(categories("正常", "正常"), ["原稿正确"])
        self.assertEqual(categories("你好 ASR", "你好ASR"), ["空格"])
        self.assertEqual(categories("你好 ASR", "你好 asr"), ["英文大小写"])

    def test_prioritize_audit_without_fabricating_labels(self):
        from learning import audit_reason

        self.assertEqual(audit_reason("Enable开关", "Enable开关", True)[0], 0)
        self.assertEqual(audit_reason("禁止发送", "允许发送", False)[0], 1)
        self.assertEqual(audit_reason("不要发", "要发", False)[0], 1)
        self.assertEqual(audit_reason("保留2条", "保留3条", False)[0], 1)
        self.assertEqual(audit_reason(None, "语" * 90, False)[0], 2)
        self.assertIsNone(audit_reason("请确认", "请确认。", True))
        self.assertIsNone(audit_reason("Enable", "Enable me@example.com", True))

    def test_actionable_patterns(self):
        from learning import revision_patterns

        self.assertEqual(
            revision_patterns("我想说。接下来", "我想说，接下来"), ["合并断句", "增加逗号"]
        )
        self.assertEqual(revision_patterns("好", "好。"), ["补句末标点"])
        self.assertEqual(revision_patterns("你好，嗯，测试", "你好，测试"), ["删去语气词"])
        self.assertEqual(revision_patterns("这个ASR", "这个 ASR"), ["增加中英间距"])
        self.assertEqual(revision_patterns("enable", "disable"), ["核对原意与数值"])
        self.assertFalse(revision_patterns("密码：000000000", "密码：0000000000"))

    def test_audio(self):
        x = np.zeros(16000, dtype="<i2")
        x[0:160] = 2000
        self.assertFalse(early_speech(x.tobytes()))
        x[1000:3000] = 1000
        self.assertTrue(early_speech(x.tobytes()))

    def test_word_scope(self):
        r = dict(
            scope="terms",
            vocabulary=["enable", "disable"],
            expected=["disable", "enable"],
            critical=True,
        )
        self.assertEqual(measure("其它任意字 DISABLE。Enable", r)["errors"], 0)
        self.assertEqual(measure("enable disable", r)["risk"], 1)
        self.assertEqual(measure("disable", r)["risk"], 1)
        self.assertEqual(measure("enabled", r)["observed"], [])
        self.assertEqual(measure("不要发", dict(scope="full", corrected="要发"))["risk"], 1)

    def rows(self):
        return [
            dict(
                audio=f"录音/2025-09-{n:02d}/091010-123456.wav",
                saved_at=f"2025-09-{n:02d}T10:00:00",
                original="请更新 Cyclan 文档",
                corrected="请更新 Cyclon 文档",
                transcript="请更新 Cyclan 文档",
                scope="full",
            )
            for n in range(1, 5)
        ]

    def test_discovery(self):
        rows = self.rows()
        self.assertFalse(hypotheses([rows[0], rows[0]], []))
        self.assertEqual(hypotheses(rows, []), {"Cyclon": rows[1]["saved_at"]})
        self.assertFalse(hypotheses(rows, ["Cyclon"]))
        self.assertFalse(candidate_terms(dict(rows[0], corrected="请更新 Enable 文档")))
        self.assertFalse(candidate_terms(dict(rows[0], kind="style")))

    def test_holdout_and_regression(self):
        rows = self.rows()

        def metric(error):
            return dict(
                errors=error,
                risk=0,
                ms=400,
                asr_errors=error,
                asr_risk=0,
                words={"Cyclon": [error, error]},
            )

        runs = {r["audio"]: dict(current=metric(1), candidate=metric(0)) for r in rows}
        opts = hypotheses(rows, [])
        self.assertFalse(promote(rows[:3], runs, opts)[0])
        self.assertEqual(promote(rows, runs, opts)[0], ["Cyclon"])
        last = runs[rows[-1]["audio"]]["candidate"]
        last["words"]["Cyclon"] = [1, 1]
        self.assertFalse(promote(rows, runs, opts)[0])
        last["words"]["Cyclon"] = [0, 0]
        for result in runs.values():
            result["candidate"]["ms"] = 551
        self.assertFalse(promote(rows, runs, opts)[0])
        for result in runs.values():
            result["candidate"]["ms"] = 400
        runs[rows[0]["audio"]]["candidate"]["risk"] = 1
        self.assertFalse(promote(rows, runs, opts)[0])
        pair = runs[rows[0]["audio"]]
        pair["current"].update(risk=1, risk_key="old")
        pair["candidate"].update(risk_key="new")
        self.assertFalse(promote(rows, runs, opts)[0])
        pair["candidate"].update(risk_key="old")
        self.assertEqual(promote(rows, runs, opts)[0], ["Cyclon"])

    def test_manual_control(self):
        with TemporaryDirectory() as tmp, patch("learning.PROFILE", Path(tmp) / "p.json"):
            import learning

            fb.save_json(
                learning.PROFILE, dict(base=signature(["Foo"]), terms=["Cyclon", "ENABLE", "bar="])
            )
            self.assertEqual(active_terms(["Foo"]), ["Foo", "Cyclon"])
            for words in ([], ["Other"]):
                self.assertEqual(active_terms(words), words)
            self.assertEqual(active_terms(["Foo"], False), ["Foo"])


class WritingPreferences(unittest.TestCase):
    def test_spacing_preference(self):
        from learning import apply_preferences, apply_spacing, verified_spacing

        rows = Optimization().rows()
        for row in rows:
            row.update(original="这个ASR模型", corrected="这个 ASR 模型", kind="style")
        self.assertFalse(verified_spacing(rows[:3]))
        rules = verified_spacing(rows)
        self.assertEqual(rules, {"asr": " "})
        self.assertEqual(apply_spacing("这个ASR模型和LLM", rules), "这个 ASR 模型和LLM")
        self.assertEqual(apply_spacing("应用 ASR 模型", {"asr": ""}), "应用ASR模型")
        for s in ["“测试ASR模型”", "测试ASR_v2", "网址https://asr.ai", "测试ASR.dev", "测试enable功能"]:
            self.assertEqual(apply_spacing(s, dict(rules, enable=" ")), s)
        with TemporaryDirectory() as folder, patch("learning.PROFILE", Path(folder) / "profile"):
            import learning

            fb.save_json(learning.PROFILE, dict(case={"asr": "ASR"}, spacing=rules))
            self.assertEqual(apply_preferences("使用asr转写"), "使用 ASR 转写")
        rows[-1]["corrected"] = rows[-1]["original"]
        self.assertFalse(verified_spacing(rows))

    def test_case_requires_two_fresh_examples_and_no_conflicts(self):
        from learning import apply_case, verified_case

        rows = Optimization().rows()
        for row in rows:
            row.update(original="请打开 openai。", corrected="请打开 OpenAI。")
        self.assertEqual(verified_case(rows[:3]), {})
        self.assertEqual(verified_case(rows), {"openai": "OpenAI"})
        self.assertEqual(apply_case("启动 openai。", verified_case(rows)), "启动 OpenAI。")
        for s in ["“openai”", "openai.com", "openai_2", "https://openai.com", "foo@openai", "`openai`"]:
            self.assertEqual(apply_case(s, verified_case(rows)), s)
        rows[2]["corrected"] = rows[2]["original"]
        self.assertEqual(verified_case(rows), {})
        self.assertEqual(apply_case("enable 即可", {"enable": "disable"}), "enable 即可")

    def test_source_stage(self):
        from learning import stage

        self.assertEqual(stage("enable", "enable", "disable"), "识别原文")
        self.assertEqual(stage("不要发", "要发", "不要发"), "排版引入")
        self.assertEqual(stage("原稿", "原稿", "原稿"), "原稿正确")
