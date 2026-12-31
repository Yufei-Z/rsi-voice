import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from feedback import placement
from offline.preferences import delta, shadow, simulate


def key(i, day=1):
    return f"录音/2026-01-{day:02d}/0800{i:02d}-123456.wav"


class PreferenceTests(unittest.TestCase):
    def test_manual_brackets_are_only_counted(self):
        rows = [(key(1), "请回电。", "请回电）"), (key(2, 2), "下班后。", "下班后）")]
        (pattern,) = shadow(rows, {}, set())["repeated"]["patterns"]
        self.assertEqual(pattern["clips"], 2)
        self.assertEqual(pattern["later"], {})

    def test_cross_day_mark_discovery_has_negative_controls(self):
        rows = [
            (key(0), "请回电。", "请回电！"),
            (key(1), "方便时回电。", "方便时回电！"),
            (key(2, 2), "明天下午。", "明天下午！"),
            (key(3, 2), "今天回电。", "明天回电。"),
            (key(4, 2), "看到请回复。", "看到请回复"),
            (key(5, 2), "放在这里。", "放在这里！"),
        ]
        entries = {
            key(2, 2): {"text": "明天下午。", "parenthesis": "open"},
            key(3, 2): {"text": "今天回电。", "parenthesis": "pair"},
            key(4, 2): {"text": "早期版本。", "parenthesis": "open"},
        }
        data = shadow(rows + [rows[0]], entries, {key(5, 2)})["repeated"]
        self.assertEqual(len(data["patterns"]), 1)
        first = data["patterns"][0]
        self.assertEqual(first["name"], "句末把「。」改成「！」")
        self.assertEqual((first["days"], first["clips"]), (2, 3))
        self.assertEqual(first["later"]["全部"], {"wins": 1, "ties": 1, "worse": 1})
        self.assertEqual(first["later"]["紧跟左括号且右侧为空"]["wins"], 1)
        self.assertEqual(first["later"]["已有成对括号"]["worse"], 1)
        self.assertEqual(shadow(rows[:2], {}, {})["repeated"]["patterns"], [])
        self.assertNotIn("回电", str(data))
        self.assertNotIn("录音", str(data))

    def test_cross_day_asr_counts_are_anonymous_and_not_a_dictionary(self):
        from edit_intent import ASR, identity

        rows = [
            (key(i, d), "那座青山很好看。", "那座清山很好看。")
            for i, d in enumerate([1, 1, 2])
        ]
        labels = {identity(*triple): [ASR] for triple in rows}
        early = shadow(rows, {}, {key(2, 2)}, labels=labels)["repeated"]
        self.assertEqual((early["suspected"], early["recurring"]), (2, 0))
        late = shadow(rows, {}, set(), labels=labels)["repeated"]
        self.assertEqual(late, {"suspected": 3, "recurring": 1, "patterns": []})
        different = (key(9, 3), "那座青山很好看。", "那座晴山很好看。")
        self.assertEqual(
            shadow(
                rows[:2] + [different],
                {},
                set(),
                labels={**labels, identity(*different): [ASR]},
            )["repeated"]["recurring"],
            0,
        )

    def test_check_parenthesis_uses_verified_indices_only(self):
        from feedback import parenthesis_context

        self.assertIsNone(parenthesis_context("左（", None))
        self.assertIsNone(parenthesis_context("左（", (1, 7)))
        self.assertEqual(parenthesis_context("左（", (2, 2)), "open")
        self.assertEqual(parenthesis_context("左（右", (2, 2)), "other")
        self.assertEqual(parenthesis_context("🚲(选中)后", (2, 4)), "pair")
        self.assertEqual(parenthesis_context("左（）右", (2, 2)), "pair")
        self.assertEqual(parenthesis_context("左（)右", (2, 2)), "other")
        self.assertEqual(parenthesis_context("", (0, 0)), "other")

    def test_short_period_benefits_and_harms(self):
        records = [
            (key(1), "明天来。", "明天来"),
            (key(2), "就先这样。", "先这样。"),
            (key(3, 2), "明天来。", "明天来"),
            (key(4, 2), "别急。很快就好。", "别急。很快就好"),
        ]
        entries = {
            key(1): {"text": records[0][1], "placement": "selection"},
            key(2): {"text": "另一段", "placement": "empty"},
            key(5): {"text": "未改稿。"},
            key(6, 5): {"text": "窗口外记录。"},
        }
        out = shadow(iter(records), entries, set())
        self.assertEqual(out["used"], 4)
        self.assertEqual(out["days"], 2)
        self.assertEqual(out["places"], {"替换选区": 1})
        self.assertNotIn("明天来", json.dumps(out, ensure_ascii=False))
        trials = {r["name"]: r for r in out["trials"]}
        short = trials["短句省略末句号"]
        self.assertEqual(short["early"], {"wins": 1, "worse": 1, "ties": 0, "saved": 0})
        self.assertEqual(short["later"]["wins"], 1)
        self.assertEqual(short["verdict"], "有反例")
        self.assertEqual(short["unlabelled"], 1)
        self.assertEqual(trials["所有陈述句省略末句号"]["later"]["wins"], 2)
        self.assertEqual(trials["短句省略末句号 · 替换选区"]["early"]["wins"], 1)

    def test_blind_and_conflicting_recordings_never_count(self):
        rows = [
            (key(1), "隔离。", "隔离"),
            (key(1), "隔离。", "不同"),
            (key(2), "重复。", "重复"),
            (key(2), "重复。", "重复"),
            (key(3), "冲突。", "冲突"),
            (key(3), "冲突。", "冲突！"),
            (key(4), "看这个。", "请看 https://example.com"),
            (key(5), "来" * 361 + "。", "来" * 361),
        ]
        out = shadow(rows, {key(1): {"text": "隔离。"}}, {key(1)})
        self.assertEqual(out["used"], 1)
        self.assertEqual(out["blind_edits"], 1)
        self.assertEqual(out["excluded"], 1)
        self.assertTrue(all(r["unlabelled"] == 0 for r in out["trials"]))
        self.assertTrue(all(r["later"]["wins"] == 0 for r in out["trials"]))

    def test_distinct_days_required_for_suggestion(self):
        rows = [(key(i), "还好吗？", "还好吗") for i in range(4)]
        result = shadow(rows, {}, set())
        self.assertEqual(result["trials"][0]["verdict"], "继续观察")
        rows += [(key(i, 2), "有什么事吗？", "有什么事吗") for i in range(2)]
        result = shadow(rows, {}, set())
        self.assertEqual(result["trials"][0]["verdict"], "值得复核")
        self.assertEqual(result["only_stop"], 6)

    def test_fail_closed_on_invalid_cohort(self):
        from offline.personal import INDEX

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "个人评测" / INDEX
            p.parent.mkdir()
            p.write_text("{}")
            self.assertEqual(simulate([], {}, Path(tmp)), {"blocked": True})
            p.unlink()
            p.symlink_to("missing")
            self.assertEqual(simulate([], {}, Path(tmp)), {"blocked": True})

    def test_position_has_no_text_or_length(self):
        self.assertEqual(placement("", (0, 0)), "empty")
        self.assertEqual(placement("字", (0, 0)), "middle")
        self.assertEqual(placement("🚲甲", (2, 2)), "append")
        self.assertEqual(placement("汉字", (0, 2)), "selection")
        for value in (None, (2, 1), (0, 100), ("", 2)):
            self.assertIsNone(placement("例", value))

    def test_same_edit_distance(self):
        from benchmarks.metric import distance

        for a in ("", "甲乙丙丁", "甲乙乙丁", "A。", "呀" * 35):
            for b in ("", "甲乙丙丁", "甲乙丁", "A！", "呀" * 30):
                self.assertEqual(delta(a, b), distance(a, b))

    def test_risk_is_counted_only(self):
        report = shadow([(key(1), "请打开第2组。", "请不要关闭第3组。")], {}, set())
        self.assertEqual(report["risk"], {"数字": 1, "否定词": 1, "开关或方向": 1})
        self.assertNotIn("打开", str(report))
        self.assertNotIn("关闭", str(report))

    def test_priorities_review_only_current_nonblind_items(self):
        from unittest.mock import patch

        from edit_intent import ASR, CHECK, identity
        from feedback import pending_path
        from feedback_report import prioritized
        from offline.preferences import review_order

        pairs = [(key(i), "早上好。", "下午好。") for i in range(4)]
        tags = {
            identity(*pairs[0]): [CHECK],
            identity(*pairs[2]): [ASR],
            identity(*pairs[3]): [ASR],
        }
        ordered = review_order(pairs, tags, {key(3)})
        self.assertEqual(len(ordered["asr"]), 1)
        self.assertEqual(len(ordered["risk"]), 1)
        self.assertNotIn("早上", str(ordered))
        self.assertNotIn("录音", str(ordered))
        files = [pending_path(k) for k, _, _ in pairs]
        with TemporaryDirectory() as folder:
            p = Path(folder) / "report.json"
            p.write_text(json.dumps({"preferences": {"priority": ordered}}))
            with patch("feedback_report.DATA", p):
                self.assertEqual(prioritized(files), [files[i] for i in (2, 0, 1, 3)])
                self.assertEqual(prioritized(files[:2]), files[:2])
                p.write_text("broken")
                self.assertEqual(prioritized(files), files)

    def test_blind_cases_excluded_from_profile(self):
        from unittest.mock import patch

        from eval_feedback import eligible_cases

        rows = [{"audio": key(i)} for i in range(4)]
        with patch("eval_feedback.get_cases", return_value=(rows[:2], rows[2:])):
            with patch("offline.preferences.holdout", return_value={key(1), key(2)}):
                self.assertEqual(eligible_cases({})[0], ([rows[0]], [rows[3]]))
            with patch("offline.preferences.holdout", side_effect=ValueError()):
                self.assertEqual(eligible_cases({}), (([], []), None))

    def test_history_distinguishes_signals_and_recorded_actions(self):
        from offline.preferences import repair_history

        visits = {
            key(1): {
                "transcript": "我们在楼上等，不对，在楼下等。",
                "repair_decision": "accepted",
            },
            key(2): {"transcript": "我说的对不对？", "repair_decision": "vetoed"},
            key(3): {"transcript": "周二出发，不对，周一出发。"},
            key(4): {"transcript": "转账三百元，不对，转账六百元。"},
        }
        out = repair_history(visits, {key(3)})
        self.assertEqual(
            out,
            {"examined": 3, "signals": 2, "eligible": 1, "accepted": 1, "vetoed": 1},
        )


class EndPolicyTests(unittest.TestCase):
    def setUp(self):
        words = ("改天细聊", "已经收到", "稍后联系", "明天见面")
        self.items = []
        self.meta = {}
        for i, word in enumerate(words):
            day = 1 + i // 2
            k = key(i, day)
            self.items.append(
                {
                    "audio": k,
                    "original": word + "。",
                    "corrected": word,
                    "kind": "style",
                    "saved_at": f"2026-01-{day:02d}T10:00:00+08:00",
                }
            )
            self.meta[k] = {"placement": "empty", "text": word + "。"}

    def test_two_later_different_confirmed_clips(self):
        from learning import period_policy

        self.assertTrue(period_policy(self.items, self.meta)["eligible"])
        self.assertFalse(period_policy(self.items[:3], self.meta)["eligible"])
        self.assertFalse(period_policy(self.items[:2] * 5, self.meta)["eligible"])
        self.assertFalse(
            period_policy(self.items[:3] + [self.items[2]], self.meta)["eligible"]
        )
        self.items[0]["saved_at"] = "2026-01-04T12:00:00+08:00"
        self.assertFalse(period_policy(self.items, self.meta)["eligible"])

    def test_same_words_or_unknown_placement_do_not_vote(self):
        from learning import period_policy

        final = self.items[-1]
        meta = self.meta[final["audio"]]
        meta["placement"] = "middle"
        self.assertFalse(period_policy(self.items, self.meta)["eligible"])
        meta["placement"] = "empty"
        final.update(original="改天细聊。", corrected="改天细聊")
        meta["text"] = final["original"]
        self.assertFalse(period_policy(self.items, self.meta)["eligible"])

    def test_negative_evidence_and_passive_veto(self):
        from learning import period_policy

        k = key(5, 3)
        self.meta[k] = {"placement": "empty", "text": "排版完成"}
        undo = (k, "排版完成", "排版完成。")
        self.assertFalse(period_policy(self.items, self.meta, [undo])["eligible"])
        self.assertFalse(
            period_policy(
                [],
                self.meta,
                [(r["audio"], r["original"], r["corrected"]) for r in self.items],
            )["eligible"]
        )
        self.meta[k]["text"] = "排版完成。"
        self.items.append(
            {
                "audio": k,
                "original": "排版完成。",
                "corrected": "排版完成。",
                "kind": "accepted",
                "saved_at": "2026-01-03T10:00:00",
            }
        )
        self.assertFalse(period_policy(self.items, self.meta)["eligible"])

    def test_runtime_only_marks_simple_statements(self):
        from unittest.mock import patch

        from learning import apply_preferences, short_statement

        self.assertTrue(short_statement("我已经收到。"))
        for t in (
            "快来。晚点走。",
            "几点出发。",
            "3号见。",
            "周三见。",
            "请关闭。",
            "你好？",
            "我不去。",
            "API可用。",
            "好。",
            "好" * 31 + "。",
        ):
            self.assertFalse(short_statement(t), t)
        with (
            TemporaryDirectory() as folder,
            patch("learning.PROFILE", Path(folder) / "profile") as p,
        ):
            from feedback import save_json

            options = {}
            for value in (None, "true", 1, False):
                save_json(p, {"omit_empty_period": value})
                apply_preferences("稍后联系。", options=options)
                self.assertFalse(options)
            save_json(p, {"omit_empty_period": True})
            self.assertEqual(
                apply_preferences("稍后联系。", options=options), "稍后联系。"
            )
            self.assertEqual(options, {"omit_empty_period": True})


class ReplayChecks(unittest.TestCase):
    def test_compare_hints_hides_text_and_refuses_to_credit_ambiguous_spans(self):
        from edit_intent import ASR
        from edit_intent import FORMAT as KIND
        from offline.recheck import AFTER, BEFORE, FORMAT, ROOT, compare_edits

        seen = []

        def predict(path):
            seen.append(path)
            return {
                "当前热词": "明天去书店看书。",
                "无热词": "明天去商店看书！",
                "Whisper": "不相关。",
            }

        report = compare_edits(
            [(key(1), "明天去书店看书。", "明天去商店看书！", [ASR, KIND])], predict
        )
        self.assertEqual(seen, [ROOT / key(1)])
        self.assertEqual(report["逐组"]["当前热词"][BEFORE], 1)
        self.assertEqual(report["逐组"]["无热词"][AFTER], 1)
        self.assertEqual(report["逐组"]["Whisper"][AFTER], 0)
        self.assertEqual(report["逐组"]["Whisper"][FORMAT], 1)
        self.assertEqual(report["与当前热词配对"]["无热词"]["原稿→改稿"], 1)
        self.assertNotIn("商店", str(report))
        self.assertNotIn(key(1), str(report))
