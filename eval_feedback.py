"""Offline replay on confirmed feedback. No editor access or writes to dictation history."""

import base64
import json
import math
import re
import wave
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from time import monotonic

from benchmark_layout import marks
from benchmark_revisions import distance
from edit_intent import classify_pending
from feedback import AUDIO_KEY, REPORTS, digest, journal_rows, pending_files, read_pending, save_json
from hotwords import apply_aliases, prompts
from inference import QASR, WHISPER, Engine
from journal import DIRECTORY
from layout import AUTO, OFF, QWEN, format_text
from learning import (
    LABELS,
    PROFILE,
    audit_reason,
    categories,
    clean,
    early_speech,
    hypotheses,
    recorded_after,
    revision_patterns,
    risks,
    signature,
    stage,
    verified_case,
    verified_spacing,
    period_policy,
)
from revisions import references, vocabulary

CACHE = REPORTS / "分项评测.json"
STRATEGIES = {
    "current": "Qwen · 手动词表",
    "plain": "Qwen · 无热词",
    "prompt": "Qwen · 提示词，不加权",
    "padding": "Qwen · 补 250 毫秒前导静音",
    "whisper": "Whisper · 手动词表",
    "basic": "Qwen · 基础排版",
    "punctuate": "Qwen · 强制断句",
    "verbatim": "Qwen · 保留口头停顿",
    "candidate": "Qwen · 新术语验证",
}


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return default


def history(directory=None, *, require_duration=False):
    """Legacy rows without timing can explain edits but cannot seed a blind replay."""
    entries = {}
    source = DIRECTORY if directory is None else directory
    for file in sorted(source.glob("????-??-??.jsonl")):
        for row in journal_rows(file):
            try:
                seconds = row.get("audio_seconds")
                if (
                    AUDIO_KEY.fullmatch(row.get("audio", ""))
                    and isinstance(row.get("text"), str)
                    and row["text"].strip()
                    and isinstance(row.get("transcript"), str)
                    and (
                        not require_duration and "audio_seconds" not in row
                        or type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0
                    )
                ):
                    entries.setdefault(row["audio"], row)
            except (TypeError, OverflowError):
                continue
    return entries


def valid_audio(path):
    return path.is_file() and not any(p.is_symlink() for p in (path, path.parent, path.parent.parent))


def get_cases(entries):
    cases = {}
    for r in read_json(LABELS, []):
        if r.get("audio") in entries and r.get("expected") and r.get("vocabulary"):
            key = r["audio"]
            cases[key] = dict(
                r, scope="terms", original=entries[key]["text"], transcript=entries[key]["transcript"]
            )
    styles = []
    for r in references(include_style=True).values():
        if r.get("kind") == "style":
            styles.append(r)
        else:
            cases[r["audio"]] = dict(r, scope="full")
    return list(cases.values()), styles


def project(text, row):
    # Evaluate just the corrected spans when the rest was never labelled.
    choices = sorted(row["vocabulary"], key=len, reverse=True)

    def pattern_for(w):
        pattern = re.escape(w).replace(r"\ ", r"\s*")
        return re.sub(r"(?<=[\u3400-\u9fff])(?=[a-zA-Z])", lambda _: r"\s*", pattern)

    pattern = "|".join(map(pattern_for, choices))
    return [
        re.sub(r"\s+", "", m[0]).lower()
        for m in re.finditer(r"(?<![a-zA-Z0-9_])(?:" + pattern + r")(?![a-zA-Z0-9_])", text, re.I)
    ]


def measure(text, row):
    if row["scope"] == "terms":
        actual = project(text, row)
        desired = [clean(w) for w in row["expected"]]
        return dict(
            errors=distance(actual, desired),
            count=len(desired),
            risk=int(bool(row.get("critical")) and actual != desired),
            observed=actual[:12],
        )
    ref = row["corrected"]
    left, right = marks(text), marks(ref)
    return dict(
        errors=distance(clean(text), clean(ref)),
        count=len(clean(ref)),
        risk=int(risks(text) != risks(ref)),
        hit=len(left & right),
        marks=len(left) + len(right),
        exact=text == ref,
    )


def load_audio(path):
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("unsupported audio")
        return f.readframes(f.getnframes())


def replay(engine, path, row, mode, manual, extra, memo):
    from voice import converter, recognize

    terms = [] if mode == "plain" else manual + (extra if mode == "candidate" else [])
    decoder = "current" if mode in ("basic", "punctuate", "verbatim") else mode
    if decoder not in memo:
        start = monotonic()
        if decoder in ("padding", "prompt"):
            pcm = (bytes(8000) if decoder == "padding" else b"") + load_audio(path)
            raw = engine.request(
                model=QASR,
                pcm=base64.b64encode(pcm).decode(),
                hotwords=prompts(terms),
                bias=decoder != "prompt",
            )
            raw = converter.convert(raw.strip())
        else:
            raw = recognize(path, WHISPER if decoder == "whisper" else QASR, engine, terms)
        memo[decoder] = (raw, monotonic() - start)
    raw, seconds = memo[decoder]
    t0 = monotonic()
    # For partial labels only ASR is scored, so an unlabelled sentence cannot
    # improve a model's apparent punctuation or character scores.
    if row["scope"] == "terms":
        output = raw
    else:
        fmt = {"basic": OFF, "punctuate": QWEN}.get(mode, AUTO)
        output = format_text(apply_aliases(raw, terms), fmt, engine, cleanup=mode != "verbatim")
    elapsed = seconds + monotonic() - t0
    raw_score = measure(raw, row)
    word_errors = {}
    for word in extra:
        pattern = re.compile(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", re.I)
        expected = len(pattern.findall(row.get("corrected", "")))
        word_errors[word] = [abs(len(pattern.findall(s)) - expected) for s in (raw, output)]

    def risk_signature(text):
        values = project(text, row) if row["scope"] == "terms" else risks(text)
        return digest(json.dumps(values, ensure_ascii=False))

    return dict(
        measure(output, row),
        ms=round(elapsed * 1000),
        asr_ms=round(seconds * 1000),
        risk_key=risk_signature(output),
        asr_risk_key=risk_signature(raw),
        asr_errors=raw_score["errors"],
        asr_risk=raw_score["risk"],
        words=word_errors,
    )


def modes(row, extra):
    options = ["current", "plain", "prompt", "padding", "whisper"]
    if row["scope"] == "full":
        options.extend(("basic", "punctuate", "verbatim"))
    if extra:
        options.append("candidate")
    return options


def version():
    root = Path(__file__).resolve().parent
    return digest(
        "".join(
            (root / name).read_text()
            for name in (
                "eval_feedback.py",
                "learning.py",
                "voice.py",
                "asr_hints.py",
                "inference.py",
                "hotwords.py",
                "layout.py",
                "parentheses.py",
                "self_repair.py",
                "refinement.py",
                "numerals.py",
                "hesitations.py",
                "spelling.py",
            )
        )
    )


def case_id(row, manual, extra, code):
    stat = (DIRECTORY / row["audio"]).stat()
    return digest(
        json.dumps([row, manual, extra, stat.st_size, stat.st_mtime_ns, code], sort_keys=True)
    )


def evaluate(rows, manual, extra, force=False):
    """Keep numeric results only. A new correction invalidates just that audio."""
    code = version()
    cache = {} if force else read_json(CACHE, {})
    runs, queue = {}, []
    for row in rows:
        path = DIRECTORY / row["audio"]
        if not valid_audio(path):
            continue
        key = case_id(row, manual, extra, code)
        result = cache.get(key, {})
        runs[row["audio"]] = result
        if not all(k in result for k in modes(row, extra)):
            queue.append((path, row, key, result))
    if queue:
        engine = Engine()
        try:
            engine.request(model=QASR, warm=True)
            for path, row, key, result in queue:
                memo = {}
                for mode in modes(row, extra):
                    if mode in result:
                        continue
                    try:
                        result[mode] = replay(engine, path, row, mode, manual, extra, memo)
                    except Exception as error:
                        print("跳过未完成的策略", mode, type(error).__name__, flush=True)
                cache[key] = result
                save_json(CACHE, cache)
        finally:
            engine.close()
    # Drop stale metrics after re-labelling, vocabulary changes or audio expiry.
    if cache:
        save_json(
            CACHE,
            {
                case_id(row, manual, extra, code): runs[row["audio"]]
                for row in rows
                if row["audio"] in runs and valid_audio(DIRECTORY / row["audio"])
            },
        )
    return runs


def summarize(rows, runs):
    scores = {}
    for mode in STRATEGIES:
        result = [runs.get(r["audio"], {}).get(mode) for r in rows]
        items = [res for res in result if res is not None]
        if not items:
            continue

        def total(field, items=items):
            return sum(item.get(field, 0) for item in items)

        scores[mode] = dict(
            n=len(items),
            risk=total("risk"),
            errors=total("errors"),
            count=total("count"),
            asr_errors=total("asr_errors"),
            asr_risk=total("asr_risk"),
            f1=round(2 * total("hit") / total("marks"), 3) if total("marks") else None,
            ms=round(median(x["ms"] for x in items)),
        )
    return scores


def promote(rows, runs, proposed):
    """Never use draft feedback, training cases or one successful replay to roll out."""
    if not proposed:
        return [], "暂无符合条件的新增术语。保留手动词表。"
    wins = Counter()
    latency = []
    for r in rows:
        result = runs.get(r["audio"], {})
        base, trial = result.get("current"), result.get("candidate")
        if not base or not trial:
            return [], "存在缺音频或未完成的对照，暂不采用。"
        if any(
            trial[k]
            and (
                not base[k]
                or not trial.get(k + "_key")
                or trial.get(k + "_key") != base.get(k + "_key")
            )
            for k in ("risk", "asr_risk")
        ):
            return [], "候选方案改变了关键项，且与校对结果不符，未自动采用。"
        if (
            trial["errors"] > base["errors"]
            or trial["asr_errors"] > base["asr_errors"]
            or trial["risk"] > base["risk"]
            or trial["asr_risk"] > base["asr_risk"]
            or trial.get("hit", 0) < base.get("hit", 0)
            or trial.get("marks", 0) - trial.get("hit", 0) > base.get("marks", 0) - base.get("hit", 0)
            or any(
                new > old
                for word in proposed
                for new, old in zip(trial["words"][word], base["words"][word], strict=True)
            )
        ):
            return [], "有样本出现退步，保留手动词表。"
        latency.append(trial["ms"] - base["ms"])
        if (
            r["scope"] != "full"
            or trial["risk"]
            or trial["asr_risk"]
            or trial["errors"] >= base["errors"]
            or trial["asr_errors"] >= base["asr_errors"]
        ):
            continue
        for word, cut in proposed.items():
            if (
                recorded_after(r, cut)
                and trial["words"][word] == [0, 0]
                and all(base["words"][word])
                and re.search(
                    r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", r["corrected"], re.I
                )
            ):
                wins[word] += 1
    if any(wins[w] < 2 for w in proposed):
        return [], "每个候选词还需要在发现之后录制的两条独立纠错上同时改善识别和最终文字。"
    if median(latency) > 150:
        return [], "候选方案耗时中位数增加超过 150 毫秒。"
    return list(proposed), "独立录音验证通过。附加词表可从菜单停用。"


def overview(entries, exclude=()):
    import numpy as np

    durations, early, available = [], 0, 0
    queue = []
    for key, row in sorted(entries.items(), reverse=True):
        if isinstance(row.get("asr_seconds"), (int, float)) and isinstance(
            row.get("format_seconds"), (int, float)
        ):
            durations.append(1000 * (row["asr_seconds"] + row["format_seconds"]))
        path = DIRECTORY / key
        if valid_audio(path):
            try:
                with wave.open(str(path)) as f:
                    near_start = early_speech(f.readframes(32000))
                    early += int(near_start)
                if key not in exclude:
                    issue = audit_reason(row.get("transcript"), row.get("text"), near_start)
                    if issue:
                        queue.append(dict(audio=key, priority=issue[0], reason=issue[1]))
                available += 1
            except (OSError, wave.Error, EOFError):
                pass
    return dict(
        logged=len(entries),
        audio=available,
        early=early,
        review=sorted(queue, key=lambda item: item["priority"])[:20],
        median_ms=round(median(durations)) if durations else "—",
        p95_ms=round(float(np.percentile(durations, 95))) if durations else "—",
    )


def pending_pairs(daily=None):
    journals = {}
    for p in pending_files():
        try:
            info = {}
            path, orig, corrected = read_pending(p, metadata=info, journals=journals)
            if daily is not None:
                try:
                    day = datetime.fromisoformat(info["saved_at"]).astimezone().date().isoformat()
                except (TypeError, ValueError):
                    day = "日期不明"
                item = daily.setdefault(day, {"clips": 0, "changes": 0})
                item["clips"] += 1
                item["changes"] += info["count"]
            yield str(path.relative_to(DIRECTORY)), orig, corrected
        except (ValueError, KeyError, TypeError, OSError):
            continue


def eligible_cases(entries):
    from offline.preferences import holdout
    try:
        held = holdout(REPORTS)
    except (ValueError, KeyError, AttributeError, OSError, TypeError, OverflowError):
        # A broken blind manifest also suspends automatic promotion.
        return ([], []), None
    rows, styles = get_cases(entries)
    return ([r for r in rows if r["audio"] not in held],
            [r for r in styles if r["audio"] not in held]), held


def build_report(summary=False, force=False):
    import fcntl

    from feedback_report import DATA, render

    REPORTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (REPORTS / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = history()
        (rows, styles), held = eligible_cases(entries)
        full = [r for r in rows if r["scope"] == "full"]
        terms = [r for r in rows if r["scope"] == "terms"]
        manual = vocabulary()
        eligible = hypotheses(full, manual)
        proposed = dict(list(eligible.items())[: max(0, min(3, 32 - len(manual)))]) if manual else {}
        at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
        prev = read_json(DATA, {})
        if not prev:
            summary = False
        if not summary:
            runs = evaluate(rows, manual, list(proposed), force)
            # Expired WAVs retain their text labels, but cannot be new wins.
            available = [r for r in rows if r["audio"] in runs]
            selected, decision = promote(available, runs, proposed)
            if manual != vocabulary() or eligible_cases(history()) != ((rows, styles), held):
                raise RuntimeError("feedback changed during evaluation")
            case = verified_case(full + styles)
            spacing = verified_spacing(full + styles)
            if held is None:
                decision = "盲听清单无法校验，保留之前的个人偏好，不启用新规则。"
            cases = []
            for r in terms:
                variants = runs.get(r["audio"], {})
                result = variants.get("current")
                name = Path(r["audio"])
                cases.append(
                    dict(
                        time=name.parent.name
                        + " "
                        + datetime.strptime(name.stem, "%H%M%S-%f").strftime("%H:%M:%S"),
                        original=project(r["original"], r),
                        expected=r["expected"],
                        all_risky=all(variants.get(m, {}).get("risk") for m in modes(r, [])),
                        available=bool(result),
                        errors=result["errors"] if result else None,
                        observed=result["observed"] if result else [],
                    )
                )
            result = dict(
                terms=summarize(terms, runs),
                full=summarize(full, runs),
                missing=sum(
                    not all(k in runs.get(r["audio"], {}) for k in modes(r, proposed)) for r in rows
                ),
                cases=cases,
                decision=decision,
                selected=selected,
                proposed=list(proposed),
                case=case,
                spacing=spacing,
                replayed_at="最近核对回放结果于 " + at + "。",
            )
        else:
            result = prev
        result["pending_days"] = {}
        pending = list(pending_pairs(result["pending_days"]))
        from offline.preferences import simulate
        policy = period_policy(full + styles, entries, (
            row for row in pending if held is not None and row[0] not in held
        ))
        if not summary and held is not None:
            save_json(
                PROFILE, dict(base=signature(manual), terms=selected, case=case,
                              spacing=spacing, evaluated_at=at, omit_empty_period=policy["eligible"])
            )
        profile = read_json(PROFILE, {})
        active = isinstance(profile, dict) and profile.get("omit_empty_period") is True
        if active and not policy["eligible"]:
            # An undo or a changed holdout should stop the live rule on the
            # next background summary, without running any ASR jobs.
            profile["omit_empty_period"] = False
            save_json(PROFILE, profile)
            active = False
        result["period_policy"] = dict(policy, active=active)
        # Diagnostic only. Unverified edits never populate the active profile.
        # These are hypotheses about individual edits. Keep them out of the
        # reference set and user profile, even on a forced replay.
        labels = classify_pending(pending, {} if force else prev.get("edit_labels", {}), Engine)
        result["preferences"] = simulate(pending, entries, REPORTS, labels=labels)
        result["edit_labels"] = labels
        result["edit_counts"] = dict(Counter(
            label for row in labels.values() for label in row
        ))
        pairs = {
            "pending": [(a, b) for _, a, b in pending],
            "verified": [(r["original"], r["corrected"]) for r in full],
            "style": [(r["original"], r["corrected"]) for r in styles],
        }
        result.update({k: len(p) for k, p in pairs.items()})
        result["categories"] = {
            key: dict(Counter(tag for a, b in items for tag in categories(a, b)))
            for key, items in pairs.items()
        }
        result["patterns"] = {
            key: dict(Counter(tag for a, b in items for tag in revision_patterns(a, b)))
            for key, items in pairs.items()
        }
        result["stages"] = dict(
            Counter(stage(r.get("transcript"), r["original"], r["corrected"]) for r in full)
        )
        result["pending_stages"] = dict(
            Counter(stage(entries.get(k, {}).get("transcript"), a, b) for k, a, b in pending)
        )
        exclude = {r["audio"] for r in full + styles} | {k for k, _, _ in pending}
        result["overview"] = overview(entries, exclude | (held if held is not None else set(entries)))
        result["at"] = at
        result["advice"] = recommendations(result)
        save_json(DATA, result)
        render(result, STRATEGIES)
        return result


def recommendations(data):
    tips = []
    terms = data["terms"].get("current", {})
    full = data["full"].get("current", {})
    if any(c.get("all_risky") for c in data["cases"]):
        tips.append(
            "有方向词在五种识别方案下都没听对。先检查录音开头，等浮窗的麦克风连接提示消失后再说。听写会提示核对部分高风险首词，保留原结果供你决定。"
        )
    elif terms.get("risk", 0) + full.get("risk", 0):
        tips.append(
            "优先核对方向、否定和数字。录音开始就说话时注意首词，听写会在浮窗提示部分高风险开头。不会自动替换反义词。"
        )
    if terms and data["terms"].get("plain", {}).get("n") == terms["n"]:
        diff = data["terms"]["plain"]["errors"] - terms["errors"]
        if diff:
            tips.append(
                f"在重点词样本中，当前词表比不使用热词{'少' if diff > 0 else '多'} {abs(diff)} 次编辑。"
                + ("建议保留现有提示。" if diff > 0 else "请复查词表中容易混淆的词。")
            )
    if full:
        for key, message in [
            ("whisper", "在这些样本上 Whisper 识别错误较少，可在菜单手动对比。"),
            ("padding", "前导静音改善了部分样本，可优先检查麦克风启动。"),
            ("verbatim", "保留口头停顿时错误较少，可检查是否误删了指代或回应。"),
            ("basic", "基础排版效果更好，建议检查排版阶段的误改。"),
            ("punctuate", "强制断句改善了标点，可对比排版耗时。"),
        ]:
            alt = data["full"].get(key)
            if (
                alt
                and alt["n"] == full["n"]
                and alt["risk"] <= full["risk"]
                and (
                    alt["errors"] < full["errors"]
                    if key != "punctuate"
                    else alt["errors"] <= full["errors"] and (alt["f1"] or 0) > (full["f1"] or 0)
                )
            ):
                tips.append(message)
    if data["stages"].get("排版引入", 0):
        tips.append("有修订在排版前更接近正确原话，建议优先检查断句、停顿清理和术语别名。")
    patterns = data["patterns"]["verified"]
    if patterns.get("合并断句", 0) >= 2:
        tips.append("你多次把分开的句子合在一起。建议核对分片边界和连接词附近的句号。")
    if patterns.get("拆分长句", 0) >= 2:
        tips.append("你多次给长句补断句。可重点比较智能断句和强制断句的标点成绩与耗时。")
    if patterns.get("保留语气词", 0) >= 2:
        tips.append("你多次补回语气词。建议核查停顿清理是否误删了有意义的回应。")
    if data.get("case"):
        tips.append(
            "通过后续修改验证的大小写偏好有 "
            + "、".join(f"{a} → {b}" for a, b in data["case"].items())
            + "。"
        )
    if data.get("spacing"):
        tips.append(
            "已验证中英间距偏好，"
            + "、".join(w + (" 与中文空一格" if s else " 紧贴中文") for w, s in data["spacing"].items())
            + "。"
        )
    if data["pending"]:
        priority = data["categories"]["pending"]
        if any(priority.get(k) for k in ("方向词", "否定", "数字")):
            tips.append("有涉及方向词、否定或数字的候选，请优先核对。")
        elif priority:
            tips.append(
                "待确认修改中最常见的类别是" + max(priority, key=priority.get) + "。复核后再用于评测。"
            )
        if data["pending_stages"].get("排版引入"):
            tips.append("部分自动记录的改动与原始识别一致，可能是排版误改。")
    if data["proposed"]:
        tips.append("参与独立验证的候选术语有 " + "、".join(data["proposed"]) + "。")
    tips.append(data["decision"])
    if data["selected"]:
        tips.append("通过验证的附加词为 " + "、".join(data["selected"]) + "。")
    return tips


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = build_report(summary=args.summary, force=args.force)
    print(
        "整段纠错", result["verified"], "重点词样本", len(result["cases"]), "待确认", result["pending"]
    )
