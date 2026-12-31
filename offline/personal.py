"""Private, edit-independent sampling and blind review. No training or uploads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from benchmarks.tasks import score, summarize
from feedback import AUDIO_KEY, REPORTS, atomic_write, digest
from journal import DIRECTORY

FOLDER = REPORTS / "个人评测"
SEED = "yipai/01/blind"
COUNT = 40
INDEX = "固定抽样.json"
PAGE = "盲听标注.html"


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(entries, folder=FOLDER, root=DIRECTORY):
    """Draw once from recordings, without receiving (or querying) edits or labels."""
    from eval_feedback import valid_audio

    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / INDEX
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("Unsafe manifest")
    if path.exists():
        return read_manifest(path)
    names = sorted(
        (k for k in entries if AUDIO_KEY.fullmatch(k) and valid_audio(root / k)),
        key=lambda k: digest(SEED + "/" + k),
    )
    if len(names) < COUNT:
        raise ValueError(f"At least {COUNT} unexpired recordings required")
    clips = []
    for i, key in enumerate(names[:COUNT]):
        row = entries[key]
        clips.append(
            {
                "id": f"{i + 1:02d}",
                "audio": key,
                "sha256": fingerprint(root / key),
                "baseline": digest(row["text"]),
                "seconds": round(float(row["audio_seconds"]), 2),
            }
        )
    spec = {"seed": SEED, "population": len(names), "clips": clips}
    data = dict(spec, cohort=digest(json.dumps(spec, sort_keys=True)))
    # An earlier draw is never replaced by a more convenient sample.
    with path.open("x", encoding="utf8") as f:
        path.chmod(0o600)
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def read_manifest(path):
    if path.is_symlink():
        raise ValueError("Unsafe manifest")
    content = json.loads(path.read_text(encoding="utf8"))
    cohort = content.pop("cohort")
    clips = content["clips"]
    if (
        cohort != digest(json.dumps(content, sort_keys=True))
        or content["seed"] != SEED
        or len(clips) != COUNT
        or {c["id"] for c in clips} != {f"{i + 1:02d}" for i in range(COUNT)}
        or len({c["audio"] for c in clips if AUDIO_KEY.fullmatch(c["audio"])}) != COUNT
        or not all(math.isfinite(c["seconds"]) and c["seconds"] >= 0 for c in clips)
    ):
        raise ValueError("Invalid cohort")
    return dict(content, cohort=cohort)


def review_page(spec):
    view = {
        "cohort": spec["cohort"],
        "clips": [{k: c[k] for k in ("id", "audio", "seconds")} for c in spec["clips"]],
    }
    data = json.dumps(view, ensure_ascii=False).replace("<", r"\u003c")
    return (
        Path(__file__)
        .with_name("review.html")
        .read_text(encoding="utf8")
        .replace("__COHORT__", data)
    )


def labels(spec, doc):
    if doc.get("cohort") != spec["cohort"] or not isinstance(doc.get("answers"), list):
        raise ValueError("Wrong cohort")
    valid = {c["id"] for c in spec["clips"]}
    out = {}
    for row in doc["answers"]:
        key, text = row["id"], row["text"]
        if key not in valid or key in out:
            raise ValueError("Unexpected or duplicated label")
        if text is not None and (
            not isinstance(text, str) or not text.strip() or len(text) > 4096
        ):
            raise ValueError("Invalid label")
        out[key] = text
    return out


def read_labels(spec, path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Invalid review file")
    return labels(spec, json.loads(path.read_text(encoding="utf8")))


def checked(spec, entries, answers, root=DIRECTORY):
    from eval_feedback import valid_audio

    for clip in spec["clips"]:
        key, tag = clip["audio"], clip["id"]
        if tag not in answers or answers[tag] is None:
            continue
        path = root / key
        if (
            not valid_audio(path)
            or fingerprint(path) != clip["sha256"]
            or key not in entries
            or digest(entries[key]["text"]) != clip["baseline"]
        ):
            raise ValueError(
                "A labelled recording expired or changed. No partial score."
            )
        yield path, entries[key], answers[tag]


@dataclass(frozen=True)
class EditorResult:
    text: str
    delivery: dict


OBSERVATIONS = (
    "first_preview_ms",
    "paste_ms",
    "verify_ms",
    "clipboard_restored",
    "single_event",
    "matched_readback",
    "fallback",
    "guarded",
)


def paired(spec, entries, answers, predict, root=DIRECTORY):
    rows = list(checked(spec, entries, answers, root))
    if not rows:
        raise ValueError("No reviewed targets")
    measured = {"已上屏或保存的旧稿": []}
    wins = Counter()
    for path, row, target in rows:
        task = {"expected": target}
        old = score(task, row["text"])
        measured["已上屏或保存的旧稿"].append(old)
        for name, value in predict(path).items():
            if isinstance(value, EditorResult):
                trial = score(task, value.text)
                metrics = value.delivery
                if metrics["landed"] != trial["landed"]:
                    raise ValueError("Editor observation disagrees with the final text")
                trial.update({k: metrics[k] for k in OBSERVATIONS if k in metrics})
            else:
                trial = score(task, value)
            measured.setdefault(name, []).append(trial)
            delta = trial["edits"] - old["edits"]
            wins[name + ("改善" if delta < 0 else "退步" if delta > 0 else "持平")] += 1
    if any(len(items) != len(rows) for items in measured.values()):
        raise ValueError("Unpaired candidates")
    stats = {}
    for name, items in measured.items():
        summary = summarize(items)
        stats[name] = {
            k: summary[k]
            for k in (
                "n",
                "content",
                "surface",
                "optional_stop",
                "exact",
                "edits",
                "characters",
                "edit_pct",
            )
        }
        if "matched_readback" in summary:
            stats[name]["landed"] = summary["landed"]
            stats[name].update({k: summary[k] for k in OBSERVATIONS if k in summary})
    return {
        "抽样": len(spec["clips"]),
        "标注": len(rows),
        "跳过": list(answers.values()).count(None),
        "未处理": len(spec["clips"]) - len(answers),
        "成稿对比": stats,
        "逐段比较": dict(wins),
        "说明": "只有已标注段参与配对。历史稿来自真实使用，候选为整段离线回放，不含光标、上屏或原始设备。未标注段不算正确。",
    }


def recent_counts(entries, edits, days, *, today=None, root=DIRECTORY, folder=FOLDER):
    """Read-only coverage report. No audio is opened or fed to a model."""
    from edit_intent import LABELS
    from eval_feedback import valid_audio
    from feedback import patch_for

    if not 1 <= days <= 365:
        raise ValueError("Expected 1 to 365 local calendar days")
    end = today or date.today()
    fields = (
        "听写",
        "仍有录音",
        "有修改",
        "修改处数",
        "可回放且未留作盲听",
        "对应修改处数",
    )
    daily = {
        (end - timedelta(days=i)).isoformat(): Counter(dict.fromkeys(fields, 0))
        for i in reversed(range(days))
    }
    manifest = folder / INDEX
    held = set()
    if manifest.exists():
        held = {c["audio"] for c in read_manifest(manifest)["clips"]}
    available = set()
    for key in entries:
        if not AUDIO_KEY.fullmatch(key) or key.split("/")[1] not in daily:
            continue
        day = daily[key.split("/")[1]]
        day["听写"] += 1
        if valid_audio(root / key):
            day["仍有录音"] += 1
            available.add(key)
    labels = Counter()
    seen = set()
    for key, _, before, after, tags in edits:
        if key not in entries or not AUDIO_KEY.fullmatch(key) or key in seen:
            continue
        day = daily.get(key.split("/")[1])
        if day is None:
            continue
        patch = patch_for(before, after)
        if not patch:
            continue
        seen.add(key)
        day["有修改"] += 1
        day["修改处数"] += len(patch)
        if key in available and key not in held:
            day["可回放且未留作盲听"] += 1
            day["对应修改处数"] += len(patch)
        # Never expose unrecognized data from a stale local classifier cache.
        if not isinstance(tags, list) or len(tags) != len(patch):
            labels["未分类"] += len(patch)
        else:
            for tag in tags:
                labels[tag if isinstance(tag, str) and tag in LABELS else "未分类"] += 1
    return {
        "每日": daily,
        "合计": {k: sum(day[k] for day in daily.values()) for k in fields},
        "修改初判": labels,
        "说明": "按录音日期去重，只统计能和原稿匹配的待确认修改。未观察到修改的听写，正确与否未知。",
    }


def main():
    from eval_feedback import history

    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--score", type=Path, help="Local review JSON, never published or promoted"
    )
    action.add_argument(
        "--counts",
        type=int,
        metavar="DAYS",
        help="Aggregate recent local edits without inference",
    )
    p.add_argument("--whisper", action="store_true")
    p.add_argument(
        "--refiner", action="store_true", help="Compare optional local Refiner"
    )
    args = p.parse_args()
    entries = history(require_duration=True)
    if args.counts is not None:
        from offline.check_refiner import candidates

        if not 1 <= args.counts <= 365 or args.whisper or args.refiner:
            p.error("--counts takes 1 to 365 days and runs without model options")
        report = recent_counts(entries, candidates(with_keys=True), args.counts)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if not args.score:
        spec = freeze(entries)
        atomic_write(FOLDER / PAGE, review_page(spec))
        print(
            f"{len(spec['clips'])}/{spec['population']} clips, {sum(c['seconds'] for c in spec['clips']):.1f} seconds"
        )
        return
    spec = read_manifest(FOLDER / INDEX)
    answers = read_labels(spec, args.score)
    from hotwords import apply_aliases
    from inference import QASR, WHISPER, Engine
    from layout import AUTO, format_text
    from revisions import vocabulary
    from voice import recognize

    engine = Engine()
    words = vocabulary()

    def predict(path):
        out = {}
        for model in [QASR, WHISPER] if args.whisper else [QASR]:
            raw = recognize(path, model, engine, words)
            out[model] = format_text(apply_aliases(raw, words), AUTO, engine)
            if args.refiner:
                from layout import REFINER

                out[model + " + Refiner"] = format_text(
                    apply_aliases(raw, words), REFINER, engine
                )
        return out

    try:
        report = paired(spec, entries, answers, predict)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
