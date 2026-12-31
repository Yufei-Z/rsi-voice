"""Private, edit-independent sampling and blind review. No training or uploads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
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
                "exact",
                "edits",
                "characters",
                "edit_pct",
            )
        }
    return {
        "抽样": len(spec["clips"]),
        "标注": len(rows),
        "跳过": list(answers.values()).count(None),
        "未处理": len(spec["clips"]) - len(answers),
        "成稿对比": stats,
        "逐段比较": dict(wins),
        "说明": "只有已标注段参与配对。历史稿来自真实使用，候选为整段离线回放，不含光标、上屏或原始设备。未标注段不算正确。",
    }


def main():
    from eval_feedback import history

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--score", type=Path, help="Local review JSON, never published or promoted"
    )
    p.add_argument("--whisper", action="store_true")
    p.add_argument(
        "--refiner", action="store_true", help="Compare optional local Refiner"
    )
    args = p.parse_args()
    entries = history()
    if not args.score:
        spec = freeze(entries)
        atomic_write(FOLDER / PAGE, review_page(spec))
        print(
            f"{len(spec['clips'])}/{spec['population']} clips, {sum(c['seconds'] for c in spec['clips']):.1f} seconds"
        )
        return
    spec = read_manifest(FOLDER / INDEX)
    if args.score.is_symlink() or args.score.stat().st_size > 2_000_000:
        raise ValueError("Invalid review file")
    answers = labels(spec, json.loads(args.score.read_text(encoding="utf8")))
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
