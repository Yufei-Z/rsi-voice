"""Compare one guarded deletion to automatic punctuation and manual full rewriting."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.agent import private_home
from benchmarks.evaluate import RATE, export, load_rows, pcm16, results, signature
from benchmarks.fetch import CACHE, aasr_records, fleurs_records
from benchmarks.metric import distance
from benchmarks.score import check_ids, normalize, paired, pct
from numerals import DIGITS, _integer

NUMBER = re.compile(f"[0-9{DIGITS}十百千]+")
PIN = Path(__file__).with_name("repair-cases.json")


def digits(s):
    """Diagnostic only. Compare equivalent integer spellings without changing scores."""
    return NUMBER.sub(lambda m: _integer(m[0]) or m[0], s)


def subsequence(a, b):
    it = iter(b)
    return all(letter in it for letter in a)


def change_type(before, after):
    """Exclusive, ordered descriptions of edits, without guessing model intent."""
    if before == after:
        return "same"
    if digits(before) == digits(after):
        return "integer_spelling"
    if NUMBER.sub("#", before) == NUMBER.sub("#", after):
        return "other_numeric"
    if subsequence(after, before):
        return "deletion"
    if subsequence(before, after):
        return "insertion"
    return "mixed"


def compare(dataset, rows, samples):
    check_ids(rows, samples)
    if dataset not in {"aasr", "fleurs"} or not rows:
        raise ValueError("Expected an entire known suite")
    targets = [
        normalize(row["oral" if dataset == "fleurs" else "clean"]) for row in rows
    ]
    lengths = [len(t) for t in targets]
    clusters = [row["oral"] for row in rows] if dataset == "fleurs" else None
    values = [samples[row["audio"]] for row in rows]
    baseline = [normalize(x["original"]) for x in values]
    base = [distance(t, b) for t, b in zip(targets, baseline, strict=True)]
    report = {
        "n": len(rows),
        "characters": sum(lengths),
        "baseline_errors": sum(base),
        "baseline_body_pct": pct(sum(base), sum(lengths)),
        "decisions": dict(Counter(x["action"] for x in values)),
        "preview_missing": sum(not x["draft"] for x in values),
    }
    for field in ("repaired", "draft"):
        proposed = [normalize(x[field] or x["original"]) for x in values]
        counts = [distance(t, b) for t, b in zip(targets, proposed, strict=True)]
        groups = defaultdict(Counter)
        for old, new, x, y in zip(baseline, proposed, base, counts, strict=True):
            side = "better" if y < x else "worse" if y > x else "tied"
            if x != y:
                out = groups[change_type(old, new)]
                out[side] += 1
                out["exact_lost"] += int(x == 0 and y > 0)
                out["net_edits"] += y - x
        report[field] = {
            "errors": sum(counts),
            "body_pct": pct(sum(counts), sum(lengths)),
            "paired": paired(counts, base, lengths, clusters=clusters),
            "edits_added": sum(
                max(0, y - x) for x, y in zip(base, counts, strict=True)
            ),
            "edits_saved": sum(
                max(0, x - y) for x, y in zip(base, counts, strict=True)
            ),
            "change_types": dict(groups),
        }
    return report


def propose_output(raw, original, engine):
    from layout import AUTO, format_text
    from self_repair import propose

    if not propose(raw):
        return original, "skipped"
    audit = {}
    result = format_text(raw, AUTO, engine, audit=audit)
    return result, audit.get("refinement", "skipped")


def record(raw, engine):
    from layout import AUTO, REFINER, format_text
    from polish_preview import sections

    original = format_text(raw, AUTO, engine, repair=False) if raw else ""
    draft = sections(
        original, lambda x: engine.request(model=REFINER, text=x), threading.Event()
    )
    result, action = propose_output(raw, original, engine)
    return {"original": original, "draft": draft, "repaired": result, "action": action}


def corpus(dataset, root, engine):
    import hashlib

    from scipy.io import wavfile

    from inference import QASR
    from voice import recognize

    rows = load_rows(dataset, root)
    base = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(signature(dataset).encode())
    for name in ("benchmarks/repairs.py", "benchmarks/refiner.py", "polish_preview.py"):
        digest.update((base / name).read_bytes())
    checkpoint = root / f"repair-{dataset}-{digest.hexdigest()[:16]}.jsonl"
    prior = results(checkpoint, digest.hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "utterance.wav"
        for row in rows:
            key = row["audio"]
            if key in prior:
                continue
            wavfile.write(path, RATE, pcm16(root / key, row.get("frames")))
            raw = recognize(path, QASR, engine, [])
            prior[key] = dict(
                id=key, signature=digest.hexdigest(), **record(raw, engine)
            )
            export(checkpoint, prior[key])
    ordered = (aasr_records if dataset == "aasr" else fleurs_records)(root)
    return compare(dataset, ordered, prior)


def text_controls(rows, decide):
    from self_repair import correct

    seen = set()
    groups = defaultdict(Counter)
    for item in rows:
        raw, target = item["text"], item["expected"]
        if not raw or not target or item["id"] in seen:
            raise ValueError("Bad control or repeated id")
        seen.add(item["id"])
        group = item["group"]
        if (raw != target) != (group in ("restart", "repair")):
            raise ValueError("Invalid target for this group")
        result, status = correct(raw, decide)
        counter = groups[group]
        counter["n"] += 1
        counter["correct"] += int(result == target)
        counter["unresolved"] += int(result == raw != target)
        counter["incorrect_change"] += int(result != raw and result != target)
        counter[status] += 1
    return dict(groups)


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["controls", "aasr", "fleurs"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    root = args.cache.resolve()
    with private_home(root):
        from inference import Engine, offline_environment
        from layout import QWEN

        os.environ.update(offline_environment())
        engine = Engine()
        try:
            if args.dataset == "controls":
                rows = json.loads(PIN.read_text(encoding="utf8"))
                out = text_controls(
                    rows, lambda pair: engine.request(model=QWEN, repair=pair)
                )
            else:
                from benchmarks.refiner import prepare

                prepare(root, fetch=False)
                out = corpus(args.dataset, root, engine)
            print(json.dumps(out, ensure_ascii=False, indent=2))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
