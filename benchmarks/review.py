"""Evaluate the draft shown in the menu and a hypothetical warning-based fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from collections import Counter
from pathlib import Path

from benchmarks.agent import private_home
from benchmarks.evaluate import export, results, signature
from benchmarks.fetch import CACHE, aasr_records, fleurs_records
from benchmarks.metric import distance
from benchmarks.score import check_ids, normalize, paired, pct


def tag(dataset):
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(signature(dataset).encode())
    for name in (
        "benchmarks/review.py",
        "benchmarks/refiner.py",
        "polish_preview.py",
        "learning.py",
    ):
        h.update((root / name).read_bytes())
    return h.hexdigest()


def key_for(raw):
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def summarize(dataset, rows, samples):
    """A user can always keep the original when the preview is unavailable."""
    check_ids(rows, samples)
    if dataset not in ("aasr", "fleurs") or not rows:
        raise ValueError("Unknown or empty suite")
    from polish_preview import warnings

    base, all_drafts, quiet = [], [], []
    alerts = Counter()
    skipped = flagged = unchanged = 0
    for row in rows:
        result = samples[row["audio"]]
        original, draft = result["original"], result["draft"]
        skipped += not draft
        unchanged += bool(draft) and original == draft
        flags = warnings(original, draft) if draft else []
        alerts.update(flags)
        flagged += bool(flags)
        base.append(original)
        all_drafts.append(draft or original)
        quiet.append(draft if draft and not flags else original)
    report = {
        "n": len(rows),
        "warnings": flagged,
        "unchanged": unchanged,
        "unavailable": skipped,
        "alerts": dict(alerts),
    }
    groups = [r["oral"] for r in rows] if dataset == "fleurs" else None
    for punctuation, label in [(False, "body"), (True, "surface")]:
        key = "oral" if groups and not punctuation else "clean"
        targets = [normalize(r[key], punctuation) for r in rows]
        lengths = list(map(len, targets))

        def errors(outputs, punctuation=punctuation, targets=targets):
            return [
                distance(t, normalize(v, punctuation))
                for t, v in zip(targets, outputs, strict=True)
            ]

        initial = errors(base)
        summary = {"baseline_edit_pct": pct(sum(initial), sum(lengths))}
        for name, output in (("preview", all_drafts), ("quiet_only", quiet)):
            counts = errors(output)
            summary[name] = {
                "edit_pct": pct(sum(counts), sum(lengths)),
                "paired": paired(counts, initial, lengths, clusters=groups),
            }
        report[label] = summary
    return report


def replay(root, dataset, engine, pause=None):
    from benchmarks.refiner import output_tag, source_hash
    from layout import AUTO, REFINER, format_text
    from polish_preview import sections

    rows = (aasr_records if dataset == "aasr" else fleurs_records)(root)
    raw = results(root / f"{dataset}-results.jsonl", signature(dataset))
    check_ids(rows, raw)
    existing = {}
    if dataset == "aasr":
        existing = results(root / "refined.jsonl", output_tag())
        check_ids(rows, existing)
        if any(existing[k]["input_hash"] != source_hash(v) for k, v in raw.items()):
            raise ValueError("Refiner input changed")

    stamp = tag(dataset)
    path = root / f"menu-{dataset}.jsonl"
    cache = results(path, stamp)
    if not set(cache) <= set(raw) or any(
        v["source"] != key_for(raw[k]) for k, v in cache.items()
    ):
        raise ValueError("Stale review cache")

    cancel = threading.Event()
    for i, row in enumerate(rows, 1):
        key = row["audio"]
        if key in cache:
            continue
        while pause and pause.exists():
            time.sleep(1)
        text = raw[key]["qwen"]["text"]
        if dataset == "aasr":
            original = raw[key]["qwen_auto"]["text"]
        else:
            original = format_text(text, AUTO, engine) if text else ""

        def generate(part, key=key, text=text):
            # The same pinned deterministic prompt. Reuse only identical inputs.
            if key in existing and part == text:
                return existing[key]["qwen_refiner"]["text"]
            return engine.request(model=REFINER, text=part)

        draft = sections(original, generate, cancel)
        item = {
            "id": key,
            "signature": stamp,
            "source": key_for(raw[key]),
            "original": original,
            "draft": draft,
        }
        export(path, item)
        cache[key] = item
        if i % 25 == 0 or i == len(rows):
            print(dataset, i, "/", len(rows), flush=True)
    report = summarize(dataset, rows, cache)
    report["code_signature"] = stamp
    if dataset == "aasr":
        same = [r for r in rows if r["oral"] == r["clean"]]
        report["verbatim"] = summarize(
            dataset, same, {r["audio"]: cache[r["audio"]] for r in same}
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    root = args.cache.resolve()
    with private_home(root):
        from benchmarks.refiner import MODEL_VERSION, prepare
        from inference import Engine

        prepare(root, fetch=False)
        engine = Engine()
        try:
            report = {
                ds: replay(root, ds, engine, args.pause_file)
                for ds in ("aasr", "fleurs")
            }
        finally:
            engine.close()
    report["revision"] = MODEL_VERSION
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
