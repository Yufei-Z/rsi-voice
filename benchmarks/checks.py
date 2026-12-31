"""Paired diagnostics on public corpora. Export aggregate counts, never transcripts."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from benchmarks.evaluate import results, signature
from benchmarks.fetch import CACHE, aasr_records, fleurs_records
from benchmarks.metric import distance
from benchmarks.refiner import output_tag, source_hash
from benchmarks.score import check_ids, normalize, paired, pct
from learning import risks
from numerals import normalize_numbers
from refinement import restricted


def digits(text):
    return re.findall(r"[0-9]+", unicodedata.normalize("NFKC", text))


def number_check(references, raw):
    stats = Counter()
    old, new, lengths, keys = [], [], [], []
    for target, text in zip(references, raw, strict=True):
        candidate = normalize_numbers(text)
        expected, previous, after = map(digits, (target, text, candidate))
        stats["clips"] += 1
        stats["changed"] += candidate != text
        if expected:
            stats["with_digits"] += 1
            stats["match_before"] += previous == expected
            stats["match_after"] += after == expected
            stats["improved"] += previous != expected == after
            stats["regressed"] += previous == expected != after
        else:
            stats["without_digits"] += 1
            stats["unexpected_before"] += bool(previous)
            stats["unexpected_after"] += bool(after)
            if after and not previous:
                # A written-out number in the reference can legitimately be
                # rendered as digits. This extra check never alters the score.
                stats["new_digit_form"] += 1
                stats["new_form_matches_formatted_reference"] += (
                    after == digits(normalize_numbers(target))
                )
        ref = normalize(target, True)
        old.append(distance(ref, normalize(text, True)))
        new.append(distance(ref, normalize(candidate, True)))
        lengths.append(len(ref))
        keys.append(normalize(target))
    return {
        **stats,
        "before_edit_pct": pct(sum(old), sum(lengths)),
        "after_edit_pct": pct(sum(new), sum(lengths)),
        "paired": paired(new, old, lengths, clusters=keys),
    }


DAYPARTS = re.compile(r"凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|午夜|半夜")


def signals(text):
    return (*risks(text), DAYPARTS.findall(text))


def critical_counts(targets, baseline, model):
    # Literal signal matches, never a claim to infer the speaker's intention.
    out = {key: Counter() for key in ("direction", "negation", "numbers", "daypart")}
    for target, old, new in zip(targets, baseline, model, strict=True):
        for name, ref, a, b in zip(
            out, signals(target), signals(old), signals(new), strict=True
        ):
            if not (ref or a or b):
                continue
            c = out[name]
            c["active"] += 1
            c["same_before"] += ref == a
            c["same_after"] += ref == b
            c["lost_match"] += a == ref != b
            c["gained_match"] += a != ref == b
            if ref:
                c["reference_present"] += 1
                c["matched_present_before"] += a == ref
                c["matched_present_after"] += b == ref
                c["lost_present"] += a == ref != b
                c["lost_all_mentions"] += a == ref and not b
            elif not a and b:
                c["new_unexpected"] += 1
    return out


def cleanup_check(rows, raw, refined, generate):
    targets = []
    auto = []
    full = []
    bounded = []
    actions = Counter()
    for row in rows:
        key = row["audio"]
        if refined[key]["input_hash"] != source_hash(raw[key]):
            raise ValueError("Refiner source mismatch")
        base = raw[key]["qwen_auto"]["text"]
        proposed, decision = restricted(base, generate)
        actions[decision] += 1
        if decision == "unavailable":
            raise ValueError("Model unavailable")
        targets.append(row["clean"])
        auto.append(base)
        full.append(refined[key]["qwen_refiner"]["text"])
        bounded.append(proposed)
    lengths = [len(normalize(t)) for t in targets]

    def edits(values):
        return [
            distance(normalize(t), normalize(x))
            for t, x in zip(targets, values, strict=True)
        ]

    default = edits(auto)
    report = {
        "n": len(rows),
        "auto_pct": pct(sum(default), sum(lengths)),
        "actions": actions,
    }
    for name, values in (("unrestricted", full), ("restricted", bounded)):
        counts = edits(values)
        report[name] = {
            "edit_pct": pct(sum(counts), sum(lengths)),
            "paired": paired(counts, default, lengths),
            "signals": critical_counts(targets, auto, values),
        }
    return report


def run(dataset, root):
    rows = (aasr_records if dataset == "aasr" else fleurs_records)(root)
    tag = signature(dataset)
    raw = results(root / (dataset + "-results.jsonl"), tag)
    check_ids(rows, raw)
    report = {"dataset": dataset, "code_signature": tag}
    if dataset == "fleurs":
        for name in ("qwen", "whisper"):
            report[name] = number_check(
                [r["clean"] for r in rows],
                [raw[r["audio"]][name]["text"] for r in rows],
            )
    else:
        from benchmarks.refiner import generator, prepare

        refined = results(root / "refined.jsonl", output_tag())
        check_ids(rows, refined)
        generate = None

        def propose(s):
            nonlocal generate
            if generate is None:
                generate = generator(root / "refiner", prepare(root, fetch=False))
            return generate(s)

        for key, subset in (
            ("all", rows),
            ("unchanged", [r for r in rows if r["oral"] == r["clean"]]),
            ("repair_marker", [r for r in rows if "不对" in r["oral"]]),
            ("other", [r for r in rows if "不对" not in r["oral"]]),
        ):
            report[key] = cleanup_check(subset, raw, refined, propose)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["fleurs", "aasr"])
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    text = json.dumps(run(args.dataset, args.cache), ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf8")
    else:
        print(text)
