"""Paired replay on local edit traces. Keep only aggregate scores, reserve the blind sample."""

import argparse
import json
import time
from collections import Counter
from statistics import median

from eval_feedback import get_cases, history, measure, valid_audio
from feedback import MAX_CHARS, SENSITIVE
from hotwords import apply_aliases
from inference import QASR, WHISPER, Engine
from journal import DIRECTORY
from layout import AUTO, REFINER, format_text
from offline.check_refiner import candidates, paired_evidence, review
from offline.personal import FOLDER, INDEX, read_manifest
from refinement import restricted
from revisions import vocabulary


def replay(engine, *, refiner=False):
    from voice import recognize

    held = {r["audio"] for r in read_manifest(FOLDER / INDEX)["clips"]}
    words = vocabulary()
    available = list(candidates(with_keys=True))
    rows = [
        (key, raw, old, target, tags)
        for key, raw, old, target, tags in available
        if key not in held
        and valid_audio(DIRECTORY / key)
        and not any(
            len(s) > MAX_CHARS or not s.strip() or SENSITIVE.search(s)
            for s in (raw, old, target)
        )
    ]
    rows.sort(key=lambda row: row[0])
    if not rows:
        raise ValueError("No eligible private edits")
    result = {
        "paired": len(rows),
        "excluded": len(available) - len(rows),
        "held_out": sum(row[0] in held for row in available),
        "methods": {},
    }
    samples = get_cases(history())[0]
    terms = [
        r
        for r in samples
        if r["scope"] == "terms"
        and r["audio"] not in held
        and valid_audio(DIRECTORY / r["audio"])
    ]
    # Evidence is kept in memory in the original, fixed edit order. No text,
    # clip IDs or individual verdicts are written to the aggregate report.
    baseline = None
    for name in (QASR, WHISPER):
        outputs = []
        durations = []
        # No editor context, historical draft, feedback or proposed hotwords in ASR.
        for key, *_ in rows:
            start = time.monotonic()
            raw = recognize(DIRECTORY / key, name, engine, words)
            current = (
                format_text(apply_aliases(raw, words), AUTO, engine) if raw else ""
            )
            durations.append(round((time.monotonic() - start) * 1000))
            outputs.append((raw, current))
        trial = {"median_ms": median(durations), "cases": len(terms)}
        errors = Counter()
        for row in terms:
            value = recognize(DIRECTORY / row["audio"], name, engine, words)
            score = measure(value, row)
            errors.update({k: score[k] for k in ("errors", "count", "risk")})
            errors["exact"] += score["errors"] == 0
        trial["term_checks"] = dict(errors)
        for variant in (
            ["auto", "raw", "refiner", "restricted"] if refiner else ["auto", "raw"]
        ):

            def refine(text):
                return engine.request(model=REFINER, text=text) if text else ""

            def method(raw, stable, mode):
                if mode == "raw":
                    return raw
                if mode == "auto":
                    return stable
                if mode == "refiner":
                    return refine(raw)
                return restricted(stable, refine)[0]

            values = iter(method(raw, stable, variant) for raw, stable in outputs)
            evidence = []
            trial[variant] = review(
                [r[1:] for r in rows],
                lambda _, values=values: next(values),
                confirmed=False,
                evidence=evidence,
            )
            if trial[variant]["合计"]["对比段数"] != len(rows):
                raise ValueError("Unpaired output")
            if name == QASR and variant == "auto":
                baseline = evidence
            else:
                trial[variant]["与默认 Qwen 配对"] = paired_evidence(baseline, evidence)
        result["methods"][name] = trial
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refiner", action="store_true")
    args = parser.parse_args()
    engine = Engine()
    try:
        print(
            json.dumps(
                replay(engine, refiner=args.refiner), ensure_ascii=False, indent=2
            )
        )
    finally:
        engine.close()
