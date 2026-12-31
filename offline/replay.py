"""Run a local what-if on pending feedback, without promoting any output.

Headroom for more terms is deliberately zero. The history rule uses completed
earlier dictations, never the feedback, target transcript, or text in a field.
Only aggregate counts are suitable for a report. No extra transcript cache.
"""

import argparse
import base64
import json
import sys
import time
from collections import Counter
from datetime import datetime
from statistics import median

from eval_feedback import (
    get_cases,
    history,
    load_audio,
    measure,
    pending_pairs,
    valid_audio,
)
from feedback import patch_for
from hotwords import prompts, term_pattern
from inference import QASR, Engine
from learning import clean, risks
from offline.speech_data import ROOT
from revisions import vocabulary

MODES = ("manual", "plain", "recent")


def recent_terms(manual, previous, now):
    """Keep only terms attested in at most six preceding minutes of dictation history."""
    evidence = []
    for row in reversed(previous):
        t = row.get("completed_at")
        if not t:
            continue
        gap = (now - datetime.fromisoformat(t)).total_seconds()
        if 0 < gap <= 360:
            evidence.append(row.get("transcript", ""))
            if len(evidence) == 6:
                break
    return [
        name
        for name in prompts(manual)
        if any(term_pattern(name).search(s) for s in evidence)
    ]


def run(targets, limit, details=False):
    from opencc import OpenCC

    converter = OpenCC("t2s")
    manual = vocabulary()
    history_rows = history()
    labels = {
        r["audio"]: r
        for r in get_cases(history_rows)[0]
        if r["scope"] == "terms" and r["audio"][3:20] <= limit
    }
    pairs = {k: (a, b) for k, a, b in pending_pairs() if k[3:20] <= limit}
    selected = set(labels) | set(pairs)
    previous = []
    cases = []
    for k, item in sorted(history_rows.items()):
        if k in selected:
            if not valid_audio(ROOT / k):
                raise ValueError("Missing audio for evaluation")
            candidates = recent_terms(
                manual, previous, datetime.fromisoformat(item["started_at"])
            )
            cases.append(
                (k, {"manual": prompts(manual), "plain": [], "recent": candidates})
            )
        previous.append(item)
    if len(cases) != len(selected) or not cases:
        raise ValueError("Empty or incomplete evaluation set")
    lengths = {mode: [] for mode in MODES}
    counts = {mode: Counter() for mode in MODES}
    pending = sum(len(patch_for(*pair)) for pair in pairs.values())
    print(
        "Samples",
        len(pairs),
        pending,
        "labels",
        len(labels),
        "manual",
        len(manual),
        flush=True,
    )
    engine = Engine()
    try:
        engine.request(model=QASR, warm=True)
        for n, (k, vocabs) in enumerate(cases):
            pcm = base64.b64encode(load_audio(ROOT / k)).decode()
            outputs = {}
            sample = k[8:13].replace("-", "") + "-" + k[14:20]
            # Rotate order to distribute transient load. Run even equivalent
            # prompts twice so their speed and repeatability can be inspected.
            for mode in MODES[n % 3 :] + MODES[: n % 3]:
                start = time.monotonic()
                raw = engine.request(model=QASR, pcm=pcm, hotwords=vocabs[mode])
                text = outputs[mode] = converter.convert(raw.strip())
                lengths[mode].append(time.monotonic() - start)
                c = counts[mode]
                c["with_prompt"] += bool(vocabs[mode])
                if k in labels:
                    score = measure(text, labels[k])
                    c["errors"] += score["errors"]
                    c["N"] += score["count"]
                    c["critical_misses"] += score["risk"]
                    c["labels_exact"] += score["errors"] == 0
                if sample in targets and k in pairs:
                    for column, terms in targets[sample].items():
                        for term in terms:
                            c[column + "_hits"] += clean(term) in clean(text)
                            c[column + "_n"] += 1
            for mode in MODES:
                if k in pairs:
                    ref = outputs["manual"]
                    counts[mode]["different"] += clean(outputs[mode]) != clean(ref)
                    counts[mode]["review"] += risks(outputs[mode]) != risks(ref)
            if details and (k in labels or sample in targets or vocabs["recent"]):
                print(sample, len(vocabs["recent"]), end=" ")
                for mode in MODES:
                    if k in labels:
                        print(
                            mode, measure(outputs[mode], labels[k])["observed"], end=" "
                        )
                    elif sample in targets:
                        print(
                            mode,
                            [
                                a
                                for a in targets[sample].get("probe", [])
                                if clean(a) in clean(outputs[mode])
                            ],
                            end=" ",
                        )
                print(flush=True)
    finally:
        engine.close()
    for mode in MODES:
        counts[mode]["median_ms"] = round(median(lengths[mode]) * 1000)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    # Probes are private, optional scoring spans. Never passed to the engine.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", default=datetime.now().strftime("%Y-%m-%d/%H%M%S"))
    parser.add_argument(
        "--probes", action="store_true", help="Read editing probes from standard input"
    )
    parser.add_argument(
        "--details", action="store_true", help="Print local partial-label comparisons"
    )
    args = parser.parse_args()
    run(json.load(sys.stdin) if args.probes else {}, args.until, args.details)
