"""Calculate paired, aggregate-only results. Incomplete or mixed runs cannot be published."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from opencc import OpenCC

from benchmarks.evaluate import SEED, results, signature
from benchmarks.fetch import AASR, CACHE, FLEURS, aasr_records, fleurs_records
from download_models import MODELS

T2S = OpenCC("t2s")
REPLICATES = 5000


@lru_cache(maxsize=16384)
def normalize(text: str, punctuation=False) -> str:
    text = T2S.convert(unicodedata.normalize("NFKC", text)).casefold()
    if punctuation:
        return "".join(text.split())
    return "".join(x for x in text if unicodedata.category(x)[0] in "LNM")


def distance(left, right):
    """Levenshtein distance, including an empty or missing hypothesis."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        current = [i]
        for j, y in enumerate(right, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def pct(n, d):
    return round(100 * int(n) / int(d), 4) if d else None


def latin_terms(references, hypotheses, *, case_sensitive=True):
    """Count each Latin token occurrence once within a clip. Do not mix clips."""

    def tokens(text):
        names = re.findall(
            r"[A-Za-z][A-Za-z0-9_]*", unicodedata.normalize("NFKC", text)
        )
        return Counter(w if case_sensitive else w.casefold() for w in names)

    found = expected = proposed = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        a, b = tokens(ref), tokens(hyp)
        found += sum((a & b).values())
        expected += sum(a.values())
        proposed += sum(b.values())
    return {
        "matched": found,
        "reference": expected,
        "hypothesis": proposed,
        "precision_pct": pct(found, proposed),
        "recall_pct": pct(found, expected),
        "f1_pct": pct(2 * found, expected + proposed),
    }


def writing_forms(references, predictions):
    """Literal written forms only. Do not infer numeric meaning or boundary quality."""
    result = Counter(
        reference_terminal=0,
        output_terminal=0,
        reference_has_digits=0,
        same_digit_runs=0,
        no_digits_when_expected=0,
        digits_when_absent=0,
    )
    ending = re.compile(r'[。.!?][」』”’）)\]"\']*$')
    for target, actual in zip(references, predictions, strict=True):
        ref = unicodedata.normalize("NFKC", target).strip()
        hyp = unicodedata.normalize("NFKC", actual).strip()
        result["reference_terminal"] += bool(ending.search(ref))
        result["output_terminal"] += bool(ending.search(hyp))
        expected, found = re.findall("[0-9]+", ref), re.findall("[0-9]+", hyp)
        if expected:
            result["reference_has_digits"] += 1
            result["same_digit_runs"] += expected == found
            result["no_digits_when_expected"] += not found
        else:
            result["digits_when_absent"] += bool(found)
    return dict(result)


def latency(values, audio=None):
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid elapsed time")
    p50, p95 = np.percentile(values, [50, 95])
    ret = {
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "mean_ms": round(sum(values) / len(values), 2),
    }
    if audio:
        ret["rtf"] = round(sum(values) / 1000 / audio, 5)
    return ret


def paired(challenger, baseline, lengths, *, bootstrap=True, clusters=None):
    """Negative values favor the challenger. Resample entire clips, not characters."""
    differences = np.array(challenger, dtype=np.int64) - np.array(
        baseline, dtype=np.int64
    )
    den = np.asarray(lengths, dtype=np.int64)
    if not len(den) or np.any(den <= 0) or len(differences) != len(den):
        raise ValueError("Invalid paired reference")
    out = {
        "better": int((differences < 0).sum()),
        "tied": int((differences == 0).sum()),
        "worse": int((differences > 0).sum()),
        "exact_lost": sum(
            a > 0 and b == 0 for a, b in zip(challenger, baseline, strict=True)
        ),
        "exact_gained": sum(
            a == 0 and b > 0 for a, b in zip(challenger, baseline, strict=True)
        ),
        "delta_pp": pct(differences.sum(), den.sum()),
    }
    if bootstrap:
        if clusters is not None:
            # FLEURS includes several readings of the very same prompt.
            # Keep all readings of a prompt together in each draw.
            if len(clusters) != len(den):
                raise ValueError("Missing prompt groups")
            units, index = np.unique(clusters, return_inverse=True)
            diff_sum = np.zeros(len(units), dtype=np.int64)
            den_sum = np.zeros_like(diff_sum)
            np.add.at(diff_sum, index, differences)
            np.add.at(den_sum, index, den)
            differences, den = diff_sum, den_sum
            out["prompt_clusters"] = len(units)
        rng = np.random.default_rng(SEED)
        values = []
        for _ in range(REPLICATES // 100):
            index = rng.integers(len(den), size=(100, len(den)))
            values.extend(100 * differences[index].sum(axis=1) / den[index].sum(axis=1))
        out["ci95_pp"] = [
            round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])
        ]
    return out


def compare(rows, predicted, dataset, systems, *, bootstrap=True):
    if not rows:
        raise ValueError("Empty benchmark")
    ref = "oral" if dataset == "fleurs" else "clean"
    target = [normalize(r[ref]) for r in rows]
    # For FLEURS column 3 is the raw, punctuated prompt. Column 4 is the
    # normalized transcription. The fields have different scoring purposes.
    surface = [normalize(r["clean"], True) for r in rows]
    clusters = [r["oral"] for r in rows] if dataset == "fleurs" else None
    inputs = [predicted[r["audio"]] for r in rows]
    if any(
        not row["seconds"] > 0 or not math.isfinite(row["seconds"]) for row in inputs
    ):
        raise ValueError("Invalid audio duration")
    if dataset == "fleurs" and any(
        abs(r["frames"] / 16000 - output["seconds"]) > 1e-5
        for r, output in zip(rows, inputs, strict=True)
    ):
        raise ValueError("Unexpected FLEURS duration")
    seconds = sum(v["seconds"] for v in inputs)
    lengths = list(map(len, target))
    punct_lengths = list(map(len, surface))
    if not all(lengths):
        raise ValueError("Empty normalized reference")
    report = {
        "clips": len(rows),
        "audio_seconds": round(seconds, 3),
        "ref_chars": sum(lengths),
        "ref_chars_with_punctuation": sum(punct_lengths),
        "systems": {},
        "paired": {},
    }
    if dataset == "aasr":
        # Script fidelity is a diagnostic. "oral" is not a verified transcription.
        oral = [normalize(r["oral"]) for r in rows]
        n_oral = sum(map(len, oral))
        report["oral_chars"] = n_oral
        report["script_to_clean_pct"] = pct(
            sum(distance(x, y) for x, y in zip(oral, target, strict=True)), sum(lengths)
        )
    errors = {}
    errors_p = {}
    for key in systems:
        base, _, variant = key.partition("_")
        outputs = [r[key] for r in inputs]
        texts = [r["text"] for r in outputs]
        own = [r["ms"] for r in outputs]
        times = [
            t + (v[base]["ms"] if variant else 0)
            for t, v in zip(own, inputs, strict=True)
        ]
        errors[key] = [
            distance(ref, normalize(hyp))
            for ref, hyp in zip(target, texts, strict=True)
        ]
        errors_p[key] = [
            distance(ref, normalize(hyp, True))
            for ref, hyp in zip(surface, texts, strict=True)
        ]
        metrics = {
            "edits": sum(errors[key]),
            "edit_pct": pct(sum(errors[key]), sum(lengths)),
            "edits_with_punctuation": sum(errors_p[key]),
            "with_punctuation_pct": pct(sum(errors_p[key]), sum(punct_lengths)),
            "exact_no_punctuation": errors[key].count(0),
            "exact_with_punctuation": errors_p[key].count(0),
            "empty": sum(not text.strip() for text in texts),
            "latency": latency(times, seconds),
        }
        if dataset == "fleurs":
            metrics["writing_forms"] = writing_forms([r["clean"] for r in rows], texts)
        if dataset == "aasr":
            scripts = [r["clean"] for r in rows]
            metrics["latin_exact"] = latin_terms(scripts, texts)
            metrics["latin_folded"] = latin_terms(scripts, texts, case_sensitive=False)
        if dataset == "aasr" and not variant:
            different = sum(
                distance(x, normalize(y)) for x, y in zip(oral, texts, strict=True)
            )
            metrics["oral_script_pct"] = pct(different, n_oral)
        if variant:
            metrics["additional_latency"] = latency(own)
            metrics["changes"] = sum(
                text != v[base]["text"] for v, text in zip(inputs, texts, strict=True)
            )
        report["systems"][key] = metrics
    pairs = [("qwen", "whisper")]
    for system in systems:
        if "_" in system:
            pairs.append((system, system.split("_")[0]))
    if "qwen_refiner" in systems:
        pairs.append(("qwen_refiner", "qwen_auto"))
    if "whisper_refiner" in systems:
        pairs.extend(
            [("whisper_refiner", "whisper_auto"), ("qwen_refiner", "whisper_refiner")]
        )
    for after, before in pairs:
        report["paired"][after + "_vs_" + before] = {
            "content": paired(
                errors[after],
                errors[before],
                lengths,
                bootstrap=bootstrap,
                clusters=clusters,
            ),
            "surface": paired(
                errors_p[after],
                errors_p[before],
                punct_lengths,
                bootstrap=bootstrap,
                clusters=clusters,
            ),
        }
    return report


def check_ids(rows, predicted):
    expected = [r["audio"] for r in rows]
    if len(set(expected)) != len(expected) or set(expected) != set(predicted):
        raise ValueError(
            "Only complete runs with one prediction per reference can be scored"
        )


def score(dataset, cache, raw_path, with_refiner=False):
    if with_refiner and dataset != "aasr":
        raise ValueError("The refiner is measured only on AASR-Bench")
    rows = (fleurs_records if dataset == "fleurs" else aasr_records)(cache)
    tag = signature(dataset)
    predicted = results(raw_path, tag)
    check_ids(rows, predicted)
    systems = ["qwen", "whisper"]
    versions = {m: MODELS[m].revision for m in ("asr", "whisper")}
    if dataset == "aasr":
        systems += ["qwen_auto", "whisper_auto"]
        versions["layout"] = MODELS["layout"].revision
    if with_refiner:
        from benchmarks.refiner import MODEL_VERSION, output_tag, source_hash

        extra = results(cache / "refined.jsonl", output_tag())
        check_ids(rows, extra)
        for key, rec in extra.items():
            if source_hash(predicted[key]) != rec["input_hash"]:
                raise ValueError("Refiner input does not match this replay")
            for field in ("qwen_refiner", "whisper_refiner"):
                predicted[key][field] = rec[field]
        systems.extend(["qwen_refiner", "whisper_refiner"])
        versions["refiner"] = MODEL_VERSION
    report = {
        "dataset": dataset,
        "source": FLEURS if dataset == "fleurs" else AASR,
        "target": "normalized transcript"
        if dataset == "fleurs"
        else "clean dictation (edit distance, not the official judge score)",
        "code_signature": tag,
        "revisions": versions,
        "bootstrap_replicates": REPLICATES,
        "seed": SEED,
        "all": compare(rows, predicted, dataset, systems),
    }
    if dataset == "fleurs":
        buckets = {}
        for r in rows:
            normalized = normalize(r["oral"])
            latin = bool(re.search(r"[a-z]", normalized))
            digit = bool(re.search(r"[0-9]", normalized))
            key = {
                (False, False): "neither",
                (True, False): "latin",
                (False, True): "digits",
                (True, True): "both",
            }[latin, digit]
            buckets.setdefault(key, []).append(r)
        report["reference_groups"] = {
            k: compare(group, predicted, dataset, systems, bootstrap=False)
            for k, group in sorted(buckets.items())
        }
    if dataset == "aasr":
        # Two cases differ between the named passthrough scene and exact
        # oral/clean equality in this dataset revision. Keep both cohorts visible.
        report["unchanged_script"] = compare(
            [r for r in rows if r["oral"] == r["clean"]],
            predicted,
            dataset,
            systems,
            bootstrap=False,
        )
        report["scenes"] = {
            scene: compare(
                [r for r in rows if r["scene"] == scene],
                predicted,
                dataset,
                systems,
                bootstrap=False,
            )
            for scene in sorted({r["scene"] for r in rows})
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fleurs", "aasr"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, help="Optional aggregate JSON file")
    parser.add_argument("--refiner", action="store_true")
    args = parser.parse_args()
    result = score(
        args.dataset,
        args.cache,
        args.input or args.cache / (args.dataset + "-results.jsonl"),
        args.refiner,
    )
    print(json.dumps(result["all"], indent=2, ensure_ascii=False, allow_nan=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf8",
        )
