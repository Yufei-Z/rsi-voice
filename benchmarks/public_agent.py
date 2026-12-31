"""Independent long clips. Measure the streaming application at 1× through final editor readback."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from benchmarks.agent import private_home, test_app, trial
from benchmarks.agent_report import SYSTEMS, safe_trial
from benchmarks.evaluate import load_rows, pcm16
from benchmarks.fetch import CACHE
from benchmarks.metric import distance
from benchmarks.score import normalize, paired, pct
from benchmarks.tasks import as_pcm, load, summarize

VERSION = "yipai-public-v1"
PIN = "a9708a7e85c8bf3076bd1378802f5fd65d40b30cf377ab396bcebf561a1e2a4e"
MODES = SYSTEMS[1:]
DATASETS = ("aasr", "fleurs")
STAGES = ("queue_ms", "asr_seconds", "format_seconds", "reused_segments")


def selection(rows, n):
    """Choose within scene by filename hash, independent of model outputs."""
    chosen = []
    for scene in sorted({r["scene"] for r in rows}):
        pool = (r for r in rows if r["scene"] == scene)
        seen = set()
        for item in sorted(
            pool,
            key=lambda r: hashlib.sha256(
                (VERSION + "|" + r["audio"]).encode()
            ).digest(),
        ):
            if item["clean"] in seen:
                continue
            seen.add(item["clean"])
            chosen.append(item)
            if len(seen) == n:
                break
        if len(seen) != n:
            raise ValueError("Insufficient unique references")
    return chosen


def suite(root):
    digest = hashlib.sha256(VERSION.encode())
    selected = []
    for dataset in DATASETS:
        rows = selection(load_rows(dataset, root), 2 if dataset == "aasr" else 10)
        if len(rows) != (20 if dataset == "aasr" else 10):
            raise ValueError("Unexpected scene count")
        for i, row in enumerate(rows, 1):
            path = root / row["audio"]
            digest.update(json.dumps(row, sort_keys=True).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            pcm = pcm16(path, row.get("frames")).tobytes()
            selected.append((dataset, f"{dataset}-{i:02d}", row, pcm))
    if digest.hexdigest() != PIN:
        raise ValueError("Unverified public corpus " + digest.hexdigest())
    return selected


def attach_times(rows, records):
    """Align the isolated test journal with editor outcomes. Exclude the warmup."""
    if len(records) != len(rows) + 1:
        return False
    measurements = []
    for row, rec in zip(rows, records[1:], strict=True):
        if not all(
            type(rec.get(k)) in (int, float)
            for k in ("audio_seconds", "stop_to_result_ms")
        ):
            return False
        if abs(rec["audio_seconds"] - row["samples"] / 16000) > 0.03:
            return False
        if abs(rec["stop_to_result_ms"] - row["verify_ms"]) > 500:
            return False
        values = {k: rec.get(k) for k in STAGES}
        if any(
            type(v) not in (int, float) or not 0 <= v < 180000 for v in values.values()
        ):
            return False
        measurements.append(values)
    for row, values in zip(rows, measurements, strict=True):
        row.update(values)
    return True


def run(args):
    selected = suite(args.cache)
    results = []
    with (
        private_home(args.cache.resolve()) as home,
        test_app(home, args) as (app, child, board),
    ):
        # Always warm on an unrelated, synthetic clip. References and scene
        # metadata are only used to score the field after delivery.
        warm = {"id": "warm", "expected": "0"}
        trial(app, child, board, warm, as_pcm(load()["n01"]), False)
        for dataset, key, row, pcm in selected:
            while args.pause_file and args.pause_file.exists():
                time.sleep(1)
            item = {"id": key, "expected": row["clean"]}
            out, text = trial(app, child, board, item, pcm, True)
            ref = normalize(row["oral"] if dataset == "fleurs" else row["clean"])
            ref_p = normalize(row["clean"], True)
            # No text, paths, source metadata or personal corrections in the output.
            out.update(
                body=distance(ref, normalize(text)),
                length=len(ref),
                surface_edits=distance(ref_p, normalize(text, True)),
                surface_length=len(ref_p),
                samples=len(pcm) // 2,
            )
            results.append(out)
            print(key, out["landed"], out["paste_ms"], flush=True)
        # Only the disposable, isolated test profile. Never open the real
        # user's history, and never add text or file names to a timing report.
        from journal import DIRECTORY

        if home not in DIRECTORY.parents or DIRECTORY.is_symlink():
            raise ValueError("Expected a temporary test journal")
        records = [
            json.loads(line)
            for file in sorted(DIRECTORY.glob("*.jsonl"))
            if not file.is_symlink()
            for line in file.read_text(encoding="utf8").splitlines()
        ]
        if not attach_times(results, records):
            print("No reliable stage timing match. Using editor times only.")
    return {"suite": VERSION, "sha256": PIN, "system": args.system, "trials": results}


def verified(report, selected):
    if (report.get("suite"), report.get("sha256")) != (VERSION, PIN) or report[
        "system"
    ] not in MODES:
        raise ValueError("Wrong protocol")
    by_dataset = {d: [] for d in DATASETS}
    for row, (dataset, key, ref, pcm) in zip(report["trials"], selected, strict=True):
        if row["id"] != key or row["samples"] != len(pcm) // 2:
            raise ValueError("Unexpected recording")
        safe = safe_trial(row)
        if safe["fallback"]:
            raise ValueError("A model fell back")
        if all(k in row for k in STAGES):
            for k in STAGES:
                if type(row[k]) not in (int, float) or not 0 <= row[k] < 180000:
                    raise ValueError("Invalid stage times")
                safe[k] = row[k]
        if row["length"] != len(
            normalize(ref["oral"] if dataset == "fleurs" else ref["clean"])
        ) or row["surface_length"] != len(normalize(ref["clean"], True)):
            raise ValueError("Reference mismatch")
        for k in ("body", "length", "surface_edits", "surface_length", "samples"):
            val = row[k]
            if type(val) is not int or not 0 <= val <= (
                2_000_000 if k == "samples" else 8192
            ):
                raise ValueError("Invalid metric")
            safe[k] = val
        by_dataset[dataset].append(safe)
    return by_dataset


def batch_edits(cache, selected, modes):
    """Match optional full-clip runs to this same subset, without replaying a model."""
    from benchmarks.evaluate import results, signature
    from benchmarks.refiner import output_tag, source_hash

    records = {
        ds: results(cache / (ds + "-results.jsonl"), signature(ds)) for ds in DATASETS
    }
    refined = {}
    if any(name.endswith("-full") for name in modes):
        refined = results(cache / "refined.jsonl", output_tag())
    by_mode = {}
    for ds, _, row, _ in selected:
        key = row["audio"]
        source = records[ds][key]
        ref = normalize(row["oral"] if ds == "fleurs" else row["clean"])
        for mode in modes:
            if mode.endswith("-refiner") or (ds == "fleurs" and mode.endswith("-full")):
                continue  # no equivalent whole-clip condition
            if ds == "fleurs":
                text = source[mode]["text"]
            elif mode.endswith("-full"):
                if refined[key]["input_hash"] != source_hash(source):
                    raise ValueError("Mismatched batch output")
                text = refined[key][mode.split("-")[0] + "_refiner"]["text"]
            else:
                text = source[mode + "_auto"]["text"]
            by_mode.setdefault((ds, mode), []).append(distance(ref, normalize(text)))
    return by_mode


def summary(reports, selected, *, batch_cache=None):
    runs = {}
    for report in reports:
        name = report["system"]
        if name in runs:
            raise ValueError("Duplicate configuration")
        runs[name] = verified(report, selected)
    if "qwen" not in runs:
        raise ValueError("Missing Qwen baseline")
    batch = batch_edits(batch_cache, selected, runs) if batch_cache else {}
    result = {
        "suite": VERSION,
        "sha256": PIN,
        "transport": "direct-cocoa",
        "datasets": {},
    }
    for dataset in DATASETS:
        base = runs["qwen"][dataset]
        lengths = [r["length"] for r in base]
        group = {
            "n": len(base),
            "seconds": round(sum(r["samples"] for r in base) / 16000, 3),
            "body_characters": sum(lengths),
            "surface_characters": sum(r["surface_length"] for r in base),
            "systems": {},
        }
        for name, run in runs.items():
            items = run[dataset]
            out = summarize(items)
            info = {
                k: out[k]
                for k in (
                    "landed",
                    "single_event",
                    "matched_readback",
                    "clipboard_restored",
                    "first_preview_ms",
                    "paste_ms",
                    "verify_ms",
                    "guarded",
                )
                if k in out
            }
            info["body_edit_pct"] = pct(sum(r["body"] for r in items), sum(lengths))
            info["surface_edit_pct"] = pct(
                sum(r["surface_edits"] for r in items), group["surface_characters"]
            )
            info["exact_body"] = sum(not r["body"] for r in items)
            if (dataset, name) in batch:
                whole = batch[dataset, name]
                info["batch_body_edit_pct"] = pct(sum(whole), sum(lengths))
                info["editor_vs_batch"] = paired(
                    [r["body"] for r in items], whole, lengths, bootstrap=False
                )
            if all("format_seconds" in r for r in items):
                info["clips_reusing_segments"] = sum(
                    r["reused_segments"] > 0 for r in items
                )
                info["clips_format_over_1s"] = sum(
                    r["format_seconds"] > 1 for r in items
                )
                info["clip_totals_s"] = {
                    k.split("_")[0]: round(sum(r[k] for r in items) / scale, 3)
                    for k, scale in (
                        ("asr_seconds", 1),
                        ("format_seconds", 1),
                        ("queue_ms", 1000),
                    )
                }
                info["stage_median_ms"] = {
                    k.split("_")[0]: round(
                        statistics.median(r[k] for r in items) * scale, 1
                    )
                    for k, scale in (
                        ("asr_seconds", 1000),
                        ("format_seconds", 1000),
                        ("queue_ms", 1),
                    )
                }
            if name != "qwen":
                info["vs_qwen"] = paired(
                    [r["body"] for r in items],
                    [r["body"] for r in base],
                    lengths,
                    bootstrap=False,
                )
            group["systems"][name] = info
        result["datasets"][dataset] = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--pause-file", type=Path)
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Also compare the selected recordings against completed whole-clip runs",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--system", choices=MODES)
    mode.add_argument("--compare", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch and not args.compare:
        parser.error("--batch requires --compare")
    args.offscreen = True
    if args.compare:
        data = summary(
            [json.loads(p.read_text(encoding="utf8")) for p in args.compare],
            suite(args.cache),
            batch_cache=args.cache if args.batch else None,
        )
    else:
        data = run(args)
    args.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
