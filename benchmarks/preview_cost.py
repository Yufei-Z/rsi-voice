"""Compare rolling captions, a single probe and no preview on the same public clips."""

import argparse
import base64
import json
import time
import wave
from contextlib import contextmanager
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

from benchmarks.agent import private_home, test_app, trial
from benchmarks.fetch import CACHE
from benchmarks.metric import distance
from benchmarks.public_agent import DATASETS, PIN, VERSION, suite
from benchmarks.score import normalize, paired, pct
from benchmarks.tasks import as_pcm, load, summarize

MODES = ("whole", "probe", "rolling")
ORDERS = tuple(permutations(MODES))


@contextmanager
def account(mode):
    """Instrument the actual MLX pipe, including work completed during recording."""
    import streaming
    import voice
    from inference import QASR, Engine

    original = Engine.request
    get_preview = streaming.Stream.next_preview
    work = {"samples": 0, "calls": 0, "asr_ms": 0, "format_ms": 0}

    def request(engine, **payload):
        if payload.get("warm"):
            return original(engine, **payload)
        asr = payload["model"] == QASR
        if asr:
            if "pcm" in payload:
                size = len(base64.b64decode(payload["pcm"], validate=True)) // 2
            else:
                with wave.open(payload["audio"]) as src:
                    if src.getframerate() != streaming.RATE or src.getnchannels() != 1:
                        raise ValueError("Unexpected ASR input")
                    size = src.getnframes()
            work["calls"] += 1
            work["samples"] += size
        start = time.monotonic()
        reply = original(engine, **payload)
        work["asr_ms" if asr else "format_ms"] += 1000 * (time.monotonic() - start)
        return reply

    def next_preview(stream):
        # The single-probe experiment stops after the first non-silent
        # window. It is a diagnostic condition, not an application preference.
        if mode == "probe" and stream.probed:
            return None
        return get_preview(stream)

    if mode not in MODES:
        raise ValueError("Unknown preview policy")
    with (
        patch.object(Engine, "request", request),
        patch.object(streaming.Stream, "next_preview", next_preview),
        patch.object(voice, "WHOLE_ONLY") as whole,
    ):
        whole.exists.return_value = mode == "whole"
        yield work


def summarize_group(rows):
    group = {
        "n": len(rows),
        "seconds": round(sum(r["samples"] for r in rows) / 16000, 3),
    }
    lengths = [r["length"] for r in rows]
    baseline = [r["whole"]["body"] for r in rows]
    for mode in MODES:
        items = [r[mode] for r in rows]
        stats = summarize(items)
        samples = sum(it["samples"] for it in items)
        if mode == "whole" and (
            samples != sum(r["samples"] for r in rows)
            or any(
                it["calls"] != 1 or it["first_preview_ms"] is not None for it in items
            )
        ):
            raise ValueError("Unexpected full-clip workload")
        if mode == "probe" and any(it["calls"] > 2 for it in items):
            raise ValueError("More than one preview")
        group[mode] = {
            "asr_calls": sum(it["calls"] for it in items),
            "decoded_seconds": round(samples / 16000, 3),
            "asr_total_s": round(sum(it["asr_ms"] for it in items) / 1000, 3),
            "format_total_s": round(sum(it["format_ms"] for it in items) / 1000, 3),
            "first_preview_ms": stats.get("first_preview_ms"),
            "landed": stats["landed"],
            "paste_ms": stats.get("paste_ms"),
            "body_edit_pct": pct(sum(it["body"] for it in items), sum(lengths)),
            "surface_edit_pct": pct(
                sum(it["with_marks"] for it in items),
                sum(r["marked_length"] for r in rows),
            ),
            "body_vs_whole": paired(
                [it["body"] for it in items], baseline, lengths, bootstrap=False
            ),
            "changed_from_whole": sum(it["changed"] for it in items),
            "clipboard_restored": stats["clipboard_restored"],
            "matched_readback": stats["matched_readback"],
        }
    return group


def run(args):
    selected = suite(args.cache)
    args.system, args.offscreen = "qwen", True
    rows = []
    with (
        private_home(args.cache.resolve()) as home,
        test_app(home, args) as (app, child, board),
    ):
        trial(
            app,
            child,
            board,
            {"id": "warm", "expected": "0"},
            as_pcm(load()["n01"]),
            False,
        )
        for i, (dataset, key, record, pcm) in enumerate(selected):
            ref, marked = normalize(record["clean"]), normalize(record["clean"], True)
            if dataset == "fleurs" and ref != normalize(record["oral"]):
                raise ValueError("Mismatched read-speech references")
            row = {
                "dataset": dataset,
                "samples": len(pcm) // 2,
                "length": len(ref),
                "marked_length": len(marked),
            }
            texts = {}
            for mode in ORDERS[i % len(ORDERS)]:
                while args.pause_file and args.pause_file.exists():
                    time.sleep(1)
                with account(mode) as work:
                    result, final = trial(
                        app,
                        child,
                        board,
                        {"id": key, "expected": record["clean"]},
                        pcm,
                        True,
                    )
                    app.jobs.join()
                if result["fallback"]:
                    raise RuntimeError("Unexpected fallback")
                row[mode] = dict(
                    **result,
                    **work,
                    body=distance(ref, normalize(final)),
                    with_marks=distance(marked, normalize(final, True)),
                )
                texts[mode] = final
                print(key, mode, work["calls"], result["paste_ms"], flush=True)
            for mode in MODES:
                row[mode]["changed"] = texts[mode] != texts["whole"]
            rows.append(row)
    return {
        "suite": VERSION,
        "sha256": PIN,
        "transport": "direct-cocoa",
        "all": summarize_group(rows),
        "datasets": {
            ds: summarize_group([r for r in rows if r["dataset"] == ds])
            for ds in DATASETS
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--pause-file", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    options.out.write_text(
        json.dumps(run(options), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
