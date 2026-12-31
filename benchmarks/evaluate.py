"""Paired, warmed replay on public data. Never access personal journals or hotwords."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from benchmarks.fetch import CACHE, aasr_hashes, aasr_records, fleurs_records, valid

RATE = 16000
SEED = 271828


def pcm16(path, frames=None):
    with warnings.catch_warnings():
        # Some upstream WAVs have streaming headers (RIFF size = 0xffffffff).
        # They are accepted only after verifying the upstream hashes in load_rows.
        warnings.filterwarnings(
            "ignore", message="Reached EOF prematurely", category=wavfile.WavFileWarning
        )
        warnings.filterwarnings(
            "ignore", message="Chunk .*not understood", category=wavfile.WavFileWarning
        )
        rate, data = wavfile.read(path)
    if (
        data.ndim != 1
        or data.size == 0
        or rate not in (16000, 22050, 24000, 32000, 44100, 48000)
    ):
        raise ValueError(f"Unsupported format: {path.name}")
    if frames is not None and frames != len(data):
        raise ValueError(f"Frame count mismatch: {path.name}")
    if data.dtype == np.int16 and rate == RATE:
        return data
    if data.dtype.kind == "i":
        data = data.astype(np.float64) / (1 << (8 * data.dtype.itemsize - 1))
    elif data.dtype.kind != "f":
        raise ValueError(f"Unsupported sample format: {path.name}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Invalid audio: {path.name}")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        data = resample_poly(data, RATE // divisor, rate // divisor)
    return np.rint(np.clip(data * 32768, -32768, 32767)).astype("<i2")


def load_rows(dataset, root):
    if dataset == "aasr":
        rows = aasr_records(root)
        hashes = aasr_hashes(root)
        for r in rows:
            if not valid(root / r["audio"], hashes["data/" + r["audio"]]):
                raise ValueError(
                    "Incomplete AASR data. Run python -m benchmarks.fetch aasr"
                )
    else:
        rows = fleurs_records(root)
        for r in rows:
            p = root / r["audio"]
            if not p.is_file() or p.is_symlink():
                raise ValueError(
                    "Incomplete FLEURS data. Run python -m benchmarks.fetch fleurs"
                )
    random.Random(SEED).shuffle(rows)
    return rows


def signature(dataset):
    base = Path(__file__).resolve().parents[1]
    names = [
        "inference.py",
        "voice.py",
        "asr_hints.py",
        "hotwords.py",
        "layout.py",
        "parentheses.py",
        "hesitations.py",
        "spelling.py",
        "numerals.py",
        "refinement.py",
        "self_repair.py",
        "benchmarks/evaluate.py",
        "benchmarks/fetch.py",
    ]
    key = hashlib.sha256(dataset.encode())
    for name in names:
        key.update((base / name).read_bytes())
    return key.hexdigest()


def results(path, expected=None):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if expected and r["signature"] != expected:
            raise ValueError("The replay code changed. Start a new output file.")
        if r["id"] in rows:
            raise ValueError("Duplicate item in output")
        rows[r["id"]] = r
    return rows


def export(path, record):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(
        path, "a", encoding="utf8", opener=lambda p, f: os.open(p, f, 0o600)
    ) as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def run(dataset, root, out, limit=None, *, pause_file=None):
    from inference import QASR, WHISPER, Engine, offline_environment

    os.environ.update(offline_environment())
    from layout import AUTO, QWEN, format_text
    from voice import recognize

    rows = load_rows(dataset, root)
    if limit:
        rows = rows[:limit]
    tag = signature(dataset)
    previous = results(out, tag)
    if not set(previous) <= {x["audio"] for x in rows}:
        raise ValueError("Unexpected examples in prior results")
    print(dataset, len(rows), "starting, already computed", len(previous), flush=True)
    if len(previous) == len(rows):
        return
    engine = Engine()
    models = [("qwen", QASR), ("whisper", WHISPER)]
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.wav"

            def materialize(row):
                samples = pcm16(root / row["audio"], row.get("frames"))
                wavfile.write(path, RATE, samples)
                return len(samples) / RATE

            # One complete warm-up per recognizer. No ASR prompt, personal
            # preference, text from an editor, streaming or language auto-detect.
            materialize(rows[0])
            for _, name in models:
                recognize(path, name, engine, [])
            if dataset == "aasr":
                engine.request(model=QWEN, text="周末有空吗我们去公园野餐吧")
            for i, row in enumerate(rows):
                if row["audio"] in previous:
                    continue

                def wait_if_requested():
                    while pause_file is not None and pause_file.exists():
                        time.sleep(1)

                record = {
                    "id": row["audio"],
                    "signature": tag,
                    "seconds": materialize(row),
                }
                for system, name in models if i % 2 == 0 else reversed(models):
                    wait_if_requested()
                    t = time.monotonic()
                    raw = recognize(path, name, engine, [])
                    dt = time.monotonic() - t
                    record[system] = {"text": raw, "ms": round(dt * 1000, 3)}
                if dataset == "aasr":
                    for system in ("qwen", "whisper"):
                        wait_if_requested()
                        raw = record[system]["text"]
                        t = time.monotonic()
                        output = format_text(raw, AUTO, engine) if raw else ""
                        record[system + "_auto"] = {
                            "text": output,
                            "ms": round((time.monotonic() - t) * 1000, 3),
                        }
                export(out, record)
                if (i + 1) % 10 == 0 or i < 3 or i + 1 == len(rows):
                    print(
                        dataset,
                        f"{i + 1}/{len(rows)}",
                        round(time.monotonic() - start, 1),
                        {
                            k: round(v["ms"])
                            for k, v in record.items()
                            if isinstance(v, dict)
                        },
                        flush=True,
                    )
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fleurs", "aasr"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--pause-file",
        type=Path,
        help="Pause between inferences while this file exists",
    )
    args = parser.parse_args()
    if args.limit is not None and (args.limit <= 0 or args.out is None):
        parser.error(
            "Use a positive --limit and a separate --out path for partial runs."
        )
    run(
        args.dataset,
        args.cache,
        args.out or args.cache / (args.dataset + "-results.jsonl"),
        args.limit,
        pause_file=args.pause_file,
    )
