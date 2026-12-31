"""Download pinned public benchmark data into a local cache. No dictation data is read."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

CACHE = Path.home() / ".cache" / "self-harness" / "benchmarks"
HF = "https://huggingface.co/datasets/"
FLEURS = (
    HF
    + "google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/"
)
AASR = HF + "Andrew0425/AASR-Bench/resolve/802577d4ee1424653b0152e9e37b7b4a1fa5efbf/"
AASR_META = "09ea7a9977b9e6633ca1c8e1cb3f5e717f5c35b5364d8355ba37d92eff92eecc"
AASR_SUMS = "5e20ca82e2ebe8970dc90f7c681b7f39fd7a64b9bc1bcd0417eb2054f2f9410c"
FLEURS_META = "5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21"
FLEURS_TAR = "09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166"


def valid(path, sha):
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == sha


def download(url, path, sha, cap=16_000_000):
    if valid(path, sha):
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(5):
        fd, part = tempfile.mkstemp(dir=path.parent, prefix=".download-")
        try:
            with (
                os.fdopen(fd, "wb") as out,
                requests.get(url, stream=True, timeout=(15, 90)) as response,
            ):
                response.raise_for_status()
                for block in response.iter_content(chunk_size=256 * 1024):
                    if out.tell() + len(block) > cap:
                        raise ValueError("Download exceeds size limit")
                    out.write(block)
            if not valid(Path(part), sha):
                raise ValueError("Checksum mismatch")
            os.replace(part, path)
            return path
        except (OSError, ValueError, requests.RequestException) as exc:
            if attempt == 4:
                raise RuntimeError(f"{path.name}: {type(exc).__name__}") from None
            time.sleep(2**attempt)
        finally:
            Path(part).unlink(missing_ok=True)


def aasr_records(root):
    meta = root / "aasr.jsonl"
    if not valid(meta, AASR_META):
        raise ValueError("Check your AASR-Bench metadata")
    rows = [json.loads(line) for line in meta.read_text(encoding="utf8").splitlines()]
    rows = [r for r in rows if r["language"] == "zh"]
    if len(rows) != 510 or len({r["audio"] for r in rows}) != 510:
        raise ValueError("Unexpected Mandarin subset")
    for r in rows:
        if not re.fullmatch(r"audio/[A-Za-z0-9_.-]+\.wav", r["audio"]):
            raise ValueError("Invalid audio name")
    return rows


def aasr_hashes(root):
    path = root / "sums.txt"
    if not valid(path, AASR_SUMS):
        raise ValueError("Check your AASR-Bench checksums")
    return {
        key: sha
        for sha, key in (
            s.split(maxsplit=1) for s in path.read_text().splitlines() if s.strip()
        )
    }


def get_aasr(root, workers):
    download(AASR + "data/benchmark.jsonl", root / "aasr.jsonl", AASR_META)
    download(AASR + "metadata/sha256sums.txt", root / "sums.txt", AASR_SUMS)
    hashes = aasr_hashes(root)
    rows = aasr_records(root)
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = []
        for row in rows:
            key = "data/" + row["audio"]
            tasks.append(
                executor.submit(download, AASR + key, root / row["audio"], hashes[key])
            )
        for n, future in enumerate(as_completed(tasks), 1):
            try:
                future.result()
            except RuntimeError as exc:
                errors.append(str(exc))
            if n % 25 == 0 or n == len(tasks):
                print(
                    f"AASR Mandarin {n}/{len(tasks)}, failed {len(errors)}", flush=True
                )
    if errors:
        raise RuntimeError(
            f"Rerun to retry {len(errors)} failed files, first failure {errors[0]}"
        )


def fleurs_records(root):
    path = root / "test.tsv"
    if not valid(path, FLEURS_META):
        raise ValueError("Check your FLEURS metadata")
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        fields = line.split("\t")
        if len(fields) != 7 or not re.fullmatch(r"[0-9]+\.wav", fields[1]):
            raise ValueError("Invalid FLEURS entry")
        rows.append(
            {
                "audio": "test/" + fields[1],
                "oral": fields[3],
                "clean": fields[2],
                "scene": "read",
                "frames": int(fields[5]),
            }
        )
    if len(rows) != 945 or len({r["audio"] for r in rows}) != 945:
        raise ValueError("Unexpected FLEURS split")
    return rows


def get_fleurs(root):
    download(FLEURS + "test.tsv", root / "test.tsv", FLEURS_META)
    rows = fleurs_records(root)
    archive = download(
        FLEURS + "audio/test.tar.gz", root / "test.tar.gz", FLEURS_TAR, 530_000_000
    )
    names = {Path(row["audio"]).name for row in rows}
    (root / "test").mkdir(exist_ok=True)
    seen = set()
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            name = Path(entry.name).name
            if not entry.isfile() or name not in names:
                continue
            if entry.size > 16_000_000 or name in seen:
                raise ValueError("Invalid archive")
            with tar.extractfile(entry) as source:
                data = source.read()
            dst = root / "test" / name
            if dst.is_symlink():
                raise ValueError("Refusing symlink")
            dst.write_bytes(data)
            seen.add(name)
    if seen != names:
        raise ValueError("Missing audio")
    print(f"FLEURS Mandarin test {len(seen)}/{len(names)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("fleurs", "aasr"))
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    if args.dataset == "fleurs":
        get_fleurs(args.cache)
    else:
        get_aasr(args.cache, args.workers)
