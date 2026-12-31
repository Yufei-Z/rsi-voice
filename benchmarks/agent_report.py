"""Build an aggregate product comparison from complete paired, warmed runs only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.tasks import PIN, VERSION, aggregate, cases

SYSTEMS = (
    "before",
    "qwen",
    "whisper",
    "qwen-original",
    "whisper-original",
    "qwen-refiner",
    "whisper-refiner",
    "qwen-full",
    "whisper-full",
)
FLAGS = (
    "landed",
    "intact",
    "content",
    "exact",
    "surface",
    "duplicate_end",
    "clipboard_restored",
    "single_event",
    "matched_readback",
    "fallback",
)
TIMES = ("paste_ms", "verify_ms", "first_preview_ms")


def safe_trial(row, *, loop=False):
    """Never forward arbitrary keys, text, or per-record metadata to a public report."""
    t = {"id": row["id"]}
    for name in FLAGS:
        if type(row[name]) is not bool:
            raise ValueError("Invalid trial flag")
        t[name] = row[name]
    # Older recordings only have strict match flags. They cannot distinguish
    # a missing full stop from a punctuation change within the sentence.
    if "optional_stop" in row:
        flag = row["optional_stop"]
        if (
            type(flag) is not bool
            or (t["surface"] and not flag)
            or (flag and not t["content"])
        ):
            raise ValueError("Invalid optional full stop score")
        t["optional_stop"] = flag
    for name in TIMES:
        value = row[name]
        if value is not None and (
            type(value) not in (int, float) or not 0 <= value < 180000
        ):
            raise ValueError("Unexpected time")
        t[name] = value
    if loop:
        corr, ready = row.get("loop_correlation"), row.get("ready_ms")
        if not (type(corr) in (float, int) and 0.98 <= corr <= 1):
            raise ValueError("Loopback audio did not match")
        if not (type(ready) in (float, int) and 0 <= ready < 5000):
            raise ValueError("Invalid loopback startup")
        t.update(loop_correlation=corr, ready_ms=ready)
    for name in ("edits", "characters"):
        if type(row[name]) is not int or not 0 <= row[name] <= 8192:
            raise ValueError("Invalid edit counts")
        t[name] = row[name]
    if row.get("reason"):
        if row["reason"] not in ("skipped", "accepted", "vetoed"):
            raise ValueError("Unrecognized experimental decision")
        t["guarded"] = row["reason"] == "accepted"
    return t


def compare(runs):
    if "qwen" not in runs or set(runs) - set(SYSTEMS):
        raise ValueError("Expected a current Qwen baseline")
    output = {"suite": VERSION, "sha256": PIN, "systems": {}}
    transport = None
    verified = {}
    for name, d in runs.items():
        if (
            d["suite"] != VERSION
            or d["sha256"] != PIN
            or d["realtime"] is not True
            or d["warmed"] is not True
            or d["system"] != ("qwen" if name == "before" else name)
        ):
            raise ValueError("Mixed protocol or wrong system")
        if d["transport"] not in (
            "isolated-ax",
            "direct-cocoa",
            "blackhole-cocoa",
            "blackhole-ax",
        ) or transport not in (
            None,
            d["transport"],
        ):
            raise ValueError("Different editor protocols")
        output["transport"] = transport = d["transport"]
        rows = [
            safe_trial(x, loop=transport.startswith("blackhole-")) for x in d["trials"]
        ]
        if any(x["fallback"] for x in rows):
            raise ValueError("A model fell back. Retain that run separately.")
        output["systems"][name] = aggregate(rows)
        verified[name] = {r["id"]: r for r in rows}
    base = verified["qwen"]
    for name, items in verified.items():
        if name == "qwen":
            continue
        matches = 0
        wins = 0
        losses = 0
        for task in cases():
            left, right = base[task["id"]], items[task["id"]]
            if left["characters"] != right["characters"]:
                raise ValueError("Inconsistent reference")
            matches += left["edits"] == right["edits"]
            wins += left["edits"] < right["edits"]
            losses += left["edits"] > right["edits"]
        output["systems"][name]["paired_edits_vs_qwen"] = {
            "qwen_fewer": wins,
            "equal": matches,
            "other_fewer": losses,
        }
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    runs = {}
    for name in SYSTEMS:
        path = args.folder / (args.prefix + name + ".json")
        if path.is_file():
            runs[name] = json.loads(path.read_text(encoding="utf8"))
    args.out.write_text(
        json.dumps(compare(runs), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
