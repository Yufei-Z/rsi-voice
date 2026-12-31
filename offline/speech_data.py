"""Read the earliest successful dictation per recording. No application imports."""

import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / "Documents" / "听写日志"
WORDS = (
    "然后",
    "其实",
    "我觉得",
    "我感觉",
    "就是",
    "这个",
    "那个",
    "可能",
    "大概",
    "比如说",
    "呃",
    "嗯",
)
UNIT = re.compile(r"[\u3400-\u9fff]|[A-Za-z]+|[0-9]+(?:\.[0-9]+)?")
AUDIO = re.compile(r"录音/\d{4}-\d{2}-\d{2}/\d{6}-\d{6}\.wav")


def units(text):
    return len(UNIT.findall(text))


def corpus(until=None, root=ROOT):
    until = until or datetime.now().strftime("%Y-%m-%d/%H%M%S")
    records = {}
    for f in sorted(root.glob("????-??-??.jsonl")):
        if f.stem > until[:10] or f.is_symlink() or not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # An append in progress may have written an incomplete line.
            if not isinstance(r, dict):
                continue
            k = r.get("audio")
            if not isinstance(k, str) or not AUDIO.fullmatch(k) or k[3:20] > until:
                continue
            if (
                isinstance(r.get("text"), str)
                and r["text"]
                and isinstance(r.get("transcript"), str)
                and r["transcript"]
                and isinstance(r.get("audio_seconds"), (int, float))
                and 0 <= r["audio_seconds"] < 86400
            ):
                records.setdefault(k, r)
    return [
        dict(records[k], id=k[8:13].replace("-", "") + "-" + k[14:20])
        for k in sorted(records)
    ]


def roster(rows, word):
    return [
        (r, i.start())
        for r in rows
        for i in re.finditer(re.escape(word), r["transcript"])
    ]


def stats(rows, field="transcript"):
    texts = [r[field] for r in rows]
    size = sum(map(units, texts))
    tally = {}
    for w in WORDS:
        counts = [s.count(w) for s in texts]
        tally[w] = [sum(counts), sum(n > 0 for n in counts), sum(n > 1 for n in counts)]
    return {
        "n": len(rows),
        "units": size,
        "sec": round(sum(r["audio_seconds"] for r in rows), 2),
        "terms": tally,
    }


def buckets(rows):
    for left, right in ((0, 15), (15, 30), (30, float("inf"))):
        yield stats([r for r in rows if left <= r["audio_seconds"] < right])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", default=None, help="YYYY-MM-DD/HHMMSS local time")
    p.add_argument("--from-date", default="")
    p.add_argument(
        "--word", help="Print private concordance lines only when explicitly requested"
    )
    a = p.parse_args()
    rows = [r for r in corpus(a.until) if r["audio"][3:13] >= a.from_date]
    if a.word:
        for i, (r, j) in enumerate(roster(rows, a.word), 1):
            s = r["transcript"]
            print(
                i,
                r["id"],
                s[max(0, j - 12) : j] + "•" + s[j + len(a.word) : j + len(a.word) + 16],
            )
    else:
        print("识别稿", stats(rows))
        print("整理稿", stats(rows, "text"))
        for name, group in zip(("<15s", "15–<30s", "≥30s"), buckets(rows)):
            print(name, group)
