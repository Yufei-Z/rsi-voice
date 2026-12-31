"""macOS synthetic stress test. Generate locally and compare on identical ASR output."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.agent import private_home
from benchmarks.fetch import CACHE
from benchmarks.repairs import PIN, distance, normalize, propose_output

SHA = "8515752b312d079347dcd2712143f7dd11fbdcd2151b12565122cfc62ccc501e"


def cases():
    if hashlib.sha256(PIN.read_bytes()).hexdigest() != SHA:
        raise ValueError("Synthetic control set changed")
    return json.loads(PIN.read_text(encoding="utf8"))


def synthesize(row, path):
    subprocess.run(
        [
            "/usr/bin/say",
            "-v",
            "Tingting",
            "-r",
            "183",
            "-o",
            str(path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            row["text"],
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )


def summarize(rows, predict):
    groups = defaultdict(Counter)
    for row in rows:
        before, after, action = predict(row)
        target = normalize(row["expected"])
        old = distance(normalize(before), target)
        new = distance(normalize(after), target)
        counts = groups[row["group"]]
        counts["n"] += 1
        counts["before_exact"] += int(old == 0)
        counts["after_exact"] += int(new == 0)
        counts["better" if old > new else "worse" if new > old else "tie"] += 1
        counts["before_edits"] += old
        counts["after_edits"] += new
        counts["characters"] += len(target)
        counts["changed"] += int(before != after)
        counts[action] += 1
    return dict(groups)


def run(folder, *, generate=synthesize):
    from inference import QASR, Engine
    from layout import AUTO, format_text
    from voice import recognize

    engine = Engine()
    try:

        def predict(row):
            path = folder / (row["id"] + ".wav")
            generate(row, path)
            raw = recognize(path, QASR, engine, [])
            original = format_text(raw, AUTO, engine, repair=False) if raw else ""
            result, action = propose_output(raw, original, engine)
            return original, result, action

        return summarize(cases(), predict)
    finally:
        engine.close()


if __name__ == "__main__":
    with private_home(CACHE), tempfile.TemporaryDirectory(prefix="rsi-say-") as tmp:
        print(json.dumps(run(Path(tmp)), ensure_ascii=False, indent=2))
