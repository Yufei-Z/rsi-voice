"""A fixed synthetic suite. Score the *entire* editor, not a transcript preview."""

import base64
import hashlib
import io
import json
import re
import statistics
import unicodedata
import wave
from pathlib import Path

from benchmarks.metric import distance

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks/tasks.json"
PAGE = ROOT / "docs/compare.html"
VERSION = "yipai-1"
PIN = "e1494ceb43d245e3d0e23bf019e400b9c1030524a3935a5bd756fdf2fbc90b1f"
END = "。！？.?!，,、:：;；…"


def cases():
    items = json.loads(SPEC.read_text(encoding="utf-8"))
    assert len({row["id"] for row in items}) == len(items) == 30
    return items


def parts(item):
    return tuple(item.get(k, "") for k in ("before", "replace", "after"))


def as_pcm(data):
    with wave.open(io.BytesIO(data)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Expected mono 16 kHz PCM")
        buf = f.readframes(f.getnframes())
        if (
            not 8000 <= len(buf) <= 16000 * 2 * 25
            or len(data) != len(buf) + 44
            or len(buf) != 2 * f.getnframes()
        ):
            raise ValueError("Unexpected WAV length")
        return buf


def build_assets(folder):
    from scipy.io import wavfile

    from benchmarks.evaluate import pcm16

    result = {}
    for item in cases():
        name = item["id"]
        source = folder / (name + ".wav")
        if not re.fullmatch(r"[a-z][0-9]{2}", name) or source.is_symlink():
            raise ValueError("Unexpected asset")
        buf = io.BytesIO()
        wavfile.write(buf, 16000, pcm16(source))
        data = buf.getvalue()
        as_pcm(data)
        result[name] = data
    return result


def load(page=PAGE):
    text = page.read_text(encoding="utf8")
    payload = json.loads(re.search(r"^const suite=(.*);$", text, re.MULTILINE)[1])
    if payload["cases"] != cases() or payload["version"] != VERSION:
        raise ValueError("Suite mismatch")
    audio = {k: base64.b64decode(v, validate=True) for k, v in payload["audio"].items()}
    if set(audio) != {c["id"] for c in cases()}:
        raise ValueError("Missing audio")
    for data in audio.values():
        as_pcm(data)
    if payload.get("sha256") != PIN or suite_id(audio) != PIN:
        raise ValueError("Unreviewed corpus")
    return audio


def suite_id(audio):
    h = hashlib.sha256(json.dumps(cases(), sort_keys=True).encode())
    for name in sorted(audio):
        h.update(audio[name])
    return h.hexdigest()


def surface(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def content(s):
    return "".join(c for c in surface(s) if unicodedata.category(c)[0] in "LNM")


def score(item, result):
    before, old, after = parts(item)
    valid = (
        result.startswith(before)
        and result.endswith(after)
        and len(result) >= len(before) + len(after)
    )
    inserted = result[len(before) : len(result) - len(after)] if valid else ""
    changed = bool(inserted.strip() and (not old or old not in inserted))
    expected = item["expected"]
    matches = valid and changed and surface(inserted) == surface(expected)
    return {
        "intact": valid,
        "landed": valid and changed,
        "content": valid and changed and content(inserted) == content(expected),
        "exact": result == before + expected + after,
        "surface": matches,
        "optional_stop": matches
        or (
            valid
            and changed
            and not after
            and expected.endswith("。")
            and surface(inserted) == surface(expected[:-1])
        ),
        "duplicate_end": bool(
            valid
            and after
            and after[0] in END
            and inserted.rstrip()
            and inserted.rstrip()[-1] in END
        ),
        # An unchanged selection is a miss, even when it shares characters with the answer.
        "edits": distance(surface(expected), surface(inserted) if changed else ""),
        "characters": len(surface(expected)),
    }


def summarize(items):
    if not items:
        raise ValueError("No trials")
    summary = {"n": len(items)}
    for k in (
        "landed",
        "intact",
        "content",
        "exact",
        "surface",
        "duplicate_end",
        "edits",
        "characters",
    ):
        summary[k] = sum(int(row[k]) for row in items)
    summary["edit_pct"] = round(100 * summary["edits"] / summary["characters"], 2)
    if all("loop_correlation" in r for r in items):
        summary["min_correlation"] = min(r["loop_correlation"] for r in items)
    for key in ("paste_ms", "settle_ms", "first_preview_ms", "verify_ms", "ready_ms"):
        lat = sorted(r[key] for r in items if r.get(key) is not None and r["landed"])
        if lat:
            summary[key] = {
                "n": len(lat),
                "p50": round(statistics.median(lat), 1),
                "p95": round(
                    statistics.quantiles(lat, n=100, method="inclusive")[94]
                    if len(lat) > 1
                    else lat[0],
                    1,
                ),
            }
    for k in (
        "optional_stop",
        "clipboard_restored",
        "single_event",
        "matched_readback",
        "guarded",
        "fallback",
    ):
        if all(k in r for r in items):
            summary[k] = sum(bool(r[k]) for r in items)
    return summary


def aggregate(trials):
    if sorted(x["id"] for x in trials) != sorted(x["id"] for x in cases()):
        raise ValueError("Exactly one trial per task required; keep failed trials")
    groups = {}
    for c in cases():
        groups.setdefault(c["group"], []).append(c["id"])
    return {
        "all": summarize(trials),
        "groups": {
            g: summarize([r for r in trials if r["id"] in ids])
            for g, ids in groups.items()
        },
    }
