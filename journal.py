import fcntl
import json
import os
import wave
from datetime import datetime
from pathlib import Path

DIRECTORY = Path.home() / "Documents" / "听写日志"
AUDIO = DIRECTORY / "录音"


def save_audio(started, pcm):
    folder = AUDIO / started.date().isoformat()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / (started.strftime("%H%M%S-%f") + ".wav")
    tmp = target.with_suffix(".part")
    with tmp.open("xb") as file:
        os.fchmod(file.fileno(), 0o600)
        with wave.open(file, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(pcm)
    tmp.replace(target)
    return target


def recent_audio():
    if AUDIO.exists():
        return sorted(recordings(), reverse=True)[:20]
    return []


def append_record(started, duration, transcript, text, directory=DIRECTORY, **metadata):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{started.date()}.jsonl"
    entry = {"started_at": started.isoformat(timespec="milliseconds"),
             "completed_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
             "audio_seconds": round(duration, 2), "transcript": transcript, "text": text, **metadata}
    with open(path, "a", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")


# Only the formatter's own trailing punctuation can be restored on a repeat.
# Never persist editor text in the reversible suffix.
_ENDS = "，、。；：！？.,:;!?)） \t\u3000\u00a0"


def insertion_metadata(original, delivered):
    if delivered == original:
        return {}
    added = delivered.endswith(("）", ")")) and not original.startswith(delivered)
    base = delivered[:-1] if added else delivered
    if not base or not original.startswith(base):
        return {}
    suffix = original[len(base):]
    if len(suffix) > 8 or suffix.strip(_ENDS):
        return {}
    meta = {"boundary_close": True} if added else {}
    if suffix:
        meta["standalone_end"] = suffix
    return meta


def standalone_text(row):
    """Reconstruct the unadapted formatter output for a new destination."""
    text = row["text"]
    suffix = row.get("standalone_end", "")
    if not isinstance(suffix, str) or len(suffix) > 8 or suffix.strip(_ENDS):
        return text
    if row.get("boundary_close") is True:
        if len(text) <= 1 or not text.endswith(("）", ")")):
            return text
        text = text[:-1]
    return text + suffix


def recent_results(paths, *, originals=None):
    results = {}
    wanted = {str(path.relative_to(DIRECTORY)): path for path in paths}
    for day in {path.parent.name for path in paths}:
        journal = DIRECTORY / (day + ".jsonl")
        if not journal.exists():
            continue
        for line in journal.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (isinstance(entry, dict) and isinstance(entry.get("audio"), str)
                    and entry["audio"] in wanted and isinstance(entry.get("text"), str) and entry["text"]):
                target = wanted[entry["audio"]]
                results[target] = entry["text"]
                if originals is not None:
                    originals[target] = standalone_text(entry)
    return results


def recordings():
    import re
    for path in AUDIO.glob("????-??-??/*.wav"):
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            continue
        if re.fullmatch(r"\d{6}-\d{6}", path.stem):
            try:
                datetime.strptime(path.parent.name + path.stem, "%Y-%m-%d%H%M%S-%f")
            except ValueError:
                continue
            yield path


def cleanup_candidates(files, now, days=30, byte_limit=1024**3, protected=()):
    """Time-ordered retention. Work from the recording date, never the last playback."""
    from datetime import timedelta
    remaining = byte_limit
    expired = now.replace(tzinfo=None) - timedelta(days=days)
    for path in sorted(files, reverse=True):
        stamp = datetime.strptime(path.parent.name + path.stem, "%Y-%m-%d%H%M%S-%f")
        remaining -= path.stat().st_size
        if (stamp < expired or remaining < 0) and path not in protected:
            yield path
