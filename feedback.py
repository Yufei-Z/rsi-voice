"""Bounded edit feedback. A candidate is a patch against an existing dictation only."""

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from journal import DIRECTORY, standalone_text
from parentheses import in_parentheses

PENDING = DIRECTORY / "修订" / "待确认"
REPORTS = DIRECTORY / "优化"
AUDIO_KEY = re.compile(r"录音/\d{4}-\d{2}-\d{2}/\d{6}-\d{6}\.wav")
SENSITIVE = re.compile(
    r"(?i)(?:https?://|www\.|[\w.+-]+@[\w.-]+|(?:密码|口令|令牌|密钥|验证码|"
    r"password|secret|bearer|api[ _-]?key)\s*[:=： ]|\b(?:sk-|ghp_|AKIA|eyJ)"
    r"[A-Za-z0-9_-]{7,}|[A-Za-z\d_=-]{24,}|\d{7,})"
)
MAX_CHARS = 1600
MAX_AGE = 14 * 86400
MAX_PENDING = 2000


def placement(before, bounds):
    """Convert the verified insertion range to one category, saving no text."""
    if not isinstance(before, str) or not isinstance(bounds, tuple) or len(bounds) != 2:
        return None
    start, stop = bounds
    if not (type(start) is type(stop) is int and 0 <= start <= stop <= len(before)):
        return None
    if start != stop:
        return "selection"
    if not before.strip():
        return "empty"
    return "middle" if before[start:].strip() else "append"


def parenthesis_context(before, bounds):
    """Use only adjacent delimiters. Never retain text, offsets or the exact marks."""
    if placement(before, bounds) is None:
        return None
    start, stop = bounds
    if not start or before[start-1] not in "（(":
        return "other"
    if stop == len(before):
        return "open"
    if (before[start-1], before[stop]) in (("（", "）"), ("(", ")")):
        return "pair"
    return "other"


def short_edit(a, b):
    # A single, short technical word may change two of its five letters.
    a, b = [s.strip(" .,，。!?！？").casefold() for s in (a, b)]
    if not a or not b or abs(len(a) - len(b)) > 2:
        return False
    if all(re.fullmatch("[a-z]{3,16}", s) for s in (a, b)):
        return a[0] == b[0] and SequenceMatcher(None, a, b).ratio() >= 0.4
    return (
        all(re.fullmatch(r"[\u3400-\u9fff]{2,4}", s) for s in (a, b))
        and len(a) == len(b)
        and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    )


def atomic_write(path, text):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".dict-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_json(path, obj):
    atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def patch_for(original, candidate):
    if (
        not original
        or not candidate
        or original == candidate
        or max(len(original), len(candidate)) > MAX_CHARS
    ):
        return None
    if SENSITIVE.search(candidate) or SENSITIVE.search(original):
        return None
    matcher = SequenceMatcher(None, original, candidate, autojunk=False)
    edits = []
    for tag, start, end, i, j in matcher.get_opcodes():
        if tag == "equal":
            continue
        new = candidate[i:j]
        if tag == "insert" and start in (0, len(original)) and re.search(r"\w", new):
            return None  # likely a continuation or a new message
        if len(new) > 32 or end - start > 48 or len(edits) >= 10:
            return None
        edits.append([start, end, new])
    cost = sum(max(b - a, len(s)) for a, b, s in edits)
    if cost > max(4, min(80, len(original) * 0.30)) or (
        matcher.ratio() < 0.60 and not short_edit(original, candidate)
    ):
        return None
    return edits or None


def apply_patch(original, edits):
    result = original
    for start, end, s in reversed(edits):
        if not 0 <= start <= end <= len(original):
            raise ValueError("invalid range")
        result = result[:start] + s + result[end:]
    if patch_for(original, result) != edits:
        raise ValueError("invalid edit")
    return result


def pending_path(audio):
    if not AUDIO_KEY.fullmatch(audio):
        raise ValueError("invalid audio key")
    return PENDING / (audio[3:-4].replace("/", "_") + ".json")


def pending_entries():
    """Order by the last saved change, including edits of older recordings."""
    entries = []
    try:
        with os.scandir(PENDING) as files:
            for f in files:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{6}-\d{6}\.json", f.name):
                    continue
                try:
                    if f.is_file(follow_symlinks=False):
                        entries.append((f.stat(follow_symlinks=False).st_mtime, Path(f.path)))
                except FileNotFoundError:
                    continue
    except FileNotFoundError:
        pass
    return sorted(entries, reverse=True)


def pending_files():
    return [path for _, path in pending_entries()]


def prune_pending():
    cutoff = time.time() - MAX_AGE
    for i, (modified, path) in enumerate(pending_entries()):
        try:
            if (i >= MAX_PENDING or modified < cutoff) and path.lstat().st_mtime == modified:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass


def read_pending(path, *, metadata=None, journals=None):
    """Recover the original from its own journal, also after an ASR retry."""
    if path.is_symlink() or path.parent != PENDING:
        raise ValueError("invalid feedback location")
    row = json.loads(path.read_text(encoding="utf8"))
    audio = row["audio"]
    if pending_path(audio) != path:
        raise ValueError("audio mismatch")
    original = journal_text(audio, row["base"], journals=journals)
    result = apply_patch(original, row["edits"])
    if metadata is not None:
        metadata.update(saved_at=row.get("saved_at"), count=len(row["edits"]))
    return DIRECTORY / audio, original, result


def draft_variants(row):
    """Manual re-insertion may legitimately restore or omit a sentence ending."""
    text = row.get("text")
    if not isinstance(text, str) or not text:
        return
    yield text
    original = standalone_text(row)
    if original != text:
        yield original
    if not original.endswith(("...", "……")):
        trimmed = original.rstrip("，、。；：！？.,:;!?").rstrip()
        if trimmed and trimmed != original and trimmed != text:
            yield trimmed
    # Repeating the same dictation can legitimately add or reuse a closer.
    # These variants only resolve the hash of an actual captured edit.
    for left, right in (("（", ""), ("(", ""), ("（", "）")):
        variant = in_parentheses(original, left, right, tail_known=True)
        if variant and variant not in (text, original):
            yield variant


def journal_rows(path):
    """A malformed or partially appended line must not hide an entire day's edits."""
    if path.is_symlink() or not path.is_file():
        return
    with path.open("rb") as lines:
        for line in lines:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict):
                yield row


def journal_text(audio, base=None, *, journals=None):
    """Use the first logged output for an audit, the matched retry for a patch."""
    if not AUDIO_KEY.fullmatch(audio):
        raise ValueError("invalid audio key")
    journal = DIRECTORY / (Path(audio).parent.name + ".jsonl")
    # The cache is owned by a single report or dialog. Do not keep editor text
    # in a process-wide cache. Different retries can have different base hashes.
    if journals is not None and journal in journals:
        return journals[journal][(audio, base)]
    entries = {}
    for saved in journal_rows(journal):
        try:
            key = saved["audio"]
            if journals is None and key != audio:
                continue
            for text in draft_variants(saved):
                if journals is not None:
                    entries.setdefault((key, None), text)
                    entries[(key, digest(text))] = text
                elif base is None or digest(text) == base:
                    return text
        except (ValueError, AttributeError, TypeError, KeyError):
            continue
    if journals is not None:
        journals[journal] = entries
        return entries[(audio, base)]
    raise ValueError("missing original")


@dataclass
class EditSession:
    anchor: object
    draft: str | None = None
    changed: float = 0.0
    saved: str | None = None
    ended: bool = False
    interrupted: float | None = None

    def sample(self, current, value, now):
        # No intermediate keystrokes are written. Undo removes the pending patch.
        if self.ended:
            return False
        a = self.anchor
        if now - a.timestamp > 120 or not a.target.matches(current):
            self.ended = True
            return False
        candidate = a.extract(current, value)
        if not candidate:
            # A partly typed replacement can temporarily be a poor match.
            # Never retain the intermediate value, and stop on send/clear.
            self.draft = None
            if self.interrupted is None:
                self.interrupted = now
            self.ended = not a.same_bounds(value) or now - self.interrupted > 2.0
            return False
        self.interrupted = None
        if self.draft != candidate:
            self.draft, self.changed = candidate, now
            return False
        if now - self.changed < 0.6 or self.saved == candidate:
            return False
        audio = str(a.path.relative_to(DIRECTORY))
        path = pending_path(audio)
        if candidate == a.original:
            if self.saved is None:
                return False
            path.unlink(missing_ok=True)
        else:
            edits = patch_for(a.original, candidate)
            if not edits:
                return False
            save_json(
                path,
                {
                    "audio": audio,
                    "base": digest(a.original),
                    "edits": edits,
                    "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                },
            )
            prune_pending()
        self.saved = candidate
        return True
