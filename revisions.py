"""Verified insertions and explicitly confirmed corrections."""
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import time

from journal import DIRECTORY
from feedback import short_edit

FOLDER = DIRECTORY / "修订"
VOCAB = FOLDER / "个人词表.txt"


@dataclass
class Insertion:
    path: Path
    target: object
    original: str
    timestamp: float
    left: int
    right: int
    signature: int

    @classmethod
    def capture(cls, path, target, original, before, after, *, bounds=None):
        # Keep only lengths and a per-process hash of surrounding text.
        if not isinstance(before, str) or not isinstance(after, str) or not original:
            return None
        if bounds is not None:
            left, end = bounds
            if not 0 <= left <= end <= len(before):
                return None
            prefix, suffix = before[:left], before[end:]
            if after != prefix + original + suffix:
                return None
            return cls(path, target, original, time.monotonic(), len(prefix), len(suffix),
                       hash((prefix, suffix)))
        if after.count(original) != 1:
            return None
        prefix, _, suffix = after.partition(original)
        if before != prefix + suffix:
            return None
        return cls(path, target, original, time.monotonic(), len(prefix), len(suffix),
                   hash((prefix, suffix)))

    def same_bounds(self, value):
        if not isinstance(value, str) or len(value) <= self.left+self.right:
            return False
        end = len(value)-self.right
        return hash((value[:self.left],value[end:])) == self.signature

    def extract(self, current, value):
        if time.monotonic()-self.timestamp > 600 or not self.target.matches(current):
            return None
        if not self.same_bounds(value):
            return None
        candidate = value[self.left:len(value)-self.right]
        if len(candidate) > len(self.original)*1.5 + 10:
            return None
        if candidate != self.original and candidate.startswith(self.original):
            # Ordinary typing after a dictation is not a correction.
            if re.search(r'[\w]', candidate[len(self.original):]):
                return None
        if SequenceMatcher(None, self.original, candidate).ratio() < .60:
            if not short_edit(self.original,candidate):
                return None
            names = {entry.partition("=")[0].strip().casefold() for entry in vocabulary()}
            if candidate.strip(" .,，。!?！？").casefold() not in names:
                return None
        return candidate


def parse_terms(raw):
    terms = []
    for s in re.split(r"[,，、;；\n]", raw):
        s = s.strip()
        if s and len(s) <= 32 and not any(x in s for x in "<>|") and s not in terms:
            terms.append(s)
    return terms[-32:]


def checked_terms(raw):
    entries = list(dict.fromkeys(t.strip() for t in re.split(r"[,，、;；\n]", raw) if t.strip()))
    if len(entries) > 32:
        raise ValueError("热词最多 32 条，请删减后保存。")
    for entry in entries:
        if len(entry) > 32 or any(c in entry for c in "<>|"):
            raise ValueError("每条最多 32 字，不能包含 < > |。")
        if entry.count("=") > 1 or any(not s.strip() for s in entry.split("=")):
            raise ValueError("请填写热词，或使用「标准写法 = 常见误写」。")
    return entries


def vocabulary():
    try:
        return parse_terms(VOCAB.read_text(encoding='utf-8'))
    except (OSError, UnicodeError):
        return []


def set_terms(terms):
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = VOCAB.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf8", opener=lambda p, f:os.open(p,f,0o600)) as out:
        out.write("\n".join(terms) + "\n")
    tmp.replace(VOCAB)


def save_revision(path, original, corrected, *, kind="correction", source="manual"):
    if kind not in ("correction", "style", "accepted"):
        raise ValueError("invalid kind")
    corrected = corrected.strip()
    if not original or not corrected or (original.strip() == corrected) != (kind=="accepted"):
        return False
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    audio = str(path.relative_to(DIRECTORY))
    row = {"saved_at":now.isoformat(timespec="seconds"), "audio":audio,
           "original":original, "corrected":corrected, "kind":kind, "source":source}
    journal = DIRECTORY/(path.parent.name+".jsonl")
    if journal.exists():
        for line in reversed(journal.read_text(encoding="utf8").splitlines()):
            try:
                src = json.loads(line)
            except json.JSONDecodeError:
                continue
            if src.get("audio")==audio and src.get("text")==original:
                row.update({k:src.get(k) for k in ("transcript","asr","formatter","fallback","completed_at")})
                break
    with open(FOLDER/(now.date().isoformat()+".jsonl"),"a",encoding="utf8",
              opener=lambda p,f:os.open(p,f,0o600)) as out:
        out.write(json.dumps(row,ensure_ascii=False)+"\n")
    return True


def references(*, include_style=False):
    latest = {}
    for file in sorted(FOLDER.glob("*.jsonl")):
        for line in file.read_text(encoding="utf8").splitlines():
            try:
                row = json.loads(line)
                if re.fullmatch(r"录音/\d{4}-\d{2}-\d{2}/\d{6}-\d{6}\.wav",row["audio"]) and row["corrected"]:
                    latest[DIRECTORY/row["audio"]] = row
            except (ValueError,KeyError,TypeError):
                continue
    return {p:r for p,r in latest.items() if include_style or r.get("kind") != "style"}
