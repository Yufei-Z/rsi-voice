"""Test small writing preferences on past edits, without changing live output.

Only aggregates leave this module. The separately frozen listening set stays
out of discovery, historical checks and coverage counts alike.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date

from benchmarks.metric import distance
from feedback import AUDIO_KEY, SENSITIVE, patch_for
from learning import NEGATIONS, NUMBERS, apply_spacing, boundaries, direction_words

# Deliberately test even over-broad rules to quantify their cost. None of
# these functions are used by the live formatter.
LIMIT = 360
SHORT = 30
END = re.compile(r"[。！？!?\n]")
PLACES = {
    "empty": "空白框",
    "append": "接在末尾",
    "middle": "文中插入",
    "selection": "替换选区",
}


def short_sentence(text):
    return len(text.rstrip("。？")) <= SHORT and not END.search(text[:-1])


def alternatives(text):
    if text.endswith("。"):
        yield "所有陈述句省略末句号", text[:-1]
        if short_sentence(text):
            yield "短句省略末句号", text[:-1]
    if text.endswith("？") and short_sentence(text):
        yield "短句省略末问号", text[:-1]
    for word in ("其实", "然后", "这个", "那个"):
        if word in text:
            yield f"一律去掉「{word}」", re.sub(word + r"[，,]?", "", text)
    words = {w for w, _, _ in boundaries(text)}
    if words:
        for title, value in (("中英之间留一格", " "), ("中英之间不留空格", "")):
            yield title, apply_spacing(text, dict.fromkeys(words, value))


def delta(source, target):
    """Avoid quadratic work on the common unedited prefix and suffix."""
    a = 0
    while a < min(len(source), len(target)) and source[a] == target[a]:
        a += 1
    x, y = len(source), len(target)
    while x > a and y > a and source[x - 1] == target[y - 1]:
        x -= 1
        y -= 1
    return distance(source[a:x], target[a:y])


def references(pairs, held):
    rows = {}
    ambiguous = set()
    for key, old, new in pairs:
        if (
            key in held
            or not AUDIO_KEY.fullmatch(key)
            or not old
            or not new
            or old == new
            or SENSITIVE.search(old)
            or SENSITIVE.search(new)
        ):
            continue
        try:
            day = date.fromisoformat(key.split("/")[1])
        except ValueError:
            continue
        item = (day, old, new)
        if key in rows and rows[key] != item:
            ambiguous.add(key)
        rows[key] = item
    return {k: v for k, v in rows.items() if k not in ambiguous}


def outcome(first, later):
    if first["worse"] or later["worse"]:
        return "有反例"
    if first["wins"] >= 2 and later["wins"] >= 2:
        return "值得复核"
    if not first["wins"] and not later["wins"]:
        return "暂无收益"
    return "继续观察"


# The report can display these marks, but no words or fragments of a draft.
MARKS = re.compile(r"[。！？，、：；（）()…—,.!?]{0,2}")
BRACKETS = {"pair": "已有成对括号", "open": "紧跟左括号且右侧为空", "other": "其他位置"}


def recurrent_edits(rows, entries, labels):
    """Discover edits across recording days and check all later eligible drafts.

    These are exploratory, post-selection counts. A replacement in the interior
    is not mechanically portable to a new sentence. Only replay suffix changes.
    """
    from edit_intent import ASR, identity

    repeated = defaultdict(dict)
    words = defaultdict(set)
    checked = 0
    eligible = []
    for key, (day, old, new) in rows.items():
        if max(len(old), len(new)) > LIMIT:
            continue
        edits = patch_for(old, new) or []
        tags = labels.get(identity(key, old, new), [])
        meta = entries.get(key, {})
        place = meta.get("parenthesis") if meta.get("text") == old else None
        if not isinstance(place, str) or place not in BRACKETS:
            place = None
        eligible.append((day, old, new, place))
        for idx, (start, end, add) in enumerate(edits):
            remove = old[start:end]
            if len(tags) == len(edits) and tags[idx] == ASR:
                checked += 1
                words[remove, add].add(day)
            if not MARKS.fullmatch(remove) or not MARKS.fullmatch(add):
                continue
            pos = "句末" if end == len(old) else "开头" if start == 0 else "句中"
            repeated[pos, remove, add][key] = day

    patterns = []
    for (pos, remove, add), clips in repeated.items():
        days = set(clips.values())
        if len(days) < 2:
            continue
        value = {
            "name": pos
            + (
                f"把「{remove}」改成「{add}」"
                if remove and add
                else f"删去「{remove}」"
                if remove
                else f"加上「{add}」"
            ),
            "days": len(days),
            "clips": len(clips),
            "later": {},
        }
        # Delimiters reflect the surrounding editor, not a global rewrite.
        if pos == "句末" and remove and not re.search(r"[（）()]", remove + add):
            counts = defaultdict(Counter)
            first = min(days)
            for day, old, new, place in eligible:
                if day <= first or not old.endswith(remove) or old == remove:
                    continue
                candidate = old[: -len(remove)] + add
                change = delta(old, new) - delta(candidate, new)
                result = "wins" if change > 0 else "worse" if change < 0 else "ties"
                counts["全部"][result] += 1
                if place:
                    counts[BRACKETS[place]][result] += 1
            value["later"] = {
                group: {k: detail[k] for k in ("wins", "ties", "worse")}
                for group, detail in counts.items()
            }
        patterns.append(value)
    patterns.sort(key=lambda x: (-x["clips"], x["name"]))
    return {
        "patterns": patterns[:12],
        "suspected": checked,
        "recurring": sum(len(days) >= 2 for days in words.values()),
    }


def shadow(pairs, entries, held, *, labels=None):
    """Compare proposals against the exact same edited drafts, split by day.

    A missing edit is not a positive label. An untouched log contributes only
    to exposure estimates. Multiple versions of one clip cannot vote twice.
    """
    pairs = list(pairs)
    held = set(held)
    rows = references(pairs, held)
    days = sorted(
        {day for day, old, new in rows.values() if max(len(old), len(new)) <= LIMIT}
    )
    boundary = days[(len(days) - 1) // 2] if days else None
    totals = defaultdict(lambda: (Counter(), Counter()))
    exposure, places, risk = Counter(), Counter(), Counter()
    used = edits = only_stop = excluded = 0
    for key, (day, old, new) in rows.items():
        if max(len(old), len(new)) > LIMIT:
            excluded += 1
            continue
        used += 1
        edits += len(patch_for(old, new) or [])
        only_stop += int(old.endswith(("。", "？", "！")) and old[:-1] == new)
        if direction_words(old) != direction_words(new):
            risk["开关或方向"] += 1
        if NEGATIONS.findall(old) != NEGATIONS.findall(new):
            risk["否定词"] += 1
        if NUMBERS.findall(old) != NUMBERS.findall(new):
            risk["数字"] += 1
        meta = entries.get(key, {})
        scene = meta.get("placement") if old == meta.get("text") else None
        if isinstance(scene, str) and scene in PLACES:
            places[PLACES[scene]] += 1
        original = delta(old, new)
        for label, candidate in alternatives(old):
            if not candidate or candidate == old:
                continue
            change = original - delta(candidate, new)
            keys = [label]
            if isinstance(scene, str) and scene in PLACES and label == "短句省略末句号":
                keys.append(label + " · " + PLACES[scene])
            for name in keys:
                counter = totals[name][int(day > boundary)]
                counter[
                    "wins" if change > 0 else "worse" if change < 0 else "ties"
                ] += 1
                counter["saved"] += change
    for key, entry in entries.items():
        if key in held or key in rows or not AUDIO_KEY.fullmatch(key):
            continue
        text = entry.get("text")
        if (
            not isinstance(text, str)
            or not text
            or len(text) > LIMIT
            or SENSITIVE.search(text)
            or not days
            or not days[0].isoformat() <= key.split("/")[1] <= days[-1].isoformat()
        ):
            continue
        for label, candidate in alternatives(text):
            if candidate and text != candidate:
                exposure[label] += 1
                scene = entry.get("placement")
                if (
                    isinstance(scene, str)
                    and scene in PLACES
                    and label == "短句省略末句号"
                ):
                    exposure[label + " · " + PLACES[scene]] += 1

    def stats(c):
        return {key: c[key] for key in ("wins", "ties", "worse", "saved")}

    table = [
        {
            "name": name,
            "early": stats(early),
            "later": stats(later),
            "verdict": outcome(early, later),
            "unlabelled": exposure[name],
        }
        for name, (early, later) in totals.items()
    ]
    table.sort(
        key=lambda r: (-sum(r[k]["wins"] for k in ("early", "later")), r["name"])
    )
    return {
        "repeated": recurrent_edits(rows, entries, labels or {}),
        "used": used,
        "changes": edits,
        "excluded": excluded,
        "blind": len(held),
        "blind_edits": len(held.intersection(k for k, _, _ in pairs)),
        "cut": boundary.isoformat() if boundary else None,
        "days": len(days),
        "only_stop": only_stop,
        "risk": dict(risk),
        "places": dict(places),
        "trials": table,
    }


def holdout(reports):
    """A damaged or redirected manifest must never silently empty the holdout."""
    from offline.personal import INDEX, read_manifest

    folder = reports / "个人评测"
    path = folder / INDEX
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("Invalid blind folder")
    return (
        {clip["audio"] for clip in read_manifest(path)["clips"]}
        if path.exists()
        else set()
    )


def review_order(pairs, labels, held):
    from edit_intent import ASR, CHECK, identity
    from feedback import digest, pending_path

    # No words, excerpts or file paths in the sort index. Consume it only to
    # rank current candidates, never to open a path supplied by the report.
    groups = {"asr": [], "risk": []}
    for key, (_, old, new) in references(pairs, held).items():
        tags = labels.get(identity(key, old, new), [])
        if ASR in tags or CHECK in tags:
            groups["asr" if ASR in tags else "risk"].append(
                digest(pending_path(key).name)
            )
    return groups


def repair_history(entries, held):
    from self_repair import CUE, RESTART, propose

    counts = Counter()
    for key, row in entries.items():
        raw = row.get("transcript")
        if (
            key in held
            or not isinstance(raw, str)
            or not raw
            or SENSITIVE.search(raw)
            or not AUDIO_KEY.fullmatch(key)
        ):
            continue
        counts["examined"] += 1
        if CUE.search(raw) or RESTART.search(raw):
            counts["signals"] += 1
            counts["eligible"] += int(propose(raw) is not None)
        if row.get("repair_decision") in ("accepted", "vetoed", "unavailable"):
            counts[row["repair_decision"]] += 1
    return dict(counts)


def simulate(pairs, entries, reports, *, labels=None):
    try:
        held = holdout(reports)
    except (ValueError, TypeError, AttributeError, KeyError, OSError, OverflowError):
        return {"blocked": True}
    pairs = list(pairs)
    result = shadow(pairs, entries, held, labels=labels)
    result["priority"] = review_order(pairs, labels or {}, held)
    result["repairs"] = repair_history(entries, held)
    return result
