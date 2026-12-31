"""Optional, local-only replay on your own saved drafts. Print aggregate counts only."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from edit_intent import LABELS, identity
from feedback import MAX_CHARS, SENSITIVE, draft_variants, pending_files, read_pending
from feedback_report import DATA
from journal import DIRECTORY
from learning import risks
from revisions import references


def candidates(*, with_keys=False):
    """Match a patch to the specific saved output, refusing ambiguous retries."""
    try:
        labels = json.loads(DATA.read_text(encoding="utf8")).get("edit_labels", {})
    except (OSError, ValueError, AttributeError):
        labels = {}
    journals = {}
    entries = defaultdict(dict)
    for path in pending_files():
        try:
            audio, before, after = read_pending(path, journals=journals)
            key = str(audio.relative_to(DIRECTORY))
            tags = labels.get(identity(key, before, after), [])
            entries[audio.parent.name][(key, before)] = (after, tags)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    for day, wanted in entries.items():
        variants = defaultdict(set)
        f = DIRECTORY / (day + ".jsonl")
        if not f.is_file() or f.is_symlink():
            continue
        for line in f.read_text(encoding="utf8").splitlines():
            try:
                row = json.loads(line)
                for draft in draft_variants(row):
                    key = (row["audio"], draft)
                    if key in wanted and isinstance(row.get("transcript"), str):
                        variants[key].add(row["transcript"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        for key, (target, tags) in wanted.items():
            if len(variants[key]) == 1:
                row = (next(iter(variants[key])), key[1], target, tags)
                yield (key[0], *row) if with_keys else row


def locate(candidate, old, new, opcode, width=4):
    """Count exact local evidence, preserving punctuation, spaces and letter case."""
    _, a, b, i, j = opcode

    def matches(text, start, end):
        left = max(0, start - width)
        right = min(len(text), end + width)
        needle = text[left:right]
        if not needle or (len(needle) < width and needle != candidate):
            return False
        pos = candidate.find(needle)
        if pos < 0 or candidate.find(needle, pos + 1) >= 0:
            return False
        return not (
            left == 0
            and pos != 0
            or right == len(text)
            and pos + len(needle) != len(candidate)
        )

    prev = matches(old, a, b)
    now = matches(new, i, j)
    if prev == now:
        return "无法定位"
    return "匹配修改后" if now else "匹配原稿"


def locate_content(candidate, old, new, opcode):
    """Secondary evidence only. Ignore surrounding spacing and phrase punctuation.

    Keep case, digits, decimal points, signs and code characters. Drop changes
    that only adjust typography, since the relaxed test cannot distinguish them.
    """

    def compact(value):
        folded = unicodedata.normalize("NFKC", value)
        return re.sub(r"[\s。，,、;:!?]|(?<![0-9A-Za-z])\.(?![0-9A-Za-z])", "", folded)

    def spans(value, start, end):
        left, edit, right = (
            compact(s) for s in (value[:start], value[start:end], value[end:])
        )
        if left + edit + right != compact(value):
            return None
        return left + edit + right, len(left), len(left) + len(edit), edit

    kind, a, b, i, j = opcode
    orig, target = spans(old, a, b), spans(new, i, j)
    if orig is None or target is None or orig[3] == target[3]:
        return None
    return locate(
        compact(candidate),
        orig[0],
        target[0],
        (kind, orig[1], orig[2], target[1], target[2]),
    )


def paired_evidence(baseline, candidate):
    """Compare the exact same edits. Unlocatable changes are not wins or losses."""
    report = {}
    for i, label in enumerate(("原样匹配", "忽略周围空白和句读")):
        counts = Counter()
        for a, b in zip(baseline, candidate, strict=True):
            left, right = a[i], b[i]
            if (left is None) != (right is None):
                raise ValueError("Mismatched edit eligibility")
            if left is None:
                continue
            counts["总修改"] += 1
            if left == right == "无法定位":
                counts["都无法定位"] += 1
            elif left == "无法定位":
                counts["仅候选可定位"] += 1
            elif right == "无法定位":
                counts["仅基线可定位"] += 1
            else:
                counts["共同可定位"] += 1
                if left == right:
                    counts["同为改稿" if left == "匹配修改后" else "同为原稿"] += 1
                else:
                    counts[
                        "仅候选匹配改稿" if right == "匹配修改后" else "仅基线匹配改稿"
                    ] += 1
        report[label] = dict(counts)
    return report


def review(rows, generate, *, confirmed, evidence=None):
    from benchmarks.score import distance, normalize

    count = Counter()
    found = defaultdict(Counter)
    secondary = defaultdict(Counter)
    rejected = 0
    for raw, before, after, tags in rows:
        if any(
            not isinstance(x, str)
            or not x.strip()
            or len(x) > MAX_CHARS
            or SENSITIVE.search(x)
            for x in (raw, before, after)
        ):
            rejected += 1
            continue
        # Only raw speech goes to the model. Never include the original draft,
        # the corrections, their categories or the user's editor context.
        candidate = generate(raw)
        count["对比段数"] += 1
        if not candidate.strip():
            count["空输出"] += 1
        if normalize(candidate) != normalize(before):
            count["改动正文"] += 1
        for name, a, b in zip(
            ("方向词变化", "否定词变化", "数字写法或值变化"),
            risks(before),
            risks(candidate),
            strict=True,
        ):
            if a != b:
                count[name] += 1
        if confirmed:
            target = normalize(after)
            delta = distance(normalize(candidate), target) - distance(
                normalize(before), target
            )
            count[
                "更接近确认稿"
                if delta < 0
                else "与确认稿距离增加"
                if delta > 0
                else "距离相同"
            ] += 1
        else:
            edits = [
                item
                for item in SequenceMatcher(
                    None, before, after, autojunk=False
                ).get_opcodes()
                if item[0] != "equal"
            ]
            for i, edit in enumerate(edits):
                tag = (
                    tags[i]
                    if isinstance(tags, list)
                    and len(tags) == len(edits)
                    and tags[i] in LABELS
                    else "未分类"
                )
                verdict = locate(candidate, before, after, edit)
                found[tag][verdict] += 1
                count[verdict] += 1
                relaxed = locate_content(candidate, before, after, edit)
                if relaxed:
                    secondary[tag][relaxed] += 1
                if evidence is not None:
                    evidence.append((verdict, relaxed))
    return {
        "来源": "已确认整段" if confirmed else "待确认局部差异，不能据此推断准确率",
        "跳过空白、敏感或过长文本": rejected,
        "合计": dict(count),
        "按初判分组": dict(found),
        "忽略周围空白和句读的正文证据": dict(secondary),
    }


def main():
    from benchmarks.refiner import CACHE, generator, prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument(
        "--pending", action="store_true", help="Inspect unconfirmed edits separately"
    )
    args = parser.parse_args()
    if args.pending:
        rows = list(candidates())
    else:
        rows = [
            (r.get("transcript"), r["original"], r["corrected"], [])
            for r in references().values()
        ]
    if not rows:
        print("没有可评测的记录。")
        return
    prompt = prepare(args.cache, fetch=False)
    generate = generator(args.cache / "refiner", prompt)
    print(
        json.dumps(
            review(rows, generate, confirmed=not args.pending),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
