"""Read-only cross-check of captured edits against two full-waveform decodes.

Neither recognizer is shown the edits. Classifications are review priorities,
never reference transcripts. Do not save the surrounding draft text.
"""

import argparse
import json
import os
from collections import Counter
from datetime import datetime

from edit_intent import identity
from eval_feedback import pending_pairs, valid_audio
from feedback import REPORTS, patch_for
from inference import QASR, WHISPER, Engine
from learning import clean
from offline.speech_data import ROOT
from revisions import vocabulary

BEFORE, AFTER, UNDECIDED = "原稿", "改稿", "不确定"
FORMAT = "仅格式"


def match_span(decoded, before, edit, anchor=3):
    """Require a unique exact match including available left and right anchors."""
    a, b, new = edit
    old, new = clean(before[a:b]), clean(new)
    if old == new:
        return FORMAT
    left, right = clean(before[:a])[-anchor:], clean(before[b:])[:anchor]
    probe = clean(decoded)

    def hits(part):
        needle = left + part + right
        if not needle or not probe:
            return 0
        where = probe.find(needle)
        if where < 0:
            return 0
        if probe.find(needle, where + 1) >= 0:
            return 2
        if (not left and where != 0) or (
            not right and where + len(needle) != len(probe)
        ):
            return 0
        if len(needle) < 4 and needle != probe:
            return 0
        return 1

    return {(1, 0): BEFORE, (0, 1): AFTER}.get((hits(old), hits(new)), UNDECIDED)


def consensus(a, b):
    if a == b:
        return a
    if UNDECIDED in (a, b):
        return "仅一侧可定位"
    return "互相矛盾"


def review_note(before, edit):
    """Surface editing patterns, never teach a replacement or suppress a word."""
    i, j, new = edit
    old, new = clean(before[i:j]), clean(new)
    if (
        not new
        and old
        and len(old) <= 3
        and (clean(before[:i]).endswith(old) or clean(before[j:]).startswith(old))
    ):
        return "邻接重复，需听原音"
    tentative = {"可能", "也许", "或许", "大概", "好像", "未必", "似乎"}
    certain = {"肯定", "确定", "必然", "一定", "必定", "确实"}
    if (old in tentative and new in certain) or (new in tentative and old in certain):
        return "把握程度变化"
    return ""


def note_counts(dataset):
    return Counter(
        tag
        for _, before, after in dataset
        for edit in (patch_for(before, after) or [])
        if (tag := review_note(before, edit))
    )


def compare_edits(items, predict):
    """Cross-check the same anchored changes. Labels never go to the recognizer."""
    from edit_intent import LABELS
    total, pairs, tags = {}, {}, {}
    clips = changes = 0
    for audio, original, corrected, labels in items:
        edits = patch_for(original, corrected)
        if not edits:
            continue
        predictions = predict(ROOT / audio)
        clips += 1
        changes += len(edits)
        for i, edit in enumerate(edits):
            answers = {name: match_span(text, original, edit) for name, text in predictions.items()}
            label = labels[i] if (len(labels)==len(edits) and labels[i] in LABELS) else "未分类"
            for name, answer in answers.items():
                total.setdefault(name, Counter())[answer] += 1
                tags.setdefault(name, {}).setdefault(label, Counter())[answer] += 1
                if name != "当前热词" and answer != FORMAT:
                    pairs.setdefault(name, Counter())[answers["当前热词"]+"→"+answer] += 1
    return {"段数":clips,"修改处数":changes,"逐组":total,"与当前热词配对":pairs,"按初步分类":tags}


def ablation(until):
    """Offline, aggregate-only experiment. Never adjust preferences from these counts."""
    from feedback import SENSITIVE
    from hotwords import prompts
    from offline.check_refiner import candidates
    from offline.preferences import holdout
    from voice import recognize, converter

    held = holdout(REPORTS)
    dataset = [
        (k, old, new, labels)
        for k, raw, old, new, labels in candidates(with_keys=True)
        if k not in held and k[3:20] <= until and valid_audio(ROOT/k)
        and not any(SENSITIVE.search(x) for x in (raw, old, new))
    ]
    terms = vocabulary()
    engine = Engine()

    def predict(path):
        return {
            "当前热词": recognize(path, QASR, engine, terms),
            "无热词": recognize(path, QASR, engine, []),
            "仅文字提示": converter.convert(engine.request(
                model=QASR, audio=str(path), hotwords=prompts(terms), bias=False
            ).strip()),
            "Whisper": recognize(path, WHISPER, engine, []),
        }

    try:
        return compare_edits(dataset, predict)
    finally:
        engine.close()


def run(until, details=False, notes_only=False):
    from offline.preferences import holdout
    held = holdout(REPORTS)
    os.environ["HF_HUB_OFFLINE"] = "1"
    tally, joint, individual = Counter(), Counter(), [Counter(), Counter()]
    dataset = [row for row in sorted(pending_pairs()) if row[0] not in held and row[0][3:20] <= until]
    print("Clips", len(dataset), note_counts(dataset), flush=True)
    if notes_only:
        if details:
            for audio, before, after in dataset:
                for n, edit in enumerate(patch_for(before, after) or [], 1):
                    if tag := review_note(before, edit):
                        print(audio[3:20], n, tag)
        return
    from voice import recognize

    try:
        cache = json.loads((REPORTS / "评测结果.json").read_text()).get(
            "edit_labels", {}
        )
    except (OSError, ValueError, AttributeError):
        cache = {}
    terms = vocabulary()
    engine = Engine()
    try:
        for audio, before, after in dataset:
            p = ROOT / audio
            if not valid_audio(p):
                tally["缺录音段数"] += 1
                continue
            # Whisper gets no manual hints. Qwen uses the existing manual list.
            hypotheses = (
                recognize(p, QASR, engine, terms),
                recognize(p, WHISPER, engine, []),
            )
            tags = cache.get(identity(audio, before, after), [])
            for index, edit in enumerate(patch_for(before, after) or []):
                answers = [match_span(raw, before, edit) for raw in hypotheses]
                for table, answer in zip(individual, answers, strict=True):
                    table[answer] += 1
                status = consensus(*answers)
                tally[status] += 1
                kind = tags[index] if index < len(tags) else "未分类"
                joint[(kind, status)] += 1
                if details and status != FORMAT:
                    print(audio[8:20], index + 1, kind, *answers, flush=True)
    finally:
        engine.close()
    print(tally, individual)
    print(joint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", default=datetime.now().strftime("%Y-%m-%d/%H%M%S"))
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--notes-only", action="store_true")
    parser.add_argument("--ablation", action="store_true", help="Compare three hint settings and Whisper on the same private edits")
    args = parser.parse_args()
    if args.ablation:
        if args.details or args.notes_only:
            parser.error("--ablation prints aggregate results only")
        print(json.dumps(ablation(args.until), ensure_ascii=False, indent=2))
    else:
        run(args.until, args.details, args.notes_only)
