"""Feedback labels and safety checks. Training evidence must be explicitly confirmed."""

import json
import re
from difflib import SequenceMatcher

from feedback import REPORTS, SENSITIVE, digest
from hotwords import prompts
from numerals import normalize_numbers

# Risk classes identify errors and alert the user. They are never substitutions.
DIRECTIONS = (
    ("enable", "disable"),
    ("allow", "deny"),
    ("true", "false"),
    ("on", "off"),
    ("include", "exclude"),
    ("accept", "reject"),
    ("开启", "关闭"),
    ("启用", "禁用"),
    ("允许", "禁止"),
    ("打开", "关闭"),
    ("保留", "删除"),
    ("增加", "减少"),
)
RISK_WORDS = {w for pair in DIRECTIONS for w in pair}
NEGATIONS = re.compile(
    # 别 in e.g. 识别/区别 is part of a word. Keep standalone prohibitions.
    r"不要|不能|不是|不|没|未|(?<![识区分辨特个级性类别差甄鉴告离派判])别|勿|禁止|"
    r"(?<![A-Za-z])(?:no|not|never|without|don't)(?![A-Za-z])", re.I
)
NUMBERS = re.compile(
    r"\d+(?:\.\d+)?%?|[零〇一二两三四五六七八九十百千万亿]+(?=[年月日时分秒个次件元点倍万亿])"
    r"|[一二两三四五六七八九][十百千万亿][零〇一二两三四五六七八九十百千万亿]*"
)
WORDS = re.compile(r"[A-Za-z]+|[\u3400-\u9fff]|\d+")
LABELS = REPORTS / "重点词.json"
PROFILE = REPORTS / "已验证词表.json"


def clean(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def direction_words(text):
    return [
        m[0].lower()
        for m in re.finditer(
            r"[A-Za-z]+|" + "|".join(sorted(w for w in RISK_WORDS if not w.isascii())), text
        )
        if m[0].lower() in RISK_WORDS
    ]


def risks(text):
    return (direction_words(text), NEGATIONS.findall(text.lower()), NUMBERS.findall(normalize_numbers(text)))


def categories(old, new):
    if old == new:
        return ["原稿正确"]
    kinds = []
    for a, b, tag in zip(risks(old), risks(new), ("方向词", "否定", "数字"), strict=True):
        if a != b:
            kinds.append(tag)
    if old.casefold() == new.casefold():
        kinds.append("英文大小写")
    elif old.replace(" ", "") == new.replace(" ", ""):
        kinds.append("空格")
    elif clean(old) == clean(new):
        kinds.append("标点与格式")
    elif re.sub("[嗯呃]", "", clean(old)) == re.sub("[嗯呃]", "", clean(new)):
        kinds.append("口头停顿")
    elif re.findall("[a-z]+", old.lower()) != re.findall("[a-z]+", new.lower()):
        kinds.append("英文术语")
    elif not kinds:
        kinds.append("中文措辞")
    return kinds


def revision_patterns(old, new):
    """Describe edits without placing any excerpts in the report."""
    if old == new or SENSITIVE.search(old) or SENSITIVE.search(new):
        return []
    tags = []
    if clean(old) == clean(new):
        for pattern, up, down in [
            (r"[。！？!?](?=.)", "拆分长句", "合并断句"),
            (r"[。！？!?]$", "补句末标点", "删除句末标点"),
            (r"[，,]", "增加逗号", "减少逗号"),
            (r"\n", "增加换行", "减少换行"),
            (
                r"(?<=[\u3400-\u9fff]) (?=[A-Za-z])|(?<=[A-Za-z]) (?=[\u3400-\u9fff])",
                "增加中英间距",
                "减少中英间距",
            ),
        ]:
            diff = len(re.findall(pattern, new, re.S)) - len(re.findall(pattern, old, re.S))
            if diff:
                tags.append(up if diff > 0 else down)
        if re.findall("[A-Za-z]+", old) != re.findall("[A-Za-z]+", new):
            tags.append("调整英文大小写")
    if re.sub("[嗯呃]", "", clean(old)) == re.sub("[嗯呃]", "", clean(new)) and clean(old) != clean(
        new
    ):
        tags.append("删去语气词" if len(clean(old)) > len(clean(new)) else "保留语气词")
    if risks(old) != risks(new):
        tags.append("核对原意与数值")
    return tags


def risk_alert(text, near_start):
    # Warn only about an isolated leading switch with little lead-in. A
    # sentence comparing both alternatives is not a switch instruction.
    first = text.lstrip('“「 "')
    if not near_start or len(direction_words(text)) != 1:
        return ""
    for pair in DIRECTIONS:
        for w in pair:
            if w in ("on", "off", "增加", "减少", "保留", "删除"):
                continue
            if first.lower().startswith(w) and (
                not w.isascii() or not re.match("[a-zA-Z]", first[len(w) :])
            ):
                return " / ".join(pair)
    return ""


def audit_reason(raw, text, near_start):
    """Rank existing clips without assigning a reference to unlabelled speech."""
    if not text or SENSITIVE.search(text) or SENSITIVE.search(raw or ""):
        return None
    if risk_alert(text, near_start):
        return (0, "首词涉及相反操作，且开头很快就有声音")
    if raw:
        for i, (a, b) in enumerate(zip(risks(raw), risks(text), strict=True)):
            if a != b:
                return (1, ("排版前后方向词不同", "排版前后否定词不同", "排版前后数字表达不同")[i])
    if max(map(len, re.split(r"[。？！!?\n]", text))) >= 90:
        return (2, "连续 90 字以上没有句末标点")
    return None


def early_speech(pcm):
    # Ignore the initial CoreAudio click. This is a risk indicator, not proof
    # that a phoneme was lost.
    import numpy as np

    if len(pcm) < 6400:
        return False
    x = np.frombuffer(pcm, dtype="<i2", count=min(32000, len(pcm) // 320 * 160)).astype(np.float32)
    levels = np.sqrt(np.mean(x.reshape(-1, 160) ** 2, axis=1))
    floor = max(55.0, float(np.percentile(levels, 90)) * 0.12)
    return bool(np.count_nonzero(levels[2:12] > floor) >= 3)


def candidate_terms(row):
    """Extract corrected technical spellings, not new prose, code or commands."""
    if row.get("kind", "correction") != "correction" or row.get("scope", "full") != "full":
        return set()
    before, after = row["original"], row["corrected"]
    if risks(before) != risks(after) or SENSITIVE.search(after) or SENSITIVE.search(before):
        return set()
    if not row.get("transcript") or len(before) > 1600 or len(after) > 1600:
        return set()
    a, b = WORDS.findall(before), WORDS.findall(after)
    terms = set()
    for tag, i, j, m, n in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace" or j - i > 5 or n - m != 1:
            continue
        word = b[m]
        if (
            re.fullmatch("[A-Za-z]{3,24}", word)
            and word.lower() not in RISK_WORDS
            and not NEGATIONS.fullmatch(word)
            and any(c.isupper() for c in word)
            and word.casefold() not in row["transcript"].casefold()
        ):
            terms.add(word)
    return terms


def hypotheses(rows, manual):
    # Two separate corrections discover a spelling. Only later recordings
    # can validate it. A retry of the same audio is not a second example.
    seen = {}
    existing = {t.casefold() for t in prompts(manual)}
    for row in sorted(rows, key=lambda r: r["saved_at"]):
        for word in sorted(candidate_terms(row)):
            if word.casefold() not in existing:
                seen.setdefault(word, {}).setdefault(row["audio"], row["saved_at"])
    return {w: list(times.values())[1] for w, times in seen.items() if len(times) >= 2}


def signature(entries):
    return digest(json.dumps(entries, ensure_ascii=False))


def active_terms(manual, enabled=True):
    if not enabled or not manual:
        return manual
    try:
        profile = json.loads(PROFILE.read_text(encoding="utf-8"))
        if profile["base"] != signature(manual):
            return manual
        extra = [
            word
            for word in profile["terms"]
            if re.fullmatch("[A-Za-z]{3,24}", word)
            and word.lower() not in RISK_WORDS
            and not NEGATIONS.fullmatch(word)
        ]
        return (manual + extra[:3])[:32]
    except (OSError, ValueError, KeyError, TypeError):
        return manual


def recorded_after(row, cut):
    name = row["audio"].split("/")
    recorded = name[1] + "T" + ":".join(name[2][i : i + 2] for i in (0, 2, 4))
    return recorded > cut[:19] and row["saved_at"] > cut


def surface_words(text):
    from spelling import PROTECTED, WORD

    masked = PROTECTED.sub(lambda m: " " * len(m[0]), text)
    for match in WORD.finditer(masked):
        start, end = match.span()
        if (start and text[start - 1] in ".#@/$") or (
            end < len(text) - 1
            and text[end] == "."
            and text[end + 1].isascii()
            and text[end + 1].isalnum()
        ):
            continue
        yield match


def verified_case(rows):
    """Two matching case-only edits, then two later examples and no conflicts."""
    edits, labels = {}, {}
    for row in sorted(rows, key=lambda r: r["saved_at"]):
        old, new = row["original"], row["corrected"]
        if SENSITIVE.search(new) or SENSITIVE.search(old):
            continue
        for m in surface_words(new):
            labels.setdefault(m[0].lower(), set()).add(m[0])
        if old.lower() != new.lower() or len(old) != len(new):
            continue
        for m in surface_words(old):
            key = m[0].lower()
            target = new[m.start() : m.end()]
            if (
                m[0] != target
                and key not in RISK_WORDS
                and not NEGATIONS.fullmatch(key)
                and any(c.isupper() for c in target)
                and len(key) <= 24
            ):
                edits.setdefault(m[0], {})[row["audio"]] = row
    choices = {}
    for source, examples in edits.items():
        versions = labels[source.lower()]
        if len(versions) != 1 or len(examples) < 4:
            continue
        samples = list(examples.values())
        if sum(recorded_after(row, samples[1]["saved_at"]) for row in samples[2:]) >= 2:
            choices[source] = next(iter(versions))
    return choices


def boundaries(text):
    """Chinese/English word boundaries only. Leave multi-space and code intact."""
    for match in surface_words(text):
        word = match[0].lower()
        if len(word) > 24 or word in RISK_WORDS or NEGATIONS.fullmatch(word):
            continue
        a, b = match.span()
        left = a - int(a > 0 and text[a - 1] == " ")
        right = b + int(b < len(text) and text[b] == " ")
        if left and "\u3400" <= text[left - 1] <= "\u9fff":
            yield word, left, a
        if right < len(text) and "\u3400" <= text[right] <= "\u9fff":
            yield word, b, right


def verified_spacing(rows):
    """Learn consistent spacing for a specific word, never a blanket regex."""
    labels, edits = {}, {}
    for row in sorted(rows, key=lambda r: r["saved_at"]):
        old, new = row["original"], row["corrected"]
        if SENSITIVE.search(old) or SENSITIVE.search(new):
            continue
        for word, a, b in boundaries(new):
            labels.setdefault(word, set()).add(new[a:b])
        if old == new or old.replace(" ", "") != new.replace(" ", ""):
            continue
        first, second = list(boundaries(old)), list(boundaries(new))
        if [item[0] for item in first] != [item[0] for item in second]:
            continue
        for (word, a, b), (_, c, d) in zip(first, second, strict=True):
            if old[a:b] != new[c:d]:
                edits.setdefault(word, {})[row["audio"]] = row
    rules = {}
    for word, examples in edits.items():
        if len(labels[word]) != 1 or len(examples) < 4:
            continue
        samples = list(examples.values())
        if sum(recorded_after(r, samples[1]["saved_at"]) for r in samples[2:]) >= 2:
            rules[word] = next(iter(labels[word]))
    return rules


def apply_spacing(text, rules):
    if not rules:
        return text
    parts = []
    end = 0
    for word, a, b in boundaries(text):
        if rules.get(word) in ("", " "):
            parts.extend([text[end:a], rules[word]])
            end = b
    return "".join(parts) + text[end:]


def apply_case(text, rules):
    if not rules:
        return text
    parts = []
    end = 0
    for m in surface_words(text):
        target = rules.get(m[0])
        if (
            isinstance(target, str)
            and target.lower() == m[0].lower()
            and target.isascii()
            and m[0].lower() not in RISK_WORDS
        ):
            parts.extend([text[end : m.start()], target])
            end = m.end()
    return "".join(parts) + text[end:]


def short_statement(text):
    """The only sentence eligible for a learned period omission."""
    return bool(
        re.fullmatch(r"[\u3400-\u9fff]{2,30}。", text)
        and not re.search(r"[零〇一二两三四五六七八九十百千万亿幺吗呢么谁哪几]|如何|为何|多少|可否|能否|请问", text)
        and not NEGATIONS.search(text)
        and not direction_words(text)
        and not SENSITIVE.search(text)
    )


def period_policy(rows, entries, pending=()):
    """Confirm on two examples, then require two newly recorded on later days.

    A passive edit may suspend a rule by adding the period back. It can never
    enable a rule. Require separate clips and wording, and the exact draft
    actually observed at insertion, to prevent retry/context mismatches.
    """
    evidence = {}
    conflict = set()
    for row in rows:
        key = row["audio"]
        meta = entries.get(key, {})
        old, new = row["original"], row["corrected"]
        if meta.get("placement") != "empty" or meta.get("text") != old:
            continue
        if old + "。" == new and short_statement(new):
            conflict.add(key)
        if not short_statement(old):
            continue
        if new == old[:-1] and row.get("kind") in ("style", "correction"):
            evidence.setdefault(key, row)
        elif new == old:
            conflict.add(key)
    for key, old, new in pending:
        meta = entries.get(key, {})
        if (meta.get("placement") == "empty" and meta.get("text") == old
                and old + "。" == new and short_statement(new)):
            conflict.add(key)
    distinct = {}
    for row in sorted(evidence.values(), key=lambda r:r["saved_at"]):
        distinct.setdefault(row["original"], row)
    ordered = list(distinct.values())
    later = 0
    if len(ordered) >= 2:
        # Use the confirmation date, not the original recording date.
        cut = ordered[1]["saved_at"][:10]
        later = sum(
            row["audio"].split("/")[1] > cut and row["saved_at"][:10] > cut
            for row in ordered[2:]
        )
    return {"confirmed": len(ordered), "later": later, "conflicts": len(conflict),
            "eligible": later >= 2 and not conflict}


def apply_preferences(text, *, options=None):
    try:
        profile = json.loads(PROFILE.read_text(encoding="utf8"))
        case = profile.get("case", {})
        spacing = profile.get("spacing", {})
        if isinstance(case, dict) and isinstance(spacing, dict) and not SENSITIVE.search(text):
            if options is not None and profile.get("omit_empty_period") is True and short_statement(text):
                options["omit_empty_period"] = True
            return apply_spacing(apply_case(text, case), spacing)
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return text


def stage(raw, original, corrected):
    if original == corrected:
        return "原稿正确"
    # A user may add a closing bracket to finish an aside, even if ASR
    # transcribed the entire spoken content correctly.
    if (re.sub(r"[。()（）]", "", original) == re.sub(r"[。()（）]", "", corrected)
            and any(mark in original + corrected for mark in "（）()")):
        return "标点与格式"
    if not raw:
        return "无法归因"
    if raw == corrected:
        return "排版引入"
    if raw == original:
        return "识别原文"
    if clean(raw) == clean(corrected) and clean(original) != clean(corrected):
        return "排版引入"
    if risks(raw) != risks(corrected) and risks(raw) == risks(original):
        return "识别原文"
    if clean(raw) == clean(original) and clean(original) != clean(corrected):
        return "识别原文"
    return "需对照原音"
