"""Conservative, local inverse text normalization for Mandarin dictation."""

from __future__ import annotations

import re

from hotwords import QUOTES

DIGITS = "零〇一二三四五六七八九幺两"
TABLE = str.maketrans(DIGITS, "0012345678912")
UNITS = {"千": 1000, "百": 100, "十": 10}
RUN = re.compile(
    rf"(?P<percent>百分之)?(?P<whole>[{DIGITS}十百千0-9]+)"
    rf"(?P<fraction>点[{DIGITS}0-9]+|\.[0-9]+)?"
)
# Treat quoted prose and machine-readable paths as literal data.
LITERAL = re.compile(
    QUOTES.pattern
    + r"|《[^》]*》|(?:https?://|www\.)[^\s，。！？]+|[\w.-]+@[\w.-]+\.[a-zA-Z]+"
    + rf"|[{DIGITS}十0-9]+点(?:[{DIGITS}十0-9]*十[{DIGITS}0-9]*|[{DIGITS}0-9]+(?:刻|分)|半)"
    + r"|一点一(?:点|滴)|一心一意|一五一十|三三两两|三七二十一|一二三等奖"
)
ID_LEAD = re.compile(
    r"(?:编号|号码|数字|代号|尾号|门牌|工号|序号|单号|学号|房号|柜号|座号|邮编|"
    r"端口|版本|型号|分机|车次|航班|错误码|代码|密码|验证码|后[两三四五六]位|"
    r"预算|金额|数值|总数|总计|一共|总共|共计|合计|总价|价格|得分|剩余)"
    r"(?:是|为|到|等于|有)?[：:，,\s]*$"
)
MEASURE = re.compile(
    r"(?:年|月|日|号|岁|分|秒|小时|分钟|元|块|美元|港币|人民币|米|公里|厘米|公斤|"
    r"克|千克|毫秒|毫升|升|度|人|位|个|本|份|件|页|行|次|条|张|台|只|字|倍|"
    r"篇|名|家|枚|辆|套|箱|天|周|个月|万|亿|%|％|多[个岁人篇家名条份件]|"
    r"(?i:GB|MB|KB|TB|Hz|kHz|ms|tokens?|credits?|B)\b)"
)
PLAIN = re.compile(r"[0-9]+(?:\.[0-9]+)?%?")
LITERAL_CUE = re.compile(
    r"(?:用中文写|汉字|大写的|中文数字|保留原文|繁体字|成语)[是为的：:\s]*$"
)
ONLY_MARKS = re.compile(r"[\s。，,！!？?；;：:、.]*")


def _integer(token: str) -> str | None:
    """Reject abbreviated magnitudes, reversed units and non-canonical groupings."""
    value = token.translate(TABLE)
    if value.isascii() and value.isdecimal():
        return value
    pending = None
    unit = 10000
    total = 0
    zero = False
    for i, c in enumerate(value):
        if c == "0":
            if not total or pending or zero or unit <= 10:
                return None
            zero = True
        elif c in UNITS:
            n = UNITS[c]
            if n >= unit:
                return None
            if pending is None:
                if i or n != 10:
                    return None
                pending = 1
            if total and zero != (unit > n * 10):
                return None
            total += n * pending
            unit, pending, zero = n, None, False
        elif pending is None and c in "123456789":
            pending = int(c)
        else:
            return None
    if pending and (unit > 10) != zero:
        return None
    if zero and not pending:
        return None
    return str(total + (pending or 0)) if total else None


def _spoken_run(text: str, match: re.Match, prefix: str, suffix: str) -> str:
    value = match["whole"]
    fraction = match["fraction"]
    percent = match["percent"]
    left = text[: match.start()]
    right = text[match.end() :]
    before = (prefix[-32:] + left)[-32:]
    after = (right + suffix[:16])[:16]
    alone = bool(ONLY_MARKS.fullmatch(left) and ONLY_MARKS.fullmatch(right))
    hinted = bool(ID_LEAD.search(before))
    if len(value) > 32 or LITERAL_CUE.search(before):
        return match[0]
    if before.endswith(
        ("星期", "礼拜", "周", "第", "农历", "正月初", "初", "分之", "成语", "双")
    ):
        return match[0]
    if percent and (
        after.startswith(("个百分点", "％", "%", "万", "亿"))
        or re.match(r"[.,，][0-9]", after)
    ):
        return match[0]
    if after.startswith(("分之", "之一", "几", "来个", "来岁", "而立", "生肖", "长假")):
        return match[0]
    # "三点一刻" and "三点二十分" describe a time, not a decimal.
    if (
        fraction
        and fraction.startswith("点")
        and (
            after.startswith(("刻", "分", "时", "十", "点"))
            or "两" in fraction
            or before.endswith(
                ("凌晨", "清晨", "早上", "上午", "中午", "下午", "傍晚", "晚上", "今晚")
            )
        )
    ):
        return match[0]
    digits = _integer(value)
    if digits is None:
        return match[0]
    if value.isascii() and not fraction and not percent:
        return match[0]
    if not percent and not fraction:
        if (
            not hinted
            and len(value) >= 2
            and value in "一二三四五六七八九"
            and after.startswith(
                (
                    "年级",
                    "等奖",
                    "个",
                    "种",
                    "位",
                    "次",
                    "天",
                    "条",
                    "点",
                    "步",
                    "章",
                    "节",
                )
            )
        ):
            return match[0]
        measure = bool(MEASURE.match(after))
        unit = any(c in UNITS for c in value)
        if unit:
            if not (
                measure
                or hinted
                or alone
                or len(digits) >= 4
                or len(digits) >= 3
                and (not after or after[0] in "。！？、，；,!? .\n")
            ):
                return match[0]
            if len(value) == 1 and not (
                alone or hinted or after.startswith(("月", "日", "号"))
            ):
                return match[0]
        elif len(value) == 1:
            # Keep classifiers, ordinals, weekdays and everyday idioms.
            date = (
                after.startswith("月")
                and (
                    before.endswith("年")
                    or re.match(rf"月[{DIGITS}十0-9]+[日号]", after)
                )
                or after.startswith(("日", "号"))
                and before.endswith("月")
            )
            if not date and not (
                value != "两"
                and (
                    alone
                    or hinted
                    and (
                        not after
                        or after[0] in "。！？、，；,!? .\n"
                        or (measure and value != "一")
                    )
                )
            ):
                return match[0]
        else:
            if "两" in value or (
                len(value) == 2 and value[0] == value[1] and not hinted and not alone
            ):
                return match[0]
            if len(value) == 2 and not (
                hinted or alone or value[0] in "零〇幺" and measure
            ):
                return match[0]
            if not (
                alone
                or hinted
                or measure
                or any(c in value for c in "〇零幺")
                or len(value) >= 4
                or not after
                or after[0] in "。！？、，；,!? .\n"
            ):
                return match[0]
    # A sequence like "一万二" or "二十万三千" has cross-group dependencies.
    if (
        after.startswith(("万", "亿"))
        and len(after) > 1
        and after[1] in DIGITS + "十百千"
    ):
        return match[0]
    if before.endswith(("万", "亿")) and not percent:
        return match[0]
    if fraction:
        digits += "." + fraction[1:].translate(TABLE)
    return digits + ("%" if percent else "")


# Pauses inside an explicit identifier sometimes become commas. Never join
# a general list, dates or ranges on this evidence alone.
GROUPS = re.compile(
    r"(?<![零〇幺一二三四五六七八九两十百千0-9])"
    r"[零〇幺一二三四五六七八九0-9]+(?:[，, ]+[零〇幺一二三四五六七八九0-9]+){1,20}"
    r"(?![零〇幺一二三四五六七八九两十百千0-9])"
)
CODE = re.compile(
    r"(?:编号|号码|尾号|工号|序号|单号|房号|柜号|邮编|密码|验证码|电话)"
    r"(?:是|为)?[：:，, ]*$"
)


def join_identifier(text, prefix):
    def change(match):
        before = (prefix[-32:] + text[: match.start()])[-32:]
        if not CODE.search(before) or match[0].isascii():
            return match[0]
        digits = re.sub("[，, ]+", "", match[0]).translate(TABLE)
        if not 3 <= len(digits) <= 24:
            return match[0]
        return digits

    return GROUPS.sub(change, text)


def normalize_numbers(text: str, prefix="", suffix="") -> str:
    """Only rewrite unambiguous spans. Keep leading zeros and quoted material."""
    if not LITERAL.search(text):
        text = join_identifier(text, prefix)
    out = []
    end = 0
    literals = iter(LITERAL.finditer(text))
    literal = next(literals, None)
    for match in RUN.finditer(text):
        while literal and literal.end() <= match.start():
            literal = next(literals, None)
        if literal and literal.start() < match.end():
            continue
        new = _spoken_run(text, match, prefix, suffix)
        if new != match[0]:
            out.extend((text[end : match.start()], new))
            end = match.end()
    result = "".join(out) + text[end:]
    # Pure number fields do not need a sentence terminator.
    if result.endswith(("。", ".")) and PLAIN.fullmatch(result[:-1]):
        return result[:-1]
    return result
