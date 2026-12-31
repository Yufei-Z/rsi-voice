"""Opt-in, local self-correction experiment. The model can veto a deletion, never author text."""

from __future__ import annotations

import re
from pathlib import Path

NAME = "AgenticASR-Refiner-int4"
FOLDER = Path.home() / ".cache/self-harness/benchmarks"

# Only one explicit repair in a single, simple clause. A lone “不是” is
# ambiguous. In particular “不是两张” must not turn into “两张”.
CUE = re.compile(
    r"[，,](?:[哦啊呃嗯哎][，,]?)?(?:不对|说错了|更正一下|不[，,]改成)[，,]?(?:应该是|改成|改为|是)?"
)
CLAUSE = re.compile(r"[\u3400-\u9fff]{3,48}")
RISK = re.compile(
    r"[零〇一二三四五六七八九十百千万亿两幺不没未别勿无否非]|"
    r"取消|拒绝|禁止|允许|开启|打开|关闭|启用|禁用|删除|保留|增加|减少|"
    r"如果|除非|只有|只要|因为|所以|但是|可能|必须|不能|应该|需要|务必|请勿"
)


def installed():
    # Just detect the optional pack at startup. The worker verifies every byte
    # before the first model call, off the UI thread.
    return (FOLDER / "upstream-prompt.txt").is_file() and (
        FOLDER / "refiner/model.safetensors"
    ).is_file()


def options(text):
    """Enumerate literal splices. Keep the subject and the entire final clause."""
    if len(text) > 112:
        return set()
    body = text.rstrip("。")
    cues = list(CUE.finditer(body))
    if len(cues) != 1 or len(text) - len(body) > 1:
        return set()
    marker = cues[0]
    left, right = body[: marker.start()], body[marker.end() :]
    if not (CLAUSE.fullmatch(left) and CLAUSE.fullmatch(right)) or RISK.search(
        left + right
    ):
        return set()
    # Repeated predicate or preposition must anchor the correction. No
    # deletion from before that local phrase, nor from a preceding sentence.
    allowed = set()
    for n in range(1, len(left) - 1):
        old = left[n:]
        if (
            old[0] != right[0]
            or old == right
            or abs(len(old) - len(right)) > 4
            or len(old) > 12
            or len(right) > 12
        ):
            continue
        if not (old[:2] == right[:2] or old[-1] == right[-1]):
            continue
        allowed.add(left[:n] + right + text[len(body) :])
    return allowed


def restricted(text, generate):
    allowed = options(text)
    if len(allowed) != 1:
        return text, "skipped"
    expected = next(iter(allowed))
    try:
        reply = generate(text)
    except (OSError, RuntimeError, TypeError, ValueError):
        return text, "unavailable"
    if isinstance(reply, str) and reply.strip().rstrip("。") == expected.rstrip("。"):
        return expected, "accepted"
    return text, "vetoed"
