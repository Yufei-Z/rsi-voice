"""Punctuation inside an existing aside. Never generate or consume a bracket."""

import re

PAIRS = {"（": "）", "(": ")"}
CLOSERS = tuple(PAIRS.values())
BREAK = re.compile(r"[\r\n\u2028\u2029]")


def _open(line, *, strict):
    """Only the left context can start midway through an older pair."""
    stack = []
    for char in line:
        if char in PAIRS:
            stack.append(PAIRS[char])
        elif char in CLOSERS and (not stack or stack.pop() != char):
            if strict:
                return None
            stack.clear()
    return stack


def inside_aside(left):
    return bool(_open(BREAK.split(left)[-1], strict=False))


def in_parentheses(text, left, right, *, tail_known=True):
    """Return unchanged text or a prefix missing just one terminal full stop.

    None delegates to regular insertion handling. Parentheses and punctuation
    outside them belong to the author, including a closer in the dictated text.
    """
    if not inside_aside(left) or (not tail_known and not right):
        return None
    if BREAK.search(text) or _open(text, strict=True) != []:
        return text
    if not text.endswith(("。", ".")) or text.endswith(("。。", "..")):
        return text
    if re.search(r"(?:[A-Za-z]\.){2,}$", text):
        return text
    return text[:-1] if any(c.isalnum() for c in text[:-1]) else text
