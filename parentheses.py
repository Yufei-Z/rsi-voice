"""Complete a parenthetical insertion without rewriting either side of the caret."""

import re

PAIRS = {"（": "）", "(": ")"}
CLOSERS = tuple(PAIRS.values())
SPACE = " \t\u3000\u00a0"
BREAK = re.compile(r"[\r\n\u2028\u2029]")


def _expected(left):
    """Only the nearest unmatched opening on the current line can own this paste."""
    line = BREAK.split(left)[-1]
    stack = []
    for char in line:
        if char in PAIRS:
            stack.append(PAIRS[char])
        elif char in CLOSERS and (not stack or stack.pop() != char):
            stack.clear()
    return stack[-1] if stack else None


def _payload(text):
    """Drop a final stop and at most one unmatched dictated closing mark."""
    if not text or BREAK.search(text):
        return None
    text = text.rstrip(SPACE)
    # Keep a balanced nested aside. A single unmatched final closer can
    # already be the one we need. Ambiguous interior brackets stay literal.
    stack = []
    for i, char in enumerate(text):
        if char in PAIRS:
            stack.append(PAIRS[char])
        elif char in CLOSERS:
            if stack:
                if stack.pop() != char:
                    return None
            elif text[i + 1 :] in ("", "。", "."):
                text = text[:i].rstrip(SPACE)
                break
            else:
                return None
    if stack:
        return None
    if text.endswith("。") or (
        text.endswith(".")
        and not text.endswith("..")
        and not re.search(r"(?:[A-Za-z]\.){2,}$", text)
    ):
        text = text[:-1].rstrip(SPACE)
    return text if any(char.isalnum() for char in text) else None


def in_parentheses(text, left, right, *, tail_known):
    """Return just the new insertion, or None to use normal punctuation rules.

    Never interpret an unavailable, truncated right edge as the end of a field.
    If there is already content to the right, do not cut it off with a new ')'.
    """
    expected = _expected(left)
    if not expected:
        return None
    line = BREAK.split(right, 1)[0].lstrip(SPACE)
    # Only an unmatched closer belongs to this aside. For example, in
    # "说明（|，后附（示例）" the final mark belongs to the nested example.
    depth = 0
    for char in line:
        if char in PAIRS:
            depth += 1
        elif char in CLOSERS:
            if not depth:
                expected = ""
                break
            depth -= 1
    else:
        if not tail_known and not BREAK.search(right):
            return None
        if line and (
            line[0] not in "，、。；：！？,.;:!?" or re.match(r"\.[0-9A-Za-z_]", line)
        ):
            return None
    body = _payload(text)
    return body + expected if body else None
