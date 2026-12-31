"""Short-lived, bounded editor context. Accessibility offsets use UTF-16."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import ApplicationServices as AX
import objc

from delivery import Target, attr, interaction_stamp
from layout import CONTEXT_LIMIT

_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="editor-context")


@dataclass(frozen=True)
class Surroundings:
    before: str = field(default="", repr=False)
    after: str = field(default="", repr=False)

    def __bool__(self):
        return bool(self.before.strip() or self.after.strip())


def _selection(field):
    value = attr(field, "SelectedTextRange")
    if value is None:
        return None
    ok, span = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
    if ok and 0 <= span[0] < 2**31 and 0 <= span[1] < 2**31:
        return int(span[0]), int(span[1])


def _edge(raw, before, count):
    # A window may split an emoji at its outer edge, never at the caret.
    if raw and before and 0xDC00 <= int.from_bytes(raw[:2], "little") <= 0xDFFF:
        raw = raw[2:]
    elif raw and not before and 0xD800 <= int.from_bytes(raw[-2:], "little") <= 0xDBFF:
        raw = raw[:-2]
    text = raw.decode("utf-16-le")
    return text[-count:] if before else text[:count]


def _range(field, start, count, before):
    if not count:
        return ""
    span = AX.AXValueCreate(AX.kAXValueCFRangeType, (start, count))
    error, value = AX.AXUIElementCopyParameterizedAttributeValue(
        field, "AXStringForRange", span, None
    )
    if error or not isinstance(value, str):
        return None
    raw = value.encode("utf-16-le", "surrogatepass")
    if len(raw) != count * 2:
        return None
    return _edge(raw, before, CONTEXT_LIMIT)


def from_value(value, selection, *, expected_size=None):
    """Extract adjacent text excluding the selection. Never slice by Python offsets."""
    if not isinstance(value, str) or len(value) > 8192 or selection is None:
        return None
    pos, length = selection
    raw = value.encode("utf-16-le")
    if len(raw) > 16384 or pos < 0 or length < 0 or (pos + length) * 2 > len(raw):
        return None
    if expected_size is not None and len(raw) != 2 * expected_size:
        return None
    try:
        return Surroundings(
            _edge(raw[: pos * 2], True, CONTEXT_LIMIT),
            _edge(raw[(pos + length) * 2 :], False, CONTEXT_LIMIT),
        )
    except UnicodeError:
        return None


def _around(field, selection, both):
    pos, length = selection
    end = pos + length
    size = attr(field, "NumberOfCharacters")
    if size is not None and (not isinstance(size, int) or end > size):
        return Surroundings()
    n = min(pos, CONTEXT_LIMIT * 2)
    left = _range(field, pos - n, n, True)
    right = ""
    if both:
        if size is not None:
            right = _range(field, end, min(size - end, CONTEXT_LIMIT * 2), False)
        else:
            # A few editors expose ranges but no total size. A one-character
            # probe still tells us whether the next character is punctuation.
            try:
                right = _range(field, end, 1, False) or ""
            except UnicodeError:
                right = ""
    if left is None or right is None:
        if size is not None and size <= 8192:
            value = from_value(attr(field, "Value"), selection, expected_size=size)
            if value is not None:
                return value if both else Surroundings(value.before)
        return Surroundings(left or "", right or "")
    return Surroundings(left, right)


def _read(target, stamp, deadline, *, both=False):
    with objc.autorelease_pool():
        empty = Surroundings() if both else ""
        try:

            def stable():
                return (
                    time.monotonic() < deadline
                    and stamp == interaction_stamp()
                    and target.matches(Target.capture())
                )

            if not stable():
                return empty
            field = target.field
            if attr(field, "Subrole") == "AXSecureTextField" or attr(
                field, "ProtectedContent"
            ):
                return empty
            selection = _selection(field)
            if (
                selection is None
                or (not both and not selection[0])
                or time.monotonic() >= deadline
            ):
                return empty
            context = _around(field, selection, both)
            if (
                context
                and _selection(field) == selection
                and stable()
                and time.monotonic() < deadline
            ):
                return context if both else context.before
        except (
            objc.error,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            # Avoid including any editor content in exception logs.
            return empty
        return empty


def snapshot(target, *, both=False):
    if isinstance(target, Target) and target.field is not None:
        try:
            return _reader.submit(
                _read, target, interaction_stamp(), time.monotonic() + 0.35, both=both
            )
        except (
            objc.error,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            return None


def at_delivery(field, value):
    """Read the current boundary again instead of trusting an earlier ASR snapshot."""
    if field is None:
        return None, ""
    try:
        if attr(field, "Subrole") == "AXSecureTextField" or attr(
            field, "ProtectedContent"
        ):
            return None, ""
        selection = _selection(field)
        if selection is None:
            return None, ""
        size = attr(field, "NumberOfCharacters")
        if size is not None and not isinstance(size, int):
            return None, ""
        if isinstance(value, str) and len(value) <= 8192:
            context = from_value(value, selection, expected_size=size)
            if context is None:
                return None, ""
            return selection, context.after[:12]
        end = sum(selection)
        if size is not None and not 0 <= end <= size:
            return None, ""
        length = min(size - end, 12) if size is not None else 1
        return selection, _range(field, end, length, False) or ""
    except (objc.error, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return None, ""
