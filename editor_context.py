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


def _unknown_tail(field, start, deadline):
    # Some web controls publish ranges but omit AXNumberOfCharacters. Bound
    # both the time and the amount requested. Never fall back to AXValue on
    # an unbounded document. Some editors clamp at EOF, others reject a long
    # request. A successful exact read also checks a short/clamped response.
    short = None
    for count in (CONTEXT_LIMIT, 32, 8, 1):
        if time.monotonic() >= deadline:
            break
        span = AX.AXValueCreate(AX.kAXValueCFRangeType, (start, count))
        error, value = AX.AXUIElementCopyParameterizedAttributeValue(
            field, "AXStringForRange", span, None
        )
        if error in (
            AX.kAXErrorCannotComplete,
            AX.kAXErrorAttributeUnsupported,
            AX.kAXErrorParameterizedAttributeUnsupported,
        ):
            break
        if error or not isinstance(value, str):
            continue
        raw = value.encode("utf-16-le", "surrogatepass")
        if not raw or len(raw) > 2 * count:
            break
        if len(raw) < 2 * count:
            short = raw
            if not start:
                return _edge(raw, False, CONTEXT_LIMIT)
            continue
        if short and short.startswith(raw):
            return _edge(short, False, CONTEXT_LIMIT)
        return _edge(raw, False, CONTEXT_LIMIT)
    return ""


def _around(field, selection, both, deadline=float("inf")):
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
            right = _unknown_tail(field, end, deadline)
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
            context = _around(field, selection, both, deadline)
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


def at_delivery(field, value, *, parentheses=True):
    """Read both live edges. An unavailable suffix is different from verified EOF."""
    unknown = None, Surroundings(), False
    if field is None:
        return unknown
    try:
        if attr(field, "Subrole") == "AXSecureTextField" or attr(
            field, "ProtectedContent"
        ):
            return unknown
        selection = _selection(field)
        if selection is None:
            return unknown
        size = attr(field, "NumberOfCharacters")
        if size is not None and not isinstance(size, int):
            return unknown
        pos, length = selection
        end = pos + length
        if size is not None and end > size:
            return unknown
        if isinstance(value, str) and len(value) <= 8192:
            around = from_value(value, selection, expected_size=size)
            if around is not None:
                # A bounded preview must not masquerade as the complete suffix.
                complete = len(around.after) < CONTEXT_LIMIT or (
                    size is not None and end + len(around.after.encode("utf-16-le")) // 2 == size
                )
                return selection, around, complete
        # Some web editors expose only ranges or a placeholder AXValue. Never
        # infer full-document offsets or a feedback anchor from that placeholder.
        n = min(pos, CONTEXT_LIMIT) if parentheses else 0
        left = _range(field, pos - n, n, True) or ""
        count = min(size - end, CONTEXT_LIMIT) if size is not None else 1
        right = _range(field, end, count, False)
        if _selection(field) != selection:
            return unknown
        known = right is not None and size is not None and end + count == size
        return None, Surroundings(left, right or ""), known
    except (objc.error, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return unknown
