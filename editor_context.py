"""Take a short-lived snapshot at stop, independently of ASR and the UI thread."""
from concurrent.futures import ThreadPoolExecutor
import time

import ApplicationServices as AX
import objc

from delivery import Target, attr, interaction_stamp
from layout import CONTEXT_LIMIT

_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="editor-context")


def _selection(field):
    value = attr(field, "SelectedTextRange")
    if value is None:
        return None
    ok, span = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
    if ok and span[0] > 0 and span[1] >= 0:
        return span[0], span[1]


def _prefix(field, position, length):
    # AX offsets count UTF-16 code units. Request enough for 160 astral characters.
    count = min(position, CONTEXT_LIMIT * 2)
    span = AX.AXValueCreate(AX.kAXValueCFRangeType, (position-count, count))
    error, value = AX.AXUIElementCopyParameterizedAttributeValue(field, "AXStringForRange", span, None)
    if error:
        # Some web editors expose only AXValue. Require matching offsets and
        # avoid retrieving an entire large document just for the fallback.
        size = attr(field, "NumberOfCharacters")
        if size is None or not position + length <= size <= 8192:
            return ""
        value = attr(field, "Value")
        if not isinstance(value, str) or len(value) > size:
            return ""
        raw = value.encode("utf-16-le")
        if len(raw) != 2 * size:
            return ""
        return raw[:position*2].decode("utf-16-le")[-CONTEXT_LIMIT:]
    if not isinstance(value, str) or len(value.encode("utf-16-le", "surrogatepass")) != count * 2:
        return ""
    # A split surrogate at the left boundary is outside this suffix.
    suffix = value[-CONTEXT_LIMIT:]
    suffix.encode("utf-8")
    return suffix


def _read(target, stamp, deadline):
    with objc.autorelease_pool():
        try:
            def stable():
                return (time.monotonic() < deadline and stamp == interaction_stamp()
                        and target.matches(Target.capture()))
            if not stable():
                return ""
            field = target.field
            if attr(field, "Subrole") == "AXSecureTextField" or attr(field, "ProtectedContent"):
                return ""
            selection = _selection(field)
            if not selection or time.monotonic() >= deadline:
                return ""
            text = _prefix(field, *selection)
            if text and _selection(field) == selection and stable() and time.monotonic() < deadline:
                return text if text.strip() else ""
        except Exception:
            # AX failures and malformed text must not block dictation or enter logs.
            pass
        return ""


def snapshot(target):
    if isinstance(target, Target) and target.field is not None:
        try:
            return _reader.submit(_read, target, interaction_stamp(), time.monotonic() + .35)
        except Exception:
            return None
