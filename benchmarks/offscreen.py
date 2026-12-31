"""Direct Cocoa tests without global events, accessibility access, or user focus."""

import os
import time
from contextlib import contextmanager
from unittest.mock import patch


class Field:
    def __init__(self, board, view):
        self.board, self.view = board, view
        self.pid = os.getpid()
        self.events = 0
        self.stamp = None
        self.cache()

    def cache(self):
        # Only the main thread touches NSTextView. The editor-context worker
        # reads an immutable copy of this fixture, never the desktop.
        self.state = str(self.view.string()), tuple(self.view.selectedRange())

    def command(self, action, **kwargs):
        if action == "fill":
            left, selected, right = kwargs["parts"]
            self.view.setString_(left + selected + right)
            self.view.setSelectedRange_(
                (
                    len(left.encode("utf-16-le")) // 2,
                    len(selected.encode("utf-16-le")) // 2,
                )
            )
            self.events, self.stamp = 0, None
            self.cache()
        elif action != "inspect":
            raise ValueError(action)
        return {
            "text": str(self.view.string()),
            "time": self.stamp,
            "events": self.events,
        }

    def attr(self, field, name):
        import ApplicationServices as AX

        if field is not self:
            raise AssertionError("Unexpected target")
        text, selection = self.state
        if name == "SelectedTextRange":
            return AX.AXValueCreate(AX.kAXValueCFRangeType, selection)
        if name == "NumberOfCharacters":
            return len(text.encode("utf-16-le")) // 2
        if name == "Value":
            return text
        if name == "Role":
            return "AXTextArea"
        return None

    def parameter(self, field, name, span, _):
        import ApplicationServices as AX

        if field is not self or name != "AXStringForRange":
            raise AssertionError("Unexpected range lookup")
        start, n = AX.AXValueGetValue(span, AX.kAXValueCFRangeType, None)[1]
        part = self.state[0].encode("utf-16-le")[start * 2 : (start + n) * 2]
        return 0, part.decode("utf-16-le", "surrogatepass")


class Direct:
    """Stand in for the two directed key events; no native event is even constructed."""

    kCGEventFlagMaskAlternate = 1
    kCGEventFlagMaskCommand = 2
    kCGEventFlagMaskControl = 4
    kCGEventFlagMaskShift = 8
    kCGEventSourceStateCombinedSessionState = 0

    def __init__(self, field):
        self.field = field

    def CGEventSourceFlagsState(self, source):
        return 0

    def CGEventCreateKeyboardEvent(self, source, key, pressed):
        return [key, pressed, 0]

    def CGEventSetFlags(self, event, flags):
        event[2] = flags

    def CGEventPostToPid(self, pid, event):
        field = self.field
        if (
            pid != field.pid
            or event[0] != 9
            or event[2] != self.kCGEventFlagMaskCommand
        ):
            raise AssertionError("Unexpected test input")
        if event[1]:
            field.view.readSelectionFromPasteboard_(field.board)
            field.stamp = time.monotonic()
            field.events += 1
            field.cache()


@contextmanager
def offscreen_editor(voice):
    import AppKit as A

    import delivery
    import editor_context
    from clipboard import TemporaryClipboard

    board = A.NSPasteboard.pasteboardWithUniqueName()
    if board.name() == A.NSPasteboardNameGeneral:
        raise AssertionError("Expected named board")
    view = A.NSTextView.alloc().initWithFrame_(((0, 0), (560, 180)))
    view.setRichText_(False)
    field = Field(board, view)
    fixture = delivery.Target(field.pid, object(), field, "offscreen", "AXTextArea")
    try:
        with (
            patch.object(delivery.Target, "capture", return_value=fixture),
            patch.object(voice, "recovery_anchor", return_value=None),
            patch.object(
                delivery, "TemporaryClipboard", lambda: TemporaryClipboard(board)
            ),
            patch.object(delivery, "attr", field.attr),
            patch.object(delivery, "Q", Direct(field)),
            patch.object(editor_context, "attr", field.attr),
            patch.object(editor_context, "interaction_stamp", return_value=()),
            patch.object(
                editor_context.AX,
                "AXUIElementCopyParameterizedAttributeValue",
                field.parameter,
            ),
        ):
            yield field, board
    finally:
        board.releaseGlobally()
