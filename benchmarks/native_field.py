"""An isolated NSTextView for end-to-end tests. No microphone or global clipboard."""

import json
import select
import sys
import time

import AppKit as A
import objc
from Foundation import NSDate


def units(text):
    return len(text.encode("utf-16-le")) // 2


def main():
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyProhibited)
    win = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((32, 32), (600, 180)),
        A.NSWindowStyleMaskTitled,
        A.NSBackingStoreBuffered,
        False,
    )
    win.setTitle_("RSI · 隔离评测")
    view = A.NSTextView.alloc().initWithFrame_(((0, 0), (600, 180)))
    view.setRichText_(False)
    view.setAutomaticTextReplacementEnabled_(False)
    view.setAutomaticSpellingCorrectionEnabled_(False)
    view.setAutomaticQuoteSubstitutionEnabled_(False)
    win.contentView().addSubview_(view)
    win.setAlphaValue_(0)
    win.setIgnoresMouseEvents_(True)
    win.orderBack_(None)
    win.makeFirstResponder_(view)
    app.finishLaunching()
    board = A.NSPasteboard.pasteboardWithUniqueName()

    def emit(data):
        print(json.dumps(data, ensure_ascii=True), flush=True)

    emit({"board": board.name()})
    events = 0
    stamp = None
    try:
        while True:
            with objc.autorelease_pool():
                event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    A.NSEventMaskAny,
                    NSDate.dateWithTimeIntervalSinceNow_(0.005),
                    A.NSDefaultRunLoopMode,
                    True,
                )
                if event is not None:
                    if (
                        event.type() == A.NSEventTypeKeyDown
                        and event.keyCode() == 9
                        and event.modifierFlags() & A.NSEventModifierFlagCommand
                    ):
                        # Cmd-V really arrives cross-process. Redirect only its board
                        # to a private named pasteboard. Do not use the global one.
                        view.readSelectionFromPasteboard_(board)
                        stamp = time.monotonic()
                        events += 1
                    elif event.type() not in (A.NSEventTypeKeyDown, A.NSEventTypeKeyUp):
                        app.sendEvent_(event)
                if not select.select([sys.stdin], [], [], 0)[0]:
                    continue
                request = sys.stdin.readline()
                if not request:
                    break
                q = json.loads(request)
                if q["action"] == "stop":
                    break
                if q["action"] == "fill":
                    before, old, after = q["parts"]
                    view.setString_(before + old + after)
                    view.setSelectedRange_((units(before), units(old)))
                    events, stamp = 0, None
                emit({"text": view.string(), "time": stamp, "events": events})
    finally:
        board.releaseGlobally()
        win.orderOut_(None)


if __name__ == "__main__":
    main()
