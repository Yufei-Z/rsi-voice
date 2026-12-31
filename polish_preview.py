"""One-shot local revision. No keyboard injection, journal writes or automatic copy."""

from __future__ import annotations

import re
import threading
import unicodedata
from difflib import SequenceMatcher

import AppKit as A
import objc
from Foundation import NSObject
from PyObjCTools import AppHelper

from inference import Engine
from layout import REFINER, chunks
from learning import risks
from numerals import DIGITS, MEASURE

TIMES = re.compile(
    r"凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|午夜|半夜|今天|明天|后天|昨天|(?:周|星期|礼拜)[一二三四五六日天]"
)
TOKEN = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?%?|.", re.DOTALL)
AMOUNT = re.compile(
    rf"(?:[+\-−负正]?(?:\d+(?:\.\d+)?|[{DIGITS}十百千万亿]+))\s*{MEASURE.pattern}"
)
SIGN = re.compile(rf"[+\-−负正](?=[\d{DIGITS}十百千万亿])")
ENGLISH = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
WORKER = threading.Lock()


def warnings(before, after):
    labels = ("开关或方向", "否定词", "数字", "时间", "英文词")

    def scan(text):
        text = unicodedata.normalize("NFKC", text)
        direction, negation, numbers = risks(text)
        units = [re.sub(r"\s+", "", m[0]) for m in AMOUNT.finditer(text)]
        return (
            direction,
            negation,
            (numbers, units, SIGN.findall(text)),
            TIMES.findall(text),
            ENGLISH.findall(text),
        )

    found = [
        name
        for name, a, b in zip(labels, scan(before), scan(after), strict=True)
        if a != b
    ]
    if "开关或方向" in found and "英文词" in found:
        found.remove("英文词")
    if len(after) < len(before) * 0.55:
        found.append("大段删减")
    return found


def differences(before, after):
    """Return the two sets of marked ranges in NSString's UTF-16 coordinates."""

    def offsets(tokens):
        out = [0]
        for token in tokens:
            out.append(out[-1] + len(token.encode("utf-16-le")) // 2)
        return out

    # Keep complete English words and numeric values highlighted. Marking a
    # single changed digit is easy to miss in an otherwise identical amount.
    before, after = TOKEN.findall(before), TOKEN.findall(after)
    x, y = offsets(before), offsets(after)
    old, new = [], []
    for op, a, b, c, d in SequenceMatcher(None, before, after).get_opcodes():
        if op == "equal":
            continue
        if a < b:
            old.append((x[a], x[b] - x[a]))
        if c < d:
            new.append((y[c], y[d] - y[c]))
    return old, new


def sections(text, generate, cancelled):
    """Use the same complete draft boundaries for a preview and its offline evaluation."""
    result = []
    for part in chunks(text, limit=280):
        if cancelled.is_set():
            return ""
        if not part.strip():
            continue
        answer = generate(part)
        if not isinstance(answer, str) or not answer.strip():
            return ""
        result.append(answer.strip())
    return "\n".join(result)


def propose(text, cancelled):
    # No access to the live dictation engine. Release this model even when the
    # preview was closed while the worker was generating the current section.
    engine = Engine()
    try:
        return sections(
            text, lambda part: engine.request(model=REFINER, text=part), cancelled
        )
    finally:
        engine.close()


def label(view, text, x, y, w, size, color, bold=False):
    field = A.NSTextField.labelWithString_(text)
    field.setFrame_(((x, y), (w, 24)))
    field.setFont_(
        (A.NSFont.boldSystemFontOfSize_ if bold else A.NSFont.systemFontOfSize_)(size)
    )
    field.setTextColor_(color)
    view.addSubview_(field)
    return field


def column(view, x):
    scroll = A.NSScrollView.alloc().initWithFrame_(((x, 98), (344, 229)))
    scroll.setHasVerticalScroller_(True)
    scroll.setAutohidesScrollers_(True)
    scroll.setDrawsBackground_(False)
    text = A.NSTextView.alloc().initWithFrame_(((0, 0), scroll.contentSize()))
    text.setEditable_(False)
    text.setSelectable_(True)
    text.setVerticallyResizable_(True)
    text.setHorizontallyResizable_(False)
    text.setAutoresizingMask_(A.NSViewWidthSizable)
    text.setTextContainerInset_((10, 11))
    text.setBackgroundColor_(A.NSColor.controlBackgroundColor())
    text.setAllowsUndo_(False)
    scroll.setDocumentView_(text)
    scroll.setWantsLayer_(True)
    scroll.layer().setCornerRadius_(11)
    scroll.layer().setMasksToBounds_(True)
    view.addSubview_(scroll)
    return text


def present(view, value, ranges=(), accent=None):
    style = A.NSMutableParagraphStyle.alloc().init()
    style.setLineSpacing_(5)
    display = A.NSMutableAttributedString.alloc().initWithString_attributes_(
        value,
        {
            A.NSFontAttributeName: A.NSFont.systemFontOfSize_(16),
            A.NSForegroundColorAttributeName: A.NSColor.labelColor(),
            A.NSParagraphStyleAttributeName: style,
        },
    )
    for span in ranges:
        display.addAttribute_value_range_(
            A.NSBackgroundColorAttributeName,
            accent.colorWithAlphaComponent_(0.26),
            span,
        )
    view.textStorage().setAttributedString_(display)
    view.scrollRangeToVisible_((0, 0))


class Preview(NSObject):
    @objc.python_method
    def build(self, owner):
        self.owner = owner
        self.job = None
        self.source = self.candidate = ""
        self.path = None
        style = A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable
        self.window = win = (
            A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                ((0, 0), (754, 411)), style, A.NSBackingStoreBuffered, False
            )
        )
        win.setTitle_("RSI · 整理上次听写")
        win.setReleasedWhenClosed_(False)
        win.setRestorable_(False)
        win.setDelegate_(self)
        win.setCollectionBehavior_(
            A.NSWindowCollectionBehaviorMoveToActiveSpace
            | A.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        view = win.contentView()
        label(view, "对照修改", 24, 372, 200, 19, A.NSColor.labelColor(), True)
        label(
            view,
            "本机处理   ·   原文保留",
            588,
            370,
            150,
            13,
            A.NSColor.secondaryLabelColor(),
        )
        label(view, "上次听写", 25, 333, 300, 14, A.NSColor.labelColor(), True)
        label(view, "整理稿", 388, 333, 300, 14, A.NSColor.labelColor(), True)
        self.left, self.right = column(view, 24), column(view, 386)
        self.note = label(view, "", 24, 61, 701, 14, A.NSColor.labelColor(), True)
        label(
            view,
            "仅点复制时写入剪贴板，不会自动替换输入框里的文字。",
            24,
            19,
            458,
            12,
            A.NSColor.secondaryLabelColor(),
        )
        close = A.NSButton.buttonWithTitle_target_action_("关闭", win, "performClose:")
        close.setFrame_(((505, 15), (86, 34)))
        close.setKeyEquivalent_("\x1b")
        view.addSubview_(close)
        self.copy_button = A.NSButton.buttonWithTitle_target_action_(
            "复制整理稿", self, "copyDraft:"
        )
        self.copy_button.setFrame_(((591, 15), (144, 34)))
        self.copy_button.setBezelColor_(A.NSColor.systemTealColor())
        view.addSubview_(self.copy_button)
        return self

    @objc.python_method
    def idle(self):
        return not (self.owner.stream or self.owner.pending or self.owner.manual)

    @objc.python_method
    def open(self):
        if not self.idle() or not self.owner.last:
            return
        if self.job is not None and (self.owner.last, self.owner.last_path) != (
            self.source,
            self.path,
        ):
            self.job.set()
            self.job = None
            self.candidate = ""
        if self.job is None:
            self.source, self.path = self.owner.last, self.owner.last_path
            self.job = threading.Event()
            self.copy_button.setEnabled_(False)
            self.copy_button.setTitle_("复制整理稿")
            self.note.setTextColor_(A.NSColor.secondaryLabelColor())
            self.note.setStringValue_("正在本机载入整理模型，可以随时关闭。")
            present(self.left, self.source)
            present(self.right, "")
            threading.Thread(
                target=self.run, args=(self.job, self.source), daemon=True
            ).start()
        if not self.window.isVisible():
            self.window.center()
        A.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    @objc.python_method
    def run(self, job, text):
        try:
            with WORKER:
                if job.is_set():
                    return
                value = propose(text, job)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError):
            # Do not print client text or worker messages to a log.
            value = ""
        if not job.is_set():
            AppHelper.callAfter(self.finish, job, value)

    @objc.python_method
    def finish(self, job, value):
        if job is not self.job or job.is_set():
            return
        if not value:
            self.note.setStringValue_(
                "没有生成完整的整理稿。请检查本地整理模型后重试。"
            )
            return
        self.candidate = value
        old, new = differences(self.source, value)
        present(self.left, self.source, old, A.NSColor.systemOrangeColor())
        present(self.right, value, new, A.NSColor.systemTealColor())
        flags = warnings(self.source, value)
        if flags:
            self.note.setTextColor_(A.NSColor.systemOrangeColor())
            self.note.setStringValue_(
                "改动涉及" + "、".join(flags) + "，复制前请核对。"
            )
        elif self.source == value:
            self.note.setStringValue_("两份文字相同。")
        else:
            self.note.setStringValue_(
                "橙色标出原文的改动，青色标出新内容。请核对原意。"
            )
        self.copy_button.setEnabled_(True)

    def copyDraft_(self, sender):
        if self.job is None or not self.candidate:
            return
        if not self.idle() or (self.owner.last, self.owner.last_path) != (
            self.source,
            self.path,
        ):
            self.note.setStringValue_("听写已变化或正在输入。请稍后重新打开预览。")
            return
        from delivery import copy_text

        copy_text(self.candidate)
        self.copy_button.setTitle_("已复制")

    def windowWillClose_(self, notification):
        if self.job is not None:
            self.job.set()
        self.job = self.path = None
        self.source = self.candidate = ""
        present(self.left, "")
        present(self.right, "")
