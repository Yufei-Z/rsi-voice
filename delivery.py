"""Remember the focused editor and verify a single paste without moving the caret."""
import os
import re
import time
from dataclasses import dataclass

import AppKit as A
import ApplicationServices as AX
import Quartz as Q

from clipboard import TemporaryClipboard
from parentheses import in_parentheses


def at_boundary(text, after):
    """The editor owns its next delimiter. Only alter the text to be inserted."""
    right = after.lstrip(" \t\u3000\u00a0")
    if not right or right[0] not in "，、。；：！？….,:;!?":
        return text
    if re.match(r"\.[0-9A-Za-z_]", right):
        return text  # a version, extension, or decimal, not a sentence stop
    if text.endswith(("...", "……")):
        return text
    body = text.rstrip("，、。；：！？.,:;!?").rstrip()
    return body if body and body != text else text


def insertion_bounds(before, selection):
    """Convert the live UTF-16 selection to Python offsets for exact verification."""
    if not isinstance(before, str) or not selection or len(before) > 8192:
        return None
    pos, length = selection
    raw = before.encode("utf-16-le")
    if min(pos, length) < 0 or (pos+length)*2 > len(raw):
        return None
    try:
        left = len(raw[:pos*2].decode("utf-16-le"))
        right = len(raw[(pos+length)*2:].decode("utf-16-le"))
        return left, len(before) - right
    except UnicodeError:
        return None


def attr(element, key):
    if element is None:
        return None
    return AX.AXUIElementCopyAttributeValue(element, "AX" + key, None)[1]


def copy_text(text):
    board = A.NSPasteboard.generalPasteboard()
    board.clearContents()
    board.setString_forType_(text, A.NSPasteboardTypeString)


def owner(element):
    return AX.AXUIElementGetPid(element, None)[1] if element is not None else None


def app_root(pid):
    root = AX.AXUIElementCreateApplication(pid)
    AX.AXUIElementSetMessagingTimeout(root, 0.18)
    return root


def panel_owner():
    """An accessory popover can be key while its host is still 'frontmost'."""
    windows = Q.CGWindowListCopyWindowInfo(
        Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements, 0)
    for w in windows or ():
        level = w["kCGWindowLayer"]
        if level == 0:
            break
        bounds = w["kCGWindowBounds"]
        pid = w["kCGWindowOwnerPID"]
        if (pid == os.getpid() or level not in (Q.kCGStatusWindowLevel, Q.kCGPopUpMenuWindowLevel)
                or bounds["Height"] <= 38 or bounds["Width"] < 80 or w.get("kCGWindowAlpha", 1) <= 0):
            continue
        # The screen-sized Notification Center layer also exists while typing
        # in another app. Its presence alone says nothing about keyboard focus.
        app = A.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app and app.bundleIdentifier() == "com.apple.notificationcenterui":
            continue
        # Do not let the editor underneath a visible menu panel accept the paste
        # even when the system-wide accessibility query transiently times out.
        return pid, bounds
    return None, None


def same_bounds(window, bounds):
    point, size = attr(window,"Position"), attr(window,"Size")
    if point is None or size is None:
        return False
    ok1, p = AX.AXValueGetValue(point, AX.kAXValueCGPointType, None)
    ok2, s = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    return ok1 and ok2 and all(abs(a-bounds[k]) < 3 for a,k in zip(
        (p.x,p.y,s.width,s.height), ("X","Y","Width","Height")))


def web_document(field):
    # Use the outer document to group a mail subject and an iframe body. AX
    # objects are transient, so never persist the document or its location.
    document = field if attr(field, "Role") == "AXWebArea" else None
    node = field
    for _ in range(48):
        node = attr(node, "Parent")
        if not node:
            break
        role = attr(node, "Role")
        if role in ("AXWindow", "AXApplication"):
            break
        if role == "AXWebArea":
            document = node
    if document is None:
        return None
    url = attr(document, "URL")
    return (document, hash(str(url)) if url else None)


def editor(field):
    # Chrome exposes AXSelectedTextRange even on uneditable paragraphs.
    if (field is None or attr(field, "Subrole") == "AXSecureTextField"
            or attr(field, "ProtectedContent") or attr(field, "Enabled") is False):
        return None
    candidate = attr(field, "EditableAncestor") or field
    if (attr(candidate, "Subrole") == "AXSecureTextField" or attr(candidate, "ProtectedContent")
            or attr(candidate, "Enabled") is False):
        return None
    if attr(candidate, "Role") in ("AXTextArea","AXTextField","AXComboBox","AXSearchField"):
        return candidate
    if attr(candidate, "SelectedTextRange") is not None:
        error, writable = AX.AXUIElementIsAttributeSettable(candidate, "AXSelectedText", None)
        if not error and writable:
            return candidate
    return None


CONTAINERS = ("AXWindow", "AXGroup", "AXWebArea", "AXScrollArea", "AXSplitGroup")


def focused_descendant(root, pid, container, window):
    """Reconcile system and application focus without searching for a likely editor."""
    if not window or attr(root, "FocusedWindow") != window:
        return None
    field = attr(root, "FocusedUIElement")
    if (field is None or field == container or owner(field) != pid
            or attr(field, "Window") != window or not attr(field, "Focused")
            or attr(field, "Subrole") == "AXSecureTextField"
            or attr(field, "ProtectedContent") or attr(field, "Enabled") is False):
        return None
    # Only the focused control's own ancestors can corroborate the system
    # container. A previous sibling, a different window or a popup cannot.
    node = field
    deadline = time.monotonic() + .05
    for _ in range(48):
        if time.monotonic() > deadline:
            break
        node = attr(node, "Parent")
        if not node:
            break
        if node == container:
            if (attr(root, "FocusedUIElement") == field and attr(field, "Focused")
                    and attr(root, "FocusedWindow") == window):
                return field
            break
        if node == window or attr(node, "Role") in ("AXWindow", "AXApplication"):
            break
    return None


def front_window_id(pid):
    # Fallback identity when the app has not built its AX window tree yet.
    for w in Q.CGWindowListCopyWindowInfo(17, 0) or ():
        if w["kCGWindowLayer"] == 0 and w["kCGWindowOwnerPID"] == pid:
            return w["kCGWindowNumber"]
    return None


def recovery_anchor():
    """When AX is temporarily unavailable, only retry inside the starting window."""
    if not AX.AXIsProcessTrusted():
        return None
    app = A.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not app or app.processIdentifier() == os.getpid():
        return None
    pid = app.processIdentifier()
    window_id = front_window_id(pid)
    if not window_id:
        return None
    return pid, window_id, panel_owner()[0]


def recover_target(anchor, current):
    if not anchor or not current or not current.has_destination or anchor != recovery_anchor():
        return None
    host, _, panel = anchor
    if current.pid != (panel or host) or current.panel != bool(panel):
        return None
    return current


WECHAT_PASTE = "微信已执行粘贴，无法读回"


def interaction_stamp():
    # Only read aggregate device counters. Modifier-only chords do not count
    # as key presses. Clicking another conversation invalidates the snapshot.
    return tuple(Q.CGEventSourceCounterForEventType(Q.kCGEventSourceStateHIDSystemState, kind)
                 for kind in (Q.kCGEventLeftMouseDown, Q.kCGEventRightMouseDown,
                              Q.kCGEventOtherMouseDown, Q.kCGEventKeyDown))


def wechat_paste_item(root):
    # Look up the plain Command-V menu action without relying on UI language.
    for menu in attr(attr(root, "MenuBar"), "Children") or ():
        for submenu in attr(menu, "Children") or ():
            for item in attr(submenu, "Children") or ():
                if (attr(item, "MenuItemCmdChar") == "V"
                        and attr(item, "MenuItemCmdModifiers") == 0
                        and attr(item, "Enabled")):
                    return item
    return None


def wechat_window_id(pid, root, window):
    if (not window or attr(window, "Subrole") != "AXStandardWindow"
            or attr(window, "Modal") or attr(window, "Minimized")
            or not attr(root, "Frontmost") or not attr(window, "Main")):
        return None
    for w in Q.CGWindowListCopyWindowInfo(17, 0) or ():
        if w["kCGWindowLayer"] != 0 or w["kCGWindowOwnerPID"] != pid:
            continue
        b = w["kCGWindowBounds"]
        if b["Width"] < 300 or b["Height"] < 250 or not same_bounds(window,b):
            return None
        return w["kCGWindowNumber"]
    return None


@dataclass
class Target:
    pid: int
    window: object
    field: object
    title: str
    role: str
    panel: bool = False
    document: object = None
    window_id: int | None = None
    wechat_stamp: tuple | None = None
    focus_source: str = "system"

    @property
    def has_destination(self):
        return self.field is not None or self.wechat_stamp is not None

    @classmethod
    def capture(cls, *, allow_web_context=False):
        if not AX.AXIsProcessTrusted():
            return None
        app = A.NSWorkspace.sharedWorkspace().frontmostApplication()
        if app and app.bundleIdentifier() == "com.apple.loginwindow":
            return None
        front = app.processIdentifier() if app else None
        system = AX.AXUIElementCreateSystemWide()
        AX.AXUIElementSetMessagingTimeout(system, 0.12)
        field = attr(system, "FocusedUIElement")
        keyboard = owner(field) or owner(attr(system, "FocusedApplication"))
        floating, bounds = panel_owner()
        if floating and keyboard and floating != keyboard:
            return None
        pid = keyboard or floating or front
        if not pid or pid == os.getpid():
            return None
        root = app_root(pid)
        # Query the window even on a cold AX tree. Chromium can publish the
        # focused window several run-loop turns before the editable element.
        window = attr(root, "FocusedWindow")
        source = "system" if field is not None else "application"
        field = field or attr(root, "FocusedUIElement")
        if field is not None and (owner(field) != pid or attr(field, "Subrole") == "AXSecureTextField"
                                  or attr(field, "ProtectedContent")):
            return None
        # Some Electron windows initially expose a container even though
        # the app-level focus already points to the actual text control.
        generic = (not floating and pid == front and field is not None
                   and attr(field, "Role") in CONTAINERS and attr(field, "Enabled") is not False
                   and not attr(field, "EditableAncestor") and editor(field) is None)
        if (field is None or (allow_web_context and generic)) and pid == front and app.bundleIdentifier() in (
                "com.openai.codex", "com.google.Chrome", "com.microsoft.edgemac",
                "company.thebrowser.Browser"):
            AX.AXUIElementSetAttributeValue(root, "AXManualAccessibility", True)
            AX.AXUIElementSetAttributeValue(root, "AXEnhancedUserInterface", True)
            if field is None:
                field = attr(root, "FocusedUIElement")
                if field is not None and (owner(field) != pid or attr(field,"Subrole") == "AXSecureTextField"
                                          or attr(field,"ProtectedContent")):
                    return None
        window = attr(field, "Window") or window
        if generic:
            alternative = focused_descendant(root, pid, field, window)
            if alternative is not None:
                field, source = alternative, "confirmed-descendant"
        # WeChat 4 renders its chat composer itself. macOS often exposes the
        # window and Paste command, but no focused text element at all.
        if (not floating and pid == front and app.bundleIdentifier() == "com.tencent.xinWeChat"
                and (field is None or attr(field, "Role") in ("AXWindow","AXScrollArea","AXGroup"))):
            stamp = interaction_stamp()
            wid = wechat_window_id(pid, root, window)
            if wid and stamp == interaction_stamp():
                return cls(pid, window, None, attr(window, "Title"), "WeChatWindow",
                           window_id=wid, wechat_stamp=stamp)
            return None
        if not window or field is None or attr(field, "Focused") is False:
            if allow_web_context and not floating and pid == front:
                wid = front_window_id(pid) if not window else None
                if window or wid:
                    reason = "no-window" if not window else "no-field" if field is None else "not-focused"
                    return cls(pid, window, None, attr(window, "Title"), "waiting", window_id=wid,
                               focus_source=reason)
            return None
        if floating and not (attr(root,"Frontmost") and attr(field,"Focused")
                             and same_bounds(window,bounds)):
            return None
        panel = bool(floating or pid != front)
        document = None if panel else web_document(field)
        edit = editor(field)
        if edit is None:
            if not allow_web_context or panel:
                return None
            if not document:
                return cls(pid, window, None, attr(window, "Title"), "waiting", focus_source="not-editable")
            source = "web-document"
        elif owner(edit) != pid:
            return None
        return cls(pid, window, edit, attr(window, "Title"), attr(edit,"Role"), panel, document,
                   focus_source=source)

    def same_page(self, current):
        return bool(current and not self.panel and not current.panel and self.pid == current.pid
                    and self.window == current.window and self.document
                    and self.document == current.document and self.document[1] is not None)

    def accepts_editor(self, current):
        if self.wechat_stamp is not None or not current or current.field is None:
            return False
        if self.same_page(current):
            return True
        if self.field is not None or self.pid != current.pid or current.panel or self.panel:
            return False
        if self.window_id is not None:
            return self.window_id == front_window_id(self.pid)
        return bool(self.window == current.window and self.title == current.title
                    and (self.role == "waiting" or self.document == current.document))

    def at_stop(self, current):
        # Follow an explicit change of editor within the same page until stop.
        # A queued job must never follow subsequent changes of focus.
        if self.wechat_stamp is not None:
            return self if self.matches(current) else None
        if self.accepts_editor(current):
            return current
        return self if self.field is not None else None

    def matches(self, current):
        if self.wechat_stamp is not None:
            return bool(current and not current.panel and current.pid == self.pid
                        and self.window_id == current.window_id and self.window == current.window
                        and self.title == current.title and self.wechat_stamp == current.wechat_stamp)
        return bool(current and self.field is not None and self.pid == current.pid
                    and self.window == current.window and self.field == current.field
                    and self.panel == current.panel and self.document == current.document
                    and (self.title == current.title or self.same_page(current)))


class Paste:
    def __init__(self, target, text, *, smart_end=True, omit_empty_period=False, parentheses=True):
        self.target = target
        self.original = text
        self.text = text
        self.smart_end = smart_end
        self.parentheses = parentheses
        self.omit_empty_period = omit_empty_period
        self.bounds = None
        self.exact = False
        self.start = time.monotonic()
        self.sent = None
        self.before = None
        self.after = None
        self.clipboard = None

    def finish(self):
        if self.clipboard is not None:
            self.clipboard.restore()
            self.clipboard = None

    def _prepare(self):
        from editor_context import at_delivery
        field = self.target.field
        if field is not None and (attr(field, "Subrole") == "AXSecureTextField"
                                   or attr(field, "ProtectedContent") is True):
            raise PermissionError("Protected text field")
        self.before = attr(field, "Value")
        self.text = self.original
        self.bounds = None
        if field is not None and self.smart_end:
            selection, edges, known = at_delivery(field, self.before, parentheses=self.parentheses)
            self.bounds = insertion_bounds(self.before, selection)
            if self.parentheses:
                inside = in_parentheses(self.original, edges.before, edges.after, tail_known=known)
                if inside is not None:
                    self.text = inside
                    return
            self.text = at_boundary(self.original, edges.after[:12])
            if self.omit_empty_period and self.before == "" and self.bounds == (0, 0):
                from learning import short_statement
                if short_statement(self.original):
                    self.text = self.original[:-1]

    def poll(self):
        try:
            result = self._poll()
        except Exception:
            self.finish()
            raise
        if result:
            self.finish()
        return result

    def _poll(self):
        now = time.monotonic()
        if self.sent is not None:
            if self.target.wechat_stamp is not None:
                return WECHAT_PASTE if now - self.sent >= .45 else None
            value = attr(self.target.field, "Value")
            if isinstance(value, str) and value != self.before:
                if self.bounds:
                    left, end = self.bounds
                    expected = self.before[:left] + self.text + self.before[end:]
                    self.exact = value == expected
                normalized = "".join(value.split())
                token = "".join(self.text.split())
                prior = "".join(self.before.split()) if isinstance(self.before, str) else ""
                if self.exact or (token and normalized.count(token) > prior.count(token)):
                    self.after = value
                    return "已输入"
            if now - self.sent > 0.85:
                return "已发出输入，未能核实"
            return None
        if not self.target:
            return "未找到输入框，已保留"
        if now - self.start > 1.6:
            return "焦点已改变，已保留"
        flags = Q.CGEventSourceFlagsState(Q.kCGEventSourceStateCombinedSessionState)
        if flags & (Q.kCGEventFlagMaskAlternate | Q.kCGEventFlagMaskCommand |
                    Q.kCGEventFlagMaskControl | Q.kCGEventFlagMaskShift):
            return None
        current = Target.capture()
        if not self.target.has_destination and self.target.accepts_editor(current):
            self.target = current
        if not self.target.matches(current):
            return None
        if self.target.panel:
            # A directed edit cannot fall through to the app behind a popover.
            # Never retry a failed/ambiguous edit with a synthetic Command-V.
            error, writable = AX.AXUIElementIsAttributeSettable(self.target.field, "AXSelectedText", None)
            if error or not writable:
                return "浮窗不支持直接输入，已保留"
            self._prepare()
            if not self.target.matches(Target.capture()):
                return None
            error = AX.AXUIElementSetAttributeValue(self.target.field, "AXSelectedText", self.text)
            if error:
                return "浮窗输入未确认，已保留"
            self.sent = time.monotonic()
            return None
        self.clipboard = TemporaryClipboard()
        if not self.clipboard.snapshot():
            return "剪贴板无法安全暂存，听写已保留"
        # Reading a deferred pasteboard item can block or cause a focus change.
        if not self.target.matches(Target.capture()):
            self.finish()
            return None
        # Clipboard providers can block. Inspect the current caret after the
        # snapshot and only in the target that was just revalidated.
        self._prepare()
        if not self.target.matches(Target.capture()):
            self.finish()
            return None
        if not self.clipboard.write(self.text):
            return "剪贴板已变化，听写已保留"
        if self.target.wechat_stamp is not None:
            # Paste may be disabled until the pasteboard contains text.
            command = wechat_paste_item(app_root(self.target.pid))
            if not command:
                return "微信未启用粘贴，已保留"
            if not self.target.matches(Target.capture()):
                return "微信焦点变化，已保留"
            if AX.AXUIElementPerformAction(command, "AXPress"):
                return "微信粘贴未确认，已保留"
            self.sent = time.monotonic()
            return None
        # Send directly to the captured process. Give rich-text editors one paste event.
        for pressed in (True, False):
            event = Q.CGEventCreateKeyboardEvent(None, 9, pressed)
            Q.CGEventSetFlags(event, Q.kCGEventFlagMaskCommand)
            Q.CGEventPostToPid(self.target.pid, event)
        self.sent = time.monotonic()
        return None
