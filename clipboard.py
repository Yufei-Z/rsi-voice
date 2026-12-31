"""Temporary pasteboard use. Never persist clipboard data or overwrite a later copy."""
import AppKit as A


class TemporaryClipboard:
    def __init__(self, board=None):
        self.board = board if board is not None else A.NSPasteboard.generalPasteboard()
        self.saved = []
        self.owned = None
        self.version = self.board.changeCount()

    def snapshot(self):
        items = self.board.pasteboardItems()
        if not items and self.board.types():
            return False
        total = 0
        for item in items or ():
            types = item.types()
            if not types or any("concealed" in t.lower() or "promise" in t.lower() for t in types):
                return False
            saved = A.NSPasteboardItem.alloc().init()
            for kind in types:
                data = item.dataForType_(kind)
                if data is None:
                    return False
                total += data.length()
                if total > 32*1024*1024 or not saved.setData_forType_(data, kind):
                    return False
            self.saved.append(saved)
        return self.board.changeCount() == self.version

    def write(self, text):
        item = A.NSPasteboardItem.alloc().init()
        if not item.setString_forType_(text, A.NSPasteboardTypeString):
            return False
        item.setString_forType_("", "org.nspasteboard.TransientType")
        if self.board.changeCount() != self.version:
            return False
        self.owned = self.board.clearContents()
        if not self.board.writeObjects_([item]):
            return False
        self.owned = self.board.changeCount()
        return True

    def restore(self):
        try:
            if self.owned is not None and self.board.changeCount() == self.owned:
                self.board.clearContents()
                if self.saved and not self.board.writeObjects_(self.saved):
                    raise RuntimeError("无法恢复剪贴板")
        finally:
            self.owned = None
            self.saved.clear()
