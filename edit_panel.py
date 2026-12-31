"""One-shot correction dialog. The user can review the entire saved string."""
import AppKit as A
from Foundation import NSObject
import subprocess
from revisions import checked_terms, set_terms, vocabulary, save_revision


def today_dialog(rows):
    alert = A.NSAlert.alloc().init()
    alert.setMessageText_("今天的修改")
    count = sum(len(lines) for _,lines in rows)
    if not rows:
        alert.setInformativeText_("今天暂无待复核的自动记录。在原输入框直接修改听写文字即可。")
    else:
        alert.setInformativeText_(
            f"{len(rows)} 条听写，{count} 处修改。按修改时间排列，仅展示尚未复核的片段。"
            "分类是初步判断，方括号标出发生变化的文字。")
        scroll = A.NSScrollView.alloc().initWithFrame_(((0,0),(548,360)))
        scroll.setHasVerticalScroller_(True)
        scroll.setBorderType_(A.NSBezelBorder)
        text = A.NSTextView.alloc().initWithFrame_(((0,0),(526,356)))
        text.setEditable_(False)
        text.setVerticallyResizable_(True)
        text.setHorizontallyResizable_(False)
        text.setMaxSize_((526,100000))
        text.setTextContainerInset_((10,10))
        text.setFont_(A.NSFont.systemFontOfSize_(14))
        text.setString_("\n\n".join(time+"\n"+"\n".join(lines) for time,lines in rows))
        scroll.setDocumentView_(text)
        alert.setAccessoryView_(scroll)
        text.scrollRangeToVisible_((0,0))
    alert.addButtonWithTitle_("关闭")
    return alert


class ReviewPlayback(NSObject):
    """Only play the selected recording, on demand, while the dialog is open."""
    player = None

    def toggle_(self, sender):
        if self.player and self.player.poll() is None:
            self.stop()
            return
        try:
            self.player = subprocess.Popen(["/usr/bin/afplay", str(self.path)],
                                           stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError:
            sender.setTitle_("无法播放")

    def stop(self):
        if self.player and self.player.poll() is None:
            self.player.terminate()
        self.player = None


def review(path=None, original="", suggestion=None, *, pending=False, reason=""):
    editing = path is not None
    alert = A.NSAlert.alloc().init()
    alert.setMessageText_("保存听写修订" if editing else "编辑热词")
    if editing:
        if suggestion and suggestion != original:
            info = "已提取刚才的修改。请只保留这段听写的正确内容。不会改动原输入框。"
        else:
            info = "请直接在下方修改这段原稿，保存后可用于本地评测。不会改动原输入框。"
    else:
        info = ("每行一个热词，保存后下次听写生效。清空可停用。\n"
                "可选写法为「标准写法 = 常见误写」。附近有其他热词时才纠正误写，引号内保留原文。")
    alert.setInformativeText_(info)
    if pending:
        alert.setMessageText_("复核听写修改")
        alert.setInformativeText_(f"{path.parent.name}  {path.stem[:2]}:{path.stem[2:4]}:{path.stem[4:6]}  ·  上方为原文，下方为修改稿。只保留当时实际说的话。")
    elif reason:
        alert.setMessageText_("抽查听写结果")
        alert.setInformativeText_(f"{path.parent.name}  {path.stem[:2]}:{path.stem[2:4]}:{path.stem[4:6]}  ·  {reason}。可修改后保存，或确认原稿正确。")
    alert.addButtonWithTitle_("确认保存" if pending else "保存")
    alert.addButtonWithTitle_("稍后" if pending else "取消")
    if pending:
        alert.addButtonWithTitle_("丢弃")
    elif editing:
        alert.addButtonWithTitle_("原稿正确")
    h = (364 if pending else 268) if editing else 322
    height = 166 if editing else 284
    view = A.NSView.alloc().initWithFrame_(((0,0),(400,h)))
    if pending:
        ref = A.NSScrollView.alloc().initWithFrame_(((0,274),(400,90)))
        ref.setHasVerticalScroller_(True)
        before = A.NSTextView.alloc().initWithFrame_(((0,0),(380,88)))
        before.setEditable_(False)
        before.setTextContainerInset_((5,4))
        before.setFont_(A.NSFont.systemFontOfSize_(13))
        before.setString_(original)
        ref.setDocumentView_(before)
        view.addSubview_(ref)
    scroll = A.NSScrollView.alloc().initWithFrame_(((0,102 if editing else h-height),(400,height)))
    scroll.setHasVerticalScroller_(True)
    scroll.setBorderType_(A.NSBezelBorder)
    editor = A.NSTextView.alloc().initWithFrame_(((0,0),(382,height-4)))
    editor.setRichText_(False)
    editor.setVerticallyResizable_(True)
    editor.setHorizontallyResizable_(False)
    editor.setMaxSize_((382, 100000))
    editor.setAutomaticSpellingCorrectionEnabled_(False)
    editor.setAutomaticQuoteSubstitutionEnabled_(False)
    editor.setFont_(A.NSFont.systemFontOfSize_(14))
    editor.setTextContainerInset_((5,5))
    editor.setAllowsUndo_(True)
    editor.setString_((suggestion or original) if editing else "\n".join(vocabulary()))
    editor.setSelectedRange_((0,0))
    scroll.setDocumentView_(editor)
    view.addSubview_(scroll)
    player = None
    if editing:
        style = A.NSButton.checkboxWithTitle_target_action_("仅改措辞，不用作识别标准答案",None,None)
        style.setFrame_(((0,69),(274,24)))
        view.addSubview_(style)
        if path.is_file() and not any(p.is_symlink() for p in (path,path.parent,path.parent.parent)):
            player = ReviewPlayback.alloc().init()
            player.path = path
            play = A.NSButton.buttonWithTitle_target_action_("播放 / 停止原音",player,"toggle:")
            play.setFrame_(((274,66),(126,29)))
            view.addSubview_(play)
        label = A.NSTextField.labelWithString_("可选 · 加入热词，用逗号分隔")
        label.setFrame_(((0,37),(400,20)))
        view.addSubview_(label)
        field = A.NSTextField.alloc().initWithFrame_(((0,5),(400,26)))
        field.setPlaceholderString_("只填需要提高识别率的名字或术语")
        view.addSubview_(field)
    else:
        tip = A.NSTextField.labelWithString_("最多 32 条，每条 32 字。只填标准写法时仅提示识别。")
        tip.setTextColor_(A.NSColor.secondaryLabelColor())
        tip.setFont_(A.NSFont.systemFontOfSize_(12))
        tip.setFrame_(((0,7),(400,22)))
        view.addSubview_(tip)
    alert.setAccessoryView_(view)
    alert.window().setInitialFirstResponder_(editor)
    A.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    while True:
        try:
            response = alert.runModal()
        finally:
            if player:
                player.stop()
        if pending and response == A.NSAlertThirdButtonReturn:
            return "已丢弃"
        if editing and not pending and response == A.NSAlertThirdButtonReturn:
            save_revision(path,original,original,kind="accepted")
            return "已确认原稿"
        if response != A.NSAlertFirstButtonReturn:
            return "已取消"
        try:
            if not editing:
                entries = checked_terms(editor.string())
                set_terms(entries)
                return f"已保存 {len(entries)} 条热词"
            entries = checked_terms(field.stringValue())
            if entries:
                entries = checked_terms("\n".join(vocabulary()+entries))
        except ValueError as exc:
            alert.setInformativeText_(str(exc))
            continue
        saved = save_revision(path, original, str(editor.string()),
                              kind="style" if style.state() else "correction",
                              source="reviewed" if pending else "manual")
        if entries:
            set_terms(entries)
            return "修订和热词已保存" if saved else "热词已更新"
        if saved:
            return "已记录措辞偏好" if style.state() else "已保存修订"
        return "没有修改，未保存"
