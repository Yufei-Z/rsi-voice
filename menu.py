"""Native status item for local dictation. The history window is optional."""
from datetime import datetime
from pathlib import Path
import logging

import AppKit as A
import objc
import ApplicationServices as AX
from Foundation import NSFileManager, NSObject, NSURL

from journal import AUDIO, cleanup_candidates, recordings
from feedback import pending_files, REPORTS
from inference import QASR
from refinement import installed

PRACTICE_PAGE = Path(__file__).resolve().parent / "docs" / "index.html"
STATE = Path.home() / "Library/Application Support/LocalDictation"
RETENTION = STATE / "limit-recordings"
KEEP_WARM = STATE / "keep-warm"
WHOLE_ONLY = STATE / "whole-only"
PREVIEW_ONCE = STATE / "preview-once"
PREVIEW_MODES = {
    "rolling": ("持续预览", "边说边更新预览，长录音可复用已经核对的片段。"),
    "probe": ("只预览一次", "有声音后试识别一次，确认麦克风有输入。停录后再识别整段。"),
    "whole": ("停录后识别", "录音时只显示音量和状态，停录后再识别整段。"),
}
NO_REPAIR = STATE / "no-repair"
NO_CONTEXT = STATE / "no-context"
NO_PARENTHESES = STATE / "no-parentheses"
KEEP_FILLERS = STATE / "keep-fillers"
KEEP_NUMERALS = STATE / "keep-numerals"
NO_FEEDBACK = STATE / "no-feedback"
NO_LEARNING = STATE / "no-learning"


def preview_policy():
    # Keep the existing whole-only preference across an upgrade.
    if WHOLE_ONLY.exists():
        return "whole"
    return "probe" if PREVIEW_ONCE.exists() else "rolling"


def save_preview_policy(mode):
    if mode not in PREVIEW_MODES:
        raise ValueError("Unknown preview mode")
    flags = {"whole": WHOLE_ONLY, "probe": PREVIEW_ONCE}
    if any(path.is_symlink() for path in flags.values()):
        raise ValueError("Unexpected link in settings")
    if mode in flags:
        flags[mode].touch(mode=0o600)
    for key, path in flags.items():
        if key != mode:
            path.unlink(missing_ok=True)


def open_practice(_sender):
    """Open the bundled, synthetic workbook without attaching any journal files."""
    open_local_page(PRACTICE_PAGE)


def open_local_page(page):
    if not page.is_file() or page.is_symlink():
        A.NSBeep()
        return
    url = NSURL.fileURLWithPath_(str(page))
    if not A.NSWorkspace.sharedWorkspace().openURL_(url):
        A.NSBeep()


def symbol(name):
    return A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, "听写")


class Banner(A.NSView):
    def drawRect_(self, rect):
        bounds = A.NSInsetRect(self.bounds(), 6, 3)
        path = A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bounds, 10, 10)
        rgb = A.NSColor.colorWithSRGBRed_green_blue_alpha_
        gradient = A.NSGradient.alloc().initWithStartingColor_endingColor_(rgb(.05,.13,.27,1),rgb(.06,.47,.52,1))
        gradient.drawInBezierPath_angle_(path, 15)


class MenuBar(NSObject):
    def applicationDidFinishLaunching_(self, notification):
        self.owner.show_window()
        self.item = A.NSStatusBar.systemStatusBar().statusItemWithLength_(A.NSVariableStatusItemLength)
        self.item.setAutosaveName_("LocalDictationWave")
        self.item.setBehavior_(0)
        self.item.setVisible_(True)
        self.item.button().setToolTip_("RSI 语音输入法  ·  ⌥⌘")
        self.menu = A.NSMenu.alloc().initWithTitle_("RSI 语音输入法")
        self.menu.setAutoenablesItems_(False)
        self.menu.setDelegate_(self)
        self.item.setMenu_(self.menu)
        self.make_menu()
        self.owner.status()
        self.timer = A.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            .04, self, "tick:", None, True)
        self.owner.maintain()

    def applicationWillTerminate_(self, notification):
        if getattr(self, "draft", None) is not None:
            self.draft.window.close()
        self.owner.watch.stop()
        self.owner.evaluator.interrupt()
        if self.owner.standby:
            self.owner.standby.close()
        if self.owner.stream:
            self.owner.stream.close()
        if self.owner.escape_key:
            self.owner.escape_key.enable(False)
        for paste in (self.owner.paste, self.owner.manual):
            if paste:
                paste.finish()

    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, visible):
        self.owner.show(None)
        return True

    def tick_(self, timer):
        try:
            self.owner.tick(None)
        except Exception:
            logging.exception("UI timer")

    def menuWillOpen_(self, menu):
        self.sync()

    def activate_(self, item):
        try:
            self.actions[item.tag()](item)
        except Exception:
            logging.exception("Menu action")

    @objc.python_method
    def make_menu(self):
        o = self.owner
        self.actions = []
        def add(label, icon=None, action=None, parent=None, key=""):
            item = A.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(label, "activate:" if action else None, key)
            if icon:
                item.setImage_(symbol(icon))
            if action:
                item.setTarget_(self)
                item.setTag_(len(self.actions))
                self.actions.append(action)
            (parent or self.menu).addItem_(item)
            return item

        def sep():
            self.menu.addItem_(A.NSMenuItem.separatorItem())

        def text(name, y, size, weight):
            v = A.NSTextField.labelWithString_(name)
            v.setFrame_(((23,y),(251,23)))
            v.setTextColor_(A.NSColor.whiteColor())
            v.setFont_(A.NSFont.systemFontOfSize_weight_(size,weight))
            banner.addSubview_(v)
            return v

        banner = Banner.alloc().initWithFrame_(((0,0),(292,78)))
        text("RSI 语音输入法",41,17,.5)
        self.detail = text("",13,12,.05)
        icon = A.NSImageView.alloc().initWithFrame_(((228,27),(35,31)))
        icon.setImage_(symbol("waveform"))
        icon.setContentTintColor_(A.NSColor.whiteColor())
        icon.setImageScaling_(A.NSImageScaleProportionallyUpOrDown)
        banner.addSubview_(icon)
        add("").setView_(banner)
        self.toggle = add("开始录音     ⌥⌘","mic",o.toggle)
        self.cancel = add("取消本次听写     Esc", "xmark.circle", o.cancel)
        shortcut = "     ⌃⌥⌘V" if o.repeat_key and o.repeat_key.registered else ""
        self.insert = add("插入上次听写"+shortcut, "text.cursor", o.insert_last)
        add("复制上次结果","doc.on.doc",o.copy)
        self.draft = self.preview_action = None
        if installed():
            self.preview_action = add("预览上次听写的整理稿…", "text.magnifyingglass", self.preview_draft)
            self.preview_action.setToolTip_("仅整理上次听写的文字。先对照改动，点复制后才会写入剪贴板。")
        self.correction = add("记录刚才的修改…","pencil.line",lambda _:o.revise(True))
        self.feedback = add("反馈与优化","chart.bar.xaxis")
        submenu = A.NSMenu.alloc().initWithTitle_("反馈与优化")
        submenu.setAutoenablesItems_(False)
        self.feedback.setSubmenu_(submenu)
        self.today = add("今天的修改…","list.bullet.rectangle",o.show_today,parent=submenu)
        self.today.setToolTip_("按修改时间查看自动捕捉到的片段和分类，无需手动登记。")
        self.review = add("复核修改…","square.and.pencil",o.review_pending,parent=submenu)
        self.audit = add("抽查易错录音…","ear",o.audit_recording,parent=submenu)
        self.audit.setToolTip_("优先回听相反操作、排版前后关键项不同或缺少断句的片段。")
        add("查看优化报告","chart.bar",o.report,parent=submenu)
        self.practice = add("停一拍 · 表达练习…", "headphones", open_practice, parent=submenu)
        self.practice.setToolTip_("打开本地合成示范。练习页不会自动读取你的日志，也不会打开麦克风。")
        add("输入法对测 · 30 题…", "waveform.and.magnifyingglass",
            lambda _:open_local_page(PRACTICE_PAGE.with_name("compare.html")), parent=submenu)
        comparison = REPORTS / "个人评测" / "输入法对比.html"
        if comparison.is_file() and not comparison.is_symlink():
            add("查看输入法对比…", "chart.bar.doc.horizontal",
                lambda _:open_local_page(comparison), parent=submenu)
        review = REPORTS / "个人评测" / "盲听标注.html"
        if review.is_file() and not review.is_symlink():
            add("个人盲听标注…", "headphones", lambda _:open_local_page(review), parent=submenu)
        self.replay = add("重新回放评测","play.circle",o.run_replay,parent=submenu)
        submenu.addItem_(A.NSMenuItem.separatorItem())
        self.auto_feedback = add("自动记录听写内的修改",action=lambda _:self.switch(NO_FEEDBACK),parent=submenu)
        self.auto_feedback.setToolTip_("只记录听写内的改动。可核对位置时记下插入方式和是否紧邻括号，不保存周围文字。")
        self.learning = add("使用验证过的热词和排版偏好",action=lambda _:self.switch(NO_LEARNING),parent=submenu)
        self.learning.setToolTip_("使用反复确认、后续验证通过的术语、大小写、中英间距和空白框短句末句号偏好。")
        add("录音与历史…","clock.arrow.circlepath",o.show,key="h")
        sep()
        self.models = []
        for index, (label, icon_name) in enumerate([("语音识别","waveform"),("文字排版","text.alignleft")]):
            row = add(label,icon_name)
            sub = A.NSMenu.alloc().initWithTitle_(label)
            sub.setAutoenablesItems_(False)
            row.setSubmenu_(sub)
            items = []
            for j, value in enumerate(o.options[index]):
                items.append(add(o.labels[value],action=lambda sender,i=index,k=j:o.choose(i,k),parent=sub))
            self.models.append((row,label,items))
        self.use_context = add("参考光标前后文（各 160 字）", action=lambda _:self.switch(NO_CONTEXT))
        self.use_context.setToolTip_("排版参考选区两侧。粘贴前再看右侧标点，避免重复。前后文仅供本次本地处理。")
        self.parentheses = add("补齐圆括号", action=lambda _:self.switch(NO_PARENTHESES))
        self.parentheses.setToolTip_("在圆括号里听写时省去末句号，末尾缺右括号就补齐。需要开启参考光标前后文。")
        self.use_digits = add("数字优先用 0–9", action=lambda _:self.switch(KEEP_NUMERALS))
        self.use_digits.setToolTip_("转换明确的编号、数值和百分比，保留前导零。取消勾选可保留识别器原来的写法。")
        self.clean_pauses = add("清理口头停顿和重复起头", action=lambda _:self.switch(KEEP_FILLERS))
        self.repair = add("纠正明确的改口", action=lambda _:self.switch(NO_REPAIR))
        self.repair.setToolTip_("智能断句和 Qwen 排版下生效。只删被明确替换的旧说法，或犹豫后重复的开头。保留含糊的否定，不回答问题。")
        self.words = add("编辑热词…","character.book.closed",lambda _:o.terms())
        self.preview_row = add("录音预览", "waveform")
        sub = A.NSMenu.alloc().initWithTitle_("录音预览")
        sub.setAutoenablesItems_(False)
        self.preview_row.setSubmenu_(sub)
        self.preview_items = {}
        for mode, (title, detail) in PREVIEW_MODES.items():
            choice = add(title, action=lambda _, m=mode: self.choose_preview(m), parent=sub)
            choice.setToolTip_(detail)
            self.preview_items[mode] = choice
        self.warm = add("模型常驻内存",action=lambda _: self.switch(KEEP_WARM))
        self.warm.setToolTip_("常驻时提前加载识别模型和已启用的改口模型，减少首次等待。关闭后空闲 5 分钟释放。")
        self.retention = add("录音保留 30 天，最多 1 GB",action=lambda _:self.switch(RETENTION))
        self.folder = add("打开录音文件夹", "folder", lambda _:A.NSWorkspace.sharedWorkspace().openFile_(str(AUDIO)))
        add("打开听写日志","doc.text",o.logs)
        self.access = add("允许自动输入…","lock",lambda _: A.NSWorkspace.sharedWorkspace().openURL_(
            NSURL.URLWithString_("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")))
        sep()
        self.quit = add("退出 RSI","power",lambda _: A.NSApp.terminate_(None), key="q")
        self.sync()

    @objc.python_method
    def choose_preview(self, mode):
        if not self.owner.stream:
            save_preview_policy(mode)
            self.sync()

    @objc.python_method
    def preview_draft(self, sender):
        if self.draft is None:
            from polish_preview import Preview
            self.draft = Preview.alloc().init().build(self.owner)
        self.draft.open()

    @objc.python_method
    def switch(self, path):
        if path.exists():
            path.unlink()
        else:
            path.touch(mode=0o600)
            if path == KEEP_WARM:
                from layout import AUTO, QWEN
                if self.owner.choices[0] == QASR:
                    self.owner.jobs.put("warm")
                if self.owner.choices[1] in (AUTO, QWEN):
                    self.owner.jobs.put("warm-repair")
            if path == RETENTION:
                self.owner.maintain()
            if path == NO_FEEDBACK:
                self.owner.watch.stop()
        self.sync()

    @objc.python_method
    def sync(self):
        o = self.owner
        self.toggle.setTitle_(("结束录音" if o.stream else "开始录音") + "      ⌥⌘")
        self.cancel.setHidden_(not (o.stream or o.cancel_target()))
        supports_preview = o.choices[0] == QASR
        mode = preview_policy() if supports_preview else "whole"
        self.preview_row.setTitle_("录音预览    " + PREVIEW_MODES[mode][0])
        self.preview_row.setEnabled_(bool(supports_preview and not o.stream))
        for key, choice in self.preview_items.items():
            choice.setState_(int(key == mode))
        context = not NO_CONTEXT.exists()
        self.use_context.setState_(int(context))
        self.parentheses.setEnabled_(context)
        self.parentheses.setState_(int(context and not NO_PARENTHESES.exists()))
        self.use_digits.setState_(int(not KEEP_NUMERALS.exists()))
        self.clean_pauses.setState_(int(not KEEP_FILLERS.exists()))
        from layout import AUTO, QWEN
        eligible = o.choices[1] in (AUTO, QWEN) and not KEEP_FILLERS.exists()
        self.repair.setEnabled_(eligible)
        self.repair.setState_(int(eligible and not NO_REPAIR.exists()))
        self.warm.setState_(int(KEEP_WARM.exists()))
        self.retention.setState_(int(RETENTION.exists()))
        self.access.setHidden_(bool(AX.AXIsProcessTrusted()))
        self.correction.setEnabled_(bool(o.last_delivery) and not (o.stream or o.pending))
        count = len(pending_files())
        self.feedback.setTitle_("反馈与优化" + (f"    自动记录 {count} 条" if count else ""))
        self.today.setEnabled_(not (o.stream or o.pending or o.manual))
        self.practice.setEnabled_(not (o.stream or o.pending or o.manual) and PRACTICE_PAGE.is_file())
        self.review.setTitle_(f"复核修改…    {count} 条")
        self.review.setToolTip_("优先回听疑似识别纠错，再看数字、否定等需要核实原意的修改。未确认的改稿不直接加入词表。")
        self.review.setEnabled_(bool(count and not (o.stream or o.pending or o.manual)))
        try:
            checks=len(o.audit_items())
        except OSError:
            checks=0
        self.audit.setTitle_(f"抽查易错录音…    {checks} 条")
        self.audit.setEnabled_(bool(checks and not (o.stream or o.pending or o.manual)))
        self.auto_feedback.setState_(int(not NO_FEEDBACK.exists()))
        self.learning.setState_(int(not NO_LEARNING.exists()))
        self.replay.setTitle_("重新回放评测" + ("    "+o.evaluator.message if o.evaluator.message else ""))
        self.replay.setEnabled_(not o.evaluator.proc)
        self.words.setEnabled_(not (o.stream or o.pending))
        self.quit.setEnabled_(not (o.stream or o.pending or o.manual))
        self.insert.setEnabled_(bool(o.last) and not (o.stream or o.pending or o.manual))
        if self.preview_action is not None:
            self.preview_action.setEnabled_(self.insert.isEnabled())
        for i, (row, name, items) in enumerate(self.models):
            value = o.choices[i]
            row.setTitle_(name+"    "+o.labels[value])
            for j,item in enumerate(items):
                item.setState_(int(o.options[i][j]==value))
        size = sum(p.stat().st_size for p in recordings())
        self.folder.setTitle_(f"打开录音文件夹    {size/1024**2:.1f} MB")

    @objc.python_method
    def update(self, detail):
        self.detail.setStringValue_(detail)
        name = "record.circle.fill" if self.owner.stream else ("ellipsis.circle" if self.owner.pending else "waveform")
        self.item.button().setImage_(symbol(name))
        self.item.button().setContentTintColor_(A.NSColor.systemRedColor() if self.owner.stream else None)


def maintain_audio():
    if not RETENTION.exists():
        return
    manager = NSFileManager.defaultManager()
    for path in cleanup_candidates(recordings(),datetime.now()):
        ok, _, error = manager.trashItemAtURL_resultingItemURL_error_(NSURL.fileURLWithPath_(str(path)),None,None)
        if not ok:
            logging.warning("Unable to move recording to Trash: %s",error)
