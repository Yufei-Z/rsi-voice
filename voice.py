from collections import deque
from dataclasses import dataclass, field
from concurrent.futures import Future
from datetime import datetime
import fcntl
import logging
import os
import sys
from pathlib import Path
import queue
import subprocess
import threading
import time
import wave

import AppKit as A
import ApplicationServices as AX
from Foundation import NSObject
import numpy as np
from opencc import OpenCC
from menu import MenuBar, preview_policy, KEEP_WARM, RETENTION, STATE, NO_CONTEXT, KEEP_FILLERS, maintain_audio
from menu import NO_REPAIR, NO_FEEDBACK, NO_LEARNING, KEEP_NUMERALS
from feedback import parenthesis_context, placement, journal_text, pending_files, read_pending, pending_path, prune_pending
from feedback_report import PAGE, prioritized, review_queue
from feedback_runner import Evaluator
from edit_watch import EditWatch
from learning import active_terms, apply_preferences, audit_reason, early_speech, risk_alert
from editor_context import snapshot, Surroundings
from microphone import Microphone

from delivery import Paste, Target, copy_text, attr, WECHAT_PASTE, recovery_anchor, recover_target
from streaming import Stream, Preview, decode
from revisions import Insertion, references, vocabulary
from hotwords import prompts, apply_aliases, echoes_prompt
from edit_panel import review, today_dialog
from edit_intent import today_edits
from hotkey import ModifierChord, InsertLastHotkey, EscapeHotkey
from inference import Engine, QASR, WHISPER, local_model, offline_environment
from journal import DIRECTORY, append_record, recent_audio, recent_results, save_audio
from layout import AUTO, MODELS, OFF, QWEN, REFINER, format_text

REOPEN = STATE / "show-window"
ASR = [QASR, WHISPER]
LABELS = {QASR: "Qwen3-ASR · 1.7B", WHISPER: "Whisper Turbo · Q4",
          AUTO: "智能断句 · 按需用 3.5", QWEN: "Qwen3.5 · 2B",
          OFF: "仅基础排版", REFINER: "Refiner · 限制改写"}
converter = OpenCC("t2s")


@dataclass(eq=False)
class Job:
    path: Path
    started: datetime
    target: Target | None
    asr: str
    formatter: str
    retry: bool = False
    live: Stream | None = None
    cancelled: bool = False
    context: Future | None = field(default=None, repr=False)
    mic_ready_ms: int | None = None
    warning: str = ""
    audit: bool = False
    stopped_at: float | None = None
    queued_at: float | None = None
    first_preview_ms: int | None = None
    record: dict = field(default_factory=dict, repr=False)
    refinement: str | None = None
    omit_empty_period: bool = False

    def save_result(self, text, paste=None, outcome=None):
        """Write once, after insertion, so the journal is also the edit baseline."""
        if not self.record:
            return True
        info, self.record = self.record, {}
        if self.retry:
            state = "retry"
        elif paste and paste.exact:
            state = "exact"
        elif outcome == "已输入":
            state = "observed"
        elif paste and paste.sent is not None:
            state = "unverified"
        else:
            state = "not_sent"
        elapsed = round(1000*(time.monotonic()-self.stopped_at)) if self.stopped_at else None
        if state == "exact" and not NO_FEEDBACK.exists() and not NO_CONTEXT.exists():
            location = placement(getattr(paste, "before", None), getattr(paste, "bounds", None))
            if location:
                info["placement"] = location
                info["parenthesis"] = parenthesis_context(paste.before, paste.bounds)
        if paste and paste.original != text and paste.original.startswith(text):
            # Retain only a generated suffix, never the editor's next character.
            suffix = paste.original[len(text):]
            if 0 < len(suffix) <= 8 and not suffix.strip("，、。；：！？.,:;!? "):
                info["standalone_end"] = suffix
        try:
            append_record(self.started, info.pop("duration"), info.pop("transcript"), text,
                          **info, delivery=state, stop_to_result_ms=elapsed,
                          first_preview_ms=self.first_preview_ms,
                          boundary_trimmed=bool(paste and paste.original != text))
            return True
        except OSError:
            logging.exception("Writing journal")
            return False


def live_vocabulary():
    return active_terms(vocabulary(),enabled=not NO_LEARNING.exists())


def recognize(path, name, engine, hotwords=None):
    hotwords = prompts(hotwords or [])
    if name == WHISPER:
        os.environ.update(offline_environment())
        model = local_model(Path.home() / ".cache/mlx-models/whisper-large-v3-turbo-q4")
        import mlx_whisper
        with wave.open(str(path)) as source:
            data = source.readframes(source.getnframes())
        samples = np.frombuffer(data, "<i2").astype(np.float32) / 32768
        raw = mlx_whisper.transcribe(samples, path_or_hf_repo=str(model), language="zh",
                                     initial_prompt=", ".join(hotwords) if hotwords else None,
                                     temperature=0., condition_on_previous_text=False)["text"]
        if echoes_prompt(raw, hotwords):
            return recognize(path, name, engine)
    else:
        raw = engine.request(model=name, audio=str(path), hotwords=hotwords)
    return converter.convert(raw.strip())


def warm_repairs(choices):
    return (choices[1] in (AUTO, QWEN) and not NO_REPAIR.exists()
            and not KEEP_FILLERS.exists())


def worker(jobs, events, idle_seconds=300):
    engine = Engine()
    while True:
        try:
            job = jobs.get(timeout=idle_seconds)
        except queue.Empty:
            if not KEEP_WARM.exists():
                if engine.process:
                    engine.close()
                    logging.info("Idle model released")
                if "mlx_whisper.transcribe" in sys.modules:
                    import mlx.core as mx
                    from mlx_whisper.transcribe import ModelHolder
                    ModelHolder.model = None
                    mx.clear_cache()
            continue
        if isinstance(job, Preview):
            session = job.session
            try:
                if not session.closed:
                    raw = decode(engine, session.model, job.pcm, session.terms)
                    events.put(("preview", (job, raw)))
                    if (getattr(session, "prepare_repair", False) and not session.closed
                            and jobs.empty() and raw):
                        from self_repair import propose
                        cut = propose(raw)
                        if cut and cut.kind == "correction":
                            session.prepare_repair = False
                            try:
                                engine.request(model=QWEN, warm=True)
                            except (OSError, TypeError, RuntimeError, ValueError):
                                logging.info("Repair model warm-up unavailable")
            except Exception:
                logging.exception("Preview failed")
                events.put(("preview", (job, None)))
            finally:
                jobs.task_done()
                del session, job
            continue
        if job == "warm-repair":
            try:
                if KEEP_WARM.exists() and not NO_REPAIR.exists() and not KEEP_FILLERS.exists():
                    engine.request(model=QWEN, warm=True)
            except (OSError, TypeError, RuntimeError, ValueError):
                logging.info("Repair model warm-up unavailable")
            finally:
                jobs.task_done()
            continue
        if job == "warm":
            try:
                if engine.process is None or engine.process.poll() is not None:
                    engine.request(model=QASR, warm=True)
                    logging.info("ASR ready")
            except Exception:
                logging.exception("Preload failed")
            finally:
                jobs.task_done()
            continue
        started = time.monotonic()
        try:
            if job.cancelled:
                continue
            events.put(("stage", (job, "识别中")))
            fallback = []
            with wave.open(str(job.path)) as source:
                duration = source.getnframes() / source.getframerate()
                near_start = early_speech(source.readframes(32000))
            terms = job.live.terms if job.live else live_vocabulary()
            partial = None
            engine.last_asr_hints = None
            if job.live and job.live.offset:
                try:
                    partial = job.live.finish(engine)
                except Exception:
                    logging.exception("Retrying whole recording after segment failure")
            try:
                transcript = (converter.convert(partial) if partial else
                              recognize(job.path, job.asr, engine, terms))
            except Exception:
                if job.asr == WHISPER:
                    raise
                logging.exception("ASR failure")
                engine.last_asr_hints = None
                fallback.append("改用 Whisper")
                transcript = recognize(job.path, WHISPER, engine, terms)
            if not transcript:
                raise ValueError("未识别到语音")
            recognized = time.monotonic()
            if job.cancelled:
                continue
            events.put(("stage", (job, "排版中")))
            source_text = transcript
            context = Surroundings()
            numbers = not KEEP_NUMERALS.exists()
            try:
                source_text = apply_aliases(transcript, terms)
                if job.context and job.context.done() and not NO_CONTEXT.exists():
                    context = job.context.result()
                if job.context:
                    logging.info("Editor context available=%s", bool(context))
                metrics = {}
                text = format_text(source_text, job.formatter, engine, context=context.before,
                                   following=context.after, numbers=numbers, cleanup=not KEEP_FILLERS.exists(),
                                   repair=not NO_REPAIR.exists(), audit=metrics)
                job.refinement = metrics.get("refinement")
            except Exception as exc:
                logging.warning("Formatting failure: %s", type(exc).__name__)
                fallback.append("已用基础排版")
                text = format_text(source_text, OFF, engine, numbers=numbers)
            finally:
                context = None
                job.context = None
            if job.cancelled:
                continue
            if job.formatter != OFF and not NO_LEARNING.exists():
                style = {}
                text = apply_preferences(text, options=style)
                job.omit_empty_period = style.get("omit_empty_period", False)
            finished = time.monotonic()
            job.warning = risk_alert(text, near_start)
            job.audit = bool(audit_reason(transcript,text,near_start))
            job.record = dict(duration=duration, transcript=transcript, audio=str(job.path.relative_to(DIRECTORY)),
                              asr=job.asr, formatter=job.formatter, retry=job.retry, fallback=fallback,
                              final_decode_hints=engine.last_asr_hints,
                              early_speech=near_start, mic_ready_ms=job.mic_ready_ms,
                              direction_check=bool(job.warning),
                              vocabulary_size=len(terms), reused_segments=job.live.segments if partial else 0,
                              numbers=numbers, queue_ms=round((started-job.queued_at)*1000) if job.queued_at else None,
                              asr_seconds=round(recognized-started, 2), format_seconds=round(finished-recognized, 2))
            if job.refinement:
                if job.formatter in (AUTO, QWEN):
                    job.record["repair_decision"] = job.refinement
                else:
                    job.record["refinement"] = job.refinement
                if job.refinement == "unavailable":
                    fallback.append("改口模型不可用，已保留原稿")
            job.live = None  # release audio buffers before the worker idles
            events.put(("result", (job, text, " · ".join(fallback))))
        except Exception as error:
            job.live = None
            logging.exception("Transcription failed")
            events.put(("error", (job, str(error)[:90])))
        finally:
            job.context = None
            job.live = None
            jobs.task_done()


class Controls(NSObject):
    def toggle_(self, sender):
        self.owner.toggle(None)

    def copy_(self, sender):
        self.owner.copy(None)

    def retry_(self, sender):
        self.owner.retry(None)

    def play_(self, sender):
        self.owner.play(None)

    def select_(self, sender):
        self.owner.update_preview()

    def revise_(self, sender):
        self.owner.revise(False)

    def words_(self, sender):
        self.owner.terms()

    def settings_(self, sender):
        self.owner.settings()


class Voice:
    options = [ASR, MODELS]
    labels = LABELS
    first_preview_ms = None
    def __init__(self):
        self.bar = MenuBar.alloc().init()
        self.bar.owner = self
        self.next_cleanup = 0
        self.events = queue.Queue()
        self.jobs = queue.Queue()
        self.deliveries = deque()
        self.pending = 0
        self.active_jobs = []
        self.escape_key = None
        self.cancel_until = 0
        self.check_reopen_at = 0
        self.stage = ""
        self.stream = None
        self.standby = None
        self.watch = EditWatch()
        self.last_reviewed = None
        self.last_audited = None
        self.evaluator = Evaluator()
        self.warning = ""
        self.last = ""
        self.window = None
        self.chord = ModifierChord()
        self.repeat_key = None
        self.manual = None
        self.notice = "按下 ⌥⌘ 后松开开始，再按一次结束"
        self.paste = None
        self.noted = False
        self.last_delivery = None
        self.insertion = None
        self.saved = recent_audio()
        self.results = recent_results(self.saved)
        self.last_path = next((p for p in self.saved if p in self.results),None)
        self.last = self.results.get(self.last_path,"")
        self.repeat_text = self.last
        self.recording_target = None
        self.live = None
        self.anchor = None
        self.focus_ok = False
        self.next_focus_check = 0
        self.show_at = None
        self.history_origin = None
        self.started_in_history = False
        self.feedback_until = 0
        self.settings_path = STATE / "choices.txt"
        self.choices = [QASR, AUTO]
        if self.settings_path.exists():
            choices = self.settings_path.read_text().splitlines()
            if len(choices) == 2 and choices[0] in ASR and choices[1] in MODELS:
                self.choices = choices
        if self.choices[0] == QASR:
            self.jobs.put("warm")
        if KEEP_WARM.exists() and warm_repairs(self.choices):
            self.jobs.put("warm-repair")
        threading.Thread(target=worker, args=(self.jobs, self.events), daemon=True).start()

    def run(self):
        app = A.NSApplication.sharedApplication()
        app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
        try:
            self.repeat_key = InsertLastHotkey()
            self.escape_key = EscapeHotkey()
        except Exception:
            logging.exception("Register insert shortcut")
        logging.info("Insert shortcut registered=%s", bool(self.repeat_key and self.repeat_key.registered))
        app.setDelegate_(self.bar)
        app.run()

    def maintain(self):
        self.next_cleanup = time.monotonic()+3600
        try:
            prune_pending()
        except OSError:
            logging.warning("Pending feedback cleanup failed")
        if RETENTION.exists() and not self.pending and self.stream is None:
            try:
                maintain_audio()
                self.refresh()
            except Exception:
                logging.exception("Audio retention")

    def choose(self, index, option):
        (self.source, self.layout)[index].selectItemAtIndex_(option)
        self.settings()

    def settings(self):
        self.choices = [ASR[self.source.indexOfSelectedItem()], MODELS[self.layout.indexOfSelectedItem()]]
        self.settings_path.write_text("\n".join(self.choices))

    def label_at(self, title, x, y, w, h=22):
        view = A.NSTextField.wrappingLabelWithString_(title)
        view.setFrame_(((x, y), (w, h)))
        self.window.contentView().addSubview_(view)
        return view

    def button_at(self, title, action, x, y, w):
        button = A.NSButton.buttonWithTitle_target_action_(title, self.controls, action)
        button.setFrame_(((x, y), (w, 34)))
        self.window.contentView().addSubview_(button)
        return button

    def popup(self, items, action, x, y, w):
        popup = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((x, y), (w, 28)), False)
        popup.addItemsWithTitles_(items)
        popup.setTarget_(self.controls)
        popup.setAction_(action)
        self.window.contentView().addSubview_(popup)
        return popup

    def show_window(self):
        style = A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskMiniaturizable | A.NSWindowStyleMaskClosable
        self.window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (476, 432)), style, A.NSBackingStoreBuffered, False)
        self.window.setTitle_("RSI 语音输入法")
        self.window.setAppearance_(A.NSAppearance.appearanceNamed_(A.NSAppearanceNameDarkAqua))
        self.window.setBackgroundColor_(A.NSColor.colorWithSRGBRed_green_blue_alpha_(.095, .105, .135, 1))
        self.window.setTitlebarAppearsTransparent_(True)
        self.window.setReleasedWhenClosed_(False)
        self.window.setHidesOnDeactivate_(False)
        self.window.setCollectionBehavior_(A.NSWindowCollectionBehaviorMoveToActiveSpace |
                                            A.NSWindowCollectionBehaviorFullScreenAuxiliary)
        self.window.center()
        self.controls = Controls.alloc().init()
        self.controls.owner = self
        self.accent = A.NSColor.colorWithSRGBRed_green_blue_alpha_(.36, .86, .76, 1)
        heading = self.label_at("RSI", 22, 384, 90, 32)
        heading.setFont_(A.NSFont.boldSystemFontOfSize_(23))
        self.meter = self.label_at("⌥  ⌘", 104, 385, 184, 25)
        self.meter.setTextColor_(self.accent)
        self.meter.setFont_(A.NSFont.monospacedSystemFontOfSize_weight_(15, .35))
        self.button = self.button_at("开始录音", "toggle:", 322, 379, 137)
        self.button.setBezelColor_(A.NSColor.systemTealColor())
        self.label = self.label_at("", 23, 341, 428, 31)
        self.label.setTextColor_(A.NSColor.secondaryLabelColor())
        self.label_at("语音识别", 22, 309, 150)
        self.label_at("文字排版", 246, 309, 190)
        self.source = self.popup([LABELS[m] for m in ASR], "settings:", 18, 278, 214)
        self.layout = self.popup([LABELS[m] for m in MODELS], "settings:", 242, 278, 214)
        self.source.selectItemWithTitle_(LABELS[self.choices[0]])
        self.layout.selectItemWithTitle_(LABELS[self.choices[1]])
        self.label_at("最近录音", 22, 234, 100)
        self.word_button = self.button_at("编辑热词…", "words:", 332, 230, 126)
        self.history = self.popup([], "select:", 18, 199, 272)
        self.button_at("播放", "play:", 297, 197, 74)
        self.button_at("重试", "retry:", 373, 197, 87)
        scroll = A.NSScrollView.alloc().initWithFrame_(((22, 54), (430, 130)))
        scroll.setHasVerticalScroller_(True)
        self.preview = A.NSTextView.alloc().initWithFrame_(((0, 0), (416, 130)))
        scroll.setWantsLayer_(True)
        scroll.layer().setCornerRadius_(10)
        self.preview.setBackgroundColor_(A.NSColor.colorWithSRGBRed_green_blue_alpha_(.155, .17, .21, 1))
        self.preview.setEditable_(False)
        self.preview.setSelectable_(True)
        self.preview.setTextContainerInset_((7, 6))
        self.preview.setFont_(A.NSFont.systemFontOfSize_(14))
        scroll.setDocumentView_(self.preview)
        self.window.contentView().addSubview_(scroll)
        self.button_at("复制完整结果", "copy:", 311, 12, 149)
        self.button_at("修订…", "revise:", 14, 12, 85)
        self.label_at("重试结果仅在此显示", 106, 17, 192)
        self.refresh()
        self.note = A.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (324, 60)), A.NSWindowStyleMaskNonactivatingPanel, A.NSBackingStoreBuffered, False)
        self.note.setHidesOnDeactivate_(False)
        self.note.setOpaque_(False)
        self.note.setBackgroundColor_(A.NSColor.clearColor())
        self.note.setIgnoresMouseEvents_(True)
        self.note.setLevel_(A.NSStatusWindowLevel)
        self.note.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces | A.NSWindowCollectionBehaviorFullScreenAuxiliary)
        view = self.note.contentView()
        view.setWantsLayer_(True)
        view.layer().setCornerRadius_(13)
        view.layer().setBackgroundColor_(A.NSColor.colorWithWhite_alpha_(0.09, .86).CGColor())
        self.glyph = A.NSTextField.labelWithString_("♫")
        self.glyph.setFrame_(((12, 32), (300, 20)))
        self.glyph.setFont_(A.NSFont.systemFontOfSize_weight_(12, .35))
        self.glyph.setTextColor_(A.NSColor.whiteColor())
        view.addSubview_(self.glyph)
        self.subtitle = A.NSTextField.labelWithString_("")
        self.subtitle.setFrame_(((12, 7), (300, 22)))
        self.subtitle.setFont_(A.NSFont.systemFontOfSize_(15))
        self.subtitle.setTextColor_(A.NSColor.whiteColor())
        self.subtitle.setLineBreakMode_(A.NSLineBreakByTruncatingHead)
        view.addSubview_(self.subtitle)
        if not AX.AXIsProcessTrusted():
            AX.AXIsProcessTrustedWithOptions({AX.kAXTrustedCheckOptionPrompt: True})
            self.notice = "请在辅助功能中授权。当前可复制结果。"

    def show(self, _):
        # Wait until menu tracking finishes and macOS has restored the previous app.
        self.show_at = time.monotonic() + .10

    def present_history(self):
        self.show_at = None
        app = A.NSApplication.sharedApplication()
        if not app.isActive():
            self.history_origin = Target.capture()
        app.activateIgnoringOtherApps_(True)
        if self.window.isMiniaturized():
            self.window.deminiaturize_(None)
        if not self.window.isVisible() or not self.window.screen():
            self.window.center()
        self.window.makeKeyAndOrderFront_(None)
        self.window.orderFrontRegardless()

    def failed_delivery(self):
        # Leave the editor focused so the user can press the insert shortcut.
        self.feedback_until = time.monotonic() + 2.6

    def refresh(self):
        self.saved = recent_audio()
        self.results = {k: v for k, v in self.results.items() if k in self.saved}
        self.history.removeAllItems()
        self.history.addItemsWithTitles_([p.parent.name + "  " + datetime.strptime(p.stem, "%H%M%S-%f").strftime("%H:%M:%S.%f")[:12]
                                          for p in self.saved])
        self.update_preview()

    def selected(self):
        index = self.history.indexOfSelectedItem()
        return self.saved[index] if 0 <= index < len(self.saved) else None

    def update_preview(self):
        path = self.selected()
        self.preview.setString_(self.results.get(path, "可播放或重新识别" if path else "录音结束后，文字会显示在这里。"))
        self.preview.scrollRangeToVisible_((0, 0))

    def revise(self, latest):
        if self.stream or self.pending:
            return
        suggestion = None
        if latest and self.last_delivery:
            path, original = self.last_delivery
            anchor = self.insertion
            if anchor:
                current = Target.capture()
                if anchor.target.matches(current):
                    suggestion = anchor.extract(current, attr(current.field, "Value"))
        else:
            path = self.selected()
            original = self.results.get(path, "")
        if not original:
            self.notice = "这条录音暂无结果"
        else:
            try:
                self.watch.stop()
                self.notice = review(path, original, suggestion)
                self.after_review(path)
            except OSError:
                logging.exception("Saving revision")
                self.notice = "保存修订失败"
        self.status()

    def terms(self):
        try:
            self.notice = review()
            if self.notice.startswith("已保存"):
                self.evaluator.request()
        except OSError:
            logging.exception("Saving vocabulary")
            self.notice = "保存词表失败"
        self.status()

    def after_review(self, path):
        if self.notice.startswith(("已保存修订","修订和热词","已记录措辞偏好","已确认原稿","已丢弃")):
            pending_path(str(path.relative_to(DIRECTORY))).unlink(missing_ok=True)
            self.evaluator.request(1 if self.notice=="已丢弃" else 2)
        elif self.notice=="热词已更新":
            self.evaluator.request()

    def show_today(self, _):
        if self.stream or self.pending or self.manual:
            return
        self.watch.stop()
        dialog = today_dialog(today_edits())
        A.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        dialog.runModal()

    def review_pending(self, _):
        if self.stream or self.pending:
            return
        self.watch.stop()
        for item in self.cycle_items(prioritized(pending_files()),self.last_reviewed):
            try:
                path, original, edited = read_pending(item)
                self.notice = review(path,original,edited,pending=True)
                self.last_reviewed = item
                self.after_review(path)
                break
            except (OSError,ValueError,TypeError,KeyError):
                self.notice = "暂时无法读取修改记录"
        self.status()

    @staticmethod
    def cycle_items(items, previous):
        if previous in items:
            idx=items.index(previous)+1
            return items[idx:]+items[:idx]
        return items

    def audit_items(self):
        reviewed=references(include_style=True)
        items=[]
        for audio,reason in review_queue():
            path=DIRECTORY/audio
            if (path not in reviewed and not pending_path(audio).exists() and path.is_file()
                    and not any(p.is_symlink() for p in (path,path.parent,path.parent.parent))):
                items.append((audio,reason))
        return items

    def audit_recording(self, _):
        if self.stream or self.pending or self.manual:
            return
        self.watch.stop()
        for audio,reason in self.cycle_items(self.audit_items(), self.last_audited):
            try:
                path=DIRECTORY/audio
                self.notice=review(path,journal_text(audio),reason=reason)
                self.last_audited=(audio,reason)
                self.after_review(path)
                break
            except (OSError,ValueError):
                self.notice="暂时无法读取原录音"
        self.status()

    def report(self, _):
        if PAGE.is_file():
            A.NSWorkspace.sharedWorkspace().openFile_(str(PAGE))
        else:
            self.run_replay(None)

    def run_replay(self, _):
        self.evaluator.request(3)
        self.notice = "已安排本地回放，录音优先"
        self.status()

    def logs(self, _):
        A.NSWorkspace.sharedWorkspace().openFile_(str(DIRECTORY))

    def copy(self, sender):
        text = self.last if sender is not None else self.results.get(self.selected(), "")
        if text:
            copy_text(text)
            self.notice = "已复制"
        else:
            self.notice = "这条录音暂无结果，可点重试"
        self.status()

    def insert_last(self, _=None):
        if self.manual or self.pending or self.stream or not self.last:
            return
        self.manual = Paste(Target.capture(allow_web_context=True), self.repeat_text or self.last,
                            smart_end=not NO_CONTEXT.exists())
        self.manual_path = self.last_path

    def track_insertion(self, path, paste):
        self.insertion = None
        if path is None:
            return
        self.last_delivery = (path,paste.text)
        try:
            self.insertion = Insertion.capture(path,paste.target,paste.text,paste.before,paste.after,
                                               bounds=paste.bounds)
            if not NO_FEEDBACK.exists():
                self.watch.start(self.insertion,paste.before,paste.after)
        except Exception as exc:
            logging.warning("Skipping edit feedback: %s",type(exc).__name__)
            self.watch.stop()

    def recover(self):
        try:
            result = self.manual.poll()
        except Exception:
            logging.exception("Manual insertion failed")
            result = "输入失败，听写已保留"
        if result:
            if result=="已输入":
                self.track_insertion(self.manual_path,self.manual)
            self.manual = None
            self.notice = result
            if result not in ("已输入", WECHAT_PASTE):
                self.failed_delivery()
            self.status()

    def play(self, _):
        path = self.selected()
        if path and not self.stream:
            subprocess.Popen(["/usr/bin/afplay", str(path)])

    def submit(self, job):
        if not self.pending:
            self.stage = "识别中"
        self.active_jobs.append(job)
        self.pending += 1
        job.queued_at = time.monotonic()
        self.jobs.put(job)
        self.status()

    def retry(self, sender):
        path = self.saved[0] if sender is not None and self.saved else self.selected()
        if path:
            stamp = datetime.strptime(path.parent.name + path.stem, "%Y-%m-%d%H%M%S-%f").astimezone()
            self.submit(Job(path, stamp, None, *self.choices, retry=True))

    def cancel_target(self):
        for job in reversed(self.active_jobs):
            if self.paste and self.paste.sent is not None and self.deliveries[0][0] is job:
                continue
            return job
        return None

    def sync_escape(self):
        if self.escape_key:
            self.escape_key.enable(bool(self.stream or self.cancel_target()))

    def complete(self, job):
        self.active_jobs.remove(job)
        self.pending -= 1

    def cancel(self, _=None):
        # Cancel only the newest outstanding dictation. Do not touch a paste
        # already dispatched or a previous job when a new recording is open.
        if self.stream:
            stream, self.stream = self.stream, None
            self.live.closed = True
            self.live = self.recording_target = None
            stream.close()
            self.notice = "录音已取消，未保存"
        else:
            job = self.cancel_target()
            if not job:
                return
            job.cancelled = True
            if self.paste and self.deliveries[0][0] is job:
                self.paste.finish()
                self.paste = None
            self.deliveries = deque(item for item in self.deliveries if item[0] is not job)
            self.complete(job)
            self.notice = "已取消输入，录音可重试"
        self.chord.armed = False
        self.chord.cancelled = True
        self.feedback_until = 0
        self.cancel_until = time.monotonic() + .9
        logging.info("Cancelled, pending=%d", self.pending)
        self.status()

    def status(self):
        self.sync_escape()
        self.word_button.setTitle_(f"编辑热词 · {len(vocabulary())}")
        self.word_button.setEnabled_(not (self.stream or self.pending))
        self.button.setTitle_("结束录音" if self.stream else "开始录音")
        detail = self.notice
        if self.pending:
            detail = f"{self.stage or '等待处理'} · 剩余 {self.pending} 条"
        if self.stream:
            detail = "正在录音 · ⌥⌘ 结束 · Esc 取消" + (f" · 排队 {self.pending}" if self.pending else "")
        self.label.setStringValue_(detail)
        if not self.stream:
            self.meter.setStringValue_("⌥  ⌘")
        self.bar.update(detail)

    def drain_audio(self):
        data = self.stream.drain()
        if data:
            if not self.live.pcm:
                logging.info("Microphone ready in %.3fs", self.stream.first_input-self.stream.started)
            samples = np.frombuffer(data, "<i2").astype(np.int32)
            self.level = min(7, int(np.max(np.abs(samples))*35/32768))
            self.live.append_pcm(data)

    def check_focus(self):
        if self.started_in_history and self.window.isKeyWindow():
            return
        current = Target.capture()
        old = self.recording_target
        if self.started_in_history:
            self.recording_target = current
        elif old is None:
            self.recording_target = recover_target(self.anchor, current)
        elif not old.has_destination and old.accepts_editor(current):
            self.recording_target = current
        target = self.recording_target
        ok = bool(target and (target.matches(current) or target.accepts_editor(current)))
        if ok != self.focus_ok:
            logging.info("Focus ready=%s pid=%s role=%s source=%s", ok, current.pid if current else None,
                         current.role if current else None, current.focus_source if current else None)
        self.focus_ok = ok

    def toggle(self, _, *, interrupted=None):
        try:
            if self.stream is None:
                self.cancel_until = self.feedback_until = 0
                self.warning = ""
                self.evaluator.interrupt()
                self.stream, self.standby = self.standby, None
                if self.stream:
                    try:
                        self.stream.begin()
                    except OSError:
                        self.stream.close()
                        self.stream = None
                if not self.stream:
                    self.stream = Microphone()
                self.started = datetime.now().astimezone()
                # Keep the record/stop button available throughout recording.
                self.started_in_history = self.window.isKeyWindow()
                self.anchor = None if self.started_in_history else recovery_anchor()
                self.record_choices = tuple(self.choices)
                self.level = 0
                mode = preview_policy() if self.record_choices[0] == QASR else "whole"
                self.live = Stream(16000, self.record_choices[0], live_vocabulary(), mode=mode)
                self.live.prepare_repair = warm_repairs(self.record_choices)
                self.use_preview = mode != "whole"
                self.sync_escape()
                self.started_clock = time.monotonic()
                self.first_preview = False
                self.first_preview_ms = None
                if self.live.model == QASR:
                    self.jobs.put("warm")
                self.recording_target = (self.history_origin if self.started_in_history
                                         else Target.capture(allow_web_context=True))
                self.next_focus_check = time.monotonic() + .12
                target = self.recording_target
                self.focus_ok = bool(target and target.has_destination)
                logging.info("Recording focus pid=%s role=%s trusted=%s anchor=%s source=%s",
                             target.pid if target else None, target.role if target else None,
                             AX.AXIsProcessTrusted(), self.anchor, target.focus_source if target else None)
            else:
                stopped_at = time.monotonic()
                ready = self.stream.first_input
                mic_ready_ms = round((ready-self.stream.started)*1000) if ready else None
                self.stream.close()
                self.drain_audio()
                self.stream = None
                self.live.closed = True
                if not interrupted and not self.started_in_history and not self.recording_target:
                    self.check_focus()
                target = self.recording_target
                if interrupted:
                    self.recording_target = None
                    logging.warning("Microphone interrupted: %s", interrupted)
                elif self.started_in_history:
                    if not self.window.isKeyWindow():
                        self.recording_target = Target.capture()
                    elif target:
                        previous = A.NSRunningApplication.runningApplicationWithProcessIdentifier_(target.pid)
                        if previous:
                            previous.activateWithOptions_(A.NSApplicationActivateIgnoringOtherApps)
                elif target and (target.document or target.field is None):
                    self.recording_target = target.at_stop(Target.capture())
                data = self.live.pcm
                if interrupted and data:
                    path = save_audio(self.started, data)
                    self.refresh()
                    self.notice = interrupted + "，已保留录音，可重试"
                    self.cancel_until = time.monotonic()+3.
                elif len(data) < 8000 or max(self.live.levels, default=0) < 24:
                    self.notice = interrupted or "未检测到语音"
                    if interrupted:
                        self.cancel_until = time.monotonic()+3.
                    logging.info("No speech, samples=%d", len(data)//2)
                else:
                    path = save_audio(self.started, data)
                    logging.info("Stopped %.2fs, target=%s, segments=%d", len(data)/32000,
                                 self.recording_target.role if self.recording_target else None,
                                 self.live.segments)
                    self.refresh()
                    if RETENTION.exists():
                        self.next_cleanup = 0
                    job = Job(path, self.started, self.recording_target, *self.record_choices,
                              live=self.live, mic_ready_ms=mic_ready_ms, stopped_at=stopped_at,
                              first_preview_ms=self.first_preview_ms)
                    if job.formatter != OFF and not NO_CONTEXT.exists():
                        job.context = snapshot(job.target, both=True)
                    self.submit(job)
                self.live = None
        except Exception as exc:
            logging.exception("Audio I/O")
            if self.stream:
                self.stream.close()
                self.stream = None
            self.notice = str(exc)[:80]
            self.show(None)
        self.status()

    def process_events(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == "preview":
                part, raw = value
                if part.session is self.live and self.stream:
                    self.live.accept(part, raw)
                    self.live.error = raw is None
                    if raw and not self.first_preview:
                        self.first_preview_ms = round((time.monotonic()-self.started_clock)*1000)
                        logging.info("First preview %.2fs", time.monotonic()-self.started_clock)
                        self.first_preview = True
                continue
            job = value[0]
            if job.cancelled:
                continue
            if kind == "stage":
                self.stage = value[1]
            elif kind == "error":
                self.complete(job)
                self.notice = "转写失败，可重试 · " + value[1]
                self.show(None)
            else:
                job, text, fallback = value
                self.results[job.path] = text
                self.update_preview()
                if job.retry:
                    if not job.save_result(text):
                        fallback += " 日志未写入"
                    self.last = text
                    self.repeat_text = text
                    self.last_path = job.path
                    self.complete(job)
                    self.notice = "重试完成 " + fallback
                else:
                    self.deliveries.append((job, text, fallback))
            self.status()
        if self.deliveries:
            job, text, fallback = self.deliveries[0]
            if self.paste is None:
                self.stage = "正在输入"
                self.paste = Paste(job.target, text, smart_end=not NO_CONTEXT.exists(),
                                   omit_empty_period=job.omit_empty_period and not NO_LEARNING.exists())
            try:
                result = self.paste.poll()
                if self.paste.sent is not None:
                    self.sync_escape()
            except Exception:
                logging.exception("Paste failed")
                result = "自动输入失败"
            if result:
                self.deliveries.popleft()
                self.repeat_text = text
                self.last = self.paste.text if self.paste.sent is not None else text
                if not job.save_result(self.last, self.paste, result):
                    fallback += " 日志未写入"
                if self.last != text:
                    self.results[job.path] = self.last
                    self.update_preview()
                if job.audit:
                    self.evaluator.request(1)
                self.last_path = job.path
                self.track_insertion(job.path,self.paste)
                self.paste = None
                self.complete(job)
                self.notice = result + " " + fallback
                logging.info("Delivery %s, target %s", result, job.target.pid if job.target else None)
                if result not in ("已输入", WECHAT_PASTE):
                    self.failed_delivery()
                if result == "已输入" and job.warning:
                    self.warning = job.warning
                    self.feedback_until = time.monotonic()+3.
                    self.notice = "请核对首词 · " + job.warning
                self.status()

    def tick(self, _):
        now = time.monotonic()
        if self.escape_key and self.escape_key.requested:
            self.escape_key.requested = False
            self.cancel()
        if self.show_at is not None and now >= self.show_at:
            self.present_history()
        if self.stream:
            self.drain_audio()
            problem = self.stream.problem(now)
            if problem:
                self.toggle(None, interrupted=problem)
                return
            if self.use_preview and not self.pending:
                part = self.live.next_preview()
                if part:
                    self.jobs.put(part)
            if now >= self.next_focus_check:
                self.next_focus_check = now + (.55 if self.focus_ok else .28)
                self.check_focus()
        if time.monotonic() >= self.next_cleanup and not self.pending and not self.stream:
            self.maintain()
        if time.monotonic() >= self.check_reopen_at:
            self.check_reopen_at = time.monotonic() + 0.4
            if REOPEN.exists():
                REOPEN.unlink(missing_ok=True)
                self.show(None)
        if self.repeat_key and self.repeat_key.requested:
            self.repeat_key.requested = False
            self.chord.cancelled = True
            self.chord.armed = False
            self.insert_last()
        if self.chord.released():
            self.toggle(None)
        if self.chord.armed and not self.stream and self.standby is None:
            try:
                self.standby = Microphone(standby=True)
            except OSError:
                logging.warning("Microphone preparation skipped")
        elif self.standby and not self.chord.armed:
            self.standby.close()
            self.standby = None
        try:
            if self.watch.session and self.watch.tick(now):
                self.evaluator.request(1)
            self.evaluator.tick(now, bool(self.stream or self.pending or self.manual or self.standby))
        except OSError as exc:
            # A failed report must never stall pastes or microphone handling.
            self.evaluator.level = 0
            self.evaluator.message = "评测失败"
            logging.warning("Feedback task failed: %s", type(exc).__name__)
        if self.manual:
            self.recover()
        elif self.pending or not self.events.empty():
            self.process_events()
        if self.stream or self.pending or now < max(self.feedback_until,self.cancel_until):
            pos = A.NSEvent.mouseLocation()
            for screen in A.NSScreen.screens():
                if A.NSPointInRect(pos, screen.frame()):
                    frame = screen.visibleFrame()
                    x = min(pos.x+14, A.NSMaxX(frame)-332)
                    y = pos.y-74 if pos.y-74 >= A.NSMinY(frame) else pos.y+14
                    self.note.setFrameOrigin_((max(x, A.NSMinX(frame)), y))
                    break
            ok = True
            if self.stream:
                duration = int(now-self.started_clock)
                timer = f"{duration//60:02d}:{duration%60:02d}"
                wave = "♫  ▂" + "▁▂▃▄▅▆▇█"[self.level] + "▂"
                self.meter.setStringValue_(timer + "  " + wave)
                ok = self.focus_ok
                if not ok:
                    focus = "未锁定 · 请点原窗口输入框"
                elif self.recording_target.wechat_stamp is not None:
                    focus = "微信窗口 · 无法核对输入框"
                else:
                    focus = "已找到输入框"
                caption = f"{wave}   {timer}   {focus}"
                if self.escape_key and self.escape_key.registered:
                    caption += "   Esc 取消"
                live = self.live
                line = live.preview_text[-80:]
                if self.stream.last_input is None:
                    line = "正在连接麦克风…"
                elif live.error:
                    line = "预览失败，结束后重新识别"
                elif live.model != QASR:
                    line = "Whisper · 结束后识别"
                elif not self.use_preview:
                    line = "整段识别 · 结束后出字"
                elif self.pending:
                    line = "正在处理上一条，录音继续中"
                elif live.mode == "probe" and live.probed and not live.busy:
                    line = (line[-64:] + "  ·  仅预览一次" if line else
                            "预览未出字，仍在录音，结束后重试")
                elif not line:
                    line = ("未检测到声音，请检查麦克风" if duration >= 2 and
                            max(live.levels, default=0) < 60 else
                            "正在识别…" if duration < 5 else "尚未出字，仍在录音")
            elif now < self.cancel_until:
                caption = "麦克风异常" if self.notice.startswith("麦克风") else "已取消"
                line = self.notice
            elif self.pending:
                caption = self.stage or "处理中"
                if self.escape_key and self.escape_key.registered:
                    caption += "   Esc 取消"
                line = "正在完成听写…"
            else:
                ok = False
                caption = self.notice
                if self.warning:
                    line = "起音较早，请核对已输入的开头"
                else:
                    line = "确认未上屏后按 ⌃⌥⌘V 补插" if self.repeat_key and self.repeat_key.registered else "可在菜单中插入上次听写"
            self.glyph.setStringValue_(caption)
            self.glyph.setTextColor_(self.accent if ok else A.NSColor.systemOrangeColor())
            self.subtitle.setStringValue_(line)
            if not self.noted:
                self.note.orderFrontRegardless()
                self.noted = True
        elif self.noted:
            self.note.orderOut_(None)
            self.noted = False


if __name__ == "__main__":
    os.environ.update(offline_environment())
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (STATE / "instance.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        REOPEN.touch()
        raise SystemExit(0) from None
    logging.basicConfig(filename=STATE / "status.log", level=logging.INFO,
                        format="%(asctime)s %(message)s")
    logging.info("Started, accessibility=%s", AX.AXIsProcessTrusted())
    app = Voice()
    app.run()
