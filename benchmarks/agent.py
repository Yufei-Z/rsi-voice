"""Replay preset voices into a real, isolated Cocoa editor. Run as a module, not in the app."""

import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from benchmarks.offscreen import Field, offscreen_editor


def check_session():
    # macOS hides accessibility objects while locked. Never misreport this
    # infrastructure failure as a product miss or send input to another app.
    import Quartz as Q

    state = Q.CGSessionCopyCurrentDictionary()
    if (
        not state
        or state.get("CGSSessionScreenIsLocked")
        or not state.get("kCGSSessionOnConsoleKey")
    ):
        raise RuntimeError("A logged-in, unlocked Mac is required for the native trial")


def read(child):
    if not select.select([child.stdout], [], [], 5)[0]:
        raise TimeoutError("Test editor did not reply")
    line = child.stdout.readline()
    if not line:
        raise RuntimeError("Test editor closed")
    return json.loads(line)


def command(child, action, **kw):
    if isinstance(child, Field):
        return child.command(action, **kw)
    child.stdin.write(json.dumps(dict(action=action, **kw)) + "\n")
    child.stdin.flush()
    return read(child) if action != "stop" else None


@contextmanager
def private_home(cache):
    # Refuse to reuse module-level paths resolved in a real user profile.
    if any(
        key in sys.modules
        for key in ("voice", "menu", "feedback", "journal", "inference")
    ):
        raise RuntimeError("Launch the test in a fresh Python interpreter")
    real = Path.home()
    with tempfile.TemporaryDirectory(prefix="rsi-test-") as tmp:
        home = Path(tmp)
        for rel in (
            "dictation-eval/Qwen3-ASR-1.7B-4bit",
            "dictation-eval/Qwen3.5-2B-4bit",
            "mlx-models/whisper-large-v3-turbo-q4",
        ):
            target = home / ".cache" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            source = real / ".cache" / rel
            if source.is_dir():
                target.symlink_to(source, target_is_directory=True)
        if cache.is_dir():
            path = home / ".cache/self-harness/benchmarks"
            path.mkdir(parents=True)
            for basename in ("upstream-prompt.txt", "refiner"):
                source = cache / basename
                if source.is_file() and not source.is_symlink():
                    shutil.copyfile(source, path / basename)
                elif source.is_dir():
                    (path / basename).symlink_to(source, target_is_directory=True)
        with patch.dict(
            os.environ,
            HOME=tmp,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            DO_NOT_TRACK="1",
        ):
            assert Path.home() == home
            yield home


@contextmanager
def isolated_editor(voice):
    import AppKit as A
    import ApplicationServices as AX

    import delivery
    from clipboard import TemporaryClipboard
    from delivery import Target, app_root, attr, editor, owner

    check_session()
    if not AX.AXIsProcessTrusted():
        raise RuntimeError(
            "A Mac with Accessibility permission is required. No input was sent."
        )
    with subprocess.Popen(
        [sys.executable, "-m", "benchmarks.native_field"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=1,
    ) as child:
        try:
            name = read(child)["board"]
            if not name or name == A.NSPasteboardNameGeneral:
                raise RuntimeError("No isolated board")
            board = A.NSPasteboard.pasteboardWithName_(name)
            root = app_root(child.pid)

            # The offscreen test editor need not be frontmost. Resolve the
            # actual AX objects once, via the child PID, never the active app.
            win = next(
                (
                    w
                    for w in (attr(root, "Windows") or ())
                    if attr(w, "Title") == "RSI · 隔离评测"
                ),
                None,
            )
            field = editor(
                next(
                    (
                        c
                        for c in (attr(win, "Children") or ())
                        if attr(c, "Role") == "AXTextArea"
                    ),
                    None,
                )
            )
            fixture = Target(child.pid, win, field, "test", "AXTextArea")

            def capture(**kw):
                check_session()
                if (
                    child.poll() is None
                    and owner(field) == child.pid
                    and owner(win) == child.pid
                ):
                    return fixture
                return None

            if not capture():
                raise RuntimeError("Test editor is not accessible")
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(Target, "capture", side_effect=capture)
                )
                stack.enter_context(
                    patch.object(voice, "recovery_anchor", return_value=None)
                )
                stack.enter_context(
                    patch.object(
                        delivery,
                        "TemporaryClipboard",
                        lambda: TemporaryClipboard(board),
                    )
                )
                yield child, board
        finally:
            if child.poll() is None:
                command(child, "stop")
                child.wait(timeout=5)


class Playback:
    """Inject bytes at the 16 kHz microphone boundary. Never request a live microphone."""

    def __init__(self, pcm):
        self.data = pcm
        self.index = 0
        self.closed = False

    def begin(self):
        self.started = self.first_input = time.monotonic()

    def drain(self):
        n = min(len(self.data), int((time.monotonic() - self.started) * 16000) * 2)
        if self.closed:
            n = len(self.data)
        block = self.data[self.index : n]
        self.index = n
        return block

    def close(self):
        self.closed = True


def trial(app, child, board, item, pcm, live, *, source=Playback):
    from AppKit import NSPasteboardTypeString as string

    from benchmarks.tasks import parts, score

    if not isinstance(child, Field):
        check_session()
    board.clearContents()
    board.setString_forType_("rsi-test-sentinel", string)
    initial = command(child, "fill", parts=parts(item))
    if initial["text"] != "".join(parts(item)):
        raise RuntimeError("Editor fixture did not reset")
    stream = app.standby = source(pcm)
    app.toggle(None)
    if (
        app.stream is not stream
        or app.recording_target is None
        or app.recording_target.pid != child.pid
    ):
        stream.close()
        raise RuntimeError("Could not arm isolated playback")
    t0 = time.monotonic()
    first = None
    if live:
        duration = getattr(stream, "duration", len(pcm) / 32000)
        while time.monotonic() - t0 < duration:
            app.drain_audio()
            if app.use_preview:
                clip = app.live.next_preview()
                if clip:
                    app.jobs.put(clip)
            if not app.events.empty():
                app.process_events()
            if first is None and app.first_preview:
                first = 1000 * (time.monotonic() - t0)
            time.sleep(0.04)
    stop = time.monotonic()
    app.toggle(None)
    if app.pending != 1:
        raise RuntimeError("No audio reached the queue")
    job = app.active_jobs[0]
    while app.pending and time.monotonic() - stop < 120:
        app.process_events()
        if app.pending:
            time.sleep(0.04)
    if app.pending:
        raise TimeoutError("No worker response")
    settled = time.monotonic()
    if not isinstance(child, Field):
        check_session()
    state = command(child, "inspect")
    out = score(item, state["text"])
    out.update(
        id=item["id"],
        first_preview_ms=round(first, 1) if first is not None else None,
        paste_ms=round((state["time"] - stop) * 1000, 1) if state["time"] else None,
        verify_ms=round((settled - stop) * 1000, 1),
        clipboard_restored=board.stringForType_(string) == "rsi-test-sentinel",
        single_event=state["events"] == 1,
        matched_readback=app.notice.startswith("已输入"),
        fallback="改用" in app.notice or "基础排版" in app.notice,
    )
    if getattr(job, "refinement", None):
        out["reason"] = job.refinement
    if hasattr(stream, "metrics"):
        out.update(stream.metrics())
    if getattr(job, "record", None):
        raise RuntimeError("Unexpected pending log data")
    return out, state["text"]


@contextmanager
def test_app(home, args):
    """One application and worker in a fresh interpreter for the entire run."""
    import AppKit as A

    import voice
    from journal import DIRECTORY

    if home not in DIRECTORY.parents or home not in voice.STATE.parents:
        raise RuntimeError("Unisolated profile")
    voice.STATE.mkdir(parents=True, exist_ok=True)
    voice.NO_FEEDBACK.touch()
    if args.system.endswith("-original"):
        voice.NO_REPAIR.touch()

    def no_device(*a, **kw):
        raise RuntimeError("Live microphone disabled in test suite")

    if args.system.endswith("refiner") or args.system.endswith("full"):
        from benchmarks.refiner import prepare

        prepare(args.cache.resolve(), fetch=False)
    A.NSApplication.sharedApplication().setActivationPolicy_(
        A.NSApplicationActivationPolicyProhibited
    )
    open_editor = offscreen_editor if args.offscreen else isolated_editor
    with (
        ExitStack() as restore,
        open_editor(voice) as (child, board),
        patch.object(voice, "Microphone", no_device),
    ):
        app = voice.Voice()
        app.window = type("Test", (), {"isKeyWindow": lambda _: False})()
        app.status = app.refresh = app.update_preview = lambda: None
        app.choices = [
            voice.WHISPER if args.system.startswith("whisper") else voice.QASR,
            voice.AUTO,
        ]
        if args.system.endswith("refiner"):
            from layout import REFINER

            app.choices[1] = REFINER
        if args.system.endswith("full"):
            # Diagnostic condition only. No live setting passes unconstrained
            # model output to a user. Still run the real delivery and queue.
            from layout import REFINER

            def unconstrained(text, model, engine, **options):
                if model == voice.OFF:
                    raise RuntimeError("Full Refiner unavailable")
                return engine.request(model=REFINER, text=text)

            restore.enter_context(patch.object(voice, "format_text", unconstrained))
        app.jobs.join()
        yield app, child, board


def run(home, args):
    from benchmarks.tasks import (
        PIN,
        VERSION,
        aggregate,
        as_pcm,
        build_assets,
        cases,
        load,
        suite_id,
    )

    audio = build_assets(args.takes) if args.takes else load()
    source = Playback
    transport = "direct-cocoa" if args.offscreen else "isolated-ax"
    if args.blackhole:
        if args.fast or args.takes or suite_id(audio) != PIN:
            raise ValueError(
                "Loopback requires the verified public suite at normal speed"
            )
        from benchmarks.loopback import Loopback

        source = Loopback
        transport = "blackhole-cocoa" if args.offscreen else "blackhole-ax"
    tasks = cases()
    if args.limit:
        tasks = tasks[: args.limit]
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only]
    if not tasks:
        raise ValueError("No matching tasks")
    results = []
    with test_app(home, args) as (app, child, board):
        if not args.no_warmup:
            warm = tasks[0]
            trial(app, child, board, warm, as_pcm(audio[warm["id"]]), False)
        for i, item in enumerate(tasks, 1):
            out, value = trial(
                app,
                child,
                board,
                item,
                as_pcm(audio[item["id"]]),
                not args.fast,
                source=source,
            )
            results.append(out)
            print(
                i,
                item["id"],
                out["landed"],
                out["surface"],
                out["paste_ms"],
                value if args.show else "",
                flush=True,
            )
        report = {
            "suite": VERSION,
            "sha256": suite_id(audio),
            "system": args.system,
            "transport": transport,
            "reviewed_synthetic": suite_id(audio) == PIN,
            "realtime": not args.fast,
            "warmed": not args.no_warmup,
            "trials": results,
        }
        if len(tasks) == len(cases()):
            report.update(aggregate(results))
        if "all" in report:
            print(json.dumps(report["all"], ensure_ascii=False), flush=True)
        if args.out:
            args.out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--system",
        choices=[
            "qwen",
            "whisper",
            "qwen-original",
            "whisper-original",
            "qwen-refiner",
            "whisper-refiner",
            "qwen-full",
            "whisper-full",
        ],
        default="qwen",
    )
    p.add_argument(
        "--takes",
        type=Path,
        help="Optional isolated TTS directory instead of the public page",
    )
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/self-harness/benchmarks"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--only", nargs="+")
    p.add_argument(
        "--fast",
        action="store_true",
        help="Skip real-time streaming, for diagnostics only",
    )
    p.add_argument(
        "--show", action="store_true", help="Print text from the isolated editor"
    )
    p.add_argument(
        "--offscreen",
        action="store_true",
        help="Direct NSTextView writes with a simulated AX target and no keyboard events",
    )
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument(
        "--blackhole",
        action="store_true",
        help="Route only the bundled audio through an isolated BlackHole 2ch (48 kHz)",
    )
    opts = p.parse_args()
    if opts.blackhole and (opts.fast or opts.takes):
        p.error("--blackhole cannot be combined with --fast or --takes")
    with private_home(opts.cache.resolve()) as folder:
        run(folder, opts)
