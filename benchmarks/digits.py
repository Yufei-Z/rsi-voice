"""Run eight fixed numeric editing tasks at two rates using the Mac's Tingting voice."""

import subprocess
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

from benchmarks.agent import private_home, test_app, trial

# id, dictation, existing prefix/selection/suffix, expected insertion
TASKS = (
    ("digits", "一四六七。", "", "", "", "1467"),
    ("cardinal", "一千四百六十七。", "", "", "", "1467"),
    ("overwrite", "一四六七。", "🚦 编号是", "旧编号", "。请核对。", "1467"),
    ("middle", "一千四百六十七。", "我记的是", "", "，对吗？", "1467"),
    ("leading", "零四二七。", "柜号是", "", "，卡片在桌上。", "0427"),
    ("fraction", "电池还剩百分之三十二点五。", "", "", "", "电池还剩32.5%。"),
    ("range", "可以稍等一两分钟吗？", "", "", "", "可以稍等一两分钟吗？"),
    ("weekday", "周一一起去图书馆。", "", "", "", "周一一起去图书馆。"),
)


def fixtures(directory):
    for rate in (182, 144):
        for name, spoken, left, selected, right, expected in TASKS:
            task = {
                "id": f"{rate}-{name}",
                "before": left,
                "replace": selected,
                "after": right,
                "expected": expected,
            }
            path = directory / (task["id"] + ".wav")
            subprocess.run(
                [
                    "/usr/bin/say",
                    "-v",
                    "Tingting",
                    "-r",
                    str(rate),
                    "-o",
                    str(path),
                    "--file-format=WAVE",
                    "--data-format=LEI16@16000",
                    spoken,
                ],
                check=True,
            )
            with wave.open(str(path)) as audio:
                if (
                    audio.getnchannels(),
                    audio.getsampwidth(),
                    audio.getframerate(),
                ) != (1, 2, 16000):
                    raise ValueError("Unexpected format from macOS speech synthesis")
                frames = audio.readframes(audio.getnframes())
                if not frames or not any(frames):
                    raise ValueError("No synthetic audio")
                yield task, bytes(4800) + frames + bytes(9920)


def main():
    # Synthesize before opening the test app. No physical playback or new assets.
    with tempfile.TemporaryDirectory() as tmp:
        samples = list(fixtures(Path(tmp)))
    args = SimpleNamespace(
        system="qwen",
        offscreen=True,
        cache=Path.home() / ".cache/self-harness/benchmarks",
    )
    ok = 0
    with private_home(args.cache) as home, test_app(home, args) as editor:
        for task, pcm in samples:
            result, _ = trial(*editor, task, pcm, True)
            passed = not result["fallback"] and all(
                result[k]
                for k in (
                    "surface",
                    "single_event",
                    "matched_readback",
                    "clipboard_restored",
                )
            )
            print(task["id"], "OK" if passed else "CHECK", flush=True)
            ok += passed
    print(f"{ok}/{len(samples)}")
    if ok != len(samples):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
