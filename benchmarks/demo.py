"""Run the bundled fictional voice samples with no microphone, personal data or dataset download."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import tempfile
import wave
from pathlib import Path
from time import monotonic

from inference import QASR, WHISPER, Engine
from layout import AUTO, format_text

DEMO = Path(__file__).resolve().parents[1] / "docs/index.html"


def examples(all_tracks=False):
    """Read only a literal JSON value. The HTML is never executed."""
    source = DEMO.read_text(encoding="utf8")
    matched = re.search(r"^const data=(.*);$", source, re.MULTILINE)
    if not matched:
        raise ValueError("Missing embedded workbook")
    lessons = json.loads(matched[1])["lessons"]
    if len(lessons) != 7:
        raise ValueError("Unexpected workbook structure")
    for i, lesson in enumerate(lessons if all_tracks else lessons[:1], 1):
        for entry in lesson["tracks"]:
            kind, encoded = entry["audio"].split(",", 1)
            if kind != "data:audio/wav;base64" or len(encoded) > 1600000:
                raise ValueError("Expected an embedded WAV sample")
            data = base64.b64decode(encoded, validate=True)
            with wave.open(io.BytesIO(data)) as wav:
                if (
                    wav.getparams()[:3] != (1, 2, 16000)
                    or not 0 < wav.getnframes() <= 16000 * 25
                ):
                    raise ValueError("Expected short 16 kHz mono PCM")
                yield (
                    i,
                    entry["label"],
                    entry["caption"],
                    wav.getnframes() / 16000,
                    data,
                )


def replay(*, all_tracks=False, whisper=False):
    from voice import recognize

    engine = Engine()
    systems = [QASR, WHISPER] if whisper else [QASR]
    trials = 0
    try:
        with tempfile.TemporaryDirectory(prefix="dictation-demo-") as tmp:
            audio = Path(tmp) / "sample.wav"
            for lesson, label, caption, seconds, data in examples(all_tracks):
                trials += 1
                audio.write_bytes(data)
                print(f"练习 {lesson} · {label} · {seconds:.2f} 秒")
                print("示范台词", caption)
                for system in systems:
                    when = monotonic()
                    raw = recognize(audio, system, engine, [])
                    if not raw.strip():
                        raise RuntimeError(f"{system} 输出为空")
                    asr_end = monotonic()
                    rendered = format_text(raw, AUTO, engine, context="")
                    if not rendered.strip():
                        raise RuntimeError("排版结果为空")
                    print(
                        f"{system} 识别 {asr_end - when:.2f}s + 排版 {monotonic() - asr_end:.2f}s"
                    )
                    print("  识别", raw)
                    print("  排版", rendered)
                print(flush=True)
    finally:
        engine.close()
    print(f"已运行 {trials} 条合成音轨。首次加载计入耗时，仅供试机。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Run all 19 public audio tracks"
    )
    parser.add_argument(
        "--whisper", action="store_true", help="Also compare optional Whisper weights"
    )
    args = parser.parse_args()
    replay(all_tracks=args.all, whisper=args.whisper)
