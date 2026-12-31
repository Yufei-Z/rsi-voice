"""Optional local synthesis of the fictional demo. No access to user recordings."""

import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model
from scipy.io import wavfile

SPEAKERS = {"vivian", "serena"}
MODEL = Path.home() / ".cache/mlx-models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"
LINES = Path(__file__).with_name("lines.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--take", type=int, default=0)
    parser.add_argument(
        "--tasks",
        action="store_true",
        help="Synthesize the input-method comparison tasks",
    )
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if args.tasks:
        tasks = LINES.parents[1] / "benchmarks/tasks.json"
        lines = {
            t["id"]: (("vivian", "serena")[i % 2], t["spoken"])
            for i, t in enumerate(json.loads(tasks.read_text(encoding="utf8")))
        }
    else:
        lines = json.loads(LINES.read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    model = load_model(str(args.model.resolve(strict=True)))
    for n, (key, (speaker, line)) in enumerate(lines.items()):
        if args.only and key not in args.only:
            continue
        if speaker not in SPEAKERS or not key.isalnum():
            raise ValueError("Unknown speaker or output")
        mx.random.seed(1870 + n + args.take * 1000)
        out = np.concatenate(
            [
                np.asarray(x.audio).flatten()
                for x in model.generate(
                    text=line,
                    voice=speaker,
                    lang_code="chinese",
                    instruct="像在跟朋友聊天，说自然、清楚的普通话，语调轻松，不用播音腔。",
                    max_tokens=360,
                    temperature=0.65,
                )
            ]
        )
        if len(out) / model.sample_rate > 24 or not np.all(np.isfinite(out)):
            raise ValueError(f"Check generated take {key}")
        wavfile.write(
            args.out / (key + ".wav"),
            model.sample_rate,
            (np.clip(out, -1, 1) * 32767).astype("<i2"),
        )
        print(key, round(len(out) / model.sample_rate, 2), flush=True)


if __name__ == "__main__":
    main()
