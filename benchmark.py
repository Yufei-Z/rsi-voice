"""Time each local recognizer on the same 16 kHz mono PCM files, without journaling."""
import argparse
import re
import statistics
import time
import wave
from pathlib import Path

from voice import ASR, Engine, recognize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--show-text", action="store_true", help="Print transcripts locally")
    args = parser.parse_args()
    for path in args.files:
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (1, 2, 16000):
                parser.error(f"Expected mono PCM16 16kHz WAV: {path}")
            print(path.name, round(f.getnframes()/16000, 2), "s")
    engine = Engine()
    for model in ASR:
        times, counts = [], []
        recognize(args.files[0], model, engine)
        for path in args.files:
            t = time.monotonic()
            raw = recognize(path, model, engine)
            times.append(round(time.monotonic() - t, 3))
            counts.append(len(re.findall("[。！？!?]", raw)))
            if args.show_text:
                print(path.name, raw)
        print(model, "seconds", times, "median", round(statistics.median(times), 3),
              "sentence marks", counts, flush=True)


if __name__ == "__main__":
    main()
