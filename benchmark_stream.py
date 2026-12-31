"""Compare warm whole-file and simulated real-time local ASR, without changing history."""
import argparse
import base64
import time
import wave
from pathlib import Path

from inference import Engine, QASR
from revisions import vocabulary
from streaming import Stream, decode


class Meter:
    def __init__(self, engine):
        self.engine = engine
        self.seconds = 0.
        self.audio = 0.
        self.requests = 0

    def request(self, **payload):
        self.audio += len(base64.b64decode(payload["pcm"])) / 32000.
        self.requests += 1
        start = time.perf_counter()
        text = self.engine.request(**payload)
        self.seconds += time.perf_counter()-start
        return text


def run(engine, data, terms, live, show=False):
    meter = Meter(engine)
    s = Stream(16000, QASR, terms)
    pending = None
    ready = 0
    if live:
        # Advance a virtual microphone in 40ms ticks. A speculative decode blocks
        # subsequent requests, while the microphone continues recording.
        for i in range(0, len(data), 1280):
            s.append_pcm(data[i:i+1280])
            clock = len(s.pcm)/32000
            if pending and clock >= ready:
                s.accept(*pending)
                pending = None
            if len(s.pcm) == len(data):
                break
            part = s.next_preview()
            if part:
                before = meter.seconds
                text = decode(meter, QASR, part.pcm, terms)
                ready = clock+meter.seconds-before
                pending = part, text
                if show and part.seal:
                    print("overlap", part.overlap_start/50, part.end/50, text, flush=True)
    start = meter.seconds
    partial = s.finish(meter)
    result = partial or decode(meter, QASR, data, terms)
    tail = meter.seconds - start + max(0, ready-len(data)/32000.)
    print(f"{'stream' if live else 'whole '} calls={meter.requests} audio={meter.audio:.2f} "
          f"busy={meter.seconds:.3f} stop={tail:.3f} segments={s.segments if partial else 0}", flush=True)
    if show:
        print(result,flush=True)
    return meter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--show-text", action="store_true")
    parser.add_argument("--no-terms", action="store_true")
    parser.add_argument("--terms", help="Comma separated replacement for local hotwords")
    args = parser.parse_args()
    terms = [] if args.no_terms else args.terms.split(',') if args.terms else vocabulary()
    print("terms", len(terms), flush=True)
    engine = Engine()
    try:
        engine.request(model=QASR, warm=True)
        for path in args.paths:
            with wave.open(str(path)) as wav:
                if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth()) != (16000,1,2):
                    raise ValueError("Requires mono PCM16 WAV at 16 kHz")
                data = wav.readframes(wav.getnframes())
            print(path.name, flush=True)
            for live in (False,True):
                run(engine, data, terms, live, args.show_text)
    finally:
        engine.close()
