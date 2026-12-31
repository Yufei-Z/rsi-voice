"""Rolling captions with lookahead and verified overlaps for long recordings."""
import audioop
import base64
from dataclasses import dataclass

import numpy as np

from hotwords import prompts, apply_aliases

RATE = 16000
FRAME = 320  # 20 ms, mono signed 16-bit
STEP = 80  # initial probe after 1.6 s
REFRESH = 200  # additional probes only after 4 s without a phrase result
DRAFT = 150  # a 3 s window for the floating caption only
CONTEXT = 600  # 12 s of levels for the adaptive silence threshold


def decode(engine, model, pcm, terms):
    return engine.request(model=model, pcm=base64.b64encode(pcm).decode("ascii"), hotwords=prompts(terms))


# Windows overlap at a quiet join. The first decode must include subsequent
# speech: a pause itself carries no evidence about sentence punctuation.
MIN_WINDOW = 12 * 50
LOOKAHEAD = 2 * 50
GAP = 16  # 320 ms
MAX_WINDOW = 42 * 50


def stitch(left, right):
    """Replace a provisional suffix with exactly one matching prefix.

    Require a unique lexical match. Mismatches, repetitions, ambiguous short
    fragments and unstable token boundaries are handled by a whole-file retry.
    """
    def letters(text):
        return [(c.lower(), i) for i, c in enumerate(text) if c.isalnum()]
    a = letters(left)[-64:]
    b = letters(right)[:64]
    x = "".join(c for c,_ in a)
    y = "".join(c for c,_ in b)
    sizes = [n for n in range(4, min(len(a),len(b))+1) if x[-n:] == y[:n]]
    if len(sizes) != 1:
        return None
    n = sizes[0]
    if len(set(y[:n])) < 3 or x.count(y[:n]) != 1 or y.count(y[:n]) != 1:
        return None
    # Join inside the overlap. Keep punctuation across the pause from the
    # first decode, and that near its artificial endpoint from the second.
    for i in sorted(range(1, n), key=lambda i: abs(i-n/2)):
        j, k = a[-n+i][1], b[i][1]
        if left[j-1].isascii() and left[j-1].isalnum() and left[j].isascii():
            continue
        if left[a[-n][1]:j].replace(" ","").lower() != right[b[0][1]:k].replace(" ","").lower():
            continue
        return left[:j] + right[k:]
    return None


@dataclass
class Preview:
    session: "Stream"
    start: int
    end: int
    overlap_start: int | None
    pcm: bytes

    @property
    def seal(self):
        return self.overlap_start is not None


class Stream:
    def __init__(self, rate, model, terms, *, mode="rolling"):
        if mode not in ("rolling", "probe", "whole"):
            raise ValueError("Unknown preview mode")
        self.mode = mode
        self.rate = rate
        self.model = model
        self.terms = terms
        self.state = None
        self.pcm = bytearray()
        self.levels = []
        self.offset = self.last = 0
        self.busy = self.closed = False
        self.prefix = self.draft = ""
        self.segments = 0
        self.error = False
        self.retry_after = 0
        self._preview_key = None
        self.fallback = False
        self.probed = False

    def feed(self, samples):
        raw = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        data, self.state = audioop.ratecv(raw, 2, 1, self.rate, RATE, self.state)
        self.append_pcm(data)

    def append_pcm(self, data):
        self.pcm.extend(data)
        start = len(self.levels)*FRAME*2
        size = (len(self.pcm)-start)//(FRAME*2)
        if size:
            frames = np.frombuffer(self.pcm, "<i2", size*FRAME, start).astype(np.float32)
            rms = np.sqrt(np.mean(frames.reshape(size, FRAME)**2, axis=1))
            self.levels.extend(rms.tolist())

    def next_preview(self):
        if self.mode == "whole" or (self.mode == "probe" and self.probed):
            return None
        n = len(self.levels)
        if self.busy or self.closed or n < self.retry_after or n-self.offset < STEP or n-self.last < 10:
            return None
        recent = self.levels[max(self.offset, n-CONTEXT):n]
        # Adapt the quiet threshold to the current speaker volume.
        threshold = min(400, max(32, np.percentile(recent, 90)*.105))
        cut = None
        if (self.mode == "rolling" and not self.fallback and MIN_WINDOW+LOOKAHEAD <= n-self.offset <= MAX_WINDOW
                and max(self.levels[-GAP:]) < threshold):
            # Start the next window at an earlier pause. End this one only
            # after hearing at least 900 ms of speech and a second quiet gap.
            # Never split simply because the speaker is thinking.
            for mid in range(n-LOOKAHEAD, max(self.offset+MIN_WINDOW-1,n-7*50), -1):
                if max(self.levels[mid-GAP//2:mid+GAP//2]) >= threshold:
                    continue
                following = self.levels[mid+GAP//2:n-GAP]
                if sum(v > max(90,threshold*1.5) for v in following) >= 45:
                    cut = mid
                    break
        if cut is None and self.probed and n-self.last < REFRESH:
            return None
        end = n
        start = self.offset if cut else max(self.offset, end-DRAFT)
        if not cut:
            # Skip sparse clicks and background noise in the floating preview.
            # Quiet speech still goes into the final recording and recognition.
            levels = self.levels[max(start, self.last):end]
            floor = min(330, max(65, np.percentile(recent, 20)*3))
            if sum(v > floor for v in levels) < 8:
                self.retry_after = n+10
                return None
        if max(self.levels[start:end], default=0) < max(60, threshold*1.5):
            self.last = n
            return None
        if cut is None and self.draft and max(self.levels[self.last:n], default=0) < threshold:
            self.last = n
            return None
        self.last = n
        self.probed = True
        self.busy = True
        return Preview(self, start, end, cut, bytes(self.pcm[start*FRAME*2:end*FRAME*2]))

    def accept(self, part, text):
        if part.session is not self or self.closed:
            return
        self.busy = False
        if not text:
            # Empty/silent chunks should not trigger repeated speculative decodes.
            self.retry_after = len(self.levels)+STEP
            return
        self.draft = text
        if part.seal and part.start == self.offset:
            merged = stitch(self.prefix, text) if self.offset else text
            if merged is None:
                self.fallback = True
                return
            self.prefix = merged
            self.segments += 1
            self.offset = part.overlap_start
            self.draft = ""

    @property
    def preview_text(self):
        key = self.prefix, self.draft
        if self._preview_key != key:
            caption = self.draft if self.draft else self.prefix
            self._preview = apply_aliases(caption, self.terms)
            self._preview_key = key
        return self._preview

    def finish(self, engine):
        """Decode across the last join, or let the caller transcribe the original."""
        if not self.offset or self.fallback:
            return None
        tail = self.pcm[self.offset*FRAME*2:]
        text = decode(engine, self.model, tail, self.terms)
        return stitch(self.prefix, text) if text else None
