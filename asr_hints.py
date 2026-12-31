"""Local Qwen3-ASR vocabulary prompt and constrained English token bias."""
from functools import lru_cache

import numpy as np

from hotwords import echoes_prompt


def has_speech(data):
    """Require sustained energy relative to the recording's own noise floor."""
    frames = data[:len(data)//320*320].reshape(-1, 320)
    if len(frames) < 12:
        return False
    rms = np.sqrt(np.mean(frames**2, axis=1))
    noise, loud = np.percentile(rms, [15, 95])
    if loud < max(.0015, noise * 1.7):
        return False
    threshold = max(.0012, min(.01, noise * 3, loud * .55))
    return np.count_nonzero(rms > threshold) >= (12 if len(frames) < 100 else 18)


def _key(word):
    # Only compare whole-looking English tokens with similar spelling. Never
    # boost an English term over a Chinese character, punctuation or EOS.
    word = word.removeprefix("Ġ").lower()
    if word.isascii() and word.isalpha() and len(word) >= 4:
        return word[0] + word.removesuffix("e")[-1]
    return ""


def bias_table(vocab, terms):
    words = {w.lower() for w in terms if w.isascii() and w.isalpha() and len(w) >= 4}
    targets = {}
    for word in words:
        for spelling in (word, word.capitalize()):
            for prefix in ("", "Ġ"):
                index = vocab.get(prefix + spelling)
                if index is not None:
                    targets[index] = word
    if not targets:
        return None
    groups = {key:i+1 for i,key in enumerate(sorted({_key(w) for w in targets.values()}))}
    lookup = np.zeros(max(vocab.values()) + 1, dtype=np.int32)
    for piece, index in vocab.items():
        if piece.removeprefix("Ġ").lower() not in words:
            lookup[index] = groups.get(_key(piece), 0)
    ids = sorted(targets)
    return lookup, ids, [groups[_key(targets[i])] for i in ids]


@lru_cache(maxsize=1)
def _processor(tokenizer, terms):
    import mlx.core as mx
    table = bias_table(tokenizer.get_vocab(), terms)
    if table is None:
        return None
    lookup, ids, groups = map(mx.array, table)

    def adjust(tokens, logits):
        # Add a bounded preference only when an alternative is already plausible.
        # After emitting a term, let the acoustics decide its immediate neighbours.
        winner = mx.argmax(logits, axis=-1)
        active = (winner < lookup.size) & ~mx.any(tokens[-3:, None] == ids[None, :])
        match = lookup[mx.minimum(winner, lookup.size-1)] == groups
        logits[:, ids] += mx.where(active & match, 4.5, 0.)
        return logits
    return adjust


def transcribe(model, data, terms, max_tokens, *, bias=True):
    import mlx.core as mx
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks, _join_chunk_texts
    texts, modes = [], []
    for chunk, _ in split_audio_into_chunks(data, sr=16000, chunk_duration=45.):
        mode = "off" if not terms else "quiet"
        text = None
        if terms and has_speech(chunk):
            processor = _processor(model._tokenizer, tuple(terms)) if bias else None
            prompt = "以下是可能出现的术语：" + "、".join(terms)
            # mlx-audio 0.6.12's generate() ignores custom logits_processors.
            # Its lower-level stream_generate() accepts them during decoding.
            tokens = model.stream_generate(mx.array(chunk), language="Chinese",
                                           max_tokens=max_tokens, system_prompt=prompt,
                                           logits_processors=[processor] if processor else None)
            text = model._tokenizer.decode([int(t) for t,_ in tokens], skip_special_tokens=True).strip()
            mode = "prompt+bias" if processor else "prompt"
            if not text or echoes_prompt(text, terms) or "以下是可能出现的术语" in text:
                text, mode = None, "retry_plain"
        if text is None:
            text = model.generate(mx.array(chunk), language="Chinese", max_tokens=max_tokens).text.strip()
        texts.append(text)
        modes.append(mode)
    return _join_chunk_texts(texts, ["Chinese"]*len(texts)), modes
