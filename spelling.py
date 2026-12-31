"""Constrain local formatter edits to spellings attested on either side of the caret."""
import re
import unicodedata

from hotwords import QUOTES

# Do not rewrite quoted terms, links, addresses, versions or code identifiers.
PROTECTED = re.compile(QUOTES.pattern + r'|(?:https?://|www\.)\S+|[A-Za-z0-9_./@:+-]*[0-9_/@:+-][A-Za-z0-9_./@:+-]*')
WORD = re.compile(r'(?<![A-Za-z0-9_])[A-Za-z]{3,32}(?![A-Za-z0-9_])')
PAIR = re.compile(r'(?=([\u3400-\u9fff]{2}))')
FIXED = set("不未没无非别勿否莫零〇一二两三四五六七八九十百千万亿点第年月日时分秒的是了着过在地得和与或有就也吗吧啊")


def _mask(text):
    return PROTECTED.sub(lambda m: ' ' * len(m[0]), text)


def _pinyin(char):
    # The macOS UI process has Foundation. The MLX subprocess only builds prompts.
    from Foundation import NSString, NSStringTransformMandarinToLatin
    reading = NSString.stringWithString_(char).stringByApplyingTransform_reverse_(
        NSStringTransformMandarinToLatin, False)
    return unicodedata.normalize("NFD", reading).encode("ascii", "ignore").decode()


def _near(a, b):
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1 or len(a) < 5 or a[0] != b[0]:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a,b)) if x != y]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0]+1
                                  and a[diff[0]:diff[1]+1] == b[diff[0]:diff[1]+1][::-1])
    return any(a == b[:i] + b[i+1:] for i in range(len(b)))


def spellings(text, context):
    """Apply unambiguous capitalization. Other suggestions require model agreement."""
    if not context:
        return text, []
    visible = _mask(text)
    terms = {m[0] for m in WORD.finditer(context)}
    variants = {}
    for name in terms:
        variants.setdefault(name.lower(), set()).add(name)
    names = {}
    for key, choices in variants.items():
        if len(choices) != 1:
            continue
        name = next(iter(choices))
        if name.islower() or name.istitle():
            continue
        names[key] = name
        for boundary in re.finditer(r'(?<=[a-z])(?=[A-Z])', name):
            i = boundary.start()
            names[key[:i] + " " + key[i:]] = name
    # Use fixed patterns so the regex cache never holds editor content.
    pieces = []
    end = 0
    for match in re.finditer(r'(?<![A-Za-z0-9_])[A-Za-z]{1,32}(?![A-Za-z0-9_])', visible):
        a,b = match.span()
        if a < end:
            continue
        word = match[0].lower()
        second = re.match(r' [A-Za-z]{1,32}(?![A-Za-z0-9_])', visible[b:b+34])
        if second and word + second[0].lower() in names:
            word += second[0].lower()
            b += len(second[0])
        if word in names:
            pieces.extend((text[end:a], names[word]))
            end = b
    text = "".join(pieces) + text[end:]

    visible = _mask(text)
    options = {}
    for match in WORD.finditer(visible):
        word = match[0]
        if word.lower() in variants:
            continue
        for name in terms:
            if not name.islower() and _near(word.lower(), name.lower()):
                options.setdefault(match.span(), set()).add(name)

    # A Chinese substitution needs a shared neighbour in the editor, similar
    # pronunciation, and the model's independent choice at this exact position.
    pairs = {m[1] for m in PAIR.finditer(context)}
    sounds = {}
    def sound(c):
        if c not in sounds:
            sounds[c] = _pinyin(c)
        return sounds[c]

    for m in PAIR.finditer(visible):
        pair = m[1]
        if pair in pairs:
            continue
        for i in (0,1):
            old = pair[i]
            if old in FIXED or pair[1-i] in FIXED:
                continue
            for other in pairs:
                new = other[i]
                if other[1-i] == pair[1-i] and new not in FIXED and sound(old) and sound(old) == sound(new):
                    start = m.start()+i
                    options.setdefault((start, start+1), set()).add(new)
    return text, [(a,b,next(iter(names))) for (a,b),names in sorted(options.items()) if len(names)==1][:8]


def confirmed(text, candidate, options, punctuation):
    """Only accept a complete transcription modulo punctuation and allowed edits."""
    if not options:
        return text
    def compact(s):
        return ''.join(c for c in s if c not in punctuation and not c.isspace())
    rest = compact(candidate)
    pieces = []
    pos = 0
    for start, end, name in options:
        gap = text[pos:start]
        if not rest.startswith(compact(gap)):
            return text
        rest = rest[len(compact(gap)):]
        choices = sorted((name, text[start:end]), key=len, reverse=True)
        value = next((v for v in choices if rest.startswith(v)), None)
        if not value:
            return text
        pieces.extend((gap, value))
        rest = rest[len(value):]
        pos = end
    return "".join(pieces) + text[pos:] if rest == compact(text[pos:]) else text
