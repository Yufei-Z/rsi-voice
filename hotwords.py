"""Optional spelling hints from the local, user-editable vocabulary."""
import re

QUOTES = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|`[^`]*`')


def outside_quotes(text, change):
    parts = []
    start = 0
    for span in QUOTES.finditer(text):
        parts.extend((change(text[start:span.start()]), span[0]))
        start = span.end()
    return "".join(parts) + change(text[start:])


def prompts(entries):
    return list(dict.fromkeys(e.partition("=")[0].strip() for e in entries if e.partition("=")[0].strip()))


def term_pattern(term):
    word = r'[ \t]+'.join(map(re.escape, term.split()))
    word = re.sub(r'(?<=[\u3400-\u9fff])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u3400-\u9fff])', lambda _:r'[ \t]*',word)
    return re.compile(r'(?<![a-zA-Z0-9_])' + word + r'(?![a-zA-Z0-9_])', re.I)


def apply_aliases(text, entries):
    """Allow explicit pronunciation variants only near another configured term."""
    names = prompts(entries)
    aliases = {}
    for entry in entries:
        name, sep, alias = (s.strip() for s in entry.partition('='))
        if sep and name and alias:
            aliases[alias] = name
    if not aliases:
        return text
    patterns = {n:term_pattern(n) for n in names}
    def apply(span):
        def replace(m):
            window = span[max(0, m.start()-60):m.start()] + ' ' + span[m.end():m.end()+60]
            if any(p.search(window) for n,p in patterns.items() if n != name):
                return name
            return m[0]
        for alias,name in aliases.items():
            span = term_pattern(alias).sub(replace, span)
        return span
    return outside_quotes(text, apply)


def echoes_prompt(text, terms):
    # A near-silent recording can cause ASR to recite its entire prompt.
    def normalized(s):
        return re.sub(r'[\W_]+', '', s).casefold()
    if not terms or len(terms) < 2:
        return False
    output = normalized(text)
    words = [normalized(term) for term in terms]
    # Require several ordered terms and little other content. Re-decode
    # without hints instead of deleting any potentially spoken words.
    # A short list of three spoken terms may legitimately be the first
    # three entries of a much larger personal vocabulary.
    size = min(4 if len(words) >= 8 else 3, len(words))
    return bool(output and any(''.join(words[i:i+size]) in output for i in range(len(words)-size+1))
                and len(output) <= len(''.join(words))*1.25+2)
