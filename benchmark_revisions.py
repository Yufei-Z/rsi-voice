"""Local replay on confirmed corrections. Never print the content or change history."""
from statistics import median
from time import monotonic
import re
from benchmark_layout import marks
from inference import QASR, WHISPER, Engine
from layout import AUTO, format_text
from revisions import references, vocabulary
from hotwords import apply_aliases
from voice import recognize


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a,1):
        current = [i]
        for j,y in enumerate(b,1):
            current.append(min(previous[j]+1,current[j-1]+1,previous[j-1]+(x!=y)))
        previous = current
    return previous[-1]


def score(pairs):
    edits = chars = hits = count = 0
    for text, ref in pairs:
        clean = lambda s: re.sub(r"[\W_]+","",s).casefold()
        edits += distance(clean(text), clean(ref))
        chars += len(clean(ref))
        a,b = marks(text),marks(ref)
        hits += len(a & b)
        count += len(a)+len(b)
    return {"字符编辑率":round(edits/chars,4) if chars else None,
            "标点F1":round(2*hits/count,4) if count else None}


def main():
    rows = references()
    valid = {path:r for path,r in rows.items() if path.is_file() and not path.is_symlink()}
    print(f"已确认 {len(rows)} 条，可重放 {len(valid)} 条。只评测修订过的样本。")
    if not valid:
        return
    print("原输出",score((r["original"],r["corrected"]) for r in valid.values()))
    engine = Engine()
    try:
        terms = vocabulary()
        for name in (QASR, WHISPER):
            for words in ([[],terms] if terms else [[]]):
                pairs, latencies = [], []
                def predict(path):
                    raw = recognize(path,name,engine,words)
                    return format_text(apply_aliases(raw,words),AUTO,engine)
                predict(next(iter(valid)))
                for path, row in valid.items():
                    t = monotonic()
                    pairs.append((predict(path), row["corrected"]))
                    latencies.append(monotonic()-t)
                print(name, "热词数",len(words),score(pairs),"耗时中位数",round(median(latencies),3),flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
