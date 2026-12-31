"""Small, manually punctuated Chinese fixture. F1 scores exact punctuation plus position."""
import re
from time import monotonic
from statistics import median
from layout import format_text, QWEN
from inference import Engine

SAMPLES = [
    "后天下午有空吗？我想请你一起去看展。",
    "昨天下单的雨伞到了。你想要蓝色的，还是绿色的？",
    "请先量一下窗框的宽度，再看看布料够不够。",
    "先别开烤箱，等面团发好再说。",
    "我说的是两斤，不是两公斤。你再称一次好吗？",
    "今天的风小了，我们还去湖边放风筝吗？",
    "附近有修车铺吗？几点关门？能换轮胎吗？",
    "书架还剩下一层，放相册正合适。",
    "等第一班车开走，我们再到站台上去。这样人少一点。",
    "这批海报是怎么印的？用的是丝网印刷吗？颜色真鲜艳！",
    "在表格里按 Tab，光标会移到哪里？",
    "如果明天下雨，我们就在室内排练。另外，别忘了带乐谱。",
]
MARKS = re.compile("[。？！，、；：,!?;:]")
def marks(text):
    result = set()
    pos = 0
    for c in text.translate(str.maketrans(",!?:;", "，！？：；")):
        if MARKS.fullmatch(c):
            result.add((pos,c))
        elif not c.isspace():
            pos += 1
    return result

def evaluate(model):
    engine = Engine()
    times = []
    correct = predicted = total = exact = 0
    for i, sample in enumerate([SAMPLES[0]] + SAMPLES):
        raw = MARKS.sub("",sample)
        start = monotonic()
        result = format_text(raw,model,engine)
        if i == 0:
            continue
        times.append(monotonic()-start)
        a,b = marks(sample),marks(result)
        correct += len(a & b)
        predicted += len(b)
        total += len(a)
        exact += a == b
    print(model, 'median',round(median(times),3),'correct',correct,'predicted',predicted,'ref',total,
          'micro-F1', round(2*correct/(total+predicted),3),'exact',exact, '/',len(SAMPLES), flush=True)

if __name__ == '__main__':
    import sys
    for m in sys.argv[1:] or [QWEN]:
        evaluate(m)
