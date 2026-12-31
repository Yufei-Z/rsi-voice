"""Conservative, transcript-only cleanup before spelling and punctuation."""
import re

from hotwords import outside_quotes

SOUND = re.compile(r"[嗯呃]+(?:[，,、… \t]*[嗯呃]+)*")
PAUSES = "，,；;…、 \t"
MENTION = re.compile(r"(?:回答|回复|答了?|念了?|写了?|发了?|读作|念作|写作|发音|"
                     r"比如说?|例如|语气词|口头禅|口癖词?|这个字|这个词|打了?个)"
                     r"[，,：:、 \t]*$")
LITERAL = ("这个字", "这个词", "这两个字", "的发音", "怎么写", "怎么读", "是什么意思",
           "一声", "了一声", "了一下", "了一句", "了几声", "了两声", "字", "声", "逆")
AGREEMENT = re.compile(r"(?:好(?:的|啊|呀)?|是的|是啊|对(?:的|啊)?|没错|可以|行|明白|收到|知道了|"
                       r"我知道|我同意|同意|没问题|没关系|确实|当然|谢谢)(?=$|[，,。！？!?；;\s])")
UNFINISHED = ("一个", "一种", "那种", "这种", "比较", "非常", "想要", "想把", "准备",
              "因为", "如果", "而是", "而不是", "就是", "的是", "包括", "觉得", "打算", "希望")


def _meaningful(out, sound, tail, after):
    # Protect replies, literal mentions and discussions of the sounds themselves.
    if MENTION.search(out) or after.startswith(LITERAL) or tail.startswith(("？", "?", "！", "!")):
        return True
    if re.search(r"[嗯呃](?:和|或是?|跟|与|还是|以及)$", out) or re.match(r"(?:和|或是?|跟|与|还是|以及)[嗯呃]", after):
        return True
    if re.search(r"(?:[我你他她]说了?|说了|说的是|一声)[，,：: ]*$", out):
        return True
    if out.endswith(("把", "将")) and after.startswith(("改成", "写成", "去掉", "删除", "删掉", "换成")):
        return True
    if out.endswith(("一个", "说")) and (not tail or tail[0] in "。！？，,；;" and not after.strip("。")):
        return True
    return sound.startswith("嗯") and AGREEMENT.match(after.lstrip("。"))


def _sounds(text):
    if not SOUND.search(text) or not re.search(r"[^嗯呃\s，,。；;、…]", text):
        return text
    out, pos = "", 0
    for m in SOUND.finditer(text):
        out += text[pos:m.start()]
        pos = m.end()
        tail = text[pos:]
        after = tail.lstrip(PAUSES)
        left = out.rstrip(PAUSES)
        if _meaningful(out, m[0], tail, after):
            out += m[0]
            continue
        # A trailing hesitation should not leave a dangling comma or two stops.
        if not after or after.startswith("。"):
            out = left
            pos += len(tail)-len(after)
            if after.startswith("。") and (not left or left.endswith(("。","！","？","!","?"))):
                pos += 1
            continue
        pos += len(tail)-len(after)
        # A restarted word can overlap the abandoned fragment. Require an
        # actual hesitation between the two, never reduce ordinary repetition.
        overlap = next((n for n in range(min(6,len(left)),1,-1)
                        if after.startswith(left[-n:]) and re.fullmatch(r"[\u3400-\u9fff]+",left[-n:])),0)
        if overlap and left == out and not re.search(r"[不没未无非别一二两三四五六七八九十]", left[-overlap:]):
            out = left[:-overlap]
        elif left.endswith(UNFINISHED):
            out = left
        elif left and left == out and tail.startswith(("，",",")) and left[-1] not in "。！？!?":
            out += "，"
        if out and out[-1].isalnum() and after[0].isascii() and after[0].isalnum():
            out += " "
    return out + text[pos:]


# Require evidence beyond a pause. A topic such as “这个，我觉得不错”
# can be followed by a comma and a complete clause.
RESTART = re.compile(r"(?P<word>[这那](?:个|些))[，,… \t嗯呃]*(?P=word)"
                     r"(?=[\u3400-\u9fffA-Za-z0-9])")
PLURAL = re.compile(r"([这那])个[，,… \t嗯呃]*(?=\1些[\u3400-\u9fffA-Za-z])")
CLASSIFIER = re.compile(r"([这那])个(?=(?:[两二三四五六七八九十几]|\d{1,2})个(?!月|小时|星期|礼拜)"
                        r"|一点(?:是|要|需要|很|非常))")
HESITANT = re.compile(r"[这那]个[，,… \t嗯呃]+")
LEAD = re.compile(r"(?:^|[，,。？！!?]|然后|所以|那|接下来)(?:我们|咱们|你们|我|你|大家)(?:打算|可以|应该|还是|就)?$")
RESUME = re.compile(r"(?:先|再|接着|继续|来|去|把|用|从|给|请|试着|看一下|讨论|分析|考虑|做一下|说一下|确认一下)")


def _references(text):
    def restart(m):
        if text[m.end():].startswith(("和", "还有", "都", "也", "或者", "这", "那")):
            return m[0]
        return m["word"]

    text = RESTART.sub(restart, text)

    def plural(m):
        if text[:m.start()].endswith(("把", "用", "看", "整理", "处理", "分析", "比较", "检查")):
            return ""
        return m[0]
    text = PLURAL.sub(plural, text)
    text = CLASSIFIER.sub(r"\1", text)

    def hesitation(m):
        left = text[:m.start()].rstrip(PAUSES + "嗯呃")
        right = text[m.end():]
        if LEAD.search(left) and RESUME.match(right):
            return ""
        opening = not left or left.endswith(("。", "！", "？", "!", "?"))
        if opening and re.search("[嗯呃]|那个", m[0]) and right.startswith(
                ("我想问一下", "我想请问", "请问一下", "我想说的是", "我们接下来先")):
            return ""
        return m[0]

    return HESITANT.sub(hesitation, text)


def clean_hesitations(text):
    def clean(span):
        return _sounds(_references(span))
    return outside_quotes(text, clean).strip() or text


def clean_after_punctuation(text):
    # A restored sentence boundary can reveal a fresh start mid-transcript.
    return outside_quotes(text, _references) if HESITANT.search(text) else text
