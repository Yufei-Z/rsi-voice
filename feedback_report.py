"""A static local report. No requests, scripts, full transcripts or draft excerpts."""

import json
from collections import Counter
from html import escape

from feedback import AUDIO_KEY, MAX_AGE, MAX_PENDING, REPORTS, atomic_write

PAGE = REPORTS / "优化报告.html"
DATA = REPORTS / "评测结果.json"


def review_queue():
    try:
        items = json.loads(DATA.read_text(encoding="utf8"))["overview"]["review"]
        return [
            (item["audio"], item["reason"])
            for item in items
            if AUDIO_KEY.fullmatch(item["audio"]) and isinstance(item["reason"], str)
        ]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def html(data, names):
    def esc(value):
        return escape(str(value))

    def table(columns, rows):
        head = "".join(f"<th>{esc(x)}</th>" for x in columns)
        body = "".join("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in row) + "</tr>" for row in rows)
        return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    def results(key, title):
        values = data[key]
        if not values:
            return f"<h2>{title}</h2><p>暂无可评测样本。</p>"
        full = key == "full"
        cols = (
            ["方案", "录音", "方向等关键项错误", "识别编辑数", "排版后编辑数", "标点 F1", "中位耗时"]
            if full
            else ["方案", "录音", "方向错误或遗漏", "重点词编辑数", "中位耗时"]
        )
        rows = []
        for mode, x in values.items():
            values = [names[mode], x["n"], x["risk"], f"{x['asr_errors']} / {x['count']}"]
            if full:
                values.extend(
                    [f"{x['errors']} / {x['count']}", x["f1"] if x["f1"] is not None else "—"]
                )
            rows.append(values + [str(x["ms"]) + " ms"])
        return f"<h2>{title}</h2>" + table(cols, rows)

    overview = data["overview"]
    cards = "".join(
        f"<div><span>{label}</span><strong>{value}</strong></div>"
        for label, value in [
            ("可用录音", overview["audio"]),
            ("自动捕捉待复核", data["pending"]),
            ("整段确认", data["verified"]),
            ("重点词样本", len(data["cases"])),
        ]
    )
    directions = "".join("<li>" + esc(x) + "</li>" for x in data["advice"])
    detail = table(
        ["录音时间", "需核对的词", "记录原文", "当前方案回放", "结果"],
        [
            [
                c["time"],
                " · ".join(c["expected"]),
                " · ".join(c["original"]) or "未命中",
                (" · ".join(c["observed"]) or "未命中") if c["available"] else "未回放",
                ("待改进" if c["errors"] else "通过") if c["available"] else "跳过",
            ]
            for c in data["cases"]
        ],
    )
    changes = table(
        ["来源", "条数", "改动类型", "具体变化"],
        [
            [
                label,
                data[key],
                "　".join(f"{t} × {n}" for t, n in data["categories"][key].items()) or "—",
                "　".join(f"{t} × {n}" for t, n in data["patterns"][key].items()) or "—",
            ]
            for key, label in [("verified", "整段确认"), ("pending", "未确认"), ("style", "仅措辞偏好")]
        ],
    )
    stages = "　".join(f"{esc(k)} × {v}" for k, v in data.get("stages", {}).items())
    intents = ""
    if data.get("edit_counts"):
        counts = data["edit_counts"]
        intents = (
            f"<h2>自动捕捉的 {sum(counts.values())} 处改动</h2>"
            + table(["初步判断", "修改处数"], counts.items())
            + "<p>一条听写可以包含多处不同修改。按修改前后的文字、读音和本地小模型推测，"
              "不代表已核实原音。菜单栏 → 反馈与优化 → 今天的修改 可查看当日片段。</p>"
        )
    queue = Counter(item["reason"] for item in overview.get("review", []))
    if data.get("pending_days"):
        days = sorted(data["pending_days"].items(), reverse=True)
        intents += (
            "<h2>最近的修改记录</h2>"
            + table(["修改日期", "待复核听写", "修改处数"],
                    [(d, v["clips"], v["changes"]) for d, v in days])
            + f"<p>每段录音只计最新一次保存的差异，最多保留 {MAX_AGE // 86400} 天、{MAX_PENDING} 段。"
              "复核、撤销、过期的记录会退出此表。未能核对输入框的修改也不会出现在这里。</p>"
        )
    audit = ""
    if queue:
        audit = (
            "<section><h2>值得回听的录音</h2>"
            + table(["筛选依据", "录音数"], queue.items())
            + "<p>这些是待核实的线索。可在菜单栏 → 反馈与优化 → 抽查易错录音中回听并确认。最多显示 20 条，未确认前不计入整段成绩。</p></section>"
        )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>听写 · 优化报告</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f8;color:#152c40;font:15px/1.65 -apple-system,BlinkMacSystemFont,sans-serif}}
main{{max-width:1020px;margin:auto;padding:36px 4% 60px}}header{{padding:28px 30px;background:linear-gradient(113deg,#10243d,#146564);border-radius:22px;color:white}}
h1{{font-size:27px;margin:0}}small,span{{font-size:13px;opacity:.83}}section{{background:white;padding:22px 26px;border:1px solid #dde6ea;border-radius:17px;margin:16px 0}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-top:25px}}strong{{display:block;color:#91f1d6;font-size:27px}}
h2{{font-size:19px;margin:0 0 12px}}p,footer{{font-size:14px;color:#52697a}}ul{{padding-left:21px;margin-bottom:5px}}li{{margin:8px 0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
td,th{{text-align:left;white-space:nowrap;padding:10px;border-bottom:1px solid #e4ebed}}th{{color:#57717b;background:#eff6f6}}td:first-child{{font-weight:550}}li::marker{{color:#148375}}
@media(max-width:580px){{.cards{{grid-template-columns:1fr 1fr}}section,header{{padding:18px}}}}
</style><main><header><h1>听写 · 优化报告</h1><small>{esc(data["at"])} 更新　·　仅在这台 Mac 上处理</small><div class=cards>{cards}</div></header>
<section><h2>优先改进</h2><ul>{directions}</ul></section>
<section><h2>修改反馈</h2>{changes}<p>{stages}</p><p>直接在原输入框修改即可。复核是可选步骤，整段评测使用明确确认的纠错和正确原稿。仅改措辞的记录可用于学习大小写和中英间距。</p>{intents}</section>
{audit}
<section>{results("terms", "重点词回放")}<p>只对比指定词的顺序和次数。编辑数包括误写、遗漏和多写，越低越好。方向错误单独按录音计数。</p>{detail}</section>
<section>{results("full", "整段纠错回放")}<p>整段评测另查方向词、否定和数字变化。字符编辑数忽略大小写和标点。标点 F1 同时比较位置和类型，越高越好。</p></section>
<section><h2>录音与等待时间</h2><p>共有 {overview["logged"]} 条可关联的听写记录，去重后有 {overview["audio"]} 条录音可用。{overview["early"]} 条在开头 120 毫秒内已有较强声音，可能存在起音风险。这个指标不能证明录音缺字。</p>
<p>历史记录中，识别和排版耗时之和的中位数为 {overview["median_ms"]} ms，P95 为 {overview["p95_ms"]} ms。它不包含粘贴等待。</p></section>
<footer>本次仅评测有明确参照的样本，偏向历史难例，不能推算日常准确率。回放使用完整录音，不读取当前窗口或历史输入框前文。未回放 {data["missing"]} 条。耗时为单机参考，受模型加载和系统负载影响。{esc(data["replayed_at"])}</footer></main></html>"""


def render(data, names):
    atomic_write(PAGE, html(data, names))
