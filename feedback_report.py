"""A static local report. No requests, scripts, full transcripts or draft excerpts."""

import json
from collections import Counter
from html import escape

from feedback import AUDIO_KEY, MAX_AGE, MAX_PENDING, REPORTS, atomic_write

PAGE = REPORTS / "优化报告.html"
DATA = REPORTS / "评测结果.json"


def prioritized(paths):
    """Preserve recency within a category. Never add paths from the index."""
    from feedback import digest
    try:
        groups = json.loads(DATA.read_text(encoding="utf8"))["preferences"]["priority"]
        early, risk = set(groups["asr"]), set(groups["risk"])
    except (OSError, ValueError, KeyError, TypeError):
        return paths

    def rank(path):
        tag = digest(path.name)
        return 0 if tag in early else 1 if tag in risk else 2

    return sorted(paths, key=rank)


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
    preference = ""
    trial = data.get("preferences", {})
    if trial.get("blocked"):
        preference = "<section><h2>个人偏好试算</h2><p>盲听清单无法校验，已跳过本轮试算。</p></section>"
    elif trial.get("used"):
        def pair(row):
            return f"{row['wins']} / {row['ties']} / {row['worse']}"
        policy = data.get("period_policy", {})
        status = "验证通过，可在菜单关闭个人偏好" if policy.get("active") else "尚未启用"
        period = (
            f'<p><b>空白框短句省略句号 · {status}</b><br>'
            f'已明确确认 {policy.get("confirmed", 0)} 种不同短句，后续跨天验证 {policy.get("later", 0)} 种，'
            f'反例 {policy.get("conflicts", 0)} 段。确认两条，再用之后录下的两条验证，发现反例即停用。'
            '只处理空白框中 2 至 30 字的中文陈述句，不改问号、数字、否定和方向词。</p>'
        )
        check = table(
            ["尝试的规则", "较早改稿", "后续改稿", "净省编辑数", "另影响未标注段", "建议"],
            [(r["name"], pair(r["early"]), pair(r["later"]),
              r["early"]["saved"] + r["later"]["saved"], r["unlabelled"], r["verdict"])
             for r in trial["trials"]],
        )
        cutoff = (f"按录音日期分组，{esc(trial['cut'])} 当天及以前为较早改稿，其余用于回看。"
                  if trial["days"] > 1 else "还只有一天的记录，等另一天的改稿再判断。")
        risk = "、".join(f"{esc(name)} {n} 段" for name, n in trial["risk"].items())
        places = "、".join(f"{esc(name)} {n} 段" for name, n in trial["places"].items())
        risk_line = f"<p>{risk}有改动，可能是在补充意思。优先回听，暂不替换这些词。各类可重叠。</p>" if risk else ""
        scene_line = f"<p>可核对插入位置的改稿中有{places}。早期记录没有位置分类。</p>" if places else ""
        groups = trial.get("priority", {})
        queue_line = (
            f"<p>「复核修改」优先显示 {len(groups.get('asr', []))} 段疑似识别纠错，"
            f"随后是 {len(groups.get('risk', []))} 段需要核实原意的改稿。每段仅归入一组。</p>"
            if groups.get("asr") or groups.get("risk") else ""
        )
        recurring = trial.get("repeated", {})
        discovered = recurring.get("patterns", [])
        pattern_line = ""
        if discovered:
            details = table(
                ["跨天重复的修改", "录音数", "天数", "次日起一律照改，改善 / 持平 / 变差"],
                [(item["name"], item["clips"], item["days"],
                  " · ".join(f"{name} {pair(count)}" for name, count in item["later"].items()) or "仅统计")
                 for item in discovered],
            )
            pattern_line = (
                '<h3 id="recurring">哪些改法在不同天出现过</h3>' + details
                + '<p>同一段最多计一次。手动输入括号属于排版，只计次数。对其他替换或删除句末标点的改法，从首次出现的次日开始，'
                  '拿所有有相同结尾的改稿试算，包括原来没有改这个标点的录音。'
                  '有括号位置记录时分开显示。只展现跨天重复的改法，结果可能偏乐观，不能据此自动套用。</p>'
            )
        if recurring.get("suspected"):
            pattern_line += (
                f'<p>疑似识别纠错有 {recurring["suspected"]} 处，'
                f'其中同一写法改成同一新写法、且跨天出现的有 {recurring["recurring"]} 种。'
                '这里只计数，不把修改内容放进报告或词表。</p>'
            )
        counts = trial.get("repairs", {})
        repair_line = (
            f'<p>目前记录中有 {counts.get("examined", 0)} 段可检查的非敏感原稿。'
            f'{counts.get("signals", 0)} 段出现明确改口或犹豫后重说的结构，'
            f'{counts.get("eligible", 0)} 段符合当前规则。实际记录到 {counts.get("accepted", 0)} 次纠正，'
            f'{counts.get("vetoed", 0)} 次否决，{counts.get("unavailable", 0)} 次模型不可用。'
            '历史稿只检查形式，不代表纠正是否准确。</p>'
            if counts else ""
        )
        preference = (
            '<section id="preferences"><h2>个人偏好试算</h2>'
            f'<p>用 {trial["used"]} 段改稿、{trial["changes"]} 处差异试算。'
            f'{trial["only_stop"]} 段仅删了句末标点。固定盲听 {trial["blind"]} 段已隔离，'
            f'其中有 {trial["blind_edits"]} 段改稿。另跳过 {trial["excluded"]} 段长文。{cutoff}</p>'
            '<p>每组三个数字依次是更接近改稿 / 持平 / 更远的段数。只计会发生变化的段落。'
            '负数表示要多改几个字。未标注段只估算影响面，不参与判断。</p>'
            + check + scene_line + period + risk_line + queue_line + pattern_line + repair_line
            + '<p>这张表只做本地试算，不会改动上屏文字。两个时间段各改善至少两段且没有变差，'
              '才标为「值得复核」。记录可能包含补充、改主意或漏记，不能当作日常准确率。</p></section>'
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
<title>RSI · 听写优化报告</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f8;color:#152c40;font:15px/1.65 -apple-system,BlinkMacSystemFont,sans-serif}}
main{{max-width:1020px;margin:auto;padding:36px 4% 60px}}header{{padding:28px 30px;background:linear-gradient(113deg,#10243d,#146564);border-radius:22px;color:white}}
h1{{font-size:27px;margin:0}}small,span{{font-size:13px;opacity:.83}}section{{background:white;padding:22px 26px;border:1px solid #dde6ea;border-radius:17px;margin:16px 0}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-top:25px}}strong{{display:block;color:#91f1d6;font-size:27px}}
h2{{font-size:19px;margin:0 0 12px}}p,footer{{font-size:14px;color:#52697a}}ul{{padding-left:21px;margin-bottom:5px}}li{{margin:8px 0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
td,th{{text-align:left;white-space:nowrap;padding:10px;border-bottom:1px solid #e4ebed}}th{{color:#57717b;background:#eff6f6}}td:first-child{{font-weight:550}}li::marker{{color:#148375}}
@media(max-width:580px){{.cards{{grid-template-columns:1fr 1fr}}section,header{{padding:18px}}}}
</style><main><header><h1>RSI · 听写优化报告</h1><small>{esc(data["at"])} 更新　·　仅在这台 Mac 上处理</small><div class=cards>{cards}</div></header>
<section><h2>优先改进</h2><ul>{directions}</ul></section>
<section><h2>修改反馈</h2>{changes}<p>{stages}</p><p>直接在原输入框修改即可。复核是可选步骤，整段评测使用明确确认的纠错和正确原稿。仅改措辞的记录可用于学习大小写和中英间距。</p>{intents}</section>
{preference}
{audit}
<section>{results("terms", "重点词回放")}<p>只对比指定词的顺序和次数。编辑数包括误写、遗漏和多写，越低越好。方向错误单独按录音计数。</p>{detail}</section>
<section>{results("full", "整段纠错回放")}<p>整段评测另查方向词、否定和数字变化。字符编辑数忽略大小写和标点。标点 F1 同时比较位置和类型，越高越好。</p></section>
<section><h2>录音与等待时间</h2><p>共有 {overview["logged"]} 条可关联的听写记录，去重后有 {overview["audio"]} 条录音可用。{overview["early"]} 条在开头 120 毫秒内已有较强声音，可能存在起音风险。这个指标不能证明录音缺字。</p>
<p>历史记录中，识别和排版耗时之和的中位数为 {overview["median_ms"]} ms，P95 为 {overview["p95_ms"]} ms。它不包含粘贴等待。</p></section>
<footer>本次仅评测有明确参照的样本，偏向历史难例，不能推算日常准确率。回放使用完整录音，不读取当前窗口或历史输入框前文。未回放 {data["missing"]} 条。耗时为单机参考，受模型加载和系统负载影响。{esc(data["replayed_at"])}</footer></main></html>"""


def render(data, names):
    atomic_write(PAGE, html(data, names))
