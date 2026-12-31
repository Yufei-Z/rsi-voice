"""Rebuild the README figure from the public aggregate, without a plotting dependency."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmarks/results/aasr.json"
OUTPUT = ROOT / "docs/benchmark.svg"
PALETTE = {"ink": "#142c2d", "sub": "#506464", "edit": "#077564", "time": "#596f9b"}


def figure():
    result = json.loads(SOURCE.read_text(encoding="utf8"))["all"]
    systems = result["systems"]
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 442" width="960" height="442" role="img" aria-labelledby="title desc">',
        '<title id="title">中文口述的成稿编辑率和本机耗时</title>',
        '<desc id="desc">两组识别器各比较原稿、智能断句和 Refiner。两项均越小越好。数据见评测说明。</desc>',
        """<style>
        @media (prefers-color-scheme:dark) {
          .bg { fill:#142525 } .ink { fill:#f2faf5 } .sub { fill:#b6cac6 }
          .grid { stroke:#354947 } .edit { fill:#59cbb6 } .time { fill:#a5bff5 }
        }
        text { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; font-variant-numeric:tabular-nums }
        </style>""",
        '<rect width="960" height="442" rx="16" class="bg" fill="#f6f7f4"/>',
    ]

    def label(x, y, body, size=19, weight=500, color="ink", align="start"):
        rows.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'class="{color}" fill="{PALETTE[color]}" text-anchor="{align}">{body}</text>'
        )

    label(30, 46, "距离成稿还有多远？", 28, 650)
    label(
        930,
        44,
        f"AASR-Bench  ·  中文 {result['clips']} 段  /  M1 Pro",
        18,
        500,
        "sub",
        "end",
    )
    label(30, 94, "识别器", 18, 500, "sub")
    label(197, 94, "整理方式", 18, 500, "sub")
    label(328, 94, "成稿编辑率", 19, 650, "edit")
    label(661, 94, "推理耗时中位数（毫秒）", 19, 650, "time")
    for y in (110, 246, 382):
        rows.append(f'<path d="M30 {y}H930" class="grid" stroke="#dae2dd"/>')
    for group, (key, model, variant) in enumerate(
        [
            ("qwen", "Qwen3-ASR", "1.7B · 4-bit"),
            ("whisper", "Whisper", "large-v3-turbo · Q4"),
        ]
    ):
        y = 143 + group * 136
        label(30, y + 29, model, 22, 650)
        label(30, y + 55, variant, 16, 500, "sub")
        for suffix, name in [
            ("", "仅识别"),
            ("_auto", "智能断句"),
            ("_refiner", "Refiner"),
        ]:
            system = systems[key + suffix]
            edit = system["edit_pct"]
            ms = system["latency"]["p50_ms"]
            label(197, y, name)
            for start, width, color, right, value in [
                (328, 208 * edit / 40, "edit", 621, f"{edit:.2f}%"),
                (661, 195 * ms / 1500, "time", 930, f"{ms:,.0f}"),
            ]:
                if not 0 <= width <= right - start - 72:
                    raise ValueError("Adjust chart scales for the new results")
                rows.append(
                    f'<rect x="{start}" y="{y - 14}" width="{width:.2f}" '
                    f'height="15" rx="3" class="{color}" fill="{PALETTE[color]}"/>'
                )
                label(right, y, value, 19, 600, "ink", "end")
            y += 41
    label(
        30,
        418,
        "条形越短越好。成稿编辑率忽略标点，耗时包含识别和所选的整理步骤，模型已预热。",
        17,
        400,
        "sub",
    )
    return "\n".join([*rows, "</svg>", ""])


if __name__ == "__main__":
    OUTPUT.write_text(figure(), encoding="utf8")
