"""Replay fixed, synthetic speech at different insertion points on a Mac."""

import argparse
from pathlib import Path

from benchmarks.agent import private_home, test_app, trial
from benchmarks.tasks import as_pcm, cases, load

# Prefix, selection, suffix, then the expected change to the dictation's ending.
# None = keep the whole dictation. "" = omit the stop, use the existing closer.
CASES = (
    ("open", "p05", "备注（", "", "", "）"),
    ("pair", "p05", "备注（", "", "）。请确认。", ""),
    ("selected", "p05", "🚲 备注（", "旧🚀", "），可以上门。", ""),
    ("stop", "p05", "备注（", "", "。", "）"),
    ("plain", "p05", "备注：", "", "", None),
    ("closed", "p05", "之前（已确认）。", "", "", None),
    ("continued", "p05", "备注（注意，", "", "", "）"),
    ("question", "p04", "想问一句（", "", "", "）"),
    ("question-pair", "p04", "想问一句（", "", "）", ""),
    ("ascii", "n05", "电量(", "", "", ")"),
    ("ascii-pair", "n05", "电量(", "旧数据", ")。", ""),
    ("code", "n02", "柜号（", "", "", "）"),
    ("negation", "p02", "建议（", "", "，避免重复。", "）"),
    ("heading", "p01", "计划（", "", "）已确认。", ""),
    ("quantity", "n03", "说明（", "旧数据", "", "）"),
    ("repair", "r01", "备注（", "", "", "）"),
    ("nonempty", "b04", "安排（", "", "见面）", ""),
    ("middle", "n03", "共计（", "", "），详见公告。", ""),
    ("paragraph", "p01", "行程（", "", "\n下一段", "）"),
    ("normal", "p02", "提示：", "", "", None),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--native",
        action="store_true",
        help="Use a separate hidden AX editor on an unlocked Mac",
    )
    args = p.parse_args()
    args.system, args.offscreen = "qwen", not args.native
    args.cache = Path.home() / ".cache/self-harness/benchmarks"
    audio = load()
    references = {item["id"]: item["expected"] for item in cases()}
    passed = exact = 0
    with private_home(args.cache) as home, test_app(home, args) as editor:
        app = editor[0]
        for label, key, left, old, right, ending in CASES:
            expected = references[key]
            if ending is not None:
                expected = expected.removesuffix("。") + ending
            item = {
                "id": label,
                "before": left,
                "replace": old,
                "after": right,
                "expected": expected,
            }
            row, result = trial(*editor, item, as_pcm(audio[key]), True)
            # Test the boundary operation independently of ASR punctuation.
            # Keep the fixed reference score as well, including internal commas.
            original = app.repeat_text
            insertion = (
                original if ending is None else original.removesuffix("。") + ending
            )
            ok = (
                not row["fallback"]
                and result == left + insertion + right
                and all(
                    row[k]
                    for k in (
                        "content",
                        "landed",
                        "intact",
                        "single_event",
                        "matched_readback",
                        "clipboard_restored",
                    )
                )
            )
            print(label, "boundary", ok, "exact", row["exact"], flush=True)
            passed += ok
            exact += row["exact"]
    print(f"Boundary {passed}/{len(CASES)}, exact {exact}/{len(CASES)}")
    if passed != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
