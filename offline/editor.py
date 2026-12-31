"""Replay labelled private recordings through the app, with a local, empty editor."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from benchmarks.agent import private_home, test_app, trial
from benchmarks.agent_report import SYSTEMS, safe_trial
from benchmarks.tasks import as_pcm, load


def run(real, home, args):
    # All app modules must resolve their state, vocabulary and logs under the
    # temporary profile. Only the evaluator reads from the original directory.
    from eval_feedback import history, load_audio
    from journal import DIRECTORY
    from offline.personal import (
        FOLDER,
        INDEX,
        EditorResult,
        paired,
        read_labels,
        read_manifest,
    )

    root = real / DIRECTORY.relative_to(home)
    folder = root / FOLDER.relative_to(DIRECTORY)
    if real == home or root.is_symlink() or folder.is_symlink():
        raise ValueError("Unsafe recording directory")
    spec = read_manifest(folder / INDEX)
    answers = read_labels(spec, args.score)
    entries = history(root, require_duration=True)
    args.offscreen = True
    with ExitStack() as stack:
        editor = None

        def predict(path):
            nonlocal editor
            # paired() validates ALL selected clips before the first prediction.
            if editor is None:
                editor = stack.enter_context(test_app(home, args))
                warm = as_pcm(load()["n01"])
                trial(*editor, {"id": "warm", "expected": ""}, warm, False)
            # No answer, original draft, path, or recording ID in the editor.
            metrics, text = trial(
                *editor, {"id": "blind", "expected": ""}, load_audio(path), True
            )
            return {args.system: EditorResult(text, safe_trial(metrics))}

        report = paired(spec, entries, answers, predict, root)
    report["说明"] = (
        "只对已标注的同一批录音计分。旧稿取自历史，候选用空白配置按原速写入隔离的原生文本框。"
        "不复现历史热词、光标、软件权限或真实麦克风。未上屏仍计入编辑数，耗时只统计已写入的段落。"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", required=True, type=Path, help="Blind review JSON")
    parser.add_argument("--system", choices=SYSTEMS[1:], default="qwen")
    args = parser.parse_args()
    real = Path.home()
    args.cache = real / ".cache/self-harness/benchmarks"
    with private_home(args.cache) as home:
        report = run(real, home, args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
