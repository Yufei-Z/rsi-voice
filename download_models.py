"""Explicit model installation. The menu app never invokes this module."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path.home() / ".cache"


@dataclass(frozen=True)
class Model:
    repository: str
    revision: str
    folder: Path
    weights: dict[str, str]


MODELS = {
    "asr": Model(
        "mlx-community/Qwen3-ASR-1.7B-4bit",
        "78a389c776a5483b2d0d4ea5494e11012e0d6159",
        ROOT / "dictation-eval/Qwen3-ASR-1.7B-4bit",
        {
            "model.safetensors": "9848eaf7a5c1589c671b35035ac27b72e248dd0c604eacae547e7e403d29db45"
        },
    ),
    "layout": Model(
        "mlx-community/Qwen3.5-2B-4bit",
        "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
        ROOT / "dictation-eval/Qwen3.5-2B-4bit",
        {
            "model.safetensors": "713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5"
        },
    ),
    "whisper": Model(
        "mlx-community/whisper-large-v3-turbo-q4",
        "660c343bbf4e52ac257f0b7d952e5388e6f93bef",
        ROOT / "mlx-models/whisper-large-v3-turbo-q4",
        {
            "weights.npz": "862bbc832b05f3f4ec19dd632b701d61a6d3f5c7906360a10d72a79870642a80"
        },
    ),
    "tts": Model(
        "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
        "41d3337e8b7f2843a75841595fc14e4b9a7a4b96",
        ROOT / "mlx-models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
        {
            "model.safetensors": "b696f4bf45f54497b6de758981e76f1410bd68af05a657477dee466b0202df1a",
            "speech_tokenizer/model.safetensors": "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
        },
    ),
}


def installed(model):
    # Verify all substantial weight files, not just the presence of the folder.
    if not (model.folder / "config.json").is_file():
        return False
    for name, expected in model.weights.items():
        path = model.folder / name
        if not path.is_file():
            return False
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                return False
    return True


def install(name, *, check=False, repair=False):
    model = MODELS[name]
    if not repair and installed(model):
        print(name, "权重校验通过", model.folder)
        return
    if check:
        raise SystemExit(
            f"{name} 权重不完整，请先运行 python download_models.py {name}"
        )
    if not repair and any((model.folder / n).exists() for n in model.weights):
        raise SystemExit(
            f"{name} 已有不同版本或不完整的权重，请先备份。重新下载可加 --repair。"
        )
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    from huggingface_hub import snapshot_download

    print(name, model.repository, model.revision, flush=True)
    snapshot_download(
        model.repository,
        revision=model.revision,
        local_dir=model.folder,
        allow_patterns=[
            "*.safetensors",
            "*.npz",
            "*.json",
            "*.txt",
            "*.jinja",
            "*.model",
            "LICENSE*",
            "README.md",
        ],
        force_download=repair,
        token=False,
        max_workers=3,
    )
    if not installed(model):
        raise SystemExit(f"{name} 下载后的权重校验失败")
    print("完成", model.folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="*", metavar="MODEL", help="asr layout (default), whisper or tts"
    )
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--check",
        action="store_true",
        help="Verify local model weights without network access",
    )
    flags.add_argument(
        "--repair",
        action="store_true",
        help="Redownload and replace selected weights and configs",
    )
    args = parser.parse_args()
    if any(n not in MODELS for n in args.names):
        parser.error("Choose from " + ", ".join(MODELS))
    for name in args.names or ["asr", "layout"]:
        install(name, check=args.check, repair=args.repair)
