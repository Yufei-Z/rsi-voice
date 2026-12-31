"""Optional whole-transcript replay through an MLX dictation specialist, off the app path."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path

from benchmarks.evaluate import export, results, signature
from benchmarks.fetch import CACHE, aasr_records, download, valid
from inference import offline_environment

MODEL_VERSION = "e41ca3654e2fc325f4e015b9127763d4b5ded5b8"
BASE = f"https://huggingface.co/Andrew0425/AgenticASR-Refiner/resolve/{MODEL_VERSION}/mlx-int4/"
PROMPT_URL = "https://raw.githubusercontent.com/AnXMuy/AgenticASR/b0b80c53133237e682bf01b62edf013c4ddf5eaf/experiments/scripts/postprocess_asr.py"
PROMPT_SHA = "fdea3ede8400087f0b465f0a2884e8520d76418c059dbf50961d3fba52d5a811"
PARTS = {
    "chat_template.jinja": [
        9062,
        "7451a05cf1e28a79d97d7c0bc951028c0b1915119bf9046acd06a0e3d931f47c",
    ],
    "config.json": [
        1039,
        "8aed50ec8aa94f457aa7a6fc2e5c4463b3414964570fac005f1ca8d8ef8dc9bc",
    ],
    "generation_config.json": [
        220,
        "e7feb60aa6fc1f051c1ac1b780a21598b067f196ba7205e304c024703078af99",
    ],
    "model.safetensors": [
        675711614,
        "5f99fc91b86cc8fe7e22194059c88706fdcfa0f6620166e0aa6456ad5c5cc616",
    ],
    "model.safetensors.index.json": [
        39380,
        "b892a7333526cd1812513bcc4c5744a4ae6d7830fc84f4047f7a35a9c9c25785",
    ],
    "tokenizer.json": [
        9894271,
        "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81",
    ],
    "tokenizer_config.json": [
        609,
        "e00d566a4ca85cd0bf0d3ef7325d56dc179bc592a5b80e474446484fcad75d11",
    ],
}


def prepare(root, *, fetch):
    prompt_file = root / "upstream-prompt.txt"
    for name, (size, digest) in PARTS.items():
        path = root / "refiner" / name
        if fetch:
            download(BASE + name, path, digest, size)
        if not valid(path, digest):
            raise ValueError(
                f"Model file missing or corrupt: {name}. Run --fetch first."
            )
    if fetch:
        download(PROMPT_URL, prompt_file, PROMPT_SHA, 300000)
    if not valid(prompt_file, PROMPT_SHA):
        raise ValueError("Pinned prompt missing. Run --fetch first.")
    # Only take the string literal. Never import or execute the upstream script.
    for node in ast.parse(prompt_file.read_text(encoding="utf8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in node.targets
        ):
            prompt = ast.literal_eval(node.value)
            if isinstance(prompt, str) and 0 < len(prompt) < 2000:
                return prompt
    raise ValueError("System prompt not found")


def output_tag():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def source_hash(record):
    payload = [
        record["id"],
        record["signature"],
        record["qwen"]["text"],
        record["whisper"]["text"],
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def cleanup(reply):
    return reply.split("</think>")[-1].partition("<KEY>")[0].strip()


def generator(path, system_prompt):
    os.environ.update(offline_environment())
    import mlx_lm

    # MLX-LM 0.32.2's LlamaModel expects a flat field. Transformers stores
    # the model's actual rotary base in the nested rope_parameters object.
    config = json.loads((path / "config.json").read_text())
    rope = config["rope_parameters"]
    if rope["rope_type"] != "default":
        raise ValueError("Unexpected rotary configuration")
    model, tok = mlx_lm.load(
        str(path.resolve()), model_config={"rope_theta": rope["rope_theta"]}
    )

    def generate(text):
        if not text.strip():
            return ""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        tokens = tok.encode(prompt, add_special_tokens=False)
        answer = mlx_lm.generate(
            model, tok, prompt=tokens, max_tokens=512, verbose=False
        )
        return cleanup(answer)

    return generate


def run(root, system_prompt, pause_file=None):
    source = results(root / "aasr-results.jsonl", signature("aasr"))
    if {r["audio"] for r in aasr_records(root)} != set(source):
        raise ValueError("Complete the AASR-Bench replay first")
    path = root / "refined.jsonl"
    tag = output_tag()
    old = results(path, tag)
    if not set(old) <= set(source) or any(
        v["input_hash"] != source_hash(source[k]) for k, v in old.items()
    ):
        raise ValueError("Different input detected: choose a new cache directory")
    if len(old) == len(source):
        return
    generate = generator(root / "refiner", system_prompt)
    generate("准备两份啊不对三份午餐")
    print("refiner ready", len(source), "already processed", len(old), flush=True)
    start = time.monotonic()
    for idx, (key, rec) in enumerate(source.items()):
        if key in old:
            continue
        latest = {"id": key, "signature": tag, "input_hash": source_hash(rec)}
        for engine in ("qwen", "whisper") if idx % 2 == 0 else ("whisper", "qwen"):
            while pause_file is not None and pause_file.exists():
                time.sleep(1)
            t = time.monotonic()
            text = generate(rec[engine]["text"])
            latest[engine + "_refiner"] = {
                "text": text,
                "ms": round((time.monotonic() - t) * 1000, 3),
            }
        export(path, latest)
        if idx < 3 or (idx + 1) % 10 == 0:
            print(
                "refiner",
                idx + 1,
                len(source),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch and verify the pinned model and upstream prompt only",
    )
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    prompt = prepare(args.cache, fetch=args.fetch)
    if not args.fetch:
        run(args.cache, prompt, args.pause_file)
