"""Local MLX inference process. The UI talks to one serial worker over pipes."""
import contextlib
import json
import logging
import os
import select
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/dictation-eval"
QASR = "Qwen3-ASR-1.7B-4bit"
WHISPER = "Whisper Turbo Q4"


def offline_environment():
    # The installer and benchmark downloader are separate, opt-in commands.
    return {
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "DO_NOT_TRACK": "1",
    }


def local_model(folder):
    """Fail locally instead of letting a library interpret a missing path as a model ID."""
    if not (folder / "config.json").is_file() or not any(
        (folder / name).is_file() for name in ("model.safetensors", "weights.npz", "weights.safetensors")
    ):
        raise FileNotFoundError(f"缺少本地模型 {folder.name}，请先运行模型下载脚本")
    return str(folder)


class Engine:
    def __init__(self):
        self.process = None
        self.last_asr_hints = None

    def close(self):
        child, self.process = self.process, None
        if child is not None:
            child.stdin.close()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdout.close()

    def request(self, **payload):
        if self.process is None or self.process.poll() is not None:
            self.process = subprocess.Popen([ROOT / ".venv-mlx/bin/python", __file__],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                env={**os.environ, **offline_environment()})
        child = self.process
        child.stdin.write(json.dumps(payload) + "\n")
        child.stdin.flush()
        timeout = 5 if "repair" in payload or (payload.get("warm") and payload.get("model") != QASR) else 90
        if not select.select([child.stdout], [], [], timeout)[0]:
            child.kill()
            child.wait()
            raise TimeoutError("模型响应超时")
        line = child.stdout.readline()
        if not line:
            raise RuntimeError("模型进程已退出")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        if "asr_hints" in response:
            self.last_asr_hints = response["asr_hints"]
            logging.info("ASR hotwords configured=%d chunks=%s", len(payload.get("hotwords") or ()),
                         ",".join(self.last_asr_hints))
        return response["text"]


def serve():
    os.environ.update(offline_environment())
    import mlx.core as mx
    from layout import messages, QWEN, REFINER
    from asr_hints import transcribe
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def asr(name):
        from mlx_audio.stt import load
        return load(local_model(CACHE / name))

    @lru_cache(maxsize=1)
    def formatter(name):
        import mlx_lm
        return mlx_lm.load(local_model(CACHE / name))

    @lru_cache(maxsize=1)
    def refiner():
        from benchmarks.refiner import prepare, generator
        from refinement import FOLDER
        return generator(FOLDER / "refiner", prepare(FOLDER, fetch=False))

    def compute(model, audio=None, text=None, warm=False, hotwords=None, pcm=None, context="", hints=None, bias=True, edit=None, following="", repair=None):
        if warm and model == QWEN:
            formatter(QWEN)
            return "ready"
        if warm:
            asr(model).generate(mx.zeros((16000,)), language="Chinese", max_tokens=4)
            return "ready"
        if audio is not None or pcm is not None:
            import base64
            import wave
            import numpy as np
            if pcm is not None:
                raw = base64.b64decode(pcm)
            else:
                with wave.open(audio) as wav:
                    raw = wav.readframes(wav.getnframes())
            data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
            limit = min(2048, 96 + len(data) // 900)
            return transcribe(asr(model), data, hotwords, limit, bias=bias)
        if model == REFINER:
            return refiner()(text)
        import mlx_lm
        net, tokenizer = formatter(model)
        if repair is not None or edit is not None:
            if repair is not None:
                from self_repair import repair_messages
                conversation = repair_messages(repair)
            else:
                from edit_intent import classifier_messages
                conversation = classifier_messages(edit)
            prompt = tokenizer.apply_chat_template(conversation, tokenize=False,
                            add_generation_prompt=True, enable_thinking=False)
            # Prefill the complete prompt. Reusing a split prefix changed
            # borderline decisions on the quantized hybrid model.
            return mlx_lm.generate(net, tokenizer, prompt=prompt, max_tokens=4, verbose=False).strip()
        prompt = tokenizer.apply_chat_template(messages(text, context, hints, following), tokenize=False,
                         add_generation_prompt=True, enable_thinking=False)
        output = mlx_lm.generate(net, tokenizer, prompt=prompt, max_tokens=512, verbose=False)
        return output.split("</think>")[-1].strip()

    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = compute(**json.loads(line))
            if isinstance(result, tuple):
                answer = {"text":result[0], "asr_hints":result[1]}
            else:
                answer = {"text":result}
        except Exception as exc:
            answer = {"error":str(exc)[:300]}
        print(json.dumps(answer), flush=True)
        del line, answer
        result = None


if __name__ == "__main__":
    serve()
