"""Build the self-contained editor comparison page from reviewed synthetic audio."""

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

from benchmarks.tasks import PAGE, PIN, VERSION, build_assets, cases, load, suite_id

TEMPLATE = Path(__file__).with_name("compare.html")


def render(audio):
    if suite_id(audio) != PIN:
        raise ValueError("Only the reviewed synthetic suite may be published")
    payload = {
        "version": VERSION,
        "cases": cases(),
        "sha256": PIN,
        "audio": {k: base64.b64encode(v).decode("ascii") for k, v in audio.items()},
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    page = TEMPLATE.read_text(encoding="utf8").replace("__SUITE__", data)
    (script,) = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return page.replace("__HASH__", digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--takes",
        type=Path,
        help="Reviewed TTS takes, otherwise reuse the embedded audio",
    )
    p.add_argument("--output", type=Path, default=PAGE)
    args = p.parse_args()
    audio = build_assets(args.takes) if args.takes else load()
    args.output.write_text(render(audio), encoding="utf8")
    print(suite_id(load(args.output)))


if __name__ == "__main__":
    main()
