"""Build a local, menu-only macOS launcher linked to this checkout's two virtualenvs."""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_APP = Path.home() / "Applications" / "RSI 语音输入法.app"
BUNDLE = "local.selfharness.dictation"

LAUNCHER = r"""
#include <Python.h>
#include <unistd.h>
#include <sys/stat.h>
int main(int argc, char** argv) {
    umask(0077);
    if (chdir(ROOT)) return 2;
    char *args[] = { ROOT "/.venv/bin/python", ROOT "/voice.py", NULL };
    return Py_BytesMain(2, args);
}
"""


def run(*args):
    subprocess.run([str(x) for x in args], check=True)


def build(app, bundle):
    if sys.platform != "darwin" or sys.version_info[:2] != (3, 12):
        raise SystemExit("请在 macOS 上使用 .venv/bin/python（Python 3.12）构建。")
    if (
        Path(sys.prefix).resolve() != (ROOT / ".venv").resolve()
        or not (ROOT / ".venv-mlx/bin/python").is_file()
    ):
        raise SystemExit(
            "请先按 README 准备两个环境，再运行 .venv/bin/python build_app.py"
        )
    if (
        app.suffix != ".app"
        or app.is_symlink()
        or not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", bundle)
    ):
        raise SystemExit("请指定有效的应用路径和标识。")
    app.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if app.exists():
        metadata = app / "Contents/Info.plist"
        if (
            not metadata.is_file()
            or plistlib.loads(metadata.read_bytes()).get("CFBundleIdentifier") != bundle
        ):
            raise SystemExit("目标位置已有其他应用。请用 --output 选择一个空闲路径。")
    with tempfile.TemporaryDirectory(dir=app.parent, prefix=".self-harness-") as tmp:
        d = Path(tmp)
        out = d / "Staged.app"
        contents = out / "Contents"
        exe = contents / "MacOS/Dictation"
        res = contents / "Resources"
        exe.parent.mkdir(parents=True)
        res.mkdir()
        info = {
            "CFBundleExecutable": exe.name,
            "CFBundleIdentifier": bundle,
            "CFBundleIconFile": "Wave",
            "CFBundleName": "RSI",
            "CFBundleDisplayName": "RSI 语音输入法",
            "CFBundleVersion": "1",
            "CFBundleShortVersionString": "0.5.0",
            "CFBundlePackageType": "APPL",
            "NSMicrophoneUsageDescription": "按下录音快捷键后，使用麦克风在这台 Mac 上听写。",
            "NSHighResolutionCapable": True,
            "LSUIElement": True,
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        src = d / "main.c"
        src.write_text(LAUNCHER, encoding="utf8")
        lib = Path(sysconfig.get_config_var("LIBDIR"))
        run(
            "clang",
            src,
            "-I" + sysconfig.get_path("include"),
            "-L" + str(lib),
            "-lpython3.12",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            lib,
            "-DROOT=" + json.dumps(str(ROOT), ensure_ascii=False),
            "-o",
            exe,
        )
        icon = d / "Wave.iconset"
        icon.mkdir()
        run("swift", ROOT / "icon.swift", d / "art.png")
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                run("sips", "-Z", size * scale, d / "art.png", "--out", icon / name)
        run("iconutil", "-c", "icns", icon, "-o", res / "Wave.icns")
        run("codesign", "--force", "--sign", "-", out)
        run("codesign", "--verify", "--strict", out)
        old = d / "Previous.app"
        if app.exists():
            app.rename(old)
        try:
            out.rename(app)
            run("codesign", "--verify", "--strict", app)
        except BaseException:
            if not out.exists() and app.exists():
                app.rename(out)
            if old.exists():
                old.rename(app)
            raise
    print("已构建", app)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_APP)
    parser.add_argument("--bundle-id", default=BUNDLE)
    args = parser.parse_args()
    build(Path(os.path.abspath(args.output.expanduser())), args.bundle_id)
