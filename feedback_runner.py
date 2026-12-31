"""Idle-only, local feedback evaluation. Recording always takes priority."""

import logging
import os
import signal
import subprocess
import time
from pathlib import Path

from feedback import REPORTS

ROOT = Path(__file__).resolve().parent
REQUEST = REPORTS / ".待评测"


class Evaluator:
    def __init__(self):
        self.proc = None
        self.level = self.active = 0
        self.due = 0
        self.attempts = 0
        self.message = ""
        if REQUEST.exists():
            self.request(2)

    def request(self, level=2):
        # 1 = update summary, 2 = evaluate new samples, 3 = force all replays
        if level >= 2:
            REPORTS.mkdir(mode=0o700, parents=True, exist_ok=True)
            REQUEST.touch(mode=0o600)
        self.level = max(self.level, level)
        self.attempts = 0
        self.due = time.monotonic() + (0 if level == 3 else 5)
        self.message = "等待空闲"

    def interrupt(self):
        if self.proc and self.proc.poll() is None and self.active:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.level = max(self.level, self.active)
            self.active = 0
            self.message = "等待空闲"

    def tick(self, now, busy):
        if self.proc and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            if self.active:
                if code == 0:
                    if self.active >= 2 and self.level < 2:
                        REQUEST.unlink(missing_ok=True)
                    self.message = "已更新"
                elif self.attempts < 2:
                    self.attempts += 1
                    self.level = max(self.level, self.active)
                    self.due = now + 15
                    self.message = "稍后重试"
                else:
                    self.message = "未完成，请重试"
                    logging.warning("Replay failed, status %d", code)
            self.active = 0
        if busy:
            self.interrupt()
            self.due = now + 5
            return
        if self.proc or not self.level or now < self.due:
            return
        args = {1: ["--summary"], 2: [], 3: ["--force"]}[self.level]
        self.proc = subprocess.Popen(
            [ROOT / ".venv/bin/python", ROOT / "eval_feedback.py", *args],
            cwd=ROOT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.active, self.level = self.level, 0
        self.message = "正在汇总" if self.active == 1 else "正在回放"
