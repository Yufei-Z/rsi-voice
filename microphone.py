"""One PortAudio process per recording. AppKit never waits for CoreAudio."""
import logging
import select
import subprocess
import sys
import threading
import time
from pathlib import Path


def capture(standby=False):
    # This process has no UI or model access. Parent closing stdin means stop.
    import audioop
    import sounddevice as sd

    # Import while the modifier chord is held. No input device is opened
    # until the parent confirms a bare chord on release.
    if standby and sys.stdin.buffer.read(1) != b"1":
        return
    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    block = max(1, rate // 100)
    state = None
    if select.select([sys.stdin], [], [], 0)[0]:
        return
    with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=block,
                           latency="low") as device:
        while not select.select([sys.stdin], [], [], 0)[0]:
            frames, overflow = device.read(block)
            if overflow:
                print("Microphone input overflow", file=sys.stderr, flush=True)
            data, state = audioop.ratecv(frames, 2, 1, rate, 16000, state)
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


class Microphone:
    CLOSE_TIMEOUT = 0.8
    START_TIMEOUT = 4.
    STALL_TIMEOUT = 2.

    def __init__(self, command=None, *, standby=False):
        self.buffer = bytearray()
        self.lock = threading.Lock()
        self.closed = False
        self.ended = False
        self.started = time.monotonic()
        self.first_input = self.last_input = None
        self.command = command or [str(Path(__file__).parent / ".venv/bin/python"),
                                   "-W", "ignore::DeprecationWarning", __file__,
                                   "--standby" if standby else "--capture"]
        self.standby = standby
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, bufsize=0)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def begin(self):
        if self.standby and not self.closed:
            self.started = time.monotonic()
            self.process.stdin.write(b"1")
            self.standby = False
        return self

    def _read(self):
        try:
            with self.process.stdout as pipe:
                while data := pipe.read(16384):
                    with self.lock:
                        if not self.closed:
                            self.buffer.extend(data)
                            self.last_input = time.monotonic()
                            if self.first_input is None:
                                self.first_input = self.last_input
        finally:
            self.ended = True

    def drain(self):
        # A pipe read may split a 16-bit sample.
        with self.lock:
            n = len(self.buffer) // 2 * 2
            data = self.buffer[:n]
            del self.buffer[:n]
            return data

    def problem(self, now):
        if self.ended:
            return "麦克风连接已断开"
        if self.last_input is None:
            return "麦克风启动超时" if now-self.started > self.START_TIMEOUT else None
        return "麦克风无响应" if now-self.last_input > self.STALL_TIMEOUT else None

    def close(self):
        # Freeze the last received samples now. The UI can immediately drain,
        # save and submit them, even if device shutdown never returns.
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.process.stdin.close()
        threading.Thread(target=self._reap, daemon=True).start()

    def _reap(self):
        try:
            self.process.wait(timeout=self.CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            logging.warning("Microphone shutdown timed out. Terminating helper pid=%d", self.process.pid)
            self.process.kill()
            self.process.wait()


if __name__ == "__main__" and sys.argv[1:] in (["--capture"],["--standby"]):
    capture(sys.argv[1]=="--standby")
