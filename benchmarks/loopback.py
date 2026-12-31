"""Opt-in BlackHole test. Only a named virtual device, never the system microphone."""

import select
import subprocess
import sys
import time


def device(sd):
    devices = [d for d in sd.query_devices() if d["name"] == "BlackHole 2ch"]
    if len(devices) != 1:
        raise RuntimeError("Expected exactly one BlackHole 2ch device")
    d = devices[0]
    if (
        d["max_input_channels"] != 2
        or d["max_output_channels"] != 2
        or sd.query_hostapis(d["hostapi"])["name"] != "Core Audio"
        or d["default_samplerate"] != 48000
    ):
        raise RuntimeError("Expected a 48 kHz BlackHole 2ch device on macOS")
    for mode in ("input", "output"):
        if sd.query_devices(kind=mode)["index"] == d["index"]:
            raise RuntimeError("Use an isolated loop, not a default audio device")
    return d["index"]


def verify_audio(expected, received):
    """Check the recorded samples after CoreAudio and the production resampler."""
    import numpy as np
    from scipy.signal import correlate, resample_poly

    signal = np.frombuffer(expected, "<i2").astype(np.float64)
    heard = np.frombuffer(received, "<i2").astype(np.float64)
    if not signal.size or heard.size < signal.size:
        raise RuntimeError("Incomplete loopback recording")
    # Include all captured energy so extra sounds at either end count against
    # the match. Allow a hardware-dependent amount of silence before onset.
    energy = np.linalg.norm(heard)
    if not energy or not 0.95 <= np.linalg.norm(signal) / energy <= 1.05:
        raise RuntimeError("Unexpected loopback audio level")
    # The two streams start independently. Decimating 48 kHz by three has
    # three possible sampling phases. A valid recording can miss the peak of a
    # high-frequency consonant by one 48 kHz frame. Test all three origins.
    up = resample_poly(signal, 3, 1)
    match = max(
        np.max(correlate(heard, ref, mode="valid")) / (np.linalg.norm(ref) * energy)
        for ref in (up[::3], up[1::3], up[2::3])
    )
    if not 0.98 <= match < 1.001:
        raise RuntimeError("Unexpected signal or clipped audio. Discard this run.")
    return round(float(match), 5)


def capture_virtual():
    import sounddevice as sd

    from microphone import capture

    index = device(sd)
    # PortAudio defaults here are local to this short-lived capture process.
    sd.default.device = (index, index)
    if sd.query_devices(kind="input")["name"] != "BlackHole 2ch":
        raise RuntimeError("Virtual input not selected")
    capture(standby=True)


def playback(key):
    """Run CoreAudio callbacks outside the interpreter driving the UI and preview."""
    import numpy as np
    import sounddevice as sd
    from scipy.signal import resample_poly

    from benchmarks.tasks import as_pcm, load

    index = device(sd)
    pcm = as_pcm(load()[key])
    padded = bytes(5120) + pcm  # 160 ms lead-in
    mono = resample_poly(np.frombuffer(padded, "<i2").astype("float32") / 32768, 3, 1)
    data = np.stack([mono, mono], axis=1)
    print("ready", flush=True)
    if sys.stdin.buffer.read(1) != b"1" or device(sd) != index:
        return
    sd.play(data, samplerate=48000, device=index, latency="low", blocking=False)
    print("playing", flush=True)
    sd.wait()


def expect(player, msg):
    if (
        not select.select([player.stdout], [], [], 10)[0]
        or player.stdout.readline().strip() != msg
    ):
        raise RuntimeError("Virtual playback process not ready")


class Loopback:
    """Follow the same press, capture, drain and stop path as live dictation."""

    def __init__(self, pcm):
        import sounddevice as sd

        from benchmarks.tasks import as_pcm, load
        from microphone import Microphone

        self.index = device(sd)
        self.expected = pcm
        self.received = bytearray()
        self.duration = len(pcm) / 32000 + 0.16 + 0.31
        key = next((k for k, v in load().items() if as_pcm(v) == pcm), None)
        if not key:
            raise ValueError("Expected a reviewed synthetic recording")
        self.mic = Microphone(
            [
                sys.executable,
                "-W",
                "ignore::DeprecationWarning",
                "-m",
                "benchmarks.loopback",
                "--capture",
            ],
            standby=True,
        )
        self.player = None
        try:
            self.player = subprocess.Popen(
                [sys.executable, "-m", "benchmarks.loopback", "--play", key],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=0,
            )
            expect(self.player, b"ready")
        except BaseException:
            self.close()
            raise

    def begin(self):
        import sounddevice as sd

        try:
            self.mic.begin()
            self.started = self.mic.started
            while not self.mic.first_input and time.monotonic() - self.started < 4:
                if self.mic.ended:
                    break
                time.sleep(0.01)
            self.first_input = self.mic.first_input
            if not self.first_input or self.index != device(sd):
                raise RuntimeError("No virtual input or audio devices changed")
            self.player.stdin.write(b"1")
            expect(self.player, b"playing")
        except BaseException:
            self.close()
            raise

    def drain(self):
        block = self.mic.drain()
        self.received.extend(block)
        return block

    def close(self):
        self.mic.close()
        if self.player and not self.player.stdin.closed:
            self.player.stdin.close()
            self.player.stdout.close()
            try:
                self.player.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.player.terminate()
                self.player.wait(timeout=1)

    def metrics(self):
        if self.player.returncode != 0:
            raise RuntimeError("Virtual output did not complete")
        return {
            "loop_correlation": verify_audio(self.expected, self.received),
            "ready_ms": round((self.first_input - self.started) * 1000, 1),
        }


if __name__ == "__main__":
    if sys.argv[1:] == ["--capture"]:
        capture_virtual()
    elif len(sys.argv) == 3 and sys.argv[1] == "--play":
        playback(sys.argv[2])
