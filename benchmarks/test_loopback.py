"""The optional loop must never select a physical or shared device as a fallback."""

import importlib.util
import unittest
from unittest.mock import Mock

from benchmarks.agent_report import FLAGS, TIMES, compare, safe_trial
from benchmarks.loopback import device, verify_audio
from benchmarks.tasks import PIN, VERSION, cases


def audio_api():
    api = Mock()
    api.query_hostapis.return_value = {"name": "Core Audio"}
    virtual = {
        "name": "BlackHole 2ch",
        "index": 0,
        "max_input_channels": 2,
        "max_output_channels": 2,
        "default_samplerate": 48000,
        "hostapi": 0,
    }
    api.query_devices.side_effect = lambda kind=None: (
        [virtual] if kind is None else {"index": 1}
    )
    return api


class LoopTests(unittest.TestCase):
    def test_selected_by_name_including_index_zero(self):
        api = audio_api()
        self.assertEqual(device(api), 0)
        api.query_hostapis.return_value = {"name": "unknown"}
        with self.assertRaises(RuntimeError):
            device(api)

    def test_missing_ambiguous_shared_and_wrong_rate(self):
        api = audio_api()
        d = api.query_devices()[0]
        for values, default in [
            ([], 1),
            ([d, d], 1),
            ([d], 0),
            ([dict(d, default_samplerate=44100)], 1),
            ([dict(d, name="Microphone")], 1),
        ]:
            api.query_devices.side_effect = (
                lambda kind=None, values=values, default=default: (
                    values if kind is None else {"index": default}
                )
            )
            with self.assertRaises(RuntimeError):
                device(api)

    @unittest.skipUnless(
        importlib.util.find_spec("scipy"), "Install benchmark dependencies"
    )
    def test_roundtrip(self):
        import numpy as np
        from scipy.signal import resample_poly

        sig = (
            np.random.default_rng(123)
            .integers(-2000, 2000, 5000, dtype="<i2")
            .tobytes()
        )
        self.assertEqual(verify_audio(sig, bytes(400) + sig + bytes(100)), 1.0)
        # Exercise independent device start phases, including a fractional
        # 16 kHz offset that would fail a single integer-lag correlation.
        x = np.round(1000 * np.sin(2 * np.pi * 0.22 * np.arange(5000)))
        for i in range(3):
            recorded = resample_poly(x, 3, 1)[i::3].round().astype("<i2")
            self.assertGreater(
                verify_audio(
                    x.astype("<i2").tobytes(), bytes(200) + recorded.tobytes()
                ),
                0.999,
            )
        for bad in [sig[:-4], bytes(len(sig)), sig + sig, sig[::-1]]:
            with self.assertRaises(RuntimeError):
                verify_audio(sig, bad)

    def test_new_and_legacy_stop_flags(self):
        row = {
            **dict.fromkeys(FLAGS, True),
            **dict.fromkeys(TIMES),
            "id": "n01",
            "edits": 0,
            "characters": 10,
        }
        self.assertNotIn("optional_stop", safe_trial(row))
        self.assertTrue(safe_trial(dict(row, optional_stop=True))["optional_stop"])
        for bad in (1, "false", False, None):
            with self.assertRaises(ValueError):
                safe_trial(dict(row, optional_stop=bad))

    def test_reject_mixed_conditions_and_dropped_audio(self):
        base = dict.fromkeys(FLAGS, True)
        base.update(dict.fromkeys(TIMES, 100))
        base.update(
            fallback=False,
            duplicate_end=False,
            edits=0,
            characters=5,
            ready_ms=38,
            loop_correlation=0.99,
            secret="ignored",
        )
        run = {
            "suite": VERSION,
            "sha256": PIN,
            "system": "qwen",
            "warmed": True,
            "realtime": True,
            "transport": "blackhole-cocoa",
            "trials": [dict(base, id=t["id"]) for t in cases()],
        }
        summary = compare({"qwen": run})
        self.assertEqual(summary["systems"]["qwen"]["all"]["min_correlation"], 0.99)
        self.assertNotIn("secret", str(summary))
        with self.assertRaises(ValueError):
            compare({"qwen": run, "before": dict(run, transport="direct-cocoa")})
        run["trials"][-1].pop("loop_correlation")
        with self.assertRaises(ValueError):
            compare({"qwen": run})
