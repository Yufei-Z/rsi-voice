"""Checks that the public workbook is self-contained and independent of local media."""

import base64
import hashlib
import io
import json
import re
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "docs/index.html"


class PracticePage(unittest.TestCase):
    def test_approved_public_assets(self):
        html = PAGE.read_text(encoding="utf8")
        self.assertNotIn("file:///", html)
        self.assertNotIn("/Users/", html)
        self.assertNotIn("getUserMedia(", html)
        self.assertEqual(html.count("<script"), 1)
        script = html.split("<script>")[1].split("</script>")[0]
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", html)
        self.assertIn("connect-src 'none'", html)
        self.assertIn("media-src data:", html)
        data = json.loads(re.search(r"^const data=(.*);$", html, re.MULTILINE)[1])
        self.assertEqual(set(data), {"lessons", "examples", "sources"})
        self.assertEqual(len(data["lessons"]), 7)
        expected = json.loads((ROOT / "practice/lessons.json").read_text())
        lines = json.loads((ROOT / "practice/lines.json").read_text())
        self.assertEqual(data["sources"], expected["sources"])
        self.assertTrue(set(data["examples"]) <= {line for _, line in lines.values()})
        self.assertEqual(len(lines), 22)
        tracks = []
        reviewed_audio = hashlib.sha256()
        for exported, lesson in zip(data["lessons"], expected["lessons"], strict=True):
            actual = exported.pop("tracks")
            specs = lesson.pop("tracks")
            self.assertEqual(exported, lesson)
            for tr, (label, parts) in zip(actual, specs, strict=True):
                self.assertEqual(tr["label"], label)
                for key in parts:
                    if isinstance(key, str):
                        self.assertIn(lines[key][1], tr["caption"])
                prefix, encoded = tr["audio"].split(",", 1)
                self.assertEqual(prefix, "data:audio/wav;base64")
                raw = base64.b64decode(encoded, validate=True)
                reviewed_audio.update(raw)
                self.assertEqual(raw[8:16], b"WAVEfmt ")
                self.assertEqual(raw[36:40], b"data")
                with wave.open(io.BytesIO(raw)) as wav:
                    self.assertEqual(
                        (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()),
                        (1, 16000, 2),
                    )
                    self.assertEqual(wav.getnframes() / 16000, tr["end"])
                    self.assertEqual(len(raw), 44 + 2 * wav.getnframes())
                self.assertEqual(len(tr["wave"]), 130)
                tracks.append(raw[44:])
        self.assertEqual(len(tracks), 19)
        # A replacement recording might still have perfectly valid WAV headers.
        # Re-audit every voice against the preset-only takes before updating this.
        self.assertEqual(
            reviewed_audio.hexdigest(),
            "f9d9fba50a3b21e3e62796b9ef63557af2d49109873f273bb63141a8dafef8c4",
            "The audio differs from the reviewed public TTS release",
        )
        # First lesson changes only where silence falls.
        a, b = tracks[:2]
        self.assertEqual(len(a), len(b))
        self.assertNotEqual(a, b)

        def remove_silence(pcm):
            return [sample for sample in memoryview(pcm).cast("h") if sample]

        self.assertEqual(remove_silence(a), remove_silence(b))

    def test_quick_start_uses_same_two_tracks(self):
        from benchmarks.demo import examples

        a, b = examples()
        self.assertEqual(a[0], 1)
        self.assertEqual(a[3], b[3])
        self.assertNotEqual(a[4], b[4])
        self.assertEqual(
            a[2].replace("｜", "").replace(" ", ""),
            b[2].replace("｜", "").replace(" ", ""),
        )
        self.assertEqual(len(list(examples(True))), 19)

    def test_menu_opens_only_bundled_page(self):
        import menu

        workspace = Mock()
        with patch.object(menu.A, "NSWorkspace") as api:
            api.sharedWorkspace.return_value = workspace
            menu.open_practice(None)
        workspace.openURL_.assert_called_once()
        url = workspace.openURL_.call_args.args[0]
        self.assertTrue(url.isFileURL())
        self.assertEqual(Path(url.path()), PAGE)
        self.assertIsNone(url.query())


if __name__ == "__main__":
    unittest.main()
