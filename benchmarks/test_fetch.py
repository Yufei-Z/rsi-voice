"""Interrupted model downloads must not install partial or mismatched weights."""

import hashlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

DEPS = importlib.util.find_spec("requests")
if DEPS:
    from benchmarks import fetch


class Reply:
    def __init__(self, data, span="", abort=False):
        self.status_code = 206 if span else 200
        self.headers = {"Content-Range": span}
        self.data = data
        self.abort = abort

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.data
        if self.abort:
            raise OSError("link dropped")


@unittest.skipUnless(DEPS, "Install benchmark dependencies")
class Downloads(unittest.TestCase):
    def test_resume_only_the_missing_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model"
            expected = hashlib.sha256(b"abcdef").hexdigest()
            first = Reply(b"ab", "bytes 0-5/6", True)
            with (
                patch.object(
                    fetch.requests,
                    "get",
                    side_effect=[first, Reply(b"cdef", "bytes 2-5/6")],
                ) as get,
                patch.object(fetch.time, "sleep"),
            ):
                fetch.resumable("test", file, expected, 10)
                self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=2-9")
                self.assertEqual(file.read_bytes(), b"abcdef")
                self.assertEqual(list(file.parent.iterdir()), [file])

    def test_wrong_range_preserves_prefix(self):
        out = io.BytesIO(b"ab")
        out.seek(2)
        for span in ["bytes 0-1/6", "bytes 2-11/12", "bytes 2-1/6", "bad"]:
            with self.assertRaises(ValueError):
                fetch.receive(Reply(b"cd", span), out, 10, 2)
            self.assertEqual(out.getvalue(), b"ab")
        self.assertTrue(fetch.receive(Reply(b"abcdef"), out, 10, 2))
        self.assertEqual(out.getvalue(), b"abcdef")

    def test_no_partial_install(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model"
            file.write_bytes(b"prior")
            with (
                patch.object(fetch.requests, "get", return_value=Reply(b"bad")),
                self.assertRaisesRegex(ValueError, "Checksum"),
            ):
                fetch.resumable(
                    "test", file, hashlib.sha256(b"expected").hexdigest(), 10
                )
            self.assertEqual(file.read_bytes(), b"prior")

    def test_no_partial_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model"
            file.write_bytes(b"old")
            (file.parent / ".model-abc.part").symlink_to(file)
            with self.assertRaises(OSError):
                fetch.resumable("test", file, "abc", 10)
            self.assertEqual(file.read_bytes(), b"old")
