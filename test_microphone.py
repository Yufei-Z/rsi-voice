"""Use short-lived fake audio producers. No microphone access or clipboard writes."""
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys
import time
import unittest

from microphone import Microphone
from voice import Voice
from streaming import Stream


class MicrophoneTests(unittest.TestCase):
    def launch(self, code):
        mic = Microphone([sys.executable, "-c", code])
        self.addCleanup(mic.close)
        return mic

    def wait_for(self, predicate):
        until = time.monotonic() + 3
        while not predicate():
            self.assertLess(time.monotonic(), until)
            time.sleep(.01)

    def test_deadlocked_device_stop_is_disposable(self):
        mic = self.launch("import sys,time,os; os.write(1,b'AB'*16000); sys.stdin.read(); time.sleep(30)")
        mic.CLOSE_TIMEOUT = .25
        self.wait_for(lambda: len(mic.buffer) == 32000)
        voice = Voice.__new__(Voice)
        voice.stream = mic
        voice.live = Stream(16000, "test", [])
        voice.started_in_history = False
        voice.recording_target = SimpleNamespace(document=None,field=1,role='test')
        voice.started = None
        voice.record_choices = ('test','test')
        voice.status, voice.refresh, voice.submit = Mock(), Mock(), Mock()
        with patch("voice.save_audio",return_value=Path("/test.wav")) as save, self.assertLogs(level="WARNING"):
            voice.toggle(None)
            self.assertIsNone(voice.stream)
            self.assertIsNone(mic.process.poll())
            save.assert_called_once_with(None, b'AB'*16000)
            voice.submit.assert_called_once()
            second = self.launch("import os,sys; os.write(1,b'CD'); sys.stdin.read()")
            self.wait_for(lambda: second.last_input)
            self.assertEqual(second.drain(),b'CD')
            second.close()
            self.wait_for(lambda: mic.process.poll() is not None)
            self.assertLess(mic.process.returncode,0)
        mic.close()

    def test_delayed_start_and_stall(self):
        mic = self.launch("import sys; sys.stdin.read()")
        self.assertIsNone(mic.problem(mic.started))
        self.assertIn("超时", mic.problem(mic.started+6))
        mic.last_input = mic.started+1
        self.assertIn("无响应", mic.problem(mic.started+4))
        mic.close()
        self.wait_for(lambda: mic.ended)

    def test_interruption_preserves_partial_audio_without_paste(self):
        mic = self.launch("import os; os.write(1,b'ABC')")
        self.wait_for(lambda: mic.ended)
        voice = Voice.__new__(Voice)
        voice.stream = mic
        voice.live = Stream(16000, "test", [])
        voice.started = None
        voice.started_in_history = False
        voice.recording_target = object()
        voice.status, voice.refresh, voice.submit = Mock(), Mock(), Mock()
        with patch("voice.save_audio") as save, self.assertLogs(level="WARNING"):
            voice.toggle(None, interrupted=mic.problem(time.monotonic()))
            save.assert_called_once_with(None,b'AB')
            voice.submit.assert_not_called()
        self.assertIsNone(voice.recording_target)
        self.assertIsNone(voice.stream)

    def test_standby_protocol_only_unblocks_after_confirmed_chord(self):
        command = [sys.executable,"-c","import sys,os; b=sys.stdin.buffer.read(1); os.write(1,b'GO' if b==b'1' else b'')"]
        mic=Microphone(command,standby=True)
        self.addCleanup(mic.close)
        self.assertIsNone(mic.first_input)
        mic.begin()
        self.wait_for(lambda:mic.ended)
        self.assertEqual(mic.drain(), b'GO')
        mic=Microphone(command,standby=True)
        mic.close()
        self.wait_for(lambda:mic.ended)
        self.assertIsNone(mic.first_input)
