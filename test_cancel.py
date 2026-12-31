import unittest
import queue
from pathlib import Path
from collections import deque
from datetime import datetime
from unittest.mock import Mock,patch
from voice import Voice, Job, QASR, AUTO, Stream


class Cancel(unittest.TestCase):
    def setUp(self):
        o = self.owner = Voice.__new__(Voice)
        o.escape_key = Mock()
        o.chord = Mock()
        o.deliveries = deque()
        o.active_jobs = []
        o.stream = o.live = o.paste = None
        o.pending = 0
        o.status = o.sync_escape
        o.jobs, o.events = queue.Queue(), queue.Queue()
        o.last = 'previous'

    def submit(self):
        job = Job(Path('unit.wav'), datetime.now(), None, QASR, AUTO)
        self.owner.submit(job)
        return job

    def test_recording_does_not_create_job(self):
        o = self.owner
        o.live = live = Stream(16000,QASR,[])
        o.stream = stream = Mock()
        o.cancel()
        self.assertTrue(live.closed)
        stream.close.assert_called_once()
        self.assertIsNone(o.live)
        self.assertIsNone(o.stream)
        self.assertTrue(o.jobs.empty())
        o.escape_key.enable.assert_called_with(False)

    def test_cancel_ignores_late_results_and_errors(self):
        o = self.owner
        job = self.submit()
        o.cancel()
        for event in [('result',(job,'cancelled','')),('error',(job,'error')),('stage',(job,'stage'))]:
            o.events.put(event)
        with patch('voice.Paste') as paste:
            o.process_events()
            paste.assert_not_called()
        self.assertEqual(o.last,'previous')
        self.assertEqual(o.pending,0)

    def test_cancel_newest_only(self):
        o = self.owner
        a, b = self.submit(), self.submit()
        o.cancel()
        self.assertTrue(b.cancelled)
        self.assertFalse(a.cancelled)
        self.assertIs(o.cancel_target(),a)
        o.escape_key.enable.assert_called_with(True)

    def test_do_not_retract_sent_paste(self):
        o = self.owner
        job = self.submit()
        o.deliveries.append((job,'abc',''))
        o.paste = Mock(sent=1)
        self.assertIsNone(o.cancel_target())
        o.cancel()
        self.assertFalse(job.cancelled)
        o.paste.sent = None
        paste = o.paste
        o.cancel()
        self.assertTrue(job.cancelled)
        paste.finish.assert_called_once()
        self.assertFalse(o.deliveries)
