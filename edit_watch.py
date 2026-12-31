"""Watch recent verified insertions in one editor. AX reads run off the UI thread."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import objc
import Quartz as Q

from delivery import Target, attr, interaction_stamp
from feedback import MAX_CHARS, SENSITIVE, EditSession


def read_edit(anchor):
    with objc.autorelease_pool():
        if (Q.CGSessionCopyCurrentDictionary() or {}).get("CGSSessionScreenIsLocked"):
            return None, None
        current = Target.capture()
        if not anchor.target.matches(current) or current.field is None:
            return None, None
        field = current.field
        if attr(field, "Subrole") == "AXSecureTextField" or attr(field, "ProtectedContent"):
            return None, None
        size = attr(field, "NumberOfCharacters")
        if size is not None and (size > 16384 or size <= 0):
            return None, None
        value = attr(field, "Value")
        if (
            not isinstance(value, str)
            or len(value) > 8192
            or not anchor.target.matches(Target.capture())
        ):
            return None, None
        return current, value


class EditWatch:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dictation-edits")
        self.session = self.future = None
        self.prior = []
        self.next_check = self.until = 0.0

    def stop(self):
        if self.future:
            self.future.cancel()
        self.session = self.future = None
        self.prior = []

    def start(self, anchor, before=None, after=None):
        prior = [*self.prior, self.session] if self.session else []
        self.stop()
        if (
            anchor
            and anchor.target
            and anchor.target.field is not None
            and anchor.left + anchor.right + len(anchor.original) <= 8192
            and len(anchor.original) <= MAX_CHARS
            and not SENSITIVE.search(anchor.original)
        ):
            self.session = EditSession(anchor)
            self.stamp = interaction_stamp()
            self.next_check = self.until = 0.0
            # A second verified paste may extend the same draft. Shift only
            # disjoint intervals with unchanged boundaries, never a selection.
            if (
                before is None
                or after is None
                or before != after[: anchor.left] + after[anchor.left + len(anchor.original) :]
            ):
                return
            for previous in prior[-2:]:
                old = previous.anchor
                if (
                    previous.ended
                    or old.path == anchor.path
                    or anchor.timestamp - old.timestamp > 120
                    or not old.target.matches(anchor.target)
                    or not old.same_bounds(before)
                ):
                    continue
                a, b = old.left, len(before) - old.right
                if anchor.left <= a:
                    a += len(anchor.original)
                    b += len(anchor.original)
                elif anchor.left < b:
                    continue
                previous.anchor = replace(
                    old, left=a, right=len(after) - b, signature=hash((after[:a], after[b:]))
                )
                self.prior.append(previous)

    def tick(self, now):
        if not self.session or now < self.next_check:
            return False
        self.next_check = now + 0.12
        if now - self.session.anchor.timestamp > 120:
            self.stop()
            return False
        try:
            changed = False
            if self.future and self.future.done():
                current, value = self.future.result()
                self.future = None
                sessions = [*self.prior, self.session]
                matching = [s for s in sessions if s.anchor.same_bounds(value)]
                # Insertion exactly between two dictations can belong to either.
                if len(matching) > 1 and any(
                    s.anchor.extract(current, value) != s.anchor.original for s in matching
                ):
                    return False
                for s in sessions:
                    changed |= s.sample(current, value, now)
                remaining = [s for s in sessions if not s.ended]
                if not remaining:
                    self.stop()
                    return changed
                self.prior, self.session = remaining[:-1], remaining[-1]
            # Only aggregate event counters wake a bounded burst of checks.
            # No key codes, event text, or general clipboard contents.
            stamp = interaction_stamp()
            if stamp != self.stamp:
                self.stamp = stamp
                self.until = now + 1.4
            if not self.future and now < self.until:
                self.future = self.pool.submit(read_edit, self.session.anchor)
            return changed
        except Exception as exc:
            logging.warning("Feedback read stopped: %s", type(exc).__name__)
            self.stop()
            return False
