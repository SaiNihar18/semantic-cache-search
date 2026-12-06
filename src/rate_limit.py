"""Limits how many searches run per minute, per visitor and in total."""
import threading
import time
from collections import deque


class RateLimiter:

    def __init__(self, per_visitor, total, window=60.0, clock=time.monotonic):
        """A limit of 0 means no limit."""
        self.per_visitor, self.total = per_visitor, total
        self.window, self.clock = window, clock
        self.lock = threading.Lock()
        self.everyone = deque()
        self.visitors = {}

    def allow(self, visitor):
        now = self.clock()

        with self.lock:
            self._drop_old(self.everyone, now)
            # Forget idle visitors so memory stays bounded
            if len(self.visitors) > 10_000:
                self.visitors = {v: q for v, q in self.visitors.items() if q and q[-1] > now - self.window}
            times = self.visitors.setdefault(visitor, deque())
            self._drop_old(times, now)

            if (self.per_visitor and len(times) >= self.per_visitor) or (
                    self.total and len(self.everyone) >= self.total):
                return False

            times.append(now)
            self.everyone.append(now)
            return True

    def _drop_old(self, times, now):
        while times and times[0] <= now - self.window:
            times.popleft()
