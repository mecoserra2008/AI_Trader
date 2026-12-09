"""Historical-data pacer for the IBKR API.

IBKR pacing rules (https://interactivebrokers.github.io/tws-api/historical_limitations.html), kept with a margin:
  * at most 60 historical requests in any 10-minute window (we allow `max_weight`, default 55);
  * no identical request within 15 s;
  * at most 6 requests for the same contract+exchange+tick type within 2 s (we allow 5);
  * BID_ASK requests count double.
`penalize()` blocks everything after a pacing-violation error. Clock and sleep are injectable for tests.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Hashable


def weight(what: str) -> int:
    return 2 if what.upper() == "BID_ASK" else 1


class Pacer:
    def __init__(self, *, max_weight: int = 55, window: float = 600.0, ident_gap: float = 15.5,
                 per_contract_max: int = 5, per_contract_window: float = 2.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self.max_weight, self.window, self.ident_gap = max_weight, window, ident_gap
        self.per_contract_max, self.per_contract_window = per_contract_max, per_contract_window
        self.clock, self.sleep = clock, sleep
        self._hist: deque[tuple[float, int]] = deque()          # (t, weight) within `window`
        self._last_key: dict[Hashable, float] = {}               # identical-request guard
        self._per_contract: dict[Hashable, deque[float]] = {}
        self._blocked_until = 0.0
        self.waited = 0.0

    def _prune(self, now: float) -> None:
        while self._hist and now - self._hist[0][0] >= self.window:
            self._hist.popleft()
        for dq in self._per_contract.values():
            while dq and now - dq[0] >= self.per_contract_window:
                dq.popleft()
        stale = [k for k, t in self._last_key.items() if now - t >= self.ident_gap]
        for k in stale:
            del self._last_key[k]

    def delay(self, key: Hashable, contract: Hashable, w: int = 1) -> float:
        """Seconds to wait before a request of weight `w` may be sent (does not record anything)."""
        now = self.clock()
        self._prune(now)
        d = max(0.0, self._blocked_until - now)
        if key in self._last_key:
            d = max(d, self._last_key[key] + self.ident_gap - now)
        dq = self._per_contract.get(contract)
        if dq and len(dq) >= self.per_contract_max:
            d = max(d, dq[len(dq) - self.per_contract_max] + self.per_contract_window - now)
        total = sum(x for _, x in self._hist)
        if total + w > self.max_weight:
            need, acc = total + w - self.max_weight, 0
            for t, x in self._hist:
                acc += x
                if acc >= need:
                    d = max(d, t + self.window - now)
                    break
        return d

    def acquire(self, key: Hashable, contract: Hashable, w: int = 1) -> float:
        """Block until the request may go, then record it. Returns the time waited."""
        if w > self.max_weight:
            raise ValueError("request weight exceeds the window budget")
        waited = 0.0
        while (d := self.delay(key, contract, w)) > 0:
            self.sleep(d + 0.01)
            waited += d + 0.01
        now = self.clock()
        self._hist.append((now, w))
        self._last_key[key] = now
        self._per_contract.setdefault(contract, deque()).append(now)
        self.waited += waited
        return waited

    def penalize(self, seconds: float = 600.0) -> None:
        """After a pacing violation: send nothing for `seconds`."""
        self._blocked_until = max(self._blocked_until, self.clock() + seconds)

    @property
    def used(self) -> int:
        self._prune(self.clock())
        return sum(x for _, x in self._hist)
