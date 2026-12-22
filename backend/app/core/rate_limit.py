"""In-memory sliding-window rate limiter.

Deliberately process-local (no Redis): the free-tier deployment is a single instance.
If the backend is ever scaled horizontally, limits become per-instance; swap this class
for a shared store at that point.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable

from starlette.requests import Request


class RateLimiter:
    def __init__(
        self,
        limit: int,
        window_s: float,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit <= 0 or window_s <= 0:
            raise ValueError("limit and window must be positive")
        self.limit = limit
        self.window_s = window_s
        self.max_keys = max_keys
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds until retry."""
        now = self._clock()
        cutoff = now - self.window_s
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits
                while len(self._hits) > self.max_keys:  # bound memory: evict LRU key
                    self._hits.popitem(last=False)
            else:
                self._hits.move_to_end(key)
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(hits[0] + self.window_s - now, 0.0)
            hits.append(now)
            return None

    def retry_after(self, key: str) -> float | None:
        """Like ``hit`` but records nothing: None if a request would be allowed now."""
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if not hits:
                return None
            live = [t for t in hits if t > now - self.window_s]
            if len(live) < self.limit:
                return None
            return max(live[0] + self.window_s - now, 0.0)


def client_ip(request: Request, trust_proxy: bool) -> str:
    """Client IP. Behind a trusted proxy (Render), use the rightmost X-Forwarded-For hop,
    which is appended by the proxy and cannot be spoofed by the client."""
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if hops:
            return hops[-1]
    return request.client.host if request.client else "unknown"
