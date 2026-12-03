"""Per-visitor request limits, kept in memory because the server runs as one process."""
import threading
import time
from collections import deque

HITS: dict[str, deque] = {}
LOCK = threading.Lock()


def allow(key: str, limit: int, window: int, now: float | None = None) -> bool:
    """True, and the request counted, when the key has made fewer than limit requests in the last window seconds."""
    now = time.monotonic() if now is None else now
    with LOCK:
        hits = HITS.setdefault(key, deque())
        while hits and hits[0] <= now - window:
            hits.popleft()
        if len(hits) >= limit:
            return False
        hits.append(now)
        return True


def within_limits(route: str, visitor: str, limits: list[tuple[int, int]]) -> bool:
    """True when the visitor is under every (requests, seconds) limit for the route."""
    return all(allow(f"{route}:{window}:{visitor}", limit, window) for limit, window in limits)
