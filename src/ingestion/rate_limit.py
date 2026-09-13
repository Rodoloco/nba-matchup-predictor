"""Rate limiting and retry-with-backoff for nba_api calls.

nba_api has no official rate limit documentation, but hammering it
concurrently gets you timeouts and occasional 429s. This throttles
calls to one every MIN_INTERVAL_SECONDS and retries transient failures
with exponential backoff, so a 30-team backfill degrades gracefully
instead of dying on the first flaky response.
"""

import time
from functools import wraps

MIN_INTERVAL_SECONDS = 0.6
MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 2.0

_last_call_at = 0.0


def throttle():
    """Block until at least MIN_INTERVAL_SECONDS have passed since the last call."""
    global _last_call_at
    elapsed = time.monotonic() - _last_call_at
    wait = MIN_INTERVAL_SECONDS - elapsed
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


def with_retry(fn=None, *, sleep_fn=time.sleep):
    """Decorator: throttle + retry with exponential backoff on any exception.

    sleep_fn is injectable so tests can verify backoff behavior without
    actually waiting seconds between attempts.
    """

    def decorate(inner):
        @wraps(inner)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(MAX_RETRIES):
                throttle()
                try:
                    return inner(*args, **kwargs)
                except Exception as exc:  # nba_api raises plain requests exceptions
                    last_exc = exc
                    sleep_fn(BACKOFF_BASE_SECONDS * (2**attempt))
            raise last_exc

        return wrapper

    return decorate(fn) if fn is not None else decorate
