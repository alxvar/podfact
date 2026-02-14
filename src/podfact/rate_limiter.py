from __future__ import annotations

import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class RateLimiter:
    """Asyncio rate limiter for API requests.

    Enforces a global request-per-second limit across all callers
    sharing the same instance, with exponential backoff retry on
    rate limit (429) errors.
    """

    def __init__(
        self,
        requests_per_second: float = 1.0,
        max_retries: int = 5,
        base_backoff_seconds: float = 2.0,
        max_backoff_seconds: float = 60.0,
    ) -> None:
        self._interval = 1.0 / requests_per_second
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._max_backoff = max_backoff_seconds
        self._next_allowed_at: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is available, then reserve it."""
        async with self._lock:
            now = time.monotonic()
            wait = self._next_allowed_at - now
            if wait > 0:
                logger.debug("Rate limiter: waiting %.2fs for next slot", wait)
                await asyncio.sleep(wait)
            self._next_allowed_at = max(time.monotonic(), self._next_allowed_at) + self._interval

    async def call_with_retry[T](self, coro_factory: callable[[], T]) -> T:
        """Acquire a rate-limit slot then call coro_factory(), retrying on 429.

        coro_factory must be a zero-argument callable that returns a coroutine,
        so it can be re-called on each retry attempt.

        Example:
            result = await limiter.call_with_retry(
                lambda: agent.run(prompt, model=model)
            )
        """
        for attempt in range(self._max_retries + 1):
            await self.acquire()
            try:
                return await coro_factory()
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < self._max_retries:
                    backoff = min(
                        self._base_backoff * (2**attempt),
                        self._max_backoff,
                    )
                    logger.warning(
                        "Rate limit hit (attempt %d/%d). Backing off %.1fs.",
                        attempt + 1,
                        self._max_retries,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    continue
                raise


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if the exception represents an HTTP 429 response."""
    # Check status_code attribute (mistralai SDK SDKError)
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status == 429:
        return True

    # Check exception message for rate limit indicators
    exc_str = str(exc).lower()
    if "429" in exc_str or "rate limit" in exc_str or "too many requests" in exc_str:
        return True

    # Traverse exception chain (pydantic-ai may wrap the original error)
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None:
        return _is_rate_limit_error(cause)

    return False
