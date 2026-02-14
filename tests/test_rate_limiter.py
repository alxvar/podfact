import asyncio
import time

import pytest

from podfact.rate_limiter import RateLimiter, _is_rate_limit_error


class TestIsRateLimitError:
    def test_status_code_429(self):
        exc = Exception("error")
        exc.status_code = 429
        assert _is_rate_limit_error(exc) is True

    def test_status_attr_429(self):
        exc = Exception("error")
        exc.status = 429
        assert _is_rate_limit_error(exc) is True

    def test_message_contains_429(self):
        assert _is_rate_limit_error(Exception("HTTP 429 Too Many Requests")) is True

    def test_message_contains_rate_limit(self):
        assert _is_rate_limit_error(Exception("rate limit exceeded")) is True

    def test_message_contains_too_many_requests(self):
        assert _is_rate_limit_error(Exception("too many requests")) is True

    def test_chained_exception(self):
        inner = Exception("inner")
        inner.status_code = 429
        outer = Exception("outer")
        outer.__cause__ = inner
        assert _is_rate_limit_error(outer) is True

    def test_non_rate_limit_error(self):
        assert _is_rate_limit_error(ValueError("something else")) is False

    def test_status_code_500(self):
        exc = Exception("error")
        exc.status_code = 500
        assert _is_rate_limit_error(exc) is False


class TestRateLimiterAcquire:
    async def test_enforces_interval(self):
        limiter = RateLimiter(requests_per_second=10.0)  # 100ms interval
        start = time.monotonic()
        await limiter.acquire()
        await limiter.acquire()
        elapsed = time.monotonic() - start
        assert elapsed >= 0.09  # at least ~100ms between two acquires


class TestCallWithRetry:
    async def test_success_on_first_try(self):
        limiter = RateLimiter(requests_per_second=100.0)

        async def success():
            return 42

        result = await limiter.call_with_retry(success)
        assert result == 42

    async def test_retries_on_429(self):
        limiter = RateLimiter(
            requests_per_second=100.0,
            max_retries=3,
            base_backoff_seconds=0.01,
        )
        call_count = 0

        async def fail_then_succeed():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                exc = Exception("rate limit")
                exc.status_code = 429
                raise exc
            return "ok"

        result = await limiter.call_with_retry(fail_then_succeed)
        assert result == "ok"
        assert call_count == 3

    async def test_gives_up_after_max_retries(self):
        limiter = RateLimiter(
            requests_per_second=100.0,
            max_retries=2,
            base_backoff_seconds=0.01,
        )

        async def always_fail():
            exc = Exception("rate limit")
            exc.status_code = 429
            raise exc

        with pytest.raises(Exception, match="rate limit"):
            await limiter.call_with_retry(always_fail)

    async def test_non_429_propagates_immediately(self):
        limiter = RateLimiter(requests_per_second=100.0, max_retries=5)
        call_count = 0

        async def fail_with_500():
            nonlocal call_count
            call_count += 1
            exc = Exception("server error")
            exc.status_code = 500
            raise exc

        with pytest.raises(Exception, match="server error"):
            await limiter.call_with_retry(fail_with_500)
        assert call_count == 1  # No retries for non-429
