# Rate Limiting for Mistral and Tavily APIs

**Date:** 2026-02-14

## Summary

Added a shared asyncio-based `RateLimiter` class that enforces per-API request rate limits with exponential backoff retry on 429 errors. Separate instances throttle Mistral (1 req/sec) and Tavily (100 req/min dev tier) API calls.

## Problem

The Mistral API account has a hard limit of 1 request per second (global across all models) and 500K tokens/minute for `mistral-medium`. Tavily has limits of 100 RPM (development) / 1,000 RPM (production). The pipeline had no rate limiting — the verification step alone could run 5 concurrent claims, each making multiple LLM and search calls, easily exceeding both limits.

## Design

A `RateLimiter` class uses an `asyncio.Lock` with a reservation pattern (`_next_allowed_at` monotonic timestamp) to serialize and space requests. When multiple coroutines call `acquire()` concurrently, they queue correctly — each gets the next available slot.

The `call_with_retry(coro_factory)` method wraps any API call with:
- Pre-call throttling via `acquire()`
- Exponential backoff retry on 429 errors (configurable: base 2s, max 60s, up to 5 retries)
- Detection of rate limit errors by checking `status_code` attributes, message strings, and exception chains

The `coro_factory` parameter takes a zero-arg callable returning a coroutine (not a pre-created coroutine) so retries can re-invoke the call.

Two separate `RateLimiter` instances are created at pipeline startup:
- **Mistral limiter** — threaded through transcription functions, segmentation, claim extraction, research, and verification agent calls
- **Tavily limiter** — passed via `AgentDeps.tavily_rate_limiter` and used inside the `search_web` pydantic-ai tool to wrap `tavily_client.search()` calls

## Configuration

New settings in `config.py` (all env-configurable via `.env`):

**Mistral:**
- `MISTRAL_REQUESTS_PER_SECOND` (default: 1.0)
- `MISTRAL_MAX_RETRIES` (default: 5)
- `MISTRAL_BASE_BACKOFF_SECONDS` (default: 2.0)
- `MISTRAL_MAX_BACKOFF_SECONDS` (default: 60.0)

**Tavily:**
- `TAVILY_REQUESTS_PER_MINUTE` (default: 100.0 — dev tier)
- `TAVILY_MAX_RETRIES` (default: 5)
- `TAVILY_BASE_BACKOFF_SECONDS` (default: 2.0)
- `TAVILY_MAX_BACKOFF_SECONDS` (default: 60.0)

Changed `MAX_CONCURRENT_CLAIMS` default from 5 to 1, since higher concurrency just queues inside the rate limiter at 1 req/sec anyway.

## Files changed

- **New:** `src/podfact/rate_limiter.py` — `RateLimiter` class
- `src/podfact/config.py` — rate limiting settings for both APIs
- `src/podfact/agents/dependencies.py` — `rate_limiter` and `tavily_rate_limiter` fields on `AgentDeps`
- `src/podfact/agents/researcher.py` — wrapped `tavily_client.search()` with rate limiter
- `src/podfact/transcription/client.py` — optional `rate_limiter` kwarg on transcription functions
- `src/podfact/transcription/audio_chunking.py` — threads limiter to `transcribe_file()`
- `src/podfact/transcription/segmentation.py` — wraps `segmenter_agent.run()` with limiter
- `src/podfact/pipeline.py` — creates both limiters, wires them through all call sites
