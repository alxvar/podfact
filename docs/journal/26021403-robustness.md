# Phase 2: Robustness

**Date**: 2026-02-14

## Summary

Added custom exceptions, bug fixes, and a unit test suite to improve project robustness.

## Changes

### Bug fix: `audio_chunking.py`

- Fixed `audio_url` → `audio_path_or_url` on line 124 (leftover from the rename in Phase 1).
- Added early return for empty strings in `check_location_type()` — `Path("").exists()` returns `True` (current directory), which was incorrect behavior.

### Custom exception hierarchy (`exceptions.py`)

Created three exception classes inheriting from `PodFactError`:

- `AudioProcessingError` — download failures, ffmpeg/pydub errors, unsupported formats
- `TranscriptionError` — Mistral API errors during transcription
- `PipelineStageError` — wraps errors within a specific pipeline stage, carries the stage name

These are used in:
- `audio_chunking.py`: wraps download and pydub errors in `AudioProcessingError`
- `client.py`: wraps Mistral API errors in `TranscriptionError`
- `pipeline.py`: wraps unhandled stage failures in `PipelineStageError`, preserving `__cause__`

### Test suite (72 tests)

All tests are pure unit tests — no API keys, network, or database required.

| File | What it tests |
|------|--------------|
| `test_segmentation.py` | `split_into_sentences`, `number_sentences`, `resolve_segments` |
| `test_audio_chunking.py` | `check_location_type`, `get_duration_seconds`, `split_audio` (mocked pydub) |
| `test_rate_limiter.py` | `acquire`, `call_with_retry`, `_is_rate_limit_error` |
| `test_schemas.py` | Pydantic model validation, field constraints, serialization |
| `test_config.py` | Default values, derived paths, `ensure_dirs` |
| `test_debug.py` | `DebugWriter` file creation and formatting |
| `test_exceptions.py` | Inheritance chain, `__cause__` preservation |

### Pytest configuration

Added `[tool.pytest.ini_options]` to `pyproject.toml` with `asyncio_mode = "auto"` and `testpaths = ["tests"]`.
