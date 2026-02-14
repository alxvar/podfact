# Initial Implementation

**Date:** 2026-02-14

## Summary

First working implementation of PodFact — a tool that takes a podcast audio file or URL, transcribes it, extracts verifiable claims, researches them via web search, and produces fact-check verdicts.

## Architecture

The system is a sequential async pipeline with six stages, each persisted to SQLite so that any stage can be resumed after failure:

```
Audio -> Transcription -> Segmentation -> Claim Extraction -> Research -> Verification
```

### Pipeline stages

1. **Transcription** — Mistral Voxtral Mini transcribes audio with word-level timestamps. Long files are split at silence points via `pydub` to stay within API limits, then stitched back together with adjusted timestamps.
2. **Segmentation** — An LLM agent groups transcript sentences into topically coherent segments. Processed in batches of 200 sentences with 20-sentence overlap to maintain context continuity.
3. **Claim Extraction** — An LLM agent extracts only objectively verifiable factual claims from each segment, filtering out opinions, predictions, and common knowledge.
4. **Research** — An LLM agent with a Tavily web search tool generates queries and collects relevant sources for each claim.
5. **Verification** — An LLM agent evaluates accumulated evidence and assigns a verdict (true/false/misleading/unverified) with confidence and explanation. If more evidence is needed, it can request additional research rounds (up to 3).

### Key design decisions

- **Idempotent pipeline**: Every stage checks the DB before doing work. Re-running a failed job picks up exactly where it left off without reprocessing completed stages.
- **Pydantic AI structured outputs**: All four agents use typed Pydantic output models, making LLM responses predictable and parseable.
- **Iterative research-verification loop**: The verifier can signal `needs_more_research` with specific `research_guidance`, directing the next research round. This converges toward well-evidenced verdicts within bounded rounds.
- **Per-claim session isolation**: Concurrent claim verification creates a new `AsyncSession` per claim inside a semaphore to avoid async session concurrency issues.
- **Transcript stored as JSON on disk**: Full transcript data (text + word timestamps) is serialized to a JSON file rather than stored in SQLite, keeping the DB lean.

## Data model

Six SQLModel tables: `Job` → `Audio` → `Segment` → `Claim` → `Source` and `Verdict`. Job status progresses through `PENDING → TRANSCRIBING → SEGMENTING → EXTRACTING_CLAIMS → VERIFYING → COMPLETED` (or `FAILED`).

## Libraries

| Library | Role |
|---|---|
| `pydantic-ai` | Agent framework with structured outputs and tool registration |
| `mistralai` | Voxtral Mini audio transcription |
| `tavily-python` | Web search API for claim research |
| `sqlmodel` / `aiosqlite` | ORM + async SQLite persistence |
| `pydub` | Silence-aware audio chunking |
| `typer` / `rich` | CLI with colored result tables |
| `pydantic-settings` | Config from `.env` with type validation |

## CLI

Three commands via the `podfact` entry point:
- `submit <url> [--wait] [--debug-dir DIR]` — run the full pipeline
- `status <job-id>` — check job progress
- `results <job-id>` — display verdict table

## Debug support

Optional `--debug-dir` flag writes human-readable trace files for every agent interaction, numbered in pipeline order (e.g., `01-segmentation-batch-000.txt`, `03-research-claim-001-round-1.txt`).
