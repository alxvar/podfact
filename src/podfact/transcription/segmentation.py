from __future__ import annotations

import re
from typing import TYPE_CHECKING

from podfact.agents.segmenter import segmenter_agent
from podfact.agents.schemas import SegmentationResult
from podfact.config import Settings
from podfact.debug import DebugWriter

if TYPE_CHECKING:
    from podfact.rate_limiter import RateLimiter


_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "jr", "sr",
    "vs", "etc", "approx", "i.e", "e.g",
})


def split_into_sentences(text: str) -> list[str]:
    """Split transcript text into sentences.

    Uses punctuation-based splitting with basic heuristics to avoid
    splitting on abbreviations, decimal numbers, etc.
    """
    # Split on sentence-ending punctuation followed by whitespace
    raw_parts = re.split(r'(?<=[.!?])\s+', text.strip())

    # Rejoin parts that were split after an abbreviation
    sentences: list[str] = []
    for part in raw_parts:
        if not part:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = sentences[-1] + " " + part
        else:
            sentences.append(part)

    return sentences


def _ends_with_abbreviation(text: str) -> bool:
    """Check if text ends with a known abbreviation followed by a period."""
    if not text.endswith("."):
        return False
    # Get the last word (without the trailing period)
    last_word = text.rstrip(".").rsplit(None, 1)[-1].lower()
    return last_word in _ABBREVIATIONS


def number_sentences(sentences: list[str]) -> str:
    """Format sentences with index prefixes for the LLM."""
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))


async def segment_transcript(
    transcript: str,
    settings: Settings,
    *,
    debug_writer: DebugWriter | None = None,
    rate_limiter: RateLimiter | None = None,
) -> list[tuple[SegmentationResult, int]]:
    """Segment a transcript into logical sections using LLM.

    For long transcripts, processes in batches with overlap to maintain
    continuity. Returns a list of (SegmentationResult, sentence_offset) tuples.

    The caller should resolve overlapping boundaries between batches.
    """
    sentences = split_into_sentences(transcript)

    if not sentences:
        return []

    batch_size = settings.segmentation_batch_size
    overlap = 20  # sentences of overlap between batches
    results: list[tuple[SegmentationResult, int]] = []

    offset = 0
    batch_num = 0
    while offset < len(sentences):
        end = min(offset + batch_size, len(sentences))
        batch = sentences[offset:end]
        numbered = number_sentences(batch)

        prompt = f"Segment the following numbered sentences into logical groups:\n\n{numbered}"
        if rate_limiter:
            result = await rate_limiter.call_with_retry(
                lambda p=prompt: segmenter_agent.run(p, model=settings.model)
            )
        else:
            result = await segmenter_agent.run(prompt, model=settings.model)

        if debug_writer:
            debug_writer.write_agent_run(
                f"01-segmentation-batch-{batch_num:03d}.txt",
                result,
                header_lines={
                    "AGENT": "segmenter_agent",
                    "BATCH": str(batch_num),
                    "SENTENCES": f"{offset}-{end - 1} (of {len(sentences)})",
                },
            )

        results.append((result.output, offset))
        batch_num += 1

        if end >= len(sentences):
            break
        offset = end - overlap

    return results


def resolve_segments(
    batch_results: list[tuple[SegmentationResult, int]],
    sentences: list[str],
) -> list[dict]:
    """Resolve overlapping batch boundaries into final segment list.

    Returns list of dicts with keys: start_sentence, end_sentence, topic, text.
    """
    if not batch_results:
        return []

    if len(batch_results) == 1:
        result, offset = batch_results[0]
        return [
            {
                "start_sentence": seg.start_sentence + offset,
                "end_sentence": seg.end_sentence + offset,
                "topic": seg.topic,
                "text": " ".join(sentences[seg.start_sentence + offset : seg.end_sentence + offset + 1]),
            }
            for seg in result.segments
        ]

    # For multiple batches, adjust indices and merge at overlap boundaries
    all_segments = []
    for batch_idx, (result, offset) in enumerate(batch_results):
        for seg in result.segments:
            abs_start = seg.start_sentence + offset
            abs_end = seg.end_sentence + offset
            all_segments.append({
                "start_sentence": abs_start,
                "end_sentence": abs_end,
                "topic": seg.topic,
                "batch_idx": batch_idx,
            })

    # Remove duplicates in overlap regions - keep segments from earlier batch
    # for the overlap zone
    final_segments = []
    covered_up_to = -1

    for seg in sorted(all_segments, key=lambda s: s["start_sentence"]):
        if seg["start_sentence"] <= covered_up_to:
            # This segment starts in already-covered territory
            if seg["end_sentence"] <= covered_up_to:
                continue  # Fully covered, skip
            # Partially covered - adjust start
            seg["start_sentence"] = covered_up_to + 1

        if seg["start_sentence"] > seg["end_sentence"]:
            continue

        seg["text"] = " ".join(sentences[seg["start_sentence"] : seg["end_sentence"] + 1])
        covered_up_to = seg["end_sentence"]
        final_segments.append({k: v for k, v in seg.items() if k != "batch_idx"})

    return final_segments
