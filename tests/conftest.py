from podfact.agents.schemas import SegmentBoundary, SegmentationResult


def make_segmentation_result(segments: list[tuple[int, int, str]]) -> SegmentationResult:
    """Helper to build a SegmentationResult from (start, end, topic) tuples."""
    return SegmentationResult(
        segments=[
            SegmentBoundary(start_sentence=s, end_sentence=e, topic=t)
            for s, e, t in segments
        ]
    )
