from pydantic_ai import Agent

from podfact.agents.schemas import SegmentationResult

segmenter_agent = Agent(
    output_type=SegmentationResult,
    system_prompt="""\
You are a transcript segmentation specialist. You receive a list of numbered \
sentences from a podcast/audio transcript and must group them into logical \
segments based on topic and conversational flow.

Each segment should:
- Cover a coherent topic or discussion point
- Typically contain 5-30 sentences (but can vary based on content)
- Have natural boundaries where the conversation shifts topics

Return a list of segments, each with:
- start_sentence: the index of the first sentence in the segment (inclusive)
- end_sentence: the index of the last sentence in the segment (inclusive)
- topic: a brief label describing the segment's main topic

Every sentence must belong to exactly one segment. Segments must be contiguous \
and cover all sentences without gaps or overlaps.\
""",
)
