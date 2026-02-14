import pytest

from podfact.transcription.segmentation import (
    number_sentences,
    resolve_segments,
    split_into_sentences,
)
from tests.conftest import make_segmentation_result


class TestSplitIntoSentences:
    def test_basic_splitting(self):
        text = "Hello world. This is a test. Another sentence!"
        result = split_into_sentences(text)
        assert result == ["Hello world.", "This is a test.", "Another sentence!"]

    def test_question_marks(self):
        text = "Is this true? Yes it is. Are you sure?"
        result = split_into_sentences(text)
        assert len(result) == 3

    def test_abbreviation_dr(self):
        text = "Dr. Smith went to the store. He bought milk."
        result = split_into_sentences(text)
        assert result == ["Dr. Smith went to the store.", "He bought milk."]

    def test_abbreviation_mr(self):
        text = "Mr. Jones said hello. Then he left."
        result = split_into_sentences(text)
        assert result == ["Mr. Jones said hello.", "Then he left."]

    def test_abbreviation_etc(self):
        text = "Apples, oranges, etc. were on the table. She picked one."
        result = split_into_sentences(text)
        assert result == ["Apples, oranges, etc. were on the table.", "She picked one."]

    def test_empty_string(self):
        assert split_into_sentences("") == []

    def test_single_sentence(self):
        assert split_into_sentences("Just one sentence.") == ["Just one sentence."]

    def test_no_terminal_punctuation(self):
        text = "No period here"
        assert split_into_sentences(text) == ["No period here"]

    def test_multiple_spaces(self):
        text = "First sentence.   Second sentence."
        result = split_into_sentences(text)
        assert result == ["First sentence.", "Second sentence."]

    def test_exclamation_marks(self):
        text = "Wow! That is amazing! Really?"
        result = split_into_sentences(text)
        assert len(result) == 3


class TestNumberSentences:
    def test_basic(self):
        sentences = ["Hello.", "World."]
        result = number_sentences(sentences)
        assert result == "[0] Hello.\n[1] World."

    def test_empty(self):
        assert number_sentences([]) == ""

    def test_single(self):
        assert number_sentences(["One."]) == "[0] One."


class TestResolveSegments:
    def test_empty_input(self):
        assert resolve_segments([], []) == []

    def test_single_batch(self):
        sentences = ["Hello.", "World.", "Bye."]
        result = make_segmentation_result([(0, 1, "Greeting"), (2, 2, "Farewell")])
        segments = resolve_segments([(result, 0)], sentences)

        assert len(segments) == 2
        assert segments[0]["topic"] == "Greeting"
        assert segments[0]["text"] == "Hello. World."
        assert segments[0]["start_sentence"] == 0
        assert segments[0]["end_sentence"] == 1
        assert segments[1]["topic"] == "Farewell"
        assert segments[1]["text"] == "Bye."

    def test_single_batch_with_offset(self):
        sentences = ["A.", "B.", "C.", "D.", "E."]
        result = make_segmentation_result([(0, 1, "First")])
        segments = resolve_segments([(result, 2)], sentences)

        assert len(segments) == 1
        assert segments[0]["start_sentence"] == 2
        assert segments[0]["end_sentence"] == 3
        assert segments[0]["text"] == "C. D."

    def test_multiple_batches_no_overlap(self):
        sentences = ["A.", "B.", "C.", "D."]
        batch1 = make_segmentation_result([(0, 1, "Part 1")])
        batch2 = make_segmentation_result([(0, 1, "Part 2")])
        segments = resolve_segments([(batch1, 0), (batch2, 2)], sentences)

        assert len(segments) == 2
        assert segments[0]["text"] == "A. B."
        assert segments[1]["text"] == "C. D."

    def test_multiple_batches_with_overlap(self):
        sentences = [f"S{i}." for i in range(10)]
        # Batch 1 covers sentences 0-6, batch 2 covers 4-9 (overlap at 4-6)
        batch1 = make_segmentation_result([(0, 3, "Topic A"), (4, 6, "Topic B")])
        batch2 = make_segmentation_result([(0, 2, "Topic B dup"), (3, 5, "Topic C")])

        segments = resolve_segments([(batch1, 0), (batch2, 4)], sentences)

        # batch1 covers up to 6, batch2 starts at offset 4 so absolute 4-6 is overlap
        # "Topic B dup" (abs 4-6) should be skipped since batch1 already covered it
        # "Topic C" (abs 7-9) should be included
        assert any(s["topic"] == "Topic A" for s in segments)
        assert any(s["topic"] == "Topic B" for s in segments)
        assert any(s["topic"] == "Topic C" for s in segments)
