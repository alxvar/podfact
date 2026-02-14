from podfact.exceptions import (
    AudioProcessingError,
    PipelineStageError,
    PodFactError,
    TranscriptionError,
)


class TestExceptionHierarchy:
    def test_all_inherit_from_podfact_error(self):
        for cls in (AudioProcessingError, TranscriptionError, PipelineStageError):
            assert issubclass(cls, PodFactError)

    def test_can_catch_by_base_class(self):
        with __import__("pytest").raises(PodFactError):
            raise AudioProcessingError("bad audio")

    def test_pipeline_stage_error_has_stage(self):
        exc = PipelineStageError("transcribing", "something broke")
        assert exc.stage == "transcribing"
        assert "transcribing" in str(exc)

    def test_pipeline_stage_error_default_message(self):
        exc = PipelineStageError("verifying")
        assert "verifying" in str(exc)

    def test_cause_preserved(self):
        original = ValueError("root cause")
        try:
            raise AudioProcessingError("wrapped") from original
        except AudioProcessingError as exc:
            assert exc.__cause__ is original
