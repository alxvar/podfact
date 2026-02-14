"""Custom exception hierarchy for PodFact."""


class PodFactError(Exception):
    """Base exception for all PodFact errors."""


class AudioProcessingError(PodFactError):
    """Error during audio download, conversion, or chunking."""


class TranscriptionError(PodFactError):
    """Error during audio transcription via the Mistral API."""


class PipelineStageError(PodFactError):
    """Error within a specific pipeline stage.

    Attributes:
        stage: Name of the pipeline stage that failed (e.g. "transcribing").
    """

    def __init__(self, stage: str, message: str | None = None) -> None:
        self.stage = stage
        full_message = f"Pipeline failed at stage '{stage}': {message}" if message else f"Pipeline failed at stage: {stage}"
        super().__init__(full_message)
