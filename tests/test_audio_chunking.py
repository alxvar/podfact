from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from podfact.transcription.audio_chunking import check_location_type


class TestCheckLocationType:
    def test_http_url(self):
        assert check_location_type("http://example.com/audio.mp3") == "url"

    def test_https_url(self):
        assert check_location_type("https://example.com/audio.mp3") == "url"

    def test_ftp_url_not_supported(self):
        assert check_location_type("ftp://example.com/audio.mp3") is None

    def test_existing_file(self, tmp_path):
        f = tmp_path / "test.mp3"
        f.write_text("fake audio")
        assert check_location_type(str(f)) == "path"

    def test_nonexistent_path(self):
        assert check_location_type("/nonexistent/path/to/audio.mp3") is None

    def test_empty_string(self):
        # Empty string is not a valid URL and doesn't exist as a path
        result = check_location_type("")
        assert result is None

    def test_plain_text(self):
        assert check_location_type("not a url or path") is None


class TestGetDurationSeconds:
    @patch("podfact.transcription.audio_chunking.AudioSegment")
    def test_returns_duration(self, mock_audio_segment):
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=60_000)  # 60 seconds
        mock_audio_segment.from_file.return_value = mock_audio

        from podfact.transcription.audio_chunking import get_duration_seconds

        result = get_duration_seconds(Path("/fake/audio.mp3"))
        assert result == 60.0


class TestSplitAudio:
    @patch("podfact.transcription.audio_chunking.detect_silence")
    @patch("podfact.transcription.audio_chunking.AudioSegment")
    def test_short_audio_returns_original(self, mock_audio_segment, mock_detect):
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=600_000)  # 10 minutes
        mock_audio_segment.from_file.return_value = mock_audio

        from podfact.transcription.audio_chunking import split_audio

        path = Path("/fake/audio.mp3")
        result = split_audio(path, Path("/tmp/chunks"), max_chunk_minutes=25)
        assert result == [path]
        mock_detect.assert_not_called()

    @patch("podfact.transcription.audio_chunking.detect_silence")
    @patch("podfact.transcription.audio_chunking.AudioSegment")
    def test_long_audio_gets_split(self, mock_audio_segment, mock_detect, tmp_path):
        total_ms = 60 * 60 * 1000  # 60 minutes
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=total_ms)
        mock_audio.__getitem__ = MagicMock(return_value=mock_audio)

        mock_chunk = MagicMock()
        mock_chunk.export = MagicMock()
        mock_audio.__getitem__.return_value = mock_chunk

        mock_audio_segment.from_file.return_value = mock_audio
        mock_detect.return_value = []  # No silence detected

        from podfact.transcription.audio_chunking import split_audio

        result = split_audio(Path("/fake/audio.mp3"), tmp_path, max_chunk_minutes=25)
        assert len(result) > 1
