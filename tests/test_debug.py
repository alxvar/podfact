from pathlib import Path
from unittest.mock import MagicMock

from pydantic import BaseModel

from podfact.debug import DebugWriter


class FakeOutput(BaseModel):
    value: str


class TestDebugWriter:
    def test_creates_output_directory(self, tmp_path):
        debug_dir = tmp_path / "debug_output"
        assert not debug_dir.exists()
        DebugWriter(debug_dir)
        assert debug_dir.is_dir()

    def test_write_agent_run_creates_file(self, tmp_path):
        writer = DebugWriter(tmp_path)

        # Mock an AgentRunResult
        mock_result = MagicMock()
        mock_result.all_messages.return_value = []
        mock_result.output = FakeOutput(value="test")

        writer.write_agent_run("test_output.txt", mock_result)

        output_file = tmp_path / "test_output.txt"
        assert output_file.exists()
        content = output_file.read_text()
        assert "value: test" in content

    def test_write_agent_run_with_header(self, tmp_path):
        writer = DebugWriter(tmp_path)

        mock_result = MagicMock()
        mock_result.all_messages.return_value = []
        mock_result.output = FakeOutput(value="x")

        writer.write_agent_run(
            "with_header.txt",
            mock_result,
            header_lines={"AGENT": "test_agent", "ROUND": "1"},
        )

        content = (tmp_path / "with_header.txt").read_text()
        assert "AGENT: test_agent" in content
        assert "ROUND: 1" in content
