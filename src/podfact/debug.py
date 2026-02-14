"""Debug writer for logging agent interactions to human-readable text files."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic_ai.agent import AgentRunResult
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


DIVIDER = "=" * 80
SECTION_DIVIDER = "─" * 78


class DebugWriter:
    """Writes agent run results to formatted text files for debugging."""

    def __init__(self, debug_dir: Path) -> None:
        self.debug_dir = debug_dir
        self.debug_dir.mkdir(parents=True, exist_ok=True)

    def write_agent_run(
        self,
        filename: str,
        result: AgentRunResult,
        *,
        header_lines: dict[str, str] | None = None,
    ) -> None:
        """Write a single agent run's messages to a formatted text file.

        Args:
            filename: Name of the output file (without directory).
            result: The AgentRunResult from a pydantic-ai agent run.
            header_lines: Optional key-value pairs to display in the file header.
        """
        lines: list[str] = []

        # Header
        lines.append(DIVIDER)
        if header_lines:
            for key, value in header_lines.items():
                lines.append(f"{key}: {value}")
        lines.append(DIVIDER)
        lines.append("")

        # Messages
        for message in result.all_messages():
            if isinstance(message, ModelRequest):
                lines.extend(_format_request(message))
            elif isinstance(message, ModelResponse):
                lines.extend(_format_response(message))

        # Structured output
        lines.append(f"── Structured Output {SECTION_DIVIDER}"[: len(SECTION_DIVIDER) + 3])
        lines.append("")
        lines.append(_format_output(result.output))
        lines.append("")

        filepath = self.debug_dir / filename
        filepath.write_text("\n".join(lines), encoding="utf-8")


def _format_request(message: ModelRequest) -> list[str]:
    lines: list[str] = []
    lines.append(f"── Request {SECTION_DIVIDER}"[: len(SECTION_DIVIDER) + 3])
    lines.append("")

    for part in message.parts:
        if isinstance(part, SystemPromptPart):
            lines.append("[System Prompt]")
            lines.append(part.content)
            lines.append("")
        elif isinstance(part, UserPromptPart):
            lines.append("[User Prompt]")
            content = part.content if isinstance(part.content, str) else str(part.content)
            lines.append(content)
            lines.append("")
        elif isinstance(part, ToolReturnPart):
            lines.append(f"[Tool Return: {part.tool_name}]")
            content = part.content if isinstance(part.content, str) else str(part.content)
            # Indent tool return content for readability
            for line in content.splitlines():
                lines.append(f"  {line}")
            lines.append("")
        elif isinstance(part, RetryPromptPart):
            lines.append("[Retry Prompt]")
            content = part.content if isinstance(part.content, str) else str(part.content)
            lines.append(content)
            lines.append("")

    return lines


def _format_response(message: ModelResponse) -> list[str]:
    lines: list[str] = []

    meta_parts = []
    if message.model_name:
        meta_parts.append(f"Model: {message.model_name}")

    header = "── Response "
    if meta_parts:
        header += f"[{' | '.join(meta_parts)}] "
    header += SECTION_DIVIDER
    lines.append(header[: len(SECTION_DIVIDER) + 3])
    lines.append("")

    for part in message.parts:
        if isinstance(part, TextPart):
            lines.append("[Text]")
            lines.append(part.content)
            lines.append("")
        elif isinstance(part, ToolCallPart):
            lines.append(f"[Tool Call: {part.tool_name}]")
            args = part.args
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    pass
            if isinstance(args, dict):
                for key, value in args.items():
                    lines.append(f"  {key}: {value}")
            elif args is not None:
                lines.append(f"  {args}")
            lines.append("")

    return lines


def _format_output(output: object) -> str:
    """Format a pydantic model or other output for display."""
    if hasattr(output, "model_dump"):
        data = output.model_dump()
        return _format_dict(data, indent=0)
    return str(output)


def _format_dict(data: dict | list | object, indent: int = 0) -> str:
    prefix = "  " * indent
    lines: list[str] = []

    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{prefix}{key}:")
                lines.append(_format_dict(value, indent + 1))
            elif isinstance(value, list):
                lines.append(f"{prefix}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        lines.append(f"{prefix}  -")
                        lines.append(_format_dict(item, indent + 2))
                    else:
                        lines.append(f"{prefix}  - {item}")
            else:
                lines.append(f"{prefix}{key}: {value}")
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                lines.append(f"{prefix}-")
                lines.append(_format_dict(item, indent + 1))
            else:
                lines.append(f"{prefix}- {item}")
    else:
        lines.append(f"{prefix}{data}")

    return "\n".join(lines)
