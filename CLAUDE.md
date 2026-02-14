# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PodFact is a simple tool to fact-check claims in podcast shows. It is capable of transcribing podcast audio files, extracting claims that need verification and verifying them through online lookups using LLM-powered Agents. It uses Mistral AI's Voxtral Mini Transcribe v2 for transcription, Pydantic AI's Agents framework for building Agents, LLM as provided by Anthropic, and SQLModel library for managing SQLite database.

## Development Journal

This project keeps a development journal documenting key design decisions, significant code changes, and other information that helps developers or code agents understand the evolution and direction of development, as well as help avoid code decisions that were tried and abandoned.

The journal is maintained as individual entry files in `docs/journal/` with an index in `journal.md`. Each entry uses the naming format `YYMMDDXX-short-title.md` where:
- `YYMMDD` = Date (year, month, day)
- `XX` = Sequential number for multiple entries on the same day (01, 02, 03, etc.)
- `short-title` = Kebab-case descriptive title

Entries are organized in reverse chronological order (newest first). Previous entries should not be altered.

## Development Setup

This project uses `uv` for package management and Python 3.14+.

```bash
# Install dependencies
uv sync

# Install in development mode
uv pip install -e .
```

## Build Commands

```bash
# Build the package
uv build
```

## Running Code

```bash
# Run code using uv run
uv run
```

## Testing

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/models/test_agent.py
```

## Architecture

- `src/podfact/` - Main package directory (namespace package `podfact`)
- Modern Python packaging with `pyproject.toml` and `uv_build` backend
