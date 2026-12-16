"""Immutable domain models for transcription, diarization, and output formatting."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class OutputFormat(StrEnum):
    """Supported transcript output formats."""

    MD = "md"
    TXT = "txt"
    SRT = "srt"
    VTT = "vtt"
    JSON = "json"


DEFAULT_OUTPUT_FORMATS: tuple[OutputFormat, ...] = (
    OutputFormat.MD,
    OutputFormat.TXT,
    OutputFormat.JSON,
)


@dataclass(frozen=True, slots=True)
class Word:
    """Single recognized word with timestamps."""

    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True, slots=True)
class RawSegment:
    """Raw ASR segment emitted by a transcription backend."""

    text: str
    start: float
    end: float
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class TranscriptionOutput:
    """Aggregate output returned by an ASR backend."""

    segments: tuple[RawSegment, ...]
    language: str
    language_probability: float
    model: str


@dataclass(frozen=True, slots=True)
class SpeakerSpan:
    """Contiguous diarization interval attributed to one speaker ID."""

    speaker_id: str
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class LabeledWord:
    """Word paired with its assigned speaker label."""

    speaker: str
    word: Word


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """Merged conversational turn spoken by a single speaker."""

    speaker: str
    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeakerSummary:
    """Per-speaker stats and representative quotes for easy identification."""

    speaker: str
    turn_count: int
    total_seconds: float
    sample_quotes: tuple[tuple[float, str], ...]


@dataclass(frozen=True, slots=True)
class Transcript:
    """Complete diarized transcript for an audio or video recording."""

    source_file: str
    language: str
    language_probability: float
    duration_seconds: float
    model: str
    turns: tuple[SpeakerTurn, ...]
    speaker_map: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Per-invocation options controlling transcription and diarization."""

    speakers: int | None = None
    speaker_names: tuple[str, ...] = ()
    speaker_map: tuple[tuple[str, str], ...] = ()
    diarize: bool = True
    normalize: bool = False
    merge_gap_seconds: float = 1.5
    diarize_threshold: float = 0.5
    initial_prompt: str | None = None
    language: str | None = None
    formats: tuple[OutputFormat, ...] = DEFAULT_OUTPUT_FORMATS
    export_samples: bool = False
    force: bool = False


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of transcribing one audio file."""

    source_file: Path
    output_dir: Path | None
    written_files: tuple[Path, ...]
    sample_files: tuple[Path, ...]
    transcript: Transcript
    skipped: bool = False
