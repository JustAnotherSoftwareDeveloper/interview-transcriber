"""Immutable domain models for transcription, diarization, and formatting.

All internal pipeline data flows through frozen slotted dataclasses and
``StrEnum`` values; untrusted JSON or config payloads are validated at the
boundary with Pydantic before entering this layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class OutputFormat(StrEnum):
    """Supported transcript rendering formats.

    Attributes:
        MD: Human-readable Markdown script with speaker summary table.
        TXT: Timestamped plain-text conversation log.
        SRT: SubRip subtitle cues with speaker prefixes.
        VTT: WebVTT subtitle cues with ``<v Speaker>`` voice tags.
        JSON: Canonical schema-versioned transcript retaining word timestamps.
    """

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
    """Single recognized word token with audio-relative timestamps.

    Attributes:
        text: Surface word text as emitted by WhisperX.
        start: Start timestamp in seconds from audio beginning.
        end: End timestamp in seconds from audio beginning.
        probability: Token or alignment confidence score in ``[0.0, 1.0]``.
    """

    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True, slots=True)
class RawSegment:
    """Raw ASR segment emitted by a transcription backend.

    Attributes:
        text: Full segment text.
        start: Segment start offset in seconds.
        end: Segment end offset in seconds.
        words: Optional phoneme-aligned word-level timestamps within this segment.
    """

    text: str
    start: float
    end: float
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class TranscriptionOutput:
    """Aggregate result returned by an ASR backend.

    Attributes:
        segments: Ordered raw ASR segments covering the recording.
        language: Detected or forced ISO 639-1 language code.
        language_probability: Confidence in the reported language in ``[0.0, 1.0]``.
        model: Human-readable model identifier recorded in transcript metadata.
    """

    segments: tuple[RawSegment, ...]
    language: str
    language_probability: float
    model: str


@dataclass(frozen=True, slots=True)
class SpeakerSpan:
    """Contiguous diarization interval attributed to one speaker ID.

    Attributes:
        speaker_id: Stable diarizer cluster label (for example ``SPEAKER_00``).
        start: Interval start offset in seconds.
        end: Interval end offset in seconds.
    """

    speaker_id: str
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class LabeledWord:
    """Recognized word paired with its aligned speaker label.

    Attributes:
        speaker: Speaker identifier assigned during word-to-span alignment.
        word: Underlying timestamped word token.
    """

    speaker: str
    word: Word


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """Merged conversational turn spoken continuously by a single speaker.

    Attributes:
        speaker: Display name or raw speaker ID for the turn.
        start: Start timestamp in seconds (first word).
        end: End timestamp in seconds (last word).
        text: Punctuation-normalized prose text for the turn.
        words: Underlying word tokens preserved for subtitle chunking and JSON.
    """

    speaker: str
    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeakerSummary:
    """Per-speaker speaking totals and representative quotes for voice lookup.

    Attributes:
        speaker: Speaker ID or display name.
        turn_count: Total number of merged conversational turns.
        total_seconds: Sum of turn durations attributed to this speaker.
        sample_quotes: Up to ``max_quotes`` ``(start_seconds, snippet)`` pairs.
    """

    speaker: str
    turn_count: int
    total_seconds: float
    sample_quotes: tuple[tuple[float, str], ...]


@dataclass(frozen=True, slots=True)
class Transcript:
    """Complete diarized transcript for an audio or video recording.

    Attributes:
        source_file: Original recording filename (basename only).
        language: ISO 639-1 language code reported by ASR.
        language_probability: Language detection confidence in ``[0.0, 1.0]``.
        duration_seconds: Recording duration in seconds.
        model: ASR model identifier used to generate the transcript.
        turns: Ordered conversational speaker turns.
        speaker_map: Ordered ``(original_id, display_name)`` mapping pairs.
    """

    source_file: str
    language: str
    language_probability: float
    duration_seconds: float
    model: str
    turns: tuple[SpeakerTurn, ...]
    speaker_map: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Per-invocation options controlling transcription, diarization, and output.

    Attributes:
        speakers: Exact speaker count hint, or ``None`` for automatic detection.
        min_speakers: Lower bound on speaker count when ``speakers`` is omitted.
        max_speakers: Upper bound on speaker count when ``speakers`` is omitted.
        speaker_names: Positional speaker names in order of first appearance.
        speaker_map: Explicit ``(source_label, target_name)`` renames.
        diarize: Whether to run Pyannote speaker diarization.
        normalize: Whether to apply ffmpeg loudness normalization during decode.
        merge_gap_seconds: Max pause in seconds bridged within one speaker turn.
        initial_prompt: Optional ASR vocabulary bias prompt.
        language: Optional forced language code (``None`` auto-detects).
        formats: Output formats to write (canonical JSON is always ensured).
        export_samples: Whether to slice one preview WAV per detected speaker.
        force: Overwrite existing ``transcript.json`` outputs instead of skipping.
    """

    speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    speaker_names: tuple[str, ...] = ()
    speaker_map: tuple[tuple[str, str], ...] = ()
    diarize: bool = True
    normalize: bool = False
    merge_gap_seconds: float = 1.5
    initial_prompt: str | None = None
    language: str | None = None
    formats: tuple[OutputFormat, ...] = DEFAULT_OUTPUT_FORMATS
    export_samples: bool = False
    force: bool = False


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of transcribing a single recording.

    Attributes:
        source_file: Input audio or video path.
        output_dir: Destination folder for artifacts, or ``None`` in stdout mode.
        written_files: Transcript artifact paths written during this run.
        sample_files: Speaker preview WAV paths written when ``export_samples``
            was enabled.
        transcript: Resulting (or previously cached) ``Transcript`` object.
        skipped: ``True`` when an existing ``transcript.json`` was reused.
    """

    source_file: Path
    output_dir: Path | None
    written_files: tuple[Path, ...]
    sample_files: tuple[Path, ...]
    transcript: Transcript
    skipped: bool = False
