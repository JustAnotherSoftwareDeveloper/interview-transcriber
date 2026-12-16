"""Renderers and canonical JSON persistence for diarized transcripts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, ValidationError

from interview_transcriber.pipeline.alignment import (
    apply_speaker_names,
    join_words_text,
    summarize_speakers,
)
from interview_transcriber.pipeline.models import (
    OutputFormat,
    SpeakerTurn,
    Transcript,
    Word,
)
from interview_transcriber.shared.errors import ArtifactNotFoundError, ConfigError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _WordSchema(BaseModel):
    text: str
    start: float
    end: float
    probability: float = 1.0


class _TurnSchema(BaseModel):
    speaker: str
    start: float
    end: float
    text: str
    words: list[_WordSchema] = Field(default_factory=list[_WordSchema])


class _TranscriptDocument(BaseModel):
    schema_version: int = 1
    source_file: str
    language: str
    language_probability: float
    duration_seconds: float
    model: str
    speaker_map: dict[str, str] = Field(default_factory=dict[str, str])
    turns: list[_TurnSchema] = Field(default_factory=list[_TurnSchema])


def format_timestamp_hms(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS``."""
    clamped = max(0, int(seconds))
    hours, remainder = divmod(clamped, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_subtitle_ts(seconds: float, *, decimal_sep: str) -> str:
    clamped_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(clamped_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_sep}{ms:03d}"


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as SRT timestamp ``HH:MM:SS,mmm``."""
    return _format_subtitle_ts(seconds, decimal_sep=",")


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds as WebVTT timestamp ``HH:MM:SS.mmm``."""
    return _format_subtitle_ts(seconds, decimal_sep=".")


def _chunk_turn_for_subtitles(
    turn: SpeakerTurn,
    *,
    max_chars: int = 110,
    max_duration: float = 7.0,
) -> list[tuple[float, float, str]]:
    if not turn.words or (
        len(turn.text) <= max_chars and (turn.end - turn.start) <= max_duration
    ):
        return [(turn.start, turn.end, turn.text)]

    cues: list[tuple[float, float, str]] = []
    bucket: list[Word] = []
    for word in turn.words:
        if not bucket:
            bucket.append(word)
            continue
        candidate_text = join_words_text([*bucket, word])
        candidate_duration = word.end - bucket[0].start
        if len(candidate_text) > max_chars or candidate_duration > max_duration:
            cues.append((bucket[0].start, bucket[-1].end, join_words_text(bucket)))
            bucket = [word]
        else:
            bucket.append(word)

    if bucket:
        cues.append((bucket[0].start, bucket[-1].end, join_words_text(bucket)))
    return cues


def render_markdown(transcript: Transcript) -> str:
    """Render a human-readable Markdown interview script."""
    summaries = summarize_speakers(transcript.turns, max_quotes=1)
    lines: list[str] = [
        f"# Transcript: {transcript.source_file}",
        "",
        f"- **Duration:** {format_timestamp_hms(transcript.duration_seconds)}",
        (
            f"- **Language:** {transcript.language} "
            f"({transcript.language_probability:.0%})"
        ),
        f"- **Model:** `{transcript.model}`",
        f"- **Speakers detected:** {len(summaries)}",
        "",
    ]
    if summaries:
        lines.extend(
            [
                "## Speakers",
                "",
                "| Speaker | Turns | Speaking Time |",
                "| :--- | ---: | ---: |",
            ]
        )
        lines.extend(
            f"| {item.speaker} | {item.turn_count} | "
            f"{format_timestamp_hms(item.total_seconds)} |"
            for item in summaries
        )
        lines.append("")

    lines.extend(["## Conversation", ""])
    for turn in transcript.turns:
        ts = format_timestamp_hms(turn.start)
        lines.append(f"**[{ts}] {turn.speaker}:** {turn.text}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_text(transcript: Transcript) -> str:
    """Render a clean plain-text transcript."""
    lines = [
        f"[{format_timestamp_hms(turn.start)}] {turn.speaker}: {turn.text}"
        for turn in transcript.turns
    ]
    return "\n\n".join(lines) + ("\n" if lines else "")


def render_srt(transcript: Transcript) -> str:
    """Render SubRip (.srt) subtitles with speaker prefixes."""
    blocks: list[str] = []
    index = 1
    for turn in transcript.turns:
        for start, end, text in _chunk_turn_for_subtitles(turn):
            blocks.append(
                f"{index}\n"
                f"{format_timestamp_srt(start)} --> {format_timestamp_srt(end)}\n"
                f"{turn.speaker}: {text}"
            )
            index += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(transcript: Transcript) -> str:
    """Render WebVTT (.vtt) subtitles with speaker voice tags."""
    blocks: list[str] = ["WEBVTT"]
    for turn in transcript.turns:
        for start, end, text in _chunk_turn_for_subtitles(turn):
            blocks.append(
                f"{format_timestamp_vtt(start)} --> {format_timestamp_vtt(end)}\n"
                f"<v {turn.speaker}>{text}"
            )
    return "\n\n".join(blocks) + "\n"


def render_json(transcript: Transcript) -> str:
    """Serialize ``transcript`` to canonical JSON."""
    doc = _TranscriptDocument(
        source_file=transcript.source_file,
        language=transcript.language,
        language_probability=transcript.language_probability,
        duration_seconds=transcript.duration_seconds,
        model=transcript.model,
        speaker_map=dict(transcript.speaker_map),
        turns=[
            _TurnSchema(
                speaker=turn.speaker,
                start=turn.start,
                end=turn.end,
                text=turn.text,
                words=[
                    _WordSchema(
                        text=w.text,
                        start=w.start,
                        end=w.end,
                        probability=w.probability,
                    )
                    for w in turn.words
                ],
            )
            for turn in transcript.turns
        ],
    )
    return doc.model_dump_json(indent=2) + "\n"


def render_transcript(transcript: Transcript, fmt: OutputFormat) -> str:
    """Dispatch rendering for the requested ``OutputFormat``."""
    match fmt:
        case OutputFormat.MD:
            return render_markdown(transcript)
        case OutputFormat.TXT:
            return render_text(transcript)
        case OutputFormat.SRT:
            return render_srt(transcript)
        case OutputFormat.VTT:
            return render_vtt(transcript)
        case OutputFormat.JSON:
            return render_json(transcript)


def load_transcript_json(path: Path) -> Transcript:
    """Load and validate a canonical ``transcript.json`` artifact."""
    if not path.is_file():
        raise ArtifactNotFoundError(
            f"Transcript JSON not found at {path}. Run 'transcribe run' first."
        )
    raw = path.read_text(encoding="utf-8")
    try:
        doc = _TranscriptDocument.model_validate_json(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid transcript JSON at {path}: {exc}") from exc

    turns = tuple(
        SpeakerTurn(
            speaker=t.speaker,
            start=t.start,
            end=t.end,
            text=t.text,
            words=tuple(
                Word(
                    text=w.text,
                    start=w.start,
                    end=w.end,
                    probability=w.probability,
                )
                for w in t.words
            ),
        )
        for t in doc.turns
    )
    return Transcript(
        source_file=doc.source_file,
        language=doc.language,
        language_probability=doc.language_probability,
        duration_seconds=doc.duration_seconds,
        model=doc.model,
        turns=turns,
        speaker_map=tuple(doc.speaker_map.items()),
    )


def relabel_transcript(
    transcript: Transcript,
    *,
    speaker_names: Sequence[str] = (),
    speaker_map: Sequence[tuple[str, str]] = (),
) -> Transcript:
    """Return a new ``Transcript`` with updated speaker labels."""
    remapped_turns, updated_map = apply_speaker_names(
        transcript.turns,
        speaker_names=speaker_names,
        speaker_map=speaker_map,
    )
    return Transcript(
        source_file=transcript.source_file,
        language=transcript.language,
        language_probability=transcript.language_probability,
        duration_seconds=transcript.duration_seconds,
        model=transcript.model,
        turns=remapped_turns,
        speaker_map=updated_map,
    )
