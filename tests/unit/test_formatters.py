"""Unit tests for Markdown, TXT, SRT, VTT, and canonical JSON formatters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from interview_transcriber.pipeline.formatters import (
    load_transcript_json,
    relabel_transcript,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    render_vtt,
)
from interview_transcriber.pipeline.models import SpeakerTurn, Transcript, Word
from interview_transcriber.shared.errors import ArtifactNotFoundError, ConfigError

if TYPE_CHECKING:
    from pathlib import Path


def _sample_transcript() -> Transcript:
    return Transcript(
        source_file="interview.mp3",
        language="en",
        language_probability=0.98,
        duration_seconds=65.0,
        model="large-v3",
        speaker_map=(("SPEAKER_00", "Interviewer"), ("SPEAKER_01", "Guest")),
        turns=(
            SpeakerTurn(
                speaker="Interviewer",
                start=1.25,
                end=3.5,
                text="Tell me about your first job.",
                words=(
                    Word("Tell", 1.25, 1.5),
                    Word("me", 1.5, 1.7),
                    Word("about", 1.7, 2.0),
                    Word("your", 2.0, 2.4),
                    Word("first", 2.4, 2.9),
                    Word("job.", 2.9, 3.5),
                ),
            ),
            SpeakerTurn(
                speaker="Guest",
                start=4.0,
                end=15.0,
                text=(
                    "I started delivering newspapers before sunrise every morning "
                    "and saved every single nickel to buy my first bicycle."
                ),
                words=(
                    Word("I", 4.0, 4.2),
                    Word("started", 4.2, 4.8),
                    Word("delivering", 4.8, 5.5),
                    Word("newspapers", 5.5, 6.3),
                    Word("before", 6.3, 6.8),
                    Word("sunrise", 6.8, 7.4),
                    Word("every", 7.4, 7.9),
                    Word("morning", 7.9, 8.5),
                    Word("and", 9.0, 9.3),
                    Word("saved", 9.3, 9.9),
                    Word("every", 9.9, 10.4),
                    Word("single", 10.4, 11.0),
                    Word("nickel", 11.0, 11.8),
                    Word("to", 11.8, 12.1),
                    Word("buy", 12.1, 12.6),
                    Word("my", 12.6, 13.0),
                    Word("first", 13.0, 13.8),
                    Word("bicycle.", 13.8, 15.0),
                ),
            ),
        ),
    )


@pytest.mark.unit
def test_render_markdown_and_text_include_headers_and_dialogue() -> None:
    transcript = _sample_transcript()

    md = render_markdown(transcript)
    txt = render_text(transcript)

    assert "# Transcript: interview.mp3" in md
    assert "| Interviewer | 1 |" in md
    assert "**[00:00:01] Interviewer:** Tell me about your first job." in md
    assert "[00:00:01] Interviewer: Tell me about your first job." in txt


@pytest.mark.unit
def test_render_srt_and_vtt_chunk_long_turns_cleanly() -> None:
    transcript = _sample_transcript()

    srt = render_srt(transcript)
    vtt = render_vtt(transcript)

    assert "00:00:01,250 --> 00:00:03,500" in srt
    assert "3\n" in srt  # Long second turn split into multiple readable cues
    assert vtt.startswith("WEBVTT\n\n")
    assert "<v Interviewer>Tell me about your first job." in vtt


@pytest.mark.unit
def test_json_round_trip_and_relabel(tmp_path: Path) -> None:
    transcript = _sample_transcript()
    json_path = tmp_path / "transcript.json"
    json_path.write_text(render_json(transcript), encoding="utf-8")

    loaded = load_transcript_json(json_path)
    assert loaded == transcript

    relabeled = relabel_transcript(loaded, speaker_map=(("Guest", "Dr. Smith"),))
    assert [t.speaker for t in relabeled.turns] == ["Interviewer", "Dr. Smith"]


@pytest.mark.unit
def test_load_transcript_json_errors_on_missing_or_invalid(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError):
        load_transcript_json(tmp_path / "missing.json")

    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_transcript_json(bad_path)
