"""Unit tests for TranscriptionService using verified in-memory fakes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from interview_transcriber.pipeline.models import OutputFormat, RunOptions
from interview_transcriber.pipeline.service import TranscriptionService
from interview_transcriber.shared.errors import ArtifactNotFoundError

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import FakeAudioProcessor, FakeDiarizer, FakeTranscriber


@pytest.mark.unit
def test_transcribe_file_writes_outputs_and_samples(
    tmp_path: Path,
    fake_audio: FakeAudioProcessor,
    fake_transcriber: FakeTranscriber,
    fake_diarizer: FakeDiarizer,
) -> None:
    audio_file = tmp_path / "family_chat.mp3"
    audio_file.write_bytes(b"fake mp3 bytes")
    out_root = tmp_path / "output"

    service = TranscriptionService(
        audio=fake_audio,
        transcriber=fake_transcriber,
        diarizer=fake_diarizer,
    )
    options = RunOptions(
        speakers=2,
        speaker_names=("Interviewer", "Guest"),
        normalize=True,
        export_samples=True,
        formats=(OutputFormat.MD, OutputFormat.TXT, OutputFormat.SRT),
    )

    result = service.transcribe_file(audio_file, output_dir=out_root, options=options)

    assert not result.skipped
    assert fake_audio.decode_calls[0][1] is True
    assert fake_diarizer.calls[0][1] == 2
    assert len(result.transcript.turns) == 2
    assert [t.speaker for t in result.transcript.turns] == ["Interviewer", "Guest"]
    assert (out_root / "family_chat" / "transcript.md").is_file()
    assert (out_root / "family_chat" / "transcript.txt").is_file()
    assert (out_root / "family_chat" / "transcript.srt").is_file()
    assert (out_root / "family_chat" / "transcript.json").is_file()
    assert len(result.sample_files) == 2

    # Second run without --force skips re-running inference
    second = service.transcribe_file(audio_file, output_dir=out_root, options=options)
    assert second.skipped
    assert len(fake_transcriber.calls) == 1


@pytest.mark.unit
def test_transcribe_directory_processes_supported_media_and_relabels(
    tmp_path: Path,
    fake_audio: FakeAudioProcessor,
    fake_transcriber: FakeTranscriber,
    fake_diarizer: FakeDiarizer,
) -> None:
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    (in_dir / "clip_a.m4a").write_bytes(b"m4a")
    (in_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    out_dir = tmp_path / "output"

    service = TranscriptionService(
        audio=fake_audio,
        transcriber=fake_transcriber,
        diarizer=fake_diarizer,
    )
    results = service.transcribe_directory(
        in_dir,
        output_dir=out_dir,
        options=RunOptions(speakers=2),
    )
    assert len(results) == 1
    json_artifact = out_dir / "clip_a" / "transcript.json"
    assert json_artifact.is_file()

    updated, written = service.relabel_file(
        json_artifact,
        speaker_map=(("SPEAKER_00", "Host"), ("SPEAKER_01", "Guest")),
    )
    assert [t.speaker for t in updated.turns] == ["Host", "Guest"]
    assert len(written) == 3  # md, txt, json regenerated
    md_text = (out_dir / "clip_a" / "transcript.md").read_text(encoding="utf-8")
    assert "**[00:00:00] Host:**" in md_text
    assert "**[00:00:02] Guest:**" in md_text


@pytest.mark.unit
def test_transcribe_directory_raises_when_empty(
    tmp_path: Path,
    fake_audio: FakeAudioProcessor,
    fake_transcriber: FakeTranscriber,
) -> None:
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    service = TranscriptionService(audio=fake_audio, transcriber=fake_transcriber)

    with pytest.raises(ArtifactNotFoundError, match="No supported audio or video"):
        service.transcribe_directory(
            in_dir,
            output_dir=tmp_path / "output",
            options=RunOptions(),
        )
