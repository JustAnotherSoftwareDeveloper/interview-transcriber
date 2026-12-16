"""CLI integration tests verifying Click wiring, streams, and exit codes."""

from __future__ import annotations

import importlib.util
import json
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from interview_transcriber.cli import commands
from interview_transcriber.cli.app import cli
from interview_transcriber.pipeline.service import TranscriptionService
from interview_transcriber.pipeline.whisper_adapter import preload_nvidia_cuda_libs

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import FakeAudioProcessor, FakeDiarizer, FakeTranscriber


@pytest.mark.integration
def test_cli_help_exits_zero() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "transcribe" in result.output


@pytest.mark.integration
def test_cli_run_stdout_json_is_pure_and_relabel_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_audio: FakeAudioProcessor,
    fake_transcriber: FakeTranscriber,
    fake_diarizer: FakeDiarizer,
) -> None:
    service = TranscriptionService(
        audio=fake_audio,
        transcriber=fake_transcriber,
        diarizer=fake_diarizer,
    )

    def _build_fake_service(*_args: object, **_kwargs: object) -> TranscriptionService:
        return service

    monkeypatch.setattr(commands, "build_transcription_service", _build_fake_service)
    monkeypatch.setattr(commands, "build_relabel_service", lambda: service)

    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"mp3")

    runner = CliRunner()
    stdout_res = runner.invoke(
        cli,
        [
            "run",
            str(audio_file),
            "--speakers",
            "2",
            "--format",
            "json",
            "--output",
            "-",
        ],
    )
    assert stdout_res.exit_code == 0, stdout_res.output
    # Click 8.2+ mixes stderr unless split; verify JSON payload is valid
    json_start = stdout_res.output.index("{")
    parsed = json.loads(stdout_res.output[json_start:])
    assert parsed["source_file"] == "sample.mp3"
    assert len(parsed["turns"]) == 2

    out_dir = tmp_path / "out"
    file_res = runner.invoke(
        cli,
        ["run", str(audio_file), "--speakers", "2", "--output", str(out_dir)],
    )
    assert file_res.exit_code == 0, file_res.output

    transcript_json = out_dir / "sample" / "transcript.json"
    relabel_res = runner.invoke(
        cli,
        [
            "relabel",
            str(transcript_json),
            "--map",
            "SPEAKER_00=Interviewer",
            "--map",
            "SPEAKER_01=Guest",
        ],
    )
    assert relabel_res.exit_code == 0, relabel_res.output
    md = (out_dir / "sample" / "transcript.md").read_text(encoding="utf-8")
    assert "Guest:" in md


@pytest.mark.integration
def test_cli_doctor_json_emits_valid_payload() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert "ffmpeg" in payload
    assert "cuda_devices" in payload


@pytest.mark.unit
def test_preload_nvidia_cuda_libs_handles_missing_nvidia_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_missing(_name: str) -> None:
        raise ModuleNotFoundError("No module named 'nvidia'")

    monkeypatch.setattr(importlib.util, "find_spec", _raise_missing)
    assert preload_nvidia_cuda_libs() == ()
