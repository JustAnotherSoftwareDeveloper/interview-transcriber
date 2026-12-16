"""CLI integration tests verifying Click wiring, streams, and exit codes."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from interview_transcriber.cli import commands
from interview_transcriber.cli.app import cli
from interview_transcriber.cli.runtime import PACKAGE_LOGGER_NAME, ExitCode
from interview_transcriber.pipeline.service import TranscriptionService
from interview_transcriber.shared.errors import ArtifactNotFoundError, ConfigError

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
def test_cli_run_rejects_conflicting_speaker_bounds(tmp_path: Path) -> None:
    audio_file = tmp_path / "clip.mp3"
    audio_file.write_bytes(b"mp3")
    runner = CliRunner()

    conflict = runner.invoke(
        cli,
        ["run", str(audio_file), "--speakers", "2", "--min-speakers", "1"],
    )
    assert isinstance(conflict.exception, ConfigError)

    inverted = runner.invoke(
        cli,
        ["run", str(audio_file), "--min-speakers", "4", "--max-speakers", "2"],
    )
    assert isinstance(inverted.exception, ConfigError)


@pytest.mark.integration
def test_cli_doctor_json_emits_valid_payload() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert "ffmpeg" in payload
    assert "whisperx_version" in payload
    assert "torch_version" in payload
    assert "cuda_devices" in payload
    assert "hf_token_configured" in payload


@pytest.mark.integration
def test_cli_doctor_verify_hf_exits_auth_error_when_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("TRANSCRIBER_HF_TOKEN", raising=False)

    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--verify-hf"])

    assert result.exit_code == ExitCode.AUTH_ERROR
    assert "HF_TOKEN" in result.output


@pytest.mark.unit
def test_package_root_logger_attaches_null_handler() -> None:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)


@pytest.mark.integration
def test_cli_verbose_log_file_keeps_doctor_stdout_json_pure(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "diag.log"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["-v", "--log-file", str(log_path), "doctor", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "ffmpeg" in payload
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "Initialized CLI runtime" in log_text
    assert "Collected diagnostics" in log_text


@pytest.mark.integration
def test_cli_quiet_suppresses_stderr_progress(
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
    audio_file = tmp_path / "quiet.mp3"
    audio_file.write_bytes(b"mp3")
    out_dir = tmp_path / "out"

    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["-q", "run", str(audio_file), "--speakers", "2", "--output", str(out_dir)],
    )
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert (out_dir / "quiet" / "transcript.json").is_file()


@pytest.mark.integration
def test_cli_verbose_logs_traceback_to_log_file_on_domain_error(tmp_path: Path) -> None:
    log_path = tmp_path / "error.log"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["-v", "--log-file", str(log_path), "run", str(tmp_path / "missing.mp3")],
    )
    assert isinstance(result.exception, ArtifactNotFoundError)
    log_text = log_path.read_text(encoding="utf-8")
    assert "Command failed" in log_text
    assert "ArtifactNotFoundError" in log_text
