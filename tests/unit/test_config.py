"""Unit tests for four-tier configuration precedence, secrets, and validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from interview_transcriber.shared.config import load_settings
from interview_transcriber.shared.errors import ConfigError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_in_code_fallbacks_fit_2gib_vram_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "TRANSCRIBER_MODEL",
        "TRANSCRIBER_COMPUTE_TYPE",
        "TRANSCRIBER_BATCH_SIZE",
        "TRANSCRIBER_DEVICE",
        "HF_TOKEN",
        "TRANSCRIBER_HF_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(env_file=None, config_path=tmp_path / "missing.toml")

    assert settings.model == "small"
    assert settings.compute_type == "int8"
    assert settings.batch_size == 4
    assert settings.device == "auto"
    assert settings.hf_token is None


@pytest.mark.unit
def test_config_precedence_cli_over_env_over_dotenv_over_toml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        'model = "small"\ndevice = "cuda"\nlanguage = "fr"\nmerge_gap_seconds = 3.0\n',
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "TRANSCRIBER_MODEL=medium\nTRANSCRIBER_DEVICE=cpu\nHF_TOKEN=hf_from_dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRANSCRIBER_MODEL", "large-v2")
    monkeypatch.delenv("TRANSCRIBER_LANGUAGE", raising=False)
    monkeypatch.delenv("TRANSCRIBER_DEVICE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("TRANSCRIBER_HF_TOKEN", raising=False)

    settings = load_settings(
        env_file=dotenv_file,
        config_path=toml_file,
        overrides={"merge_gap_seconds": 2.25},
    )

    assert settings.model == "large-v2"  # env beats .env and TOML
    assert settings.device == "cpu"  # .env beats TOML ("cuda")
    assert settings.language == "fr"  # TOML beats default when env/.env unset
    assert settings.merge_gap_seconds == 2.25  # CLI override beats TOML
    assert settings.hf_token is not None
    assert settings.hf_token.get_secret_value() == "hf_from_dotenv"
    assert "hf_from_dotenv" not in repr(settings)


@pytest.mark.unit
def test_empty_hf_token_in_dotenv_resolves_to_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("HF_TOKEN=   \n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("TRANSCRIBER_HF_TOKEN", raising=False)

    settings = load_settings(env_file=dotenv_file, config_path=tmp_path / "none.toml")

    assert settings.hf_token is None


@pytest.mark.unit
def test_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    bad_toml = tmp_path / "config.toml"
    bad_toml.write_text("model = [unclosed", encoding="utf-8")

    with pytest.raises(ConfigError, match="Failed to parse config file"):
        load_settings(env_file=None, config_path=bad_toml)


@pytest.mark.unit
def test_log_level_and_device_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSCRIBER_LOG_LEVEL", "debug")
    settings = load_settings(env_file=None)
    assert settings.log_level == "DEBUG"

    monkeypatch.setenv("TRANSCRIBER_LOG_LEVEL", "noisy")
    with pytest.raises(ConfigError, match="Unsupported log_level"):
        load_settings(env_file=None)

    monkeypatch.delenv("TRANSCRIBER_LOG_LEVEL", raising=False)
    with pytest.raises(ConfigError, match="Unsupported device"):
        load_settings(env_file=None, overrides={"device": "tpu"})
