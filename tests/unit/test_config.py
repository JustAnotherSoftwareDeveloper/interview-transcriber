"""Unit tests for four-tier configuration precedence and validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from interview_transcriber.shared.config import load_settings
from interview_transcriber.shared.errors import ConfigError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_config_precedence_cli_over_env_over_dotenv_over_toml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        'model = "small"\nlanguage = "fr"\nmerge_gap_seconds = 3.0\n',
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "TRANSCRIBER_MODEL=medium\nTRANSCRIBER_DEVICE=cpu\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TRANSCRIBER_MODEL", "large-v2")
    monkeypatch.delenv("TRANSCRIBER_LANGUAGE", raising=False)
    monkeypatch.delenv("TRANSCRIBER_DEVICE", raising=False)

    settings = load_settings(
        env_file=dotenv_file,
        config_path=toml_file,
        overrides={"merge_gap_seconds": 2.25},
    )

    assert settings.model == "large-v2"  # env beats .env and TOML
    assert settings.device == "cpu"  # .env beats default
    assert settings.language == "fr"  # TOML beats default when env unset
    assert settings.merge_gap_seconds == 2.25  # CLI override beats TOML


@pytest.mark.unit
def test_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    bad_toml = tmp_path / "config.toml"
    bad_toml.write_text("model = [unclosed", encoding="utf-8")

    with pytest.raises(ConfigError, match="Failed to parse config file"):
        load_settings(env_file=None, config_path=bad_toml)


@pytest.mark.unit
def test_log_level_normalizes_and_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRANSCRIBER_LOG_LEVEL", "debug")
    settings = load_settings(env_file=None)
    assert settings.log_level == "DEBUG"

    monkeypatch.setenv("TRANSCRIBER_LOG_LEVEL", "noisy")
    with pytest.raises(ConfigError, match="Unsupported log_level"):
        load_settings(env_file=None)
