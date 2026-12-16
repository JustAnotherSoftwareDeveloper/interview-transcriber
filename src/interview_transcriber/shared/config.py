"""Four-tier application configuration: CLI > env/.env > XDG TOML > defaults."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from interview_transcriber.shared.errors import ConfigError


def default_config_path() -> Path:
    """Return the XDG user config path for interview-transcriber."""
    xdg_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_home).expanduser() if xdg_home else Path.home() / ".config"
    return base / "interview-transcriber" / "config.toml"


def _load_toml_defaults(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(
            f"Failed to parse config file at {config_path}: {exc}. "
            "Fix the TOML syntax or remove the file."
        ) from exc
    return dict(raw)


class AppSettings(BaseSettings):
    """Validated runtime settings loaded from environment, .env, and XDG TOML."""

    model_config = SettingsConfigDict(
        env_prefix="TRANSCRIBER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model: str = Field(default="large-v3", min_length=1)
    model_dir: Path | None = Field(default=None)
    device: str = Field(default="auto")
    compute_type: str = Field(default="auto")
    language: str | None = Field(default="en")
    input_dir: Path = Field(default=Path("input"))
    output_dir: Path = Field(default=Path("output"))
    models_dir: Path = Field(default=Path("models"))
    merge_gap_seconds: float = Field(default=1.5, ge=0.0, le=30.0)
    diarize_threshold: float = Field(default=0.5, gt=0.0, lt=2.0)
    diarize_threads: int = Field(default=4, ge=1, le=64)


def load_settings(
    *,
    env_file: Path | None = Path(".env"),
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppSettings:
    """Load settings enforcing CLI overrides > env/.env > XDG TOML > defaults."""
    resolved_config = config_path or default_config_path()
    toml_values = _load_toml_defaults(resolved_config)

    # First load env/.env values on top of TOML defaults by only supplying
    # TOML values whose env keys are unset, then apply explicit CLI overrides.
    env_prefix = "TRANSCRIBER_"
    merged_init: dict[str, Any] = {
        key: value
        for key, value in toml_values.items()
        if f"{env_prefix}{key.upper()}" not in os.environ
    }

    try:
        base = AppSettings(
            _env_file=env_file if env_file and env_file.is_file() else None,  # type: ignore[call-arg]
            **merged_init,
        )
        if not overrides:
            return base
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        if not clean_overrides:
            return base
        return AppSettings.model_validate(
            {**base.model_dump(), **clean_overrides},
        )
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration: {exc}") from exc
