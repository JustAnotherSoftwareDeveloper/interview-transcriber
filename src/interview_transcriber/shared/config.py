"""Four-tier application configuration loader and validated settings model.

Settings are resolved in strict descending precedence:
CLI flags > environment variables / ``.env`` > XDG TOML config > built-in defaults.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from interview_transcriber.shared.errors import ConfigError

logger = logging.getLogger(__name__)

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)


def default_config_path() -> Path:
    """Return the default XDG user configuration path.

    Honors ``$XDG_CONFIG_HOME`` when set and falls back to ``~/.config``.

    Returns:
        Path to ``interview-transcriber/config.toml`` under the user config root.
    """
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
    """Validated runtime settings loaded from environment, ``.env``, and TOML.

    Attributes:
        model: Whisper model identifier passed to ``faster-whisper``.
        model_dir: Optional local CTranslate2 model directory for offline runs.
        device: Inference device selector (``auto``, ``cuda``, or ``cpu``).
        compute_type: CTranslate2 quantization mode (e.g., ``auto``, ``float16``).
        language: Optional ISO 639-1 language code; ``None`` or empty auto-detects.
        input_dir: Default batch input folder for audio and video files.
        output_dir: Default root folder for generated transcript directories.
        models_dir: Local cache directory for downloaded ONNX diarization weights.
        merge_gap_seconds: Maximum pause in seconds bridged when merging turns.
        diarize_threshold: Clustering threshold used when speaker count is omitted.
        diarize_threads: CPU thread count allocated to ``sherpa-onnx``.
        log_level: Default diagnostic log level when ``-v``/``-q`` are not passed.
    """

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
    log_level: str = Field(default="WARNING")

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ValueError(
                f"Unsupported log_level '{value}'. Choose one of: {allowed}."
            )
        return normalized


def load_settings(
    *,
    env_file: Path | None = Path(".env"),
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppSettings:
    """Load validated settings enforcing four-tier precedence.

    Precedence order (highest to lowest): explicit ``overrides`` (CLI flags),
    process environment variables, ``env_file`` (``.env``), XDG TOML config,
    and built-in field defaults.

    Args:
        env_file: Optional path to a dotenv file; ignored if missing.
        config_path: Optional TOML config file path; defaults to the XDG path.
        overrides: Explicit highest-precedence values (``None`` entries ignored).

    Returns:
        Validated ``AppSettings`` instance.

    Raises:
        ConfigError: If the TOML file cannot be parsed or any setting fails
            validation.
    """
    resolved_config = config_path or default_config_path()
    toml_values = _load_toml_defaults(resolved_config)

    # Pydantic-settings gives init kwargs higher priority than environment
    # variables. Filter out TOML keys that are already set in os.environ so
    # process env vars always override the XDG TOML file.
    env_prefix = "TRANSCRIBER_"
    merged_init: dict[str, Any] = {
        key: value
        for key, value in toml_values.items()
        if f"{env_prefix}{key.upper()}" not in os.environ
    }

    active_env_file = env_file if env_file and env_file.is_file() else None
    clean_overrides = (
        {k: v for k, v in overrides.items() if v is not None} if overrides else {}
    )
    logger.debug(
        "Loading settings (toml=%s, dotenv=%s, override_keys=%s)",
        resolved_config if toml_values else None,
        active_env_file,
        sorted(clean_overrides),
    )

    try:
        base = AppSettings(
            _env_file=active_env_file,  # type: ignore[call-arg]
            **merged_init,
        )
        if not clean_overrides:
            return base
        return AppSettings.model_validate(
            {**base.model_dump(), **clean_overrides},
        )
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration: {exc}") from exc
