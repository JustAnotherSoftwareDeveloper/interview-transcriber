"""Four-tier application configuration loader and validated settings model.

Settings are resolved in strict descending precedence:
CLI flags > process environment variables > ``.env`` > XDG TOML config >
conservative 2 GiB VRAM in-code fallbacks.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from interview_transcriber.shared.errors import ConfigError

logger = logging.getLogger(__name__)

DEFAULT_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "cpu"})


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

    In-code fallback defaults (``model="small"``, ``compute_type="int8"``,
    ``batch_size=4``) are intentionally sized to fit within 2 GiB of GPU VRAM
    (or run briskly on CPU) when no ``.env`` file or CLI overrides are supplied.

    Attributes:
        model: Whisper model identifier or local directory passed to WhisperX.
        device: Inference device selector (``auto``, ``cuda``, or ``cpu``).
        compute_type: CTranslate2 compute type (``int8``, ``int8_float16``,
            ``float16``, ``float32``, or ``auto``).
        batch_size: Number of VAD speech chunks processed per WhisperX batch.
        language: Optional ISO 639-1 language code; ``None`` or empty auto-detects.
        align: Whether to run ``wav2vec2`` phoneme-level forced alignment.
        align_model: Optional custom Hugging Face or torchaudio alignment model.
        diarize_model: Hugging Face Pyannote diarization pipeline repository ID.
        hf_token: Secret Hugging Face Read token for gated Pyannote diarization.
        input_dir: Default batch input folder for audio and video files.
        output_dir: Default root folder for generated transcript directories.
        merge_gap_seconds: Maximum pause in seconds bridged when merging turns.
        log_level: Default diagnostic log level when ``-v``/``-q`` are not passed.
    """

    model_config = SettingsConfigDict(
        env_prefix="TRANSCRIBER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Conservative 2 GiB VRAM in-code fallbacks; override in .env for larger GPUs.
    model: str = Field(default="small", min_length=1)
    device: str = Field(default="auto")
    compute_type: str = Field(default="int8")
    batch_size: int = Field(default=4, ge=1, le=128)
    language: str | None = Field(default="en")
    align: bool = Field(default=True)
    align_model: str | None = Field(default=None)
    diarize_model: str = Field(default=DEFAULT_DIARIZE_MODEL, min_length=1)
    # Accept standard HF_TOKEN alongside TRANSCRIBER_HF_TOKEN so users following
    # Hugging Face documentation do not need to duplicate the secret.
    hf_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("hf_token", "TRANSCRIBER_HF_TOKEN", "HF_TOKEN"),
    )
    input_dir: Path = Field(default=Path("input"))
    output_dir: Path = Field(default=Path("output"))
    merge_gap_seconds: float = Field(default=1.5, ge=0.0, le=30.0)
    log_level: str = Field(default="WARNING")

    @field_validator("hf_token", mode="before")
    @classmethod
    def _empty_token_as_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in VALID_DEVICES:
            allowed = ", ".join(sorted(VALID_DEVICES))
            raise ValueError(f"Unsupported device '{value}'. Choose one of: {allowed}.")
        return normalized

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


def _env_or_dotenv_sets_key(key: str, dotenv_keys: set[str]) -> bool:
    if key == "hf_token":
        candidates = ("TRANSCRIBER_HF_TOKEN", "HF_TOKEN")
    else:
        candidates = (f"TRANSCRIBER_{key.upper()}",)
    return any(bool(os.environ.get(name)) or name in dotenv_keys for name in candidates)


def load_settings(
    *,
    env_file: Path | None = Path(".env"),
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppSettings:
    """Load validated settings enforcing four-tier precedence.

    Reads ``.env`` by default when present. Precedence order (highest to
    lowest): explicit ``overrides`` (CLI flags), process environment variables,
    ``env_file`` (``.env``), XDG TOML config, and 2 GiB VRAM in-code fallbacks.

    Args:
        env_file: Optional path to a dotenv file; defaults to ``Path(".env")``
            and is ignored if missing.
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

    active_env_file = env_file if env_file and env_file.is_file() else None
    dotenv_keys: set[str] = set()
    if active_env_file is not None:
        raw_dotenv = dotenv_values(active_env_file, encoding="utf-8")
        dotenv_keys = {k for k, v in raw_dotenv.items() if v is not None and v.strip()}

    # Pydantic-settings gives init kwargs higher priority than environment
    # variables and .env files. Filter out TOML keys already set in os.environ
    # or .env so both always override the XDG TOML file.
    merged_init: dict[str, Any] = {
        key: value
        for key, value in toml_values.items()
        if not _env_or_dotenv_sets_key(key, dotenv_keys)
    }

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
