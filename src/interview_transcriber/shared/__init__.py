"""Shared primitives: configuration, errors, and atomic filesystem helpers."""

from __future__ import annotations

from interview_transcriber.shared.config import (
    DEFAULT_DIARIZE_MODEL,
    AppSettings,
    load_settings,
)
from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    AudioError,
    AuthError,
    ConfigError,
    DependencyMissingError,
    DiarizationError,
    TranscriberError,
    TranscriptionError,
)
from interview_transcriber.shared.files import (
    SUPPORTED_MEDIA_EXTENSIONS,
    atomic_write_text,
    discover_media_files,
)

__all__ = [
    "DEFAULT_DIARIZE_MODEL",
    "SUPPORTED_MEDIA_EXTENSIONS",
    "AppSettings",
    "ArtifactNotFoundError",
    "AudioError",
    "AuthError",
    "ConfigError",
    "DependencyMissingError",
    "DiarizationError",
    "TranscriberError",
    "TranscriptionError",
    "atomic_write_text",
    "discover_media_files",
    "load_settings",
]
