"""Shared primitives: configuration, errors, and atomic filesystem helpers."""

from __future__ import annotations

from interview_transcriber.shared.config import AppSettings, load_settings
from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    AudioError,
    ConfigError,
    DependencyMissingError,
    DiarizationError,
    ModelDownloadError,
    TranscriberError,
    TranscriptionError,
)
from interview_transcriber.shared.files import (
    SUPPORTED_MEDIA_EXTENSIONS,
    atomic_write_text,
    discover_media_files,
)

__all__ = [
    "SUPPORTED_MEDIA_EXTENSIONS",
    "AppSettings",
    "ArtifactNotFoundError",
    "AudioError",
    "ConfigError",
    "DependencyMissingError",
    "DiarizationError",
    "ModelDownloadError",
    "TranscriberError",
    "TranscriptionError",
    "atomic_write_text",
    "discover_media_files",
    "load_settings",
]
