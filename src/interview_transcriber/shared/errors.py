"""Domain exception hierarchy for interview-transcriber."""

from __future__ import annotations


class TranscriberError(Exception):
    """Base error for all expected domain and runtime failures."""


class ConfigError(TranscriberError):
    """Invalid CLI flags, environment settings, or TOML configuration."""


class DependencyMissingError(TranscriberError):
    """Required system binary (e.g. ffmpeg) or local model asset is missing."""


class AudioError(TranscriberError):
    """Audio file cannot be probed, decoded, or sliced."""


class ModelDownloadError(TranscriberError):
    """Failed to download or verify local diarization models."""


class TranscriptionError(TranscriberError):
    """Speech-to-text inference failed."""


class DiarizationError(TranscriberError):
    """Speaker diarization failed."""


class ArtifactNotFoundError(TranscriberError):
    """Expected input file or transcript artifact was not found."""
