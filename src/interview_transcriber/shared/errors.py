"""Domain exception hierarchy for ``interview-transcriber``.

All expected configuration, filesystem, audio-decoding, model-download, and
inference errors inherit from ``TranscriberError`` so the CLI boundary can map
them to predictable ``ExitCode`` values without leaking raw tracebacks.
"""

from __future__ import annotations


class TranscriberError(Exception):
    """Base error for all expected domain and runtime failures."""


class ConfigError(TranscriberError):
    """Raised when CLI flags, environment settings, or TOML config are invalid."""


class DependencyMissingError(TranscriberError):
    """Raised when a required binary (such as ``ffmpeg``) or model file is absent."""


class AudioError(TranscriberError):
    """Raised when an audio or video file cannot be probed, decoded, or sliced."""


class ModelDownloadError(TranscriberError):
    """Raised when downloading or extracting local diarization weights fails."""


class TranscriptionError(TranscriberError):
    """Raised when speech-to-text model loading or inference fails."""


class DiarizationError(TranscriberError):
    """Raised when local speaker diarization fails."""


class ArtifactNotFoundError(TranscriberError):
    """Raised when an input recording, directory, or transcript JSON is missing."""
