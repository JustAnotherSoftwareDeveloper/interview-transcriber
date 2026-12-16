"""Domain exception hierarchy for ``interview-transcriber``.

All expected configuration, authentication, filesystem, audio-decoding, and
inference errors inherit from ``TranscriberError`` so the CLI boundary can map
them to predictable ``ExitCode`` values without leaking raw tracebacks.
"""

from __future__ import annotations


class TranscriberError(Exception):
    """Base error for all expected domain and runtime failures."""


class ConfigError(TranscriberError):
    """Raised when CLI flags, environment settings, or TOML config are invalid."""


class AuthError(TranscriberError):
    """Raised when a Hugging Face token is missing, invalid, or lacks gated access."""


class DependencyMissingError(TranscriberError):
    """Raised when a required system binary (such as ``ffmpeg``) is absent."""


class AudioError(TranscriberError):
    """Raised when an audio or video file cannot be probed, decoded, or sliced."""


class TranscriptionError(TranscriberError):
    """Raised when WhisperX speech-to-text or forced alignment fails."""


class DiarizationError(TranscriberError):
    """Raised when WhisperX/Pyannote speaker diarization fails."""


class ArtifactNotFoundError(TranscriberError):
    """Raised when an input recording, directory, or transcript JSON is missing."""
