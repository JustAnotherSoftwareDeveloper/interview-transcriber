"""Structural protocols decoupling core orchestration from ffmpeg and ML backends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.audio.models import AudioInfo
    from interview_transcriber.pipeline.models import (
        SpeakerSpan,
        TranscriptionOutput,
    )


class AudioProcessor(Protocol):
    """Port for probing, decoding, normalizing, and slicing media files."""

    def probe(self, audio_path: Path) -> AudioInfo:
        """Return metadata for ``audio_path``."""
        ...

    def to_wav_16k_mono(
        self,
        audio_path: Path,
        dest_wav: Path,
        *,
        normalize: bool = False,
    ) -> Path:
        """Decode ``audio_path`` into a 16 kHz mono WAV file at ``dest_wav``."""
        ...

    def extract_clip(
        self,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        dest_wav: Path,
    ) -> Path:
        """Write a short audio slice to ``dest_wav``."""
        ...


class Transcriber(Protocol):
    """Port for speech-to-text transcription backends."""

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        """Transcribe ``wav_path`` into timestamped segments and words."""
        ...


class Diarizer(Protocol):
    """Port for local speaker diarization backends."""

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int | None = None,
        threshold: float = 0.5,
    ) -> tuple[SpeakerSpan, ...]:
        """Partition ``wav_path`` into speaker-labeled time intervals."""
        ...


class ProgressReporter(Protocol):
    """Callback port for human-readable status messages (routed to stderr)."""

    def status(self, message: str) -> None:
        """Report a pipeline milestone."""
        ...
