"""Structural protocols decoupling core orchestration from ffmpeg and WhisperX.

Defining these ports with ``typing.Protocol`` lets ``TranscriptionService`` stay
framework-free and unit-testable with verified in-memory fakes without importing
PyTorch or WhisperX during test execution.
"""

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
        """Inspect container and audio-stream metadata for ``audio_path``.

        Args:
            audio_path: Path to an audio or video recording.

        Returns:
            ``AudioInfo`` describing duration, sample rate, channels, and codec.
        """
        ...

    def to_wav_16k_mono(
        self,
        audio_path: Path,
        dest_wav: Path,
        *,
        normalize: bool = False,
    ) -> Path:
        """Decode ``audio_path`` into a 16 kHz mono WAV file at ``dest_wav``.

        Args:
            audio_path: Source media file path.
            dest_wav: Target WAV file path.
            normalize: Whether to apply loudness normalization during decode.

        Returns:
            Resolved path to the created WAV file.
        """
        ...

    def extract_clip(
        self,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        dest_wav: Path,
    ) -> Path:
        """Write a short mono WAV slice to ``dest_wav``.

        Args:
            audio_path: Source audio path.
            start_seconds: Start timestamp in seconds.
            end_seconds: End timestamp in seconds.
            dest_wav: Output WAV clip path.

        Returns:
            Resolved path to the extracted WAV clip.
        """
        ...


class Transcriber(Protocol):
    """Port for speech-to-text and forced-alignment backends."""

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        """Transcribe a 16 kHz mono WAV file into timestamped segments and words.

        Args:
            wav_path: Path to a 16 kHz mono PCM WAV file.
            language: Optional ISO 639-1 language hint; ``None`` auto-detects.
            initial_prompt: Optional vocabulary prompt biasing spelling.

        Returns:
            ``TranscriptionOutput`` containing ordered segments and metadata.
        """
        ...


class Diarizer(Protocol):
    """Port for speaker diarization backends."""

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> tuple[SpeakerSpan, ...]:
        """Partition a 16 kHz mono WAV file into speaker-labeled time intervals.

        Args:
            wav_path: Path to a 16 kHz mono PCM WAV file.
            num_speakers: Exact speaker count, or ``None`` for automatic detection.
            min_speakers: Optional lower bound when ``num_speakers`` is omitted.
            max_speakers: Optional upper bound when ``num_speakers`` is omitted.

        Returns:
            Time-ordered tuple of ``SpeakerSpan`` intervals.
        """
        ...


class ProgressReporter(Protocol):
    """Callback port for human-readable status milestones routed to ``stderr``."""

    def status(self, message: str) -> None:
        """Emit a user-facing progress milestone.

        Args:
            message: Concise human-readable status message.
        """
        ...
