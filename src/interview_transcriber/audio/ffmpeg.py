"""FFmpeg and FFprobe subprocess adapter for media probing and decoding.

Handles arbitrary audio and video containers via system ``ffmpeg``/``ffprobe``
binaries, producing 16 kHz mono 16-bit PCM WAV files expected by both Whisper
and ``sherpa-onnx``.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

from interview_transcriber.audio.models import AudioInfo
from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    AudioError,
    DependencyMissingError,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


class FfmpegAudioProcessor:
    """Decode, probe, normalize, and slice media files using system ``ffmpeg``.

    Resolves ``ffmpeg`` and ``ffprobe`` once on initialization (from explicit
    overrides or ``PATH``) and raises ``DependencyMissingError`` lazily only
    when an operation requires the missing executable.
    """

    def __init__(
        self,
        *,
        ffmpeg_bin: str | None = None,
        ffprobe_bin: str | None = None,
    ) -> None:
        """Initialize the processor with optional explicit binary paths.

        Args:
            ffmpeg_bin: Explicit path to ``ffmpeg``; defaults to ``PATH`` lookup.
            ffprobe_bin: Explicit path to ``ffprobe``; defaults to ``PATH`` lookup.
        """
        self._ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
        self._ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")

    def ffmpeg_path(self) -> str | None:
        """Return the resolved path to ``ffmpeg``, or ``None`` if unavailable.

        Returns:
            Absolute binary path string when found, otherwise ``None``.
        """
        return self._ffmpeg_bin

    def ffprobe_path(self) -> str | None:
        """Return the resolved path to ``ffprobe``, or ``None`` if unavailable.

        Returns:
            Absolute binary path string when found, otherwise ``None``.
        """
        return self._ffprobe_bin

    def _require_ffmpeg(self) -> str:
        if not self._ffmpeg_bin:
            raise DependencyMissingError(
                "ffmpeg was not found on PATH. Install it (e.g. 'sudo apt install "
                "ffmpeg' or 'brew install ffmpeg') and retry."
            )
        return self._ffmpeg_bin

    def _require_ffprobe(self) -> str:
        if not self._ffprobe_bin:
            raise DependencyMissingError(
                "ffprobe was not found on PATH. Install ffmpeg (which includes "
                "ffprobe) and retry."
            )
        return self._ffprobe_bin

    def probe(self, audio_path: Path) -> AudioInfo:
        """Inspect container and audio-stream metadata via ``ffprobe``.

        Args:
            audio_path: Input audio or video file path.

        Returns:
            ``AudioInfo`` with duration, sample rate, channel count, and codec.

        Raises:
            ArtifactNotFoundError: If ``audio_path`` does not exist.
            DependencyMissingError: If ``ffprobe`` is not installed.
            AudioError: If ``ffprobe`` fails, returns invalid JSON, or finds no
                audio stream.
        """
        resolved = audio_path.resolve()
        if not resolved.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

        ffprobe = self._require_ffprobe()
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ]
        logger.debug("Running ffprobe command: %s", cmd)
        started = time.perf_counter()
        try:
            proc = subprocess.run(  # noqa: S603 - trusted resolved ffprobe binary
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise AudioError(f"ffprobe failed for {audio_path}: {detail}") from exc

        try:
            payload: dict[str, Any] = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise AudioError(
                f"ffprobe returned invalid JSON for {audio_path}: {exc}"
            ) from exc

        streams: list[dict[str, Any]] = payload.get("streams", [])
        audio_stream = next(
            (s for s in streams if s.get("codec_type") == "audio"),
            None,
        )
        if audio_stream is None:
            raise AudioError(f"No audio stream found in {audio_path}.")

        fmt: dict[str, Any] = payload.get("format", {})
        raw_duration = fmt.get("duration") or audio_stream.get("duration") or "0"
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            duration = 0.0

        raw_rate = audio_stream.get("sample_rate")
        sample_rate = int(raw_rate) if raw_rate is not None else None
        raw_channels = audio_stream.get("channels")
        channels = int(raw_channels) if raw_channels is not None else None
        codec = audio_stream.get("codec_name")

        info = AudioInfo(
            path=resolved,
            duration_seconds=max(0.0, duration),
            sample_rate=sample_rate,
            channels=channels,
            codec=str(codec) if codec is not None else None,
        )
        logger.debug(
            "Probed %s in %.2fs (duration=%.1fs, codec=%s, rate=%s, channels=%s)",
            audio_path.name,
            time.perf_counter() - started,
            info.duration_seconds,
            info.codec,
            info.sample_rate,
            info.channels,
        )
        return info

    def to_wav_16k_mono(
        self,
        audio_path: Path,
        dest_wav: Path,
        *,
        normalize: bool = False,
    ) -> Path:
        """Decode ``audio_path`` into a 16 kHz mono 16-bit PCM WAV file.

        Strips video/artwork streams (``-vn``) and optionally applies single-pass
        EBU R128 loudness normalization for quiet or uneven recordings.

        Args:
            audio_path: Source audio or video file.
            dest_wav: Output WAV path (parent directories are created if needed).
            normalize: Whether to apply ffmpeg ``loudnorm`` before resampling.

        Returns:
            Resolved path to the generated WAV file.

        Raises:
            ArtifactNotFoundError: If ``audio_path`` does not exist.
            DependencyMissingError: If ``ffmpeg`` is not installed.
            AudioError: If ``ffmpeg`` exits with a non-zero status.
        """
        resolved_src = audio_path.resolve()
        if not resolved_src.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

        ffmpeg = self._require_ffmpeg()
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        resolved_dest = dest_wav.resolve()

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(resolved_src),
            # Drop video tracks and embedded MP3 cover art so decode stays audio-only.
            "-vn",
        ]
        if normalize:
            # Broadcast-standard EBU R128 target (-16 LUFS, -1.5 dBTP true peak,
            # 11 LU loudness range) evens out quiet handheld or distant voices.
            cmd.extend(["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"])
        cmd.extend(
            [
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(resolved_dest),
            ]
        )

        logger.debug("Running ffmpeg decode: %s", cmd)
        started = time.perf_counter()
        try:
            subprocess.run(  # noqa: S603 - trusted resolved ffmpeg binary
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise AudioError(
                f"ffmpeg decode failed for {audio_path}: {detail}"
            ) from exc
        logger.debug(
            "Decoded %s to %s in %.2fs (normalize=%s)",
            audio_path.name,
            resolved_dest.name,
            time.perf_counter() - started,
            normalize,
        )
        return resolved_dest

    def extract_clip(
        self,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        dest_wav: Path,
    ) -> Path:
        """Extract a short 16 kHz mono WAV preview clip for speaker identification.

        Clamps negative start times to ``0.0`` and enforces a minimum clip length
        of ``0.5`` seconds so very brief turns remain audible.

        Args:
            audio_path: Source audio file (typically the decoded 16 kHz WAV).
            start_seconds: Clip start offset in seconds.
            end_seconds: Clip end offset in seconds.
            dest_wav: Output WAV path for the extracted sample.

        Returns:
            Resolved path to the written clip WAV file.

        Raises:
            ArtifactNotFoundError: If ``audio_path`` does not exist.
            DependencyMissingError: If ``ffmpeg`` is not installed.
            AudioError: If ``ffmpeg`` exits with a non-zero status.
        """
        resolved_src = audio_path.resolve()
        if not resolved_src.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

        ffmpeg = self._require_ffmpeg()
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        resolved_dest = dest_wav.resolve()
        duration = max(0.5, end_seconds - start_seconds)

        # Place -ss before -i for fast input seeking on long interviews.
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(resolved_src),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(resolved_dest),
        ]
        logger.debug("Running ffmpeg clip extraction: %s", cmd)
        try:
            subprocess.run(  # noqa: S603 - trusted resolved ffmpeg binary
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise AudioError(
                f"ffmpeg clip extraction failed for {audio_path}: {detail}"
            ) from exc
        return resolved_dest
