"""FFmpeg/FFprobe subprocess wrapper for decoding any audio or video format."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import TYPE_CHECKING, Any

from interview_transcriber.audio.models import AudioInfo
from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    AudioError,
    DependencyMissingError,
)

if TYPE_CHECKING:
    from pathlib import Path


class FfmpegAudioProcessor:
    """Decode, probe, normalize, and slice media files using system ffmpeg."""

    def __init__(
        self,
        *,
        ffmpeg_bin: str | None = None,
        ffprobe_bin: str | None = None,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
        self._ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")

    def ffmpeg_path(self) -> str | None:
        """Return resolved path to ``ffmpeg``, or ``None`` if unavailable."""
        return self._ffmpeg_bin

    def ffprobe_path(self) -> str | None:
        """Return resolved path to ``ffprobe``, or ``None`` if unavailable."""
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
        """Return duration and stream metadata for ``audio_path``."""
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

        return AudioInfo(
            path=resolved,
            duration_seconds=max(0.0, duration),
            sample_rate=sample_rate,
            channels=channels,
            codec=str(codec) if codec is not None else None,
        )

    def to_wav_16k_mono(
        self,
        audio_path: Path,
        dest_wav: Path,
        *,
        normalize: bool = False,
    ) -> Path:
        """Decode ``audio_path`` into a 16 kHz mono 16-bit PCM WAV file."""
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
            "-vn",
        ]
        if normalize:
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
        return resolved_dest

    def extract_clip(
        self,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        dest_wav: Path,
    ) -> Path:
        """Extract a short mono WAV preview clip for speaker identification."""
        resolved_src = audio_path.resolve()
        if not resolved_src.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

        ffmpeg = self._require_ffmpeg()
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        resolved_dest = dest_wav.resolve()
        duration = max(0.5, end_seconds - start_seconds)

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
