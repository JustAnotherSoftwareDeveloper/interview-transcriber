"""Integration tests for FfmpegAudioProcessor using a generated test tone."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from interview_transcriber.audio.ffmpeg import FfmpegAudioProcessor

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_probe_decode_normalize_and_extract_clip(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None

    src_audio = tmp_path / "tone.mp3"
    subprocess.run(  # noqa: S603 - trusted resolved ffmpeg binary
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(src_audio),
        ],
        check=True,
    )

    processor = FfmpegAudioProcessor()
    info = processor.probe(src_audio)
    assert info.duration_seconds == pytest.approx(2.0, abs=0.2)
    assert info.channels == 2

    decoded = processor.to_wav_16k_mono(
        src_audio,
        tmp_path / "decoded.wav",
        normalize=True,
    )
    decoded_info = processor.probe(decoded)
    assert decoded_info.sample_rate == 16000
    assert decoded_info.channels == 1

    clip = processor.extract_clip(decoded, 0.2, 1.2, tmp_path / "clip.wav")
    clip_info = processor.probe(clip)
    assert clip_info.duration_seconds == pytest.approx(1.0, abs=0.15)
