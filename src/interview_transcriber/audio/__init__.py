"""Audio probing, decoding, normalization, and clip extraction via ffmpeg."""

from __future__ import annotations

from interview_transcriber.audio.ffmpeg import FfmpegAudioProcessor
from interview_transcriber.audio.models import AudioInfo

__all__ = ["AudioInfo", "FfmpegAudioProcessor"]
