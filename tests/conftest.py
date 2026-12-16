"""Shared verified in-memory fakes for fast, deterministic unit & CLI tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from interview_transcriber.audio.models import AudioInfo
from interview_transcriber.pipeline.models import (
    RawSegment,
    SpeakerSpan,
    TranscriptionOutput,
    Word,
)


@dataclass
class FakeAudioProcessor:
    """In-memory AudioProcessor fake writing deterministic WAV placeholders."""

    duration_seconds: float = 12.0
    decode_calls: list[tuple[Path, bool]] = field(
        default_factory=list[tuple[Path, bool]]
    )
    clip_calls: list[tuple[float, float, Path]] = field(
        default_factory=list[tuple[float, float, Path]]
    )

    def probe(self, audio_path: Path) -> AudioInfo:
        return AudioInfo(
            path=audio_path.resolve(),
            duration_seconds=self.duration_seconds,
            sample_rate=16000,
            channels=1,
            codec="mp3",
        )

    def to_wav_16k_mono(
        self,
        audio_path: Path,
        dest_wav: Path,
        *,
        normalize: bool = False,
    ) -> Path:
        self.decode_calls.append((audio_path, normalize))
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        dest_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        return dest_wav

    def extract_clip(
        self,
        audio_path: Path,
        start_seconds: float,
        end_seconds: float,
        dest_wav: Path,
    ) -> Path:
        self.clip_calls.append((start_seconds, end_seconds, dest_wav))
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        dest_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        return dest_wav


@dataclass
class FakeTranscriber:
    """In-memory Transcriber fake emitting a realistic two-speaker conversation."""

    output: TranscriptionOutput | None = None
    calls: list[tuple[Path, str | None, str | None]] = field(
        default_factory=list[tuple[Path, str | None, str | None]]
    )

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        self.calls.append((wav_path, language, initial_prompt))
        if self.output is not None:
            return self.output
        return TranscriptionOutput(
            segments=(
                RawSegment(
                    text="Where did you grow up?",
                    start=0.0,
                    end=2.0,
                    words=(
                        Word(" Where", 0.0, 0.4),
                        Word(" did", 0.4, 0.7),
                        Word(" you", 0.7, 1.0),
                        Word(" grow", 1.0, 1.5),
                        Word(" up?", 1.5, 2.0),
                    ),
                ),
                RawSegment(
                    text="I grew up in Brooklyn, right near the park.",
                    start=2.4,
                    end=6.0,
                    words=(
                        Word(" I", 2.4, 2.6),
                        Word(" grew", 2.6, 3.0),
                        Word(" up", 3.0, 3.3),
                        Word(" in", 3.3, 3.5),
                        Word(" Brooklyn,", 3.5, 4.2),
                        Word(" right", 4.3, 4.7),
                        Word(" near", 4.7, 5.1),
                        Word(" the", 5.1, 5.4),
                        Word(" park.", 5.4, 6.0),
                    ),
                ),
                RawSegment(
                    text="We played stickball every summer afternoon.",
                    start=6.4,
                    end=9.2,
                    words=(
                        Word(" We", 6.4, 6.7),
                        Word(" played", 6.7, 7.2),
                        Word(" stickball", 7.2, 8.0),
                        Word(" every", 8.0, 8.4),
                        Word(" summer", 8.4, 8.8),
                        Word(" afternoon.", 8.8, 9.2),
                    ),
                ),
            ),
            language="en",
            language_probability=0.99,
            model="whisperx:fake",
        )


@dataclass
class FakeDiarizer:
    """In-memory Diarizer fake emitting deterministic two-speaker spans."""

    spans: tuple[SpeakerSpan, ...] = (
        SpeakerSpan("SPEAKER_00", 0.0, 2.1),
        SpeakerSpan("SPEAKER_01", 2.3, 9.5),
    )
    calls: list[tuple[Path, int | None, int | None, int | None]] = field(
        default_factory=list[tuple[Path, int | None, int | None, int | None]]
    )

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> tuple[SpeakerSpan, ...]:
        self.calls.append((wav_path, num_speakers, min_speakers, max_speakers))
        return self.spans


@pytest.fixture
def fake_audio() -> FakeAudioProcessor:
    return FakeAudioProcessor()


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def fake_diarizer() -> FakeDiarizer:
    return FakeDiarizer()
