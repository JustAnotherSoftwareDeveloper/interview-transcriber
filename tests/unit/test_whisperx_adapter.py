"""Unit tests for WhisperX parsing helpers and fail-fast HF auth checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from interview_transcriber.pipeline.diarize_adapter import (
    WhisperXDiarizer,
    verify_hf_access,
)
from interview_transcriber.pipeline.whisperx_adapter import (
    parse_whisperx_segments,
    resolve_compute_type,
)
from interview_transcriber.shared.config import DEFAULT_DIARIZE_MODEL
from interview_transcriber.shared.errors import AuthError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_parse_whisperx_segments_interpolates_unaligned_tokens() -> None:
    raw = [
        {
            "text": " In 1950 we moved.",
            "start": 1.0,
            "end": 3.0,
            "words": [
                {"word": "In", "start": 1.0, "end": 1.2, "score": 0.95},
                {"word": "1950"},  # digits occasionally lack wav2vec2 timestamps
                {"word": "we", "start": 1.8, "end": 2.1, "score": 0.9},
                {"word": "moved.", "start": float("nan"), "end": 2.9},
            ],
        }
    ]

    parsed = parse_whisperx_segments(raw)

    assert len(parsed) == 1
    assert parsed[0].text == "In 1950 we moved."
    words = parsed[0].words
    assert [w.text for w in words] == ["In", "1950", "we", "moved."]
    assert words[1].start == pytest.approx(1.2)
    assert words[1].end == pytest.approx(1.8)
    assert words[3].start == pytest.approx(2.1)
    assert words[3].end == pytest.approx(2.9)


@pytest.mark.unit
def test_resolve_compute_type_adapts_to_device_and_vram() -> None:
    assert resolve_compute_type("auto", device="cpu") == "int8"
    assert resolve_compute_type("auto", device="cuda", free_vram_gib=2.0) == "int8"
    assert (
        resolve_compute_type("auto", device="cuda", free_vram_gib=6.2) == "int8_float16"
    )
    assert resolve_compute_type("auto", device="cuda", free_vram_gib=12.0) == "float16"
    assert resolve_compute_type("float32", device="cuda") == "float32"


@pytest.mark.unit
def test_diarizer_fails_fast_without_hf_token(tmp_path: Path) -> None:
    wav_path = tmp_path / "audio.wav"
    wav_path.write_bytes(b"RIFF")
    diarizer = WhisperXDiarizer(hf_token=None)

    with pytest.raises(AuthError, match=DEFAULT_DIARIZE_MODEL):
        diarizer.diarize(wav_path, num_speakers=2)


@pytest.mark.unit
def test_verify_hf_access_reports_missing_token_without_network() -> None:
    ok, detail = verify_hf_access(hf_token=None)

    assert not ok
    assert "HF_TOKEN" in detail
    assert DEFAULT_DIARIZE_MODEL in detail
