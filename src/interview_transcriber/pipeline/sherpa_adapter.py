"""Lazy token-free sherpa-onnx offline speaker diarization adapter."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from interview_transcriber.pipeline.models import SpeakerSpan
from interview_transcriber.shared.errors import DiarizationError

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.model_store import SherpaModelStore
    from interview_transcriber.pipeline.protocols import ProgressReporter


class SherpaOnnxDiarizer:
    """Local ONNX diarizer using GitHub-hosted segmentation and WeSpeaker models."""

    def __init__(
        self,
        *,
        model_store: SherpaModelStore,
        num_threads: int = 4,
        auto_fetch: bool = True,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self._model_store = model_store
        self._num_threads = num_threads
        self._auto_fetch = auto_fetch
        self._reporter = reporter

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int | None = None,
        threshold: float = 0.5,
    ) -> tuple[SpeakerSpan, ...]:
        """Run offline speaker diarization on a 16 kHz mono WAV file."""
        if not self._model_store.is_ready():
            if self._auto_fetch:
                self._model_store.fetch(reporter=self._reporter)
            else:
                self._model_store.require_ready()
        paths = self._model_store.require_ready()

        np_mod: Any = importlib.import_module("numpy")
        sherpa_onnx: Any = importlib.import_module("sherpa_onnx")
        sf_mod: Any = importlib.import_module("soundfile")

        try:
            audio_data, sample_rate = sf_mod.read(str(wav_path), dtype="float32")
        except Exception as exc:
            raise DiarizationError(
                f"Failed reading WAV audio {wav_path.name}: {exc}"
            ) from exc

        if int(sample_rate) != 16000:
            raise DiarizationError(
                f"Expected 16000 Hz audio for diarization, got {sample_rate} Hz."
            )

        samples: Any = np_mod.asarray(audio_data, dtype=np_mod.float32)
        if samples.ndim > 1:
            samples = samples[:, 0]
        samples = np_mod.ascontiguousarray(samples, dtype=np_mod.float32)

        clustering = sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers is not None else -1,
            threshold=threshold,
        )
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(paths.segmentation_model),
                ),
                num_threads=self._num_threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(paths.embedding_model),
                num_threads=self._num_threads,
            ),
            clustering=clustering,
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise DiarizationError(
                "Invalid sherpa-onnx diarization configuration. "
                "Verify the downloaded models with 'uv run transcribe doctor'."
            )

        try:
            diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
            segments = diarizer.process(samples).sort_by_start_time()
        except Exception as exc:
            raise DiarizationError(
                f"sherpa-onnx diarization failed for {wav_path.name}: {exc}"
            ) from exc

        return tuple(
            SpeakerSpan(
                speaker_id=f"SPEAKER_{int(seg.speaker):02d}",
                start=float(seg.start),
                end=float(seg.end),
            )
            for seg in segments
        )
