"""Lazy token-free ``sherpa-onnx`` offline speaker diarization adapter.

Runs local CPU ONNX Runtime diarization using Pyannote segmentation and
English WeSpeaker embeddings cached by ``SherpaModelStore``.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import TYPE_CHECKING, Any

from interview_transcriber.pipeline.models import SpeakerSpan
from interview_transcriber.shared.errors import DiarizationError

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.model_store import SherpaModelStore
    from interview_transcriber.pipeline.protocols import ProgressReporter

logger = logging.getLogger(__name__)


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
        """Configure the ``sherpa-onnx`` diarizer without loading weights yet.

        Args:
            model_store: Local cache manager providing ONNX model file paths.
            num_threads: CPU thread count allocated to ONNX Runtime inference.
            auto_fetch: When ``True``, automatically download missing models
                from GitHub Releases on first run.
            reporter: Optional progress callback for download status updates.
        """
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
        """Run offline speaker diarization on a 16 kHz mono WAV file.

        Args:
            wav_path: Path to a 16 kHz mono PCM WAV recording.
            num_speakers: Known participant count, or ``None`` to cluster
                automatically using ``threshold``.
            threshold: Agglomerative clustering threshold applied when
                ``num_speakers`` is ``None`` (lower splits into more speakers).

        Returns:
            Start-time-sorted tuple of ``SpeakerSpan`` intervals with zero-padded
            labels (``SPEAKER_00``, ``SPEAKER_01``, ...).

        Raises:
            DependencyMissingError: If models are missing and ``auto_fetch`` is
                ``False``.
            ModelDownloadError: If automatic model download fails.
            DiarizationError: If audio loading, sample-rate validation,
                ``sherpa-onnx`` config validation, or inference fails.
        """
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
            # Take channel 0 if a caller passes a multi-channel WAV directly.
            samples = samples[:, 0]
        samples = np_mod.ascontiguousarray(samples, dtype=np_mod.float32)

        # sherpa-onnx interprets num_clusters == -1 as automatic speaker count
        # estimation governed by the clustering threshold.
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
            # Suppress sub-300ms speech blips and bridge brief <500ms pauses to
            # reduce rapid speaker-label chatter in conversational audio.
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise DiarizationError(
                "Invalid sherpa-onnx diarization configuration. "
                "Verify the downloaded models with 'uv run transcribe doctor'."
            )

        logger.debug(
            "Starting sherpa-onnx diarization (threads=%d, num_speakers=%s, "
            "threshold=%.2f)",
            self._num_threads,
            num_speakers,
            threshold,
        )
        started = time.perf_counter()
        try:
            diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
            segments = diarizer.process(samples).sort_by_start_time()
        except Exception as exc:
            raise DiarizationError(
                f"sherpa-onnx diarization failed for {wav_path.name}: {exc}"
            ) from exc

        spans = tuple(
            SpeakerSpan(
                speaker_id=f"SPEAKER_{int(seg.speaker):02d}",
                start=float(seg.start),
                end=float(seg.end),
            )
            for seg in segments
        )
        unique_speakers = len({span.speaker_id for span in spans})
        logger.info(
            "Diarized %s in %.2fs (%d spans, %d unique speaker(s))",
            wav_path.name,
            time.perf_counter() - started,
            len(spans),
            unique_speakers,
        )
        return spans
