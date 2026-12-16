"""Single explicit Composition Root wiring concrete adapters into domain services.

Centralizes dependency construction so CLI commands and tests never instantiate
``ffmpeg``, ``faster-whisper``, or ``sherpa-onnx`` adapters directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from interview_transcriber.audio.ffmpeg import FfmpegAudioProcessor
from interview_transcriber.pipeline.model_store import SherpaModelStore
from interview_transcriber.pipeline.service import TranscriptionService
from interview_transcriber.pipeline.sherpa_adapter import SherpaOnnxDiarizer
from interview_transcriber.pipeline.whisper_adapter import (
    FasterWhisperTranscriber,
    detect_cuda_devices,
    preload_nvidia_cuda_libs,
)

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.protocols import ProgressReporter
    from interview_transcriber.shared.config import AppSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DiagnosticsReport:
    """Environment readiness snapshot returned by the ``doctor`` command.

    Attributes:
        ffmpeg_path: Resolved ``ffmpeg`` binary path, or ``None`` if missing.
        ffprobe_path: Resolved ``ffprobe`` binary path, or ``None`` if missing.
        cuda_device_count: Number of CUDA GPUs visible to CTranslate2.
        cuda_libs_loaded: Bundled NVIDIA CUDA shared libraries loaded via ctypes.
        models_dir: Configured local directory for ONNX diarization weights.
        segmentation_model_ready: Whether the segmentation ONNX file exists.
        embedding_model_ready: Whether the speaker embedding ONNX file exists.
        input_dir: Configured batch input directory.
        output_dir: Configured transcript output directory.
    """

    ffmpeg_path: str | None
    ffprobe_path: str | None
    cuda_device_count: int
    cuda_libs_loaded: tuple[str, ...]
    models_dir: Path
    segmentation_model_ready: bool
    embedding_model_ready: bool
    input_dir: Path
    output_dir: Path


def build_transcription_service(
    settings: AppSettings,
    *,
    enable_diarization: bool = True,
    reporter: ProgressReporter | None = None,
) -> TranscriptionService:
    """Wire concrete ``ffmpeg``, ``faster-whisper``, and ``sherpa-onnx`` adapters.

    ML backends are constructed lazily; model weights are only loaded or
    downloaded when transcription or diarization actually executes.

    Args:
        settings: Validated runtime settings.
        enable_diarization: Whether to wire the local ``sherpa-onnx`` diarizer.
        reporter: Optional progress callback routed to ``stderr``.

    Returns:
        Configured ``TranscriptionService`` ready to process recordings.
    """
    logger.debug(
        "Wiring TranscriptionService (model=%s, device=%s, compute=%s, diarize=%s)",
        settings.model_dir or settings.model,
        settings.device,
        settings.compute_type,
        enable_diarization,
    )
    audio = FfmpegAudioProcessor()
    transcriber = FasterWhisperTranscriber(
        model=settings.model,
        model_dir=settings.model_dir,
        device=settings.device,
        compute_type=settings.compute_type,
        reporter=reporter,
    )
    diarizer = (
        SherpaOnnxDiarizer(
            model_store=SherpaModelStore(settings.models_dir),
            num_threads=settings.diarize_threads,
            auto_fetch=True,
            reporter=reporter,
        )
        if enable_diarization
        else None
    )
    return TranscriptionService(
        audio=audio,
        transcriber=transcriber,
        diarizer=diarizer,
    )


def build_relabel_service() -> TranscriptionService:
    """Wire a lightweight service for relabeling without loading ML backends.

    Returns:
        ``TranscriptionService`` configured for pure JSON relabeling and
        re-rendering.
    """
    audio = FfmpegAudioProcessor()
    transcriber = FasterWhisperTranscriber()
    return TranscriptionService(audio=audio, transcriber=transcriber, diarizer=None)


def collect_diagnostics(settings: AppSettings) -> DiagnosticsReport:
    """Inspect system ``ffmpeg``, CUDA devices/libs, and local diarization weights.

    Args:
        settings: Validated runtime settings supplying directory locations.

    Returns:
        Populated ``DiagnosticsReport`` snapshot.
    """
    audio = FfmpegAudioProcessor()
    cuda_libs = preload_nvidia_cuda_libs()
    cuda_count = detect_cuda_devices()
    store = SherpaModelStore(settings.models_dir)
    paths = store.expected_paths()
    report = DiagnosticsReport(
        ffmpeg_path=audio.ffmpeg_path(),
        ffprobe_path=audio.ffprobe_path(),
        cuda_device_count=cuda_count,
        cuda_libs_loaded=cuda_libs,
        models_dir=settings.models_dir,
        segmentation_model_ready=paths.segmentation_model.is_file(),
        embedding_model_ready=paths.embedding_model.is_file(),
        input_dir=settings.input_dir,
        output_dir=settings.output_dir,
    )
    logger.debug(
        "Collected diagnostics (ffmpeg=%s, cuda_devices=%d, diarizer_ready=%s)",
        bool(report.ffmpeg_path),
        report.cuda_device_count,
        report.segmentation_model_ready and report.embedding_model_ready,
    )
    return report
