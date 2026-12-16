"""Single explicit Composition Root wiring concrete adapters into domain services."""

from __future__ import annotations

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


@dataclass(frozen=True, slots=True)
class DiagnosticsReport:
    """Environment health snapshot returned by the ``doctor`` command."""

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
    """Wire concrete ffmpeg, faster-whisper, and sherpa-onnx adapters."""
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
    """Wire a lightweight service for relabeling without loading ML backends."""
    audio = FfmpegAudioProcessor()
    transcriber = FasterWhisperTranscriber()
    return TranscriptionService(audio=audio, transcriber=transcriber, diarizer=None)


def collect_diagnostics(settings: AppSettings) -> DiagnosticsReport:
    """Inspect system ffmpeg, CUDA devices/libs, and local diarization weights."""
    audio = FfmpegAudioProcessor()
    cuda_libs = preload_nvidia_cuda_libs()
    cuda_count = detect_cuda_devices()
    store = SherpaModelStore(settings.models_dir)
    paths = store.expected_paths()
    return DiagnosticsReport(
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
