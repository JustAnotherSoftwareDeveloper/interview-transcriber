"""Single explicit Composition Root wiring concrete adapters into domain services.

Centralizes dependency construction so CLI commands and tests never instantiate
``ffmpeg`` or WhisperX adapters directly.
"""

from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from interview_transcriber.audio.ffmpeg import FfmpegAudioProcessor
from interview_transcriber.pipeline.diarize_adapter import (
    WhisperXDiarizer,
    verify_hf_access,
)
from interview_transcriber.pipeline.service import TranscriptionService
from interview_transcriber.pipeline.whisperx_adapter import (
    WhisperXTranscriber,
    detect_gpu_info,
)

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.protocols import ProgressReporter
    from interview_transcriber.shared.config import AppSettings

logger = logging.getLogger(__name__)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True, slots=True)
class DiagnosticsReport:
    """Environment readiness snapshot returned by the ``doctor`` command.

    Attributes:
        ffmpeg_path: Resolved ``ffmpeg`` binary path, or ``None`` if missing.
        ffprobe_path: Resolved ``ffprobe`` binary path, or ``None`` if missing.
        whisperx_version: Installed ``whisperx`` package version, or ``None``.
        torch_version: Installed ``torch`` package version, or ``None``.
        cuda_device_count: Number of CUDA GPUs visible to PyTorch.
        cuda_device_name: Name of CUDA GPU 0, or ``None`` on CPU-only hosts.
        diarize_model: Configured Pyannote Hugging Face repository ID.
        hf_token_configured: Whether a non-empty Hugging Face token is present.
        hf_access_verified: Optional live gated-repo check result when
            ``--verify-hf`` is requested, or ``None`` if skipped.
        hf_access_detail: Human-readable status from ``--verify-hf``, if run.
        input_dir: Configured batch input directory.
        output_dir: Configured transcript output directory.
    """

    ffmpeg_path: str | None
    ffprobe_path: str | None
    whisperx_version: str | None
    torch_version: str | None
    cuda_device_count: int
    cuda_device_name: str | None
    diarize_model: str
    hf_token_configured: bool
    hf_access_verified: bool | None
    hf_access_detail: str | None
    input_dir: Path
    output_dir: Path


def build_transcription_service(
    settings: AppSettings,
    *,
    enable_diarization: bool = True,
    reporter: ProgressReporter | None = None,
) -> TranscriptionService:
    """Wire concrete ``ffmpeg`` and WhisperX ASR/diarization adapters.

    ML backends are constructed lazily; PyTorch, Whisper, ``wav2vec2``, and
    Pyannote weights are only loaded when transcription or diarization executes.

    Args:
        settings: Validated runtime settings.
        enable_diarization: Whether to wire the Pyannote diarizer.
        reporter: Optional progress callback routed to ``stderr``.

    Returns:
        Configured ``TranscriptionService`` ready to process recordings.
    """
    logger.debug(
        "Wiring TranscriptionService (model=%s, device=%s, compute=%s, "
        "batch=%d, align=%s, diarize=%s)",
        settings.model,
        settings.device,
        settings.compute_type,
        settings.batch_size,
        settings.align,
        enable_diarization,
    )
    audio = FfmpegAudioProcessor()
    transcriber = WhisperXTranscriber(
        model=settings.model,
        device=settings.device,
        compute_type=settings.compute_type,
        batch_size=settings.batch_size,
        align=settings.align,
        align_model=settings.align_model,
        reporter=reporter,
    )
    diarizer = (
        WhisperXDiarizer(
            hf_token=settings.hf_token,
            model_name=settings.diarize_model,
            device=settings.device,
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
    transcriber = WhisperXTranscriber()
    return TranscriptionService(audio=audio, transcriber=transcriber, diarizer=None)


def collect_diagnostics(
    settings: AppSettings,
    *,
    verify_hf: bool = False,
) -> DiagnosticsReport:
    """Inspect system ``ffmpeg``, PyTorch CUDA GPUs, and Hugging Face readiness.

    Args:
        settings: Validated runtime settings supplying model IDs and token state.
        verify_hf: When ``True``, perform a live gated-repo authorization check
            against Hugging Face Hub without downloading weights.

    Returns:
        Populated ``DiagnosticsReport`` snapshot.
    """
    audio = FfmpegAudioProcessor()
    cuda_count, cuda_name = detect_gpu_info()
    hf_verified: bool | None = None
    hf_detail: str | None = None
    if verify_hf:
        hf_verified, hf_detail = verify_hf_access(
            model_name=settings.diarize_model,
            hf_token=settings.hf_token,
        )

    report = DiagnosticsReport(
        ffmpeg_path=audio.ffmpeg_path(),
        ffprobe_path=audio.ffprobe_path(),
        whisperx_version=_package_version("whisperx"),
        torch_version=_package_version("torch"),
        cuda_device_count=cuda_count,
        cuda_device_name=cuda_name,
        diarize_model=settings.diarize_model,
        hf_token_configured=settings.hf_token is not None,
        hf_access_verified=hf_verified,
        hf_access_detail=hf_detail,
        input_dir=settings.input_dir,
        output_dir=settings.output_dir,
    )
    logger.debug(
        "Collected diagnostics (ffmpeg=%s, cuda_devices=%d, hf_token=%s, verified=%s)",
        bool(report.ffmpeg_path),
        report.cuda_device_count,
        report.hf_token_configured,
        report.hf_access_verified,
    )
    return report
