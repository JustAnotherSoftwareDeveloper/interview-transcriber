"""Lazy faster-whisper (CTranslate2) speech-to-text adapter with CUDA lib discovery."""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

from interview_transcriber.pipeline.models import (
    RawSegment,
    TranscriptionOutput,
    Word,
)
from interview_transcriber.shared.errors import TranscriptionError

if TYPE_CHECKING:
    from interview_transcriber.pipeline.protocols import ProgressReporter

_CUDA_LIB_PACKAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
    (
        "nvidia.cudnn",
        ("libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"),
    ),
)


def preload_nvidia_cuda_libs() -> tuple[str, ...]:
    """Preload pip/uv-installed NVIDIA CUDA 12 shared libs for CTranslate2."""
    loaded: list[str] = []
    for pkg_name, lib_names in _CUDA_LIB_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg_name)
        except ModuleNotFoundError:
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            lib_dir = Path(location) / "lib"
            if not lib_dir.is_dir():
                continue
            for lib_name in lib_names:
                candidate = lib_dir / lib_name
                if not candidate.is_file():
                    continue
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue
                loaded.append(str(candidate))
    return tuple(loaded)


def detect_cuda_devices() -> int:
    """Return number of CUDA devices visible to CTranslate2 (0 if unavailable)."""
    preload_nvidia_cuda_libs()
    try:
        ct2: Any = importlib.import_module("ctranslate2")
        return int(ct2.get_cuda_device_count())
    except Exception:
        return 0


def resolve_device_and_compute(
    device: str,
    compute_type: str,
) -> tuple[str, str]:
    """Resolve ``auto`` device and compute_type into concrete CTranslate2 values."""
    normalized_device = device.lower().strip()
    if normalized_device == "auto":
        resolved_device = "cuda" if detect_cuda_devices() > 0 else "cpu"
    elif normalized_device in {"cuda", "cpu"}:
        resolved_device = normalized_device
    else:
        raise TranscriptionError(
            f"Unsupported device '{device}'. Choose one of: auto, cuda, cpu."
        )

    normalized_compute = compute_type.lower().strip()
    if normalized_compute == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"
    else:
        resolved_compute = normalized_compute

    return resolved_device, resolved_compute


class FasterWhisperTranscriber:
    """Lazy-loading CTranslate2 Whisper adapter producing word-level timestamps."""

    def __init__(
        self,
        *,
        model: str = "large-v3",
        model_dir: Path | None = None,
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 5,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self._model_spec = str(model_dir.resolve()) if model_dir else model
        self._model_label = model_dir.name if model_dir else model
        self._device = device
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._reporter = reporter
        self._loaded_model: Any | None = None

    def _get_model(self) -> Any:
        if self._loaded_model is not None:
            return self._loaded_model

        preload_nvidia_cuda_libs()
        resolved_device, resolved_compute = resolve_device_and_compute(
            self._device,
            self._compute_type,
        )
        if self._reporter:
            self._reporter.status(
                f"Loading Whisper model '{self._model_label}' "
                f"on {resolved_device} ({resolved_compute})..."
            )
        try:
            fw: Any = importlib.import_module("faster_whisper")
            self._loaded_model = fw.WhisperModel(
                self._model_spec,
                device=resolved_device,
                compute_type=resolved_compute,
            )
        except Exception as exc:
            hint = ""
            if resolved_device == "cuda":
                hint = (
                    " If CUDA libraries are missing, run 'uv sync --extra cuda' "
                    "or pass '--device cpu --compute-type int8'."
                )
            raise TranscriptionError(
                f"Failed to load Whisper model '{self._model_spec}' "
                f"on {resolved_device}: {exc}.{hint}"
            ) from exc
        return self._loaded_model

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        """Transcribe ``wav_path`` with Silero VAD and word-level timestamps."""
        model = self._get_model()
        np_mod: Any = importlib.import_module("numpy")
        sf_mod: Any = importlib.import_module("soundfile")
        try:
            audio_data, sample_rate = sf_mod.read(str(wav_path), dtype="float32")
        except Exception as exc:
            raise TranscriptionError(
                f"Failed reading WAV audio {wav_path.name}: {exc}"
            ) from exc

        if int(sample_rate) != 16000:
            raise TranscriptionError(
                f"Expected 16000 Hz audio for Whisper, got {sample_rate} Hz."
            )
        samples: Any = np_mod.asarray(audio_data, dtype=np_mod.float32)
        if samples.ndim > 1:
            samples = samples[:, 0]
        samples = np_mod.ascontiguousarray(samples, dtype=np_mod.float32)

        try:
            # Pass decoded float32 PCM directly to bypass PyAV incompatibilities
            segments_iter, info = model.transcribe(
                samples,
                language=language or None,
                initial_prompt=initial_prompt or None,
                beam_size=self._beam_size,
                vad_filter=True,
                word_timestamps=True,
            )
            raw_segments: list[RawSegment] = []
            for seg in segments_iter:
                words: list[Word] = []
                if seg.words:
                    words.extend(
                        Word(
                            text=str(w.word),
                            start=float(w.start),
                            end=float(w.end),
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                        for w in seg.words
                    )
                raw_segments.append(
                    RawSegment(
                        text=str(seg.text).strip(),
                        start=float(seg.start),
                        end=float(seg.end),
                        words=tuple(words),
                    )
                )
        except Exception as exc:
            raise TranscriptionError(
                f"Whisper transcription failed for {wav_path.name}: {exc}"
            ) from exc

        return TranscriptionOutput(
            segments=tuple(raw_segments),
            language=str(getattr(info, "language", language or "unknown")),
            language_probability=float(getattr(info, "language_probability", 1.0)),
            model=self._model_label,
        )
