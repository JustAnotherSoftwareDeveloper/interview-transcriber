"""Lazy ``faster-whisper`` (CTranslate2) ASR adapter with CUDA library discovery.

Handles preloading pip/uv-bundled NVIDIA CUDA 12 libraries before CTranslate2
loads, automatic GPU/CPU fallback, and direct float32 PCM ingestion via
``soundfile`` to avoid PyAV ABI mismatches.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import logging
import time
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

logger = logging.getLogger(__name__)

# Load dependency libraries before dependents (libcublasLt before libcublas;
# core libcudnn before ops/cnn) so dlopen resolves symbols from global scope.
_CUDA_LIB_PACKAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
    (
        "nvidia.cudnn",
        ("libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"),
    ),
)


def preload_nvidia_cuda_libs() -> tuple[str, ...]:
    """Preload uv/pip-bundled NVIDIA CUDA 12 shared libraries for CTranslate2.

    Python wheels for ``nvidia-cublas-cu12`` and ``nvidia-cudnn-cu12`` install
    shared objects inside site-packages rather than the system loader path.
    Loading them with ``RTLD_GLOBAL`` before importing ``ctranslate2`` allows
    GPU inference without setting ``LD_LIBRARY_PATH``. Safely returns an empty
    tuple on CPU-only installations where the ``nvidia`` namespace is absent.

    Returns:
        Tuple of absolute shared-library paths successfully loaded.
    """
    loaded: list[str] = []
    for pkg_name, lib_names in _CUDA_LIB_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg_name)
        except ModuleNotFoundError:
            logger.debug("NVIDIA package namespace unavailable for %s", pkg_name)
            continue
        if spec is None or not spec.submodule_search_locations:
            logger.debug("NVIDIA package %s not installed", pkg_name)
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
                except OSError as exc:
                    logger.debug("Skipping CUDA library %s: %s", candidate, exc)
                    continue
                loaded.append(str(candidate))
    logger.debug("Preloaded %d bundled CUDA shared library file(s)", len(loaded))
    return tuple(loaded)


def detect_cuda_devices() -> int:
    """Return the number of CUDA GPUs visible to CTranslate2.

    Preloads bundled CUDA libraries first and returns ``0`` if CTranslate2 or
    CUDA drivers are unavailable.

    Returns:
        Non-negative count of detected CUDA devices.
    """
    preload_nvidia_cuda_libs()
    try:
        ct2: Any = importlib.import_module("ctranslate2")
        count = int(ct2.get_cuda_device_count())
    except Exception as exc:
        logger.debug("CUDA device probe unavailable (%s); defaulting to 0", exc)
        return 0
    logger.debug("CTranslate2 detected %d CUDA device(s)", count)
    return count


def resolve_device_and_compute(
    device: str,
    compute_type: str,
) -> tuple[str, str]:
    """Resolve ``auto`` device and compute type into concrete CTranslate2 values.

    Selects ``cuda`` + ``float16`` when at least one CUDA device is detected,
    and ``cpu`` + ``int8`` otherwise.

    Args:
        device: Requested device (``auto``, ``cuda``, or ``cpu``).
        compute_type: Requested quantization mode (``auto`` or a CTranslate2
            compute type such as ``float16`` or ``int8``).

    Returns:
        Two-tuple of ``(resolved_device, resolved_compute_type)``.

    Raises:
        TranscriptionError: If ``device`` is not one of ``auto``, ``cuda``, or
            ``cpu``.
    """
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

    logger.debug(
        "Resolved Whisper runtime: device=%s (from %s), compute_type=%s (from %s)",
        resolved_device,
        device,
        resolved_compute,
        compute_type,
    )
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
        """Configure the Whisper adapter without loading model weights yet.

        Args:
            model: Model size or CTranslate2 repository ID (for example
                ``large-v3`` or ``medium``).
            model_dir: Optional local directory containing a pre-downloaded
                CTranslate2 model; overrides ``model`` when provided.
            device: Target device (``auto``, ``cuda``, or ``cpu``).
            compute_type: CTranslate2 compute type (``auto``, ``float16``,
                ``int8``, etc.).
            beam_size: Beam search width passed to ``WhisperModel.transcribe``.
            reporter: Optional progress callback for status milestones.
        """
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
        started = time.perf_counter()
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
        logger.info(
            "Loaded Whisper model '%s' on %s (%s) in %.2fs",
            self._model_label,
            resolved_device,
            resolved_compute,
            time.perf_counter() - started,
        )
        return self._loaded_model

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        """Transcribe a 16 kHz mono WAV file with Silero VAD and word timestamps.

        Reads the WAV directly into a contiguous ``float32`` NumPy array via
        ``soundfile`` instead of handing a file path to ``faster-whisper`` so
        inference is immune to PyAV 19+ breaking changes.

        Args:
            wav_path: Path to a 16 kHz mono WAV file.
            language: Optional ISO 639-1 language code; ``None`` auto-detects.
            initial_prompt: Optional vocabulary prompt biasing spelling.

        Returns:
            ``TranscriptionOutput`` with ordered segments, words, and language
            metadata.

        Raises:
            TranscriptionError: If WAV reading, sample-rate validation, model
                loading, or Whisper inference fails.
        """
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
            # Guard against multi-channel WAVs passed directly by library callers.
            samples = samples[:, 0]
        samples = np_mod.ascontiguousarray(samples, dtype=np_mod.float32)

        started = time.perf_counter()
        try:
            # Pass a decoded 1D float32 array directly rather than a path string:
            # PyAV >= 19 removed the `metadata_errors` kwarg that faster-whisper
            # passes to av.open() when decoding file paths internally.
            segments_iter, info = model.transcribe(
                samples,
                language=language or None,
                initial_prompt=initial_prompt or None,
                beam_size=self._beam_size,
                vad_filter=True,
                word_timestamps=True,
            )
            raw_segments: list[RawSegment] = []
            word_count = 0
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
                    word_count += len(words)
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

        detected_lang = str(getattr(info, "language", language or "unknown"))
        lang_prob = float(getattr(info, "language_probability", 1.0))
        logger.info(
            "Transcribed %s in %.2fs (%d segments, %d words, lang=%s %.0f%%)",
            wav_path.name,
            time.perf_counter() - started,
            len(raw_segments),
            word_count,
            detected_lang,
            lang_prob * 100.0,
        )
        return TranscriptionOutput(
            segments=tuple(raw_segments),
            language=detected_lang,
            language_probability=lang_prob,
            model=self._model_label,
        )
