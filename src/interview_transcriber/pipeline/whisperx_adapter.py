"""WhisperX speech-to-text and ``wav2vec2`` forced-alignment adapter.

Lazy-imports PyTorch and WhisperX inside execution paths so lightweight CLI
commands (``--help``, ``relabel``) and unit tests start immediately without
loading GPU runtimes.
"""

from __future__ import annotations

import gc
import importlib
import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from interview_transcriber.pipeline.models import RawSegment, TranscriptionOutput, Word
from interview_transcriber.shared.errors import TranscriptionError

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.protocols import ProgressReporter

logger = logging.getLogger(__name__)


def detect_gpu_info() -> tuple[int, str | None]:
    """Inspect PyTorch CUDA GPU availability and primary device name.

    Returns:
        Two-tuple of ``(cuda_device_count, primary_device_name)``. Returns
        ``(0, None)`` when CUDA is unavailable or PyTorch cannot initialize it.
    """
    try:
        torch: Any = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return 0, None
        count = int(torch.cuda.device_count())
        name = str(torch.cuda.get_device_name(0)) if count > 0 else None
    except Exception:
        logger.debug("PyTorch CUDA detection failed; assuming CPU only", exc_info=True)
        return 0, None
    else:
        return count, name


def resolve_torch_device(requested: str) -> str:
    """Resolve ``auto`` into ``cuda`` when a GPU is available, else ``cpu``.

    Args:
        requested: Configured device string (``auto``, ``cuda``, or ``cpu``).

    Returns:
        Concrete device string (``cuda`` or ``cpu``).
    """
    normalized = requested.strip().lower()
    if normalized != "auto":
        return normalized
    count, _ = detect_gpu_info()
    return "cuda" if count > 0 else "cpu"


def detect_free_vram_gib() -> float | None:
    """Return currently free CUDA VRAM on GPU 0 in GiB, or ``None`` if unavailable.

    Returns:
        Free VRAM in GiB for CUDA device 0, or ``None`` on CPU-only hosts.
    """
    try:
        torch: Any = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return None
        free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
        return float(free_bytes) / float(1024**3)
    except Exception:
        logger.debug("Unable to query CUDA free VRAM", exc_info=True)
        return None


def resolve_compute_type(
    requested: str,
    *,
    device: str,
    free_vram_gib: float | None = None,
) -> str:
    """Resolve ``auto`` into a VRAM-safe CTranslate2 compute type for ``device``.

    When ``requested`` is ``auto``/``default`` on CUDA, inspects free GPU VRAM
    to avoid out-of-memory errors on consumer cards sharing memory with a
    desktop session: ``< 3 GiB`` uses ``int8``, ``< 8 GiB`` uses
    ``int8_float16``, and ``>= 8 GiB`` uses ``float16``.

    Args:
        requested: Requested compute type (``auto``, ``int8``, ``int8_float16``,
            ``float16``, ``float32``).
        device: Concrete target device (``cuda`` or ``cpu``).
        free_vram_gib: Optional free VRAM override in GiB (queried live from
            PyTorch when ``None``).

    Returns:
        Concrete compute type passed to ``whisperx.load_model``.
    """
    normalized = requested.strip().lower()
    if normalized not in {"auto", "default"}:
        return normalized
    if device != "cuda":
        return "int8"
    vram = free_vram_gib if free_vram_gib is not None else detect_free_vram_gib()
    if vram is None or vram < 3.0:
        return "int8"
    if vram < 8.0:
        return "int8_float16"
    return "float16"


def release_gpu_memory() -> None:
    """Trigger garbage collection and release cached CUDA memory blocks.

    WhisperX loads up to three separate models sequentially (Whisper,
    ``wav2vec2``, and Pyannote). Releasing VRAM between stages keeps peak
    memory well within 8 GB consumer GPUs.
    """
    gc.collect()
    try:
        torch: Any = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("Skipping torch.cuda.empty_cache()", exc_info=True)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    # Guard against NaN produced by rare alignment boundary frames.
    if num != num:
        return None
    return num


def parse_whisperx_segments(
    raw_segments: Sequence[Mapping[str, Any]],
) -> tuple[RawSegment, ...]:
    """Convert raw WhisperX segment dictionaries into immutable ``RawSegment`` tuples.

    ``wav2vec2`` forced alignment occasionally leaves digits or standalone
    punctuation without ``start``/``end`` timestamps. Missing bounds are
    interpolated from neighboring aligned words (or the enclosing segment) so no
    recognized tokens are dropped.

    Args:
        raw_segments: Sequence of segment dictionaries emitted by WhisperX
            ``transcribe()`` or ``align()``.

    Returns:
        Ordered tuple of immutable ``RawSegment`` instances.
    """
    parsed_segments: list[RawSegment] = []
    for seg in raw_segments:
        seg_start = _as_float(seg.get("start")) or 0.0
        seg_end = _as_float(seg.get("end"))
        if seg_end is None or seg_end < seg_start:
            seg_end = seg_start

        raw_words: object = seg.get("words")
        words: list[Word] = []
        if isinstance(raw_words, Sequence) and not isinstance(raw_words, (str, bytes)):
            word_entries: list[Mapping[str, Any]] = [
                cast("Mapping[str, Any]", item)
                for item in cast("Sequence[object]", raw_words)
                if isinstance(item, Mapping)
            ]
            # Pre-scan aligned start times so unaligned tokens can interpolate
            # cleanly toward the next anchored word rather than collapsing to 0.
            next_starts: list[float] = [seg_end] * len(word_entries)
            running_next = seg_end
            for idx in range(len(word_entries) - 1, -1, -1):
                candidate = _as_float(word_entries[idx].get("start"))
                if candidate is not None:
                    running_next = candidate
                next_starts[idx] = running_next

            cursor = seg_start
            for idx, item in enumerate(word_entries):
                token = str(item.get("word", ""))
                if not token.strip():
                    continue
                w_start = _as_float(item.get("start"))
                w_end = _as_float(item.get("end"))
                if w_start is None:
                    w_start = cursor
                if w_end is None or w_end < w_start:
                    w_end = max(w_start, next_starts[idx])
                score = _as_float(item.get("score"))
                words.append(
                    Word(
                        text=token,
                        start=w_start,
                        end=w_end,
                        probability=score if score is not None else 1.0,
                    )
                )
                cursor = max(cursor, w_end)

        parsed_segments.append(
            RawSegment(
                text=str(seg.get("text", "")).strip(),
                start=seg_start,
                end=seg_end,
                words=tuple(words),
            )
        )
    return tuple(parsed_segments)


class WhisperXTranscriber:
    """WhisperX adapter performing batched ASR and ``wav2vec2`` forced alignment."""

    def __init__(
        self,
        *,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        batch_size: int = 4,
        align: bool = True,
        align_model: str | None = None,
        reporter: ProgressReporter | None = None,
    ) -> None:
        """Configure WhisperX transcription and forced-alignment parameters.

        Args:
            model: Whisper model identifier (for example ``large-v3``) or local
                CTranslate2 model directory.
            device: Target device selector (``auto``, ``cuda``, or ``cpu``).
            compute_type: CTranslate2 quantization mode (``auto``, ``float16``,
                ``int8``, etc.).
            batch_size: VAD speech chunks processed per batched Whisper step.
            align: Whether to run ``wav2vec2`` phoneme-level forced alignment.
            align_model: Optional explicit Hugging Face or torchaudio alignment
                model overriding WhisperX's language default.
            reporter: Optional progress callback routed to ``stderr``.
        """
        self._model = model
        self._device = device
        self._compute_type = compute_type
        self._batch_size = batch_size
        self._align = align
        self._align_model = align_model
        self._reporter = reporter

    def transcribe(
        self,
        wav_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionOutput:
        """Transcribe ``wav_path`` with WhisperX and align word boundaries.

        Frees Whisper VRAM before loading ``wav2vec2`` so both stages run
        comfortably on 8 GB GPUs. If no default alignment model exists for a
        detected language, logs a warning and returns segment-level output
        rather than failing the run.

        Args:
            wav_path: Path to a 16 kHz mono PCM WAV file.
            language: Optional ISO 639-1 language hint; ``None`` auto-detects.
            initial_prompt: Optional vocabulary prompt biasing spelling of names
                and domain terms.

        Returns:
            ``TranscriptionOutput`` containing phoneme-aligned word timestamps.

        Raises:
            TranscriptionError: If WhisperX model loading or inference fails.
        """
        whisperx: Any = importlib.import_module("whisperx")
        device = resolve_torch_device(self._device)
        compute_type = resolve_compute_type(self._compute_type, device=device)

        asr_options: dict[str, Any] = {}
        if initial_prompt:
            asr_options["initial_prompt"] = initial_prompt

        logger.info(
            "Loading WhisperX model=%s (device=%s, compute_type=%s, batch_size=%d)",
            self._model,
            device,
            compute_type,
            self._batch_size,
        )
        if self._reporter:
            self._reporter.status(
                f"Loading WhisperX '{self._model}' on {device} ({compute_type})..."
            )

        asr_started = time.perf_counter()
        asr_model: Any = None
        try:
            audio = whisperx.load_audio(str(wav_path))
            asr_model = whisperx.load_model(
                self._model,
                device,
                compute_type=compute_type,
                language=language or None,
                asr_options=asr_options or None,
            )
            if self._reporter:
                self._reporter.status(
                    "Running batched WhisperX transcription "
                    f"(batch_size={self._batch_size})..."
                )
            raw_result: Mapping[str, Any] = asr_model.transcribe(
                audio,
                batch_size=self._batch_size,
                language=language or None,
            )
        except Exception as exc:
            raise TranscriptionError(
                f"WhisperX transcription failed for {wav_path.name}: {exc}"
            ) from exc
        finally:
            del asr_model
            release_gpu_memory()

        detected_lang = str(raw_result.get("language") or language or "en")
        raw_segments: Sequence[Mapping[str, Any]] = raw_result.get("segments", ())
        logger.info(
            "WhisperX ASR completed in %.2fs (lang=%s, segments=%d)",
            time.perf_counter() - asr_started,
            detected_lang,
            len(raw_segments),
        )

        final_segments = raw_segments
        if self._align and raw_segments:
            final_segments = self._run_forced_alignment(
                whisperx=whisperx,
                raw_segments=raw_segments,
                audio=audio,
                language_code=detected_lang,
                device=device,
            )

        parsed = parse_whisperx_segments(final_segments)
        word_count = sum(len(seg.words) for seg in parsed)
        logger.info(
            "WhisperX output ready (%d segment(s), %d aligned word(s))",
            len(parsed),
            word_count,
        )
        return TranscriptionOutput(
            segments=parsed,
            language=detected_lang,
            language_probability=1.0,
            model=f"whisperx:{self._model}",
        )

    def _run_forced_alignment(
        self,
        *,
        whisperx: Any,
        raw_segments: Sequence[Mapping[str, Any]],
        audio: Any,
        language_code: str,
        device: str,
    ) -> Sequence[Mapping[str, Any]]:
        align_started = time.perf_counter()
        if self._reporter:
            self._reporter.status(
                f"Running wav2vec2 forced alignment ({language_code})..."
            )
        align_model: Any = None
        try:
            align_model, metadata = whisperx.load_align_model(
                language_code=language_code,
                device=device,
                model_name=self._align_model,
            )
            aligned: Mapping[str, Any] = whisperx.align(
                raw_segments,
                align_model,
                metadata,
                audio,
                device,
                return_char_alignments=False,
            )
        except ValueError as exc:
            # Some low-resource languages have no bundled wav2vec2 model; keep
            # the ASR segments instead of discarding a completed transcription.
            logger.warning(
                "Skipping wav2vec2 alignment for language '%s': %s",
                language_code,
                exc,
            )
            return raw_segments
        except Exception as exc:
            raise TranscriptionError(
                f"WhisperX forced alignment failed for '{language_code}': {exc}"
            ) from exc
        finally:
            del align_model
            release_gpu_memory()

        logger.info(
            "wav2vec2 forced alignment completed in %.2fs",
            time.perf_counter() - align_started,
        )
        aligned_segments: Sequence[Mapping[str, Any]] = aligned.get("segments", ())
        return aligned_segments
