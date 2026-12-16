"""WhisperX / Pyannote speaker diarization adapter and Hugging Face auth checks.

Wraps ``whisperx.diarize.DiarizationPipeline`` (defaulting to
``pyannote/speaker-diarization-community-1``), translating missing tokens or
unaccepted gated repository licenses into actionable ``AuthError`` messages
without ever logging secret token values.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import TYPE_CHECKING, Any

from interview_transcriber.pipeline.models import SpeakerSpan
from interview_transcriber.pipeline.whisperx_adapter import (
    release_gpu_memory,
    resolve_torch_device,
)
from interview_transcriber.shared.config import DEFAULT_DIARIZE_MODEL
from interview_transcriber.shared.errors import AuthError, DiarizationError

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import SecretStr

    from interview_transcriber.pipeline.protocols import ProgressReporter

logger = logging.getLogger(__name__)


def _gated_repo_instructions(model_name: str) -> str:
    return (
        f"1. Accept the model license at https://huggingface.co/{model_name}\n"
        "2. Create a Read access token at https://huggingface.co/settings/tokens\n"
        "3. Add HF_TOKEN=hf_... to your local .env file (see SETUP.md)\n"
        "4. Verify access with: uv run transcribe doctor --verify-hf"
    )


def _is_hf_auth_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in {"GatedRepoError", "RepositoryNotFoundError", "HfHubHTTPError"}:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return not (name == "HfHubHTTPError" and status_code not in {401, 403})
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("401", "403", "gated", "unauthorized", "access token")
    )


def verify_hf_access(
    *,
    model_name: str = DEFAULT_DIARIZE_MODEL,
    hf_token: SecretStr | None,
) -> tuple[bool, str]:
    """Verify Hugging Face authentication and gated access for ``model_name``.

    Calls ``huggingface_hub.auth_check`` without downloading model weights.

    Args:
        model_name: Hugging Face repository ID to check.
        hf_token: Configured Hugging Face Read token, or ``None``.

    Returns:
        Two-tuple of ``(is_authorized, human_status_message)``.
    """
    if hf_token is None:
        return (
            False,
            f"HF_TOKEN is not configured.\n{_gated_repo_instructions(model_name)}",
        )
    hf_hub: Any = importlib.import_module("huggingface_hub")
    try:
        hf_hub.auth_check(model_name, token=hf_token.get_secret_value())
    except Exception as exc:
        if _is_hf_auth_error(exc):
            return (
                False,
                f"Access denied for gated model '{model_name}'.\n"
                f"{_gated_repo_instructions(model_name)}",
            )
        return (
            False,
            f"Could not verify Hugging Face access for '{model_name}': {exc}",
        )
    return True, f"Authorized for '{model_name}'"


class WhisperXDiarizer:
    """WhisperX ``DiarizationPipeline`` adapter backed by Pyannote."""

    def __init__(
        self,
        *,
        hf_token: SecretStr | None,
        model_name: str = DEFAULT_DIARIZE_MODEL,
        device: str = "auto",
        reporter: ProgressReporter | None = None,
    ) -> None:
        """Configure the Pyannote diarization adapter.

        Args:
            hf_token: Secret Hugging Face Read token for gated Pyannote weights.
            model_name: Hugging Face diarization pipeline repository ID.
            device: Inference device selector (``auto``, ``cuda``, or ``cpu``).
            reporter: Optional progress callback routed to ``stderr``.
        """
        self._hf_token = hf_token
        self._model_name = model_name
        self._device = device
        self._reporter = reporter

    def diarize(
        self,
        wav_path: Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> tuple[SpeakerSpan, ...]:
        """Run Pyannote neural speaker diarization on ``wav_path``.

        Args:
            wav_path: Path to a 16 kHz mono PCM WAV file.
            num_speakers: Exact speaker count, or ``None`` for automatic detection.
            min_speakers: Lower bound on speakers when ``num_speakers`` is omitted.
            max_speakers: Upper bound on speakers when ``num_speakers`` is omitted.

        Returns:
            Time-ordered tuple of ``SpeakerSpan`` intervals.

        Raises:
            AuthError: If ``hf_token`` is missing, invalid, or the gated model
                terms have not been accepted on Hugging Face.
            DiarizationError: If Pyannote inference fails for any other reason.
        """
        if self._hf_token is None:
            raise AuthError(
                f"Speaker diarization requires a Hugging Face token for "
                f"'{self._model_name}'.\n"
                f"{_gated_repo_instructions(self._model_name)}\n"
                "Or pass --no-diarize for single-speaker transcription."
            )

        device = resolve_torch_device(self._device)
        logger.info(
            "Loading WhisperX diarization model=%s on %s (num=%s, min=%s, max=%s)",
            self._model_name,
            device,
            num_speakers,
            min_speakers,
            max_speakers,
        )
        if self._reporter:
            self._reporter.status(
                f"Loading Pyannote diarization '{self._model_name}' on {device}..."
            )

        whisperx: Any = importlib.import_module("whisperx")
        diarize_mod: Any = importlib.import_module("whisperx.diarize")

        started = time.perf_counter()
        pipeline: Any = None
        try:
            pipeline = diarize_mod.DiarizationPipeline(
                model_name=self._model_name,
                token=self._hf_token.get_secret_value(),
                device=device,
            )
            audio = whisperx.load_audio(str(wav_path))
            if self._reporter:
                self._reporter.status("Running Pyannote neural speaker diarization...")
            diarize_df = pipeline(
                audio,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
        except AuthError:
            raise
        except Exception as exc:
            if _is_hf_auth_error(exc):
                raise AuthError(
                    f"Hugging Face denied access to '{self._model_name}'.\n"
                    f"{_gated_repo_instructions(self._model_name)}"
                ) from exc
            raise DiarizationError(
                f"Pyannote speaker diarization failed for {wav_path.name}: {exc}"
            ) from exc
        finally:
            del pipeline
            release_gpu_memory()

        spans = tuple(
            sorted(
                (
                    SpeakerSpan(
                        speaker_id=str(row["speaker"]),
                        start=float(row["start"]),
                        end=float(row["end"]),
                    )
                    for _, row in diarize_df.iterrows()
                    if float(row["end"]) > float(row["start"])
                ),
                key=lambda span: (span.start, span.end),
            )
        )
        unique_speakers = len({span.speaker_id for span in spans})
        logger.info(
            "Pyannote diarization completed in %.2fs (%d span(s), %d speaker(s))",
            time.perf_counter() - started,
            len(spans),
            unique_speakers,
        )
        return spans
