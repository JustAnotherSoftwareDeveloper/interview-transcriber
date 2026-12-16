"""Core orchestration service for single-file, batch, and relabel workflows.

Coordinates probing, 16 kHz mono decoding, WhisperX ASR + forced alignment,
optional Pyannote diarization, word-to-speaker alignment and smoothing, output
rendering, and preview clip extraction behind protocol ports so unit tests run
deterministically without ML runtimes.
"""

from __future__ import annotations

import logging
import re
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from interview_transcriber.pipeline.alignment import (
    apply_speaker_names,
    assign_speakers_to_words,
    merge_speaker_turns,
    smooth_speaker_islands,
    summarize_speakers,
)
from interview_transcriber.pipeline.formatters import (
    load_transcript_json,
    relabel_transcript,
    render_transcript,
)
from interview_transcriber.pipeline.models import (
    OutputFormat,
    RunResult,
    Transcript,
)
from interview_transcriber.shared.errors import ArtifactNotFoundError
from interview_transcriber.shared.files import atomic_write_text, discover_media_files

if TYPE_CHECKING:
    from collections.abc import Sequence

    from interview_transcriber.pipeline.models import RunOptions, SpeakerSpan
    from interview_transcriber.pipeline.protocols import (
        AudioProcessor,
        Diarizer,
        ProgressReporter,
        Transcriber,
    )

logger = logging.getLogger(__name__)

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_slug(label: str) -> str:
    slug = _UNSAFE_FILENAME_CHARS.sub("_", label.strip()).strip("._")
    return slug or "speaker"


class TranscriptionService:
    """Framework-free use-case orchestrator for transcribing interviews."""

    def __init__(
        self,
        *,
        audio: AudioProcessor,
        transcriber: Transcriber,
        diarizer: Diarizer | None = None,
    ) -> None:
        """Wire audio, transcription, and optional diarization ports.

        Args:
            audio: Media probing, decoding, and clip-slicing port.
            transcriber: Speech-to-text and forced-alignment port.
            diarizer: Optional speaker diarization port; ``None`` disables
                diarization even if requested in ``RunOptions``.
        """
        self._audio = audio
        self._transcriber = transcriber
        self._diarizer = diarizer

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        output_dir: Path | None,
        options: RunOptions,
        reporter: ProgressReporter | None = None,
    ) -> RunResult:
        """Transcribe and optionally diarize a single audio or video file.

        Skips inference and returns the cached transcript when
        ``output_dir/<stem>/transcript.json`` already exists and ``options.force``
        is ``False``. Decodes into a scoped temporary directory that is always
        cleaned up on exit.

        Args:
            audio_path: Path to an input audio or video recording.
            output_dir: Root directory where ``<stem>/transcript.*`` files are
                written, or ``None`` for in-memory / stdout-only execution.
            options: Per-run transcription, diarization, and output settings.
            reporter: Optional progress callback for human-readable milestones.

        Returns:
            ``RunResult`` containing written artifact paths and the resulting
            ``Transcript``.

        Raises:
            ArtifactNotFoundError: If ``audio_path`` does not exist.
            AudioError: If media probing, decoding, or clip slicing fails.
            AuthError: If Hugging Face authentication fails during diarization.
            TranscriptionError: If WhisperX inference or alignment fails.
            DiarizationError: If Pyannote speaker diarization fails.
        """
        if not audio_path.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

        run_started = time.perf_counter()
        target_dir = output_dir / audio_path.stem if output_dir is not None else None
        canonical_json = (
            target_dir / "transcript.json" if target_dir is not None else None
        )

        if (
            canonical_json is not None
            and canonical_json.is_file()
            and not options.force
        ):
            existing = load_transcript_json(canonical_json)
            logger.info(
                "Skipping %s; existing canonical transcript found at %s",
                audio_path.name,
                canonical_json,
            )
            if reporter:
                reporter.status(
                    f"Skipping {audio_path.name} (already exists at {canonical_json}; "
                    "pass --force to overwrite)."
                )
            return RunResult(
                source_file=audio_path,
                output_dir=target_dir,
                written_files=(),
                sample_files=(),
                transcript=existing,
                skipped=True,
            )

        logger.info(
            "Starting pipeline for %s (diarize=%s, speakers=%s, range=%s..%s, "
            "normalize=%s)",
            audio_path.name,
            options.diarize and self._diarizer is not None,
            options.speakers,
            options.min_speakers,
            options.max_speakers,
            options.normalize,
        )
        if reporter:
            reporter.status(f"Probing {audio_path.name}...")
        info = self._audio.probe(audio_path)

        with ExitStack() as stack:
            tmp_dir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="interview_transcriber_")
                )
            )
            wav_path = tmp_dir / "normalized_16k_mono.wav"
            if reporter:
                norm_note = (
                    " (with loudness normalization)" if options.normalize else ""
                )
                reporter.status(
                    f"Decoding {audio_path.name} to 16 kHz mono WAV{norm_note}..."
                )
            self._audio.to_wav_16k_mono(
                audio_path,
                wav_path,
                normalize=options.normalize,
            )

            if reporter:
                reporter.status("Running WhisperX speech-to-text & alignment...")
            asr_output = self._transcriber.transcribe(
                wav_path,
                language=options.language,
                initial_prompt=options.initial_prompt,
            )

            spans: tuple[SpeakerSpan, ...] = ()
            if options.diarize and self._diarizer is not None:
                if reporter:
                    speaker_note = self._format_speaker_hint(options)
                    reporter.status(f"Running speaker diarization{speaker_note}...")
                spans = self._diarizer.diarize(
                    wav_path,
                    num_speakers=options.speakers,
                    min_speakers=options.min_speakers,
                    max_speakers=options.max_speakers,
                )

            labeled_words = assign_speakers_to_words(asr_output.segments, spans)
            smoothed_words = smooth_speaker_islands(labeled_words)
            merged_turns = merge_speaker_turns(
                smoothed_words,
                merge_gap_seconds=options.merge_gap_seconds,
            )
            named_turns, mapping = apply_speaker_names(
                merged_turns,
                speaker_names=options.speaker_names,
                speaker_map=options.speaker_map,
            )
            logger.debug(
                "Aligned %d word(s) into %d turn(s) across %d speaker(s)",
                len(smoothed_words),
                len(named_turns),
                len(mapping),
            )

            transcript = Transcript(
                source_file=audio_path.name,
                language=asr_output.language,
                language_probability=asr_output.language_probability,
                duration_seconds=info.duration_seconds,
                model=asr_output.model,
                turns=named_turns,
                speaker_map=mapping,
            )

            written: list[Path] = []
            samples: list[Path] = []
            if target_dir is not None:
                formats_to_write = list(dict.fromkeys(options.formats))
                # Always persist transcript.json so `transcribe relabel` can
                # re-render all outputs later without re-running inference.
                if OutputFormat.JSON not in formats_to_write:
                    formats_to_write.append(OutputFormat.JSON)
                for fmt in formats_to_write:
                    out_path = target_dir / f"transcript.{fmt.value}"
                    atomic_write_text(out_path, render_transcript(transcript, fmt))
                    written.append(out_path)

                if options.export_samples:
                    samples.extend(
                        self._export_speaker_samples(
                            wav_path=wav_path,
                            transcript=transcript,
                            samples_dir=target_dir / "samples",
                        )
                    )

        logger.info(
            "Finished %s in %.2fs (%d turn(s), %d artifact(s), %d sample(s))",
            audio_path.name,
            time.perf_counter() - run_started,
            len(transcript.turns),
            len(written),
            len(samples),
        )
        return RunResult(
            source_file=audio_path,
            output_dir=target_dir,
            written_files=tuple(written),
            sample_files=tuple(samples),
            transcript=transcript,
            skipped=False,
        )

    @staticmethod
    def _format_speaker_hint(options: RunOptions) -> str:
        if options.speakers is not None:
            return f" (target: {options.speakers} speakers)"
        if options.min_speakers is not None or options.max_speakers is not None:
            low = options.min_speakers if options.min_speakers is not None else 1
            high = options.max_speakers if options.max_speakers is not None else "auto"
            return f" (range: {low}..{high} speakers)"
        return " (auto speaker count)"

    def _export_speaker_samples(
        self,
        *,
        wav_path: Path,
        transcript: Transcript,
        samples_dir: Path,
    ) -> list[Path]:
        written: list[Path] = []
        seen: set[str] = set()
        for summary in summarize_speakers(transcript.turns, max_quotes=1):
            if summary.speaker in seen:
                continue
            seen.add(summary.speaker)
            # Pick each speaker's longest turn and cap at 6s for fast voice ID.
            best_turn = max(
                (t for t in transcript.turns if t.speaker == summary.speaker),
                key=lambda t: t.end - t.start,
                default=None,
            )
            if best_turn is None:
                continue
            clip_end = min(best_turn.end, best_turn.start + 6.0)
            dest = samples_dir / f"{_safe_slug(summary.speaker)}_sample.wav"
            self._audio.extract_clip(wav_path, best_turn.start, clip_end, dest)
            written.append(dest)
        return written

    def transcribe_directory(
        self,
        input_dir: Path,
        *,
        output_dir: Path,
        options: RunOptions,
        reporter: ProgressReporter | None = None,
    ) -> tuple[RunResult, ...]:
        """Batch-transcribe every supported audio or video file in ``input_dir``.

        Args:
            input_dir: Folder scanned non-recursively for supported media files.
            output_dir: Root folder receiving per-recording output directories.
            options: Per-run transcription, diarization, and output settings.
            reporter: Optional progress callback for human-readable milestones.

        Returns:
            Tuple of ``RunResult`` records in sorted filename order.

        Raises:
            ArtifactNotFoundError: If ``input_dir`` is missing or contains no
                supported media files.
        """
        files = discover_media_files(input_dir)
        if not files:
            raise ArtifactNotFoundError(
                f"No supported audio or video files found in {input_dir}. "
                "Drop a recording into input/ or pass an explicit file path."
            )
        logger.info("Starting batch run for %d file(s) in %s", len(files), input_dir)
        return tuple(
            self.transcribe_file(
                media_file,
                output_dir=output_dir,
                options=options,
                reporter=reporter,
            )
            for media_file in files
        )

    def relabel_file(
        self,
        transcript_json: Path,
        *,
        speaker_names: Sequence[str] = (),
        speaker_map: Sequence[tuple[str, str]] = (),
        formats: Sequence[OutputFormat] | None = None,
    ) -> tuple[Transcript, tuple[Path, ...]]:
        """Relabel speakers on an existing ``transcript.json`` and re-render outputs.

        When ``formats`` is omitted, regenerates every ``transcript.<ext>``
        format currently present alongside ``transcript.json`` plus canonical
        ``transcript.json``.

        Args:
            transcript_json: Path to an existing canonical ``transcript.json``.
            speaker_names: Positional speaker names in first-seen order.
            speaker_map: Explicit ``(source_label, target_name)`` rename pairs.
            formats: Optional explicit list of output formats to regenerate.

        Returns:
            Two-tuple of ``(updated_transcript, written_paths)``.

        Raises:
            ArtifactNotFoundError: If ``transcript_json`` does not exist.
            ConfigError: If ``transcript_json`` fails schema validation.
        """
        original = load_transcript_json(transcript_json)
        updated = relabel_transcript(
            original,
            speaker_names=speaker_names,
            speaker_map=speaker_map,
        )
        out_dir = transcript_json.parent
        target_formats = list(
            formats
            if formats
            else [
                fmt
                for fmt in OutputFormat
                if (out_dir / f"transcript.{fmt.value}").is_file()
            ]
        )
        if OutputFormat.JSON not in target_formats:
            target_formats.append(OutputFormat.JSON)

        written: list[Path] = []
        for fmt in dict.fromkeys(target_formats):
            dest = out_dir / f"transcript.{fmt.value}"
            atomic_write_text(dest, render_transcript(updated, fmt))
            written.append(dest)
        logger.info(
            "Relabeled %s (%d turn(s), %d file(s) updated)",
            transcript_json,
            len(updated.turns),
            len(written),
        )
        return updated, tuple(written)
