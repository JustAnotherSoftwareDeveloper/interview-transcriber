"""Core orchestration service for single-file, batch, and relabel workflows."""

from __future__ import annotations

import re
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from interview_transcriber.pipeline.alignment import (
    apply_speaker_names,
    assign_speakers_to_words,
    merge_speaker_turns,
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
        """Transcribe and optionally diarize a single audio or video file."""
        if not audio_path.is_file():
            raise ArtifactNotFoundError(f"Audio file not found: {audio_path}")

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
                reporter.status("Running Whisper speech-to-text...")
            asr_output = self._transcriber.transcribe(
                wav_path,
                language=options.language,
                initial_prompt=options.initial_prompt,
            )

            spans: tuple[SpeakerSpan, ...] = ()
            if options.diarize and self._diarizer is not None:
                if reporter:
                    speaker_note = (
                        f" (target: {options.speakers} speakers)"
                        if options.speakers
                        else " (auto speaker count)"
                    )
                    reporter.status(
                        f"Running local speaker diarization{speaker_note}..."
                    )
                spans = self._diarizer.diarize(
                    wav_path,
                    num_speakers=options.speakers,
                    threshold=options.diarize_threshold,
                )

            labeled_words = assign_speakers_to_words(asr_output.segments, spans)
            merged_turns = merge_speaker_turns(
                labeled_words,
                merge_gap_seconds=options.merge_gap_seconds,
            )
            named_turns, mapping = apply_speaker_names(
                merged_turns,
                speaker_names=options.speaker_names,
                speaker_map=options.speaker_map,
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

        return RunResult(
            source_file=audio_path,
            output_dir=target_dir,
            written_files=tuple(written),
            sample_files=tuple(samples),
            transcript=transcript,
            skipped=False,
        )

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
        """Batch-transcribe every supported audio/video file in ``input_dir``."""
        files = discover_media_files(input_dir)
        if not files:
            raise ArtifactNotFoundError(
                f"No supported audio or video files found in {input_dir}. "
                "Drop a recording into input/ or pass an explicit file path."
            )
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
        """Relabel speakers on an existing ``transcript.json`` and re-render outputs."""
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
        return updated, tuple(written)
