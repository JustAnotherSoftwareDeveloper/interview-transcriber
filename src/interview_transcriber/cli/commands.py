"""Thin Click command handlers delegating all business logic to domain services.

Contains argument parsers and Click command definitions for ``run``, ``relabel``,
and ``doctor``.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import click

from interview_transcriber.bootstrap import (
    build_relabel_service,
    build_transcription_service,
    collect_diagnostics,
)
from interview_transcriber.cli.runtime import (
    ConsoleProgressReporter,
    ExitCode,
)
from interview_transcriber.pipeline.alignment import summarize_speakers
from interview_transcriber.pipeline.formatters import (
    format_timestamp_hms,
    render_transcript,
)
from interview_transcriber.pipeline.models import (
    DEFAULT_OUTPUT_FORMATS,
    OutputFormat,
    RunOptions,
)
from interview_transcriber.shared.config import load_settings
from interview_transcriber.shared.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from interview_transcriber.cli.runtime import CliRuntime
    from interview_transcriber.pipeline.models import RunResult

logger = logging.getLogger(__name__)

ALL_FORMATS: tuple[OutputFormat, ...] = tuple(OutputFormat)


def parse_formats(raw_formats: Sequence[str]) -> tuple[OutputFormat, ...]:
    """Parse repeatable or comma-separated format flags into ``OutputFormat`` values.

    Preserves input order while deduplicating entries and expands the special
    ``all`` token to every supported ``OutputFormat``.

    Args:
        raw_formats: Raw CLI ``--format`` values (e.g. ``("md,srt", "json")``).

    Returns:
        Non-empty tuple of ``OutputFormat`` values (defaults to
        ``DEFAULT_OUTPUT_FORMATS`` when ``raw_formats`` is empty).

    Raises:
        ConfigError: If any token does not match a known format or ``all``.
    """
    if not raw_formats:
        return DEFAULT_OUTPUT_FORMATS
    parsed: list[OutputFormat] = []
    for item in raw_formats:
        for token in item.split(","):
            cleaned = token.strip().lower()
            if not cleaned:
                continue
            if cleaned == "all":
                parsed.extend(ALL_FORMATS)
                continue
            try:
                parsed.append(OutputFormat(cleaned))
            except ValueError as exc:
                valid = ", ".join(f.value for f in OutputFormat)
                raise ConfigError(
                    f"Unknown output format '{cleaned}'. Choose from: {valid}, all."
                ) from exc
    return tuple(dict.fromkeys(parsed)) or DEFAULT_OUTPUT_FORMATS


def parse_speaker_names(raw: str | None) -> tuple[str, ...]:
    """Split a comma-separated speaker list such as ``Interviewer,Guest``.

    Args:
        raw: Optional comma-separated string from ``--names``.

    Returns:
        Tuple of stripped, non-empty speaker display names.
    """
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_speaker_map(pairs: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Parse repeatable ``SOURCE=TARGET`` speaker mapping options.

    Args:
        pairs: Sequence of ``KEY=VALUE`` strings from ``--map``.

    Returns:
        Ordered tuple of ``(source_label, target_name)`` pairs.

    Raises:
        ConfigError: If an entry lacks ``=`` or has an empty key or value.
    """
    result: list[tuple[str, str]] = []
    for pair in pairs:
        if "=" not in pair:
            raise ConfigError(
                f"Invalid --map value '{pair}'. Expected KEY=VALUE "
                "(e.g. --map SPEAKER_00=Interviewer)."
            )
        src, dst = pair.split("=", 1)
        src_clean, dst_clean = src.strip(), dst.strip()
        if not src_clean or not dst_clean:
            raise ConfigError(
                f"Invalid --map value '{pair}'. Both key and name must be non-empty."
            )
        result.append((src_clean, dst_clean))
    return tuple(result)


def validate_speaker_bounds(
    *,
    speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> None:
    """Ensure exact and ranged speaker hints do not contradict each other.

    Args:
        speakers: Exact speaker count, if specified.
        min_speakers: Minimum speaker bound, if specified.
        max_speakers: Maximum speaker bound, if specified.

    Raises:
        ConfigError: If ``speakers`` is combined with min/max bounds or if
            ``min_speakers > max_speakers``.
    """
    if speakers is not None and (min_speakers is not None or max_speakers is not None):
        raise ConfigError(
            "Do not combine --speakers with --min-speakers or --max-speakers."
        )
    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers > max_speakers
    ):
        raise ConfigError(
            f"--min-speakers ({min_speakers}) cannot exceed "
            f"--max-speakers ({max_speakers})."
        )


def _print_speaker_preview(runtime: CliRuntime, result: RunResult) -> None:
    if runtime.quiet:
        return
    summaries = summarize_speakers(result.transcript.turns, max_quotes=2)
    if not summaries:
        runtime.err.print("[yellow]No speech segments detected.[/yellow]")
        return
    runtime.err.print(f"\n[bold]Speakers detected in {result.source_file.name}:[/bold]")
    for item in summaries:
        runtime.err.print(
            f"  [bold green]{item.speaker}[/bold green] "
            f"({item.turn_count} turns, {format_timestamp_hms(item.total_seconds)})"
        )
        for ts, quote in item.sample_quotes:
            runtime.err.print(f'    [{format_timestamp_hms(ts)}] "{quote}"')


@click.command(
    "run",
    help=(
        "Transcribe, force-align, and diarize one audio/video file or all "
        "files in input/.\n\n"
        "Examples:\n\n"
        "  uv run transcribe run --speakers 2\n\n"
        "  uv run transcribe run interview.mp3 --speakers 3 --normalize "
        "--export-samples\n\n"
        "  uv run transcribe run interview.mp3 --min-speakers 2 --max-speakers 4\n\n"
        "  uv run transcribe run interview.mp3 --format json --output - | jq ."
    ),
)
@click.argument(
    "audio_path",
    required=False,
    type=click.Path(path_type=Path),
)
@click.option(
    "--speakers",
    type=click.IntRange(min=1),
    default=None,
    help="Exact number of speakers (improves diarization accuracy when known).",
)
@click.option(
    "--min-speakers",
    type=click.IntRange(min=1),
    default=None,
    help="Minimum speaker count hint when --speakers is omitted.",
)
@click.option(
    "--max-speakers",
    type=click.IntRange(min=1),
    default=None,
    help="Maximum speaker count hint when --speakers is omitted.",
)
@click.option(
    "--names",
    "speaker_names",
    type=str,
    default=None,
    help="Comma-separated speaker names in order of first appearance.",
)
@click.option(
    "--map",
    "speaker_maps",
    multiple=True,
    metavar="SRC=NAME",
    help="Explicit speaker rename (repeatable, e.g. --map SPEAKER_00=Interviewer).",
)
@click.option(
    "--no-diarize",
    is_flag=True,
    default=False,
    help="Disable speaker diarization (single-speaker mode; no HF token needed).",
)
@click.option(
    "--no-align",
    is_flag=True,
    default=False,
    help="Skip wav2vec2 phoneme-level forced alignment.",
)
@click.option(
    "--normalize",
    is_flag=True,
    default=False,
    help="Apply ffmpeg loudness normalization (helpful for quiet recordings).",
)
@click.option(
    "--export-samples",
    is_flag=True,
    default=False,
    help=(
        "Write a short WAV sample clip per detected speaker into "
        "output/<stem>/samples/."
    ),
)
@click.option(
    "--format",
    "formats",
    multiple=True,
    help="Output format(s): md, txt, srt, vtt, json, or all (default: md,txt,json).",
)
@click.option(
    "--output",
    "output_target",
    type=str,
    default=None,
    help=(
        "Output directory (default: ./output), or '-' to write primary format "
        "to stdout."
    ),
)
@click.option(
    "--model",
    type=str,
    default=None,
    help="Whisper model name (e.g. large-v3, medium) or local CTranslate2 path.",
)
@click.option(
    "--diarize-model",
    type=str,
    default=None,
    help="Pyannote Hugging Face diarization pipeline ID.",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1, max=128),
    default=None,
    help="WhisperX inference batch size (lower to reduce GPU VRAM usage).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "cpu"], case_sensitive=False),
    default=None,
    help="Inference device for WhisperX (default: auto).",
)
@click.option(
    "--compute-type",
    type=str,
    default=None,
    help="CTranslate2 compute type (auto, float16, int8, int8_float16, float32).",
)
@click.option(
    "--language",
    type=str,
    default=None,
    help="Language code (e.g. en). Pass '' to auto-detect.",
)
@click.option(
    "--initial-prompt",
    type=str,
    default=None,
    help="Optional vocabulary hint (family names, places, jargon).",
)
@click.option(
    "--merge-gap",
    type=float,
    default=None,
    help="Max silence gap (seconds) to merge consecutive same-speaker turns.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing transcripts instead of skipping.",
)
@click.pass_obj
def run_cmd(
    runtime: CliRuntime,
    audio_path: Path | None,
    speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
    speaker_names: str | None,
    speaker_maps: tuple[str, ...],
    no_diarize: bool,
    no_align: bool,
    normalize: bool,
    export_samples: bool,
    formats: tuple[str, ...],
    output_target: str | None,
    model: str | None,
    diarize_model: str | None,
    batch_size: int | None,
    device: str | None,
    compute_type: str | None,
    language: str | None,
    initial_prompt: str | None,
    merge_gap: float | None,
    force: bool,
) -> None:
    """Transcribe and diarize a single file or batch-process ``input/``.

    Args:
        runtime: Active CLI runtime owning separated ``stdout``/``stderr``.
        audio_path: Optional recording path; omits to batch-process ``input/``.
        speakers: Exact participant count hint, or ``None`` for auto-detection.
        min_speakers: Lower bound on speakers when ``speakers`` is omitted.
        max_speakers: Upper bound on speakers when ``speakers`` is omitted.
        speaker_names: Optional comma-separated names in first-seen order.
        speaker_maps: Repeatable ``SRC=NAME`` speaker rename mappings.
        no_diarize: Skip diarization for single-speaker recordings.
        no_align: Skip ``wav2vec2`` phoneme-level forced alignment.
        normalize: Apply ffmpeg EBU R128 loudness normalization during decode.
        export_samples: Export a short WAV sample clip per detected speaker.
        formats: Repeatable or comma-separated output format names.
        output_target: Output directory path, or ``-`` to write to ``stdout``.
        model: Whisper model override.
        diarize_model: Pyannote diarization Hugging Face model ID override.
        batch_size: WhisperX GPU/CPU batch size override.
        device: Inference device override (``auto``, ``cuda``, or ``cpu``).
        compute_type: CTranslate2 compute type override.
        language: ISO 639-1 language override, or empty string to auto-detect.
        initial_prompt: Optional ASR vocabulary prompt.
        merge_gap: Maximum silence gap in seconds merged within one turn.
        force: Overwrite existing transcripts instead of skipping.

    Raises:
        ConfigError: If ``--output -`` is requested without an explicit
            ``audio_path`` or if speaker/format/mapping flags are invalid.
    """
    validate_speaker_bounds(
        speakers=speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    settings = load_settings(
        overrides={
            "model": model,
            "diarize_model": diarize_model,
            "batch_size": batch_size,
            "align": False if no_align else None,
            "device": device,
            "compute_type": compute_type,
            "language": language,
            "merge_gap_seconds": merge_gap,
        }
    )
    parsed_formats = parse_formats(formats)
    stdout_mode = output_target == "-"
    if stdout_mode and audio_path is None:
        raise ConfigError("Pass an explicit AUDIO_PATH when using '--output -'.")

    options = RunOptions(
        speakers=speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        speaker_names=parse_speaker_names(speaker_names),
        speaker_map=parse_speaker_map(speaker_maps),
        diarize=not no_diarize,
        normalize=normalize,
        merge_gap_seconds=settings.merge_gap_seconds,
        initial_prompt=initial_prompt,
        language=settings.language or None,
        formats=parsed_formats,
        export_samples=export_samples,
        force=force,
    )

    reporter = ConsoleProgressReporter(runtime)
    service = build_transcription_service(
        settings,
        enable_diarization=not no_diarize,
        reporter=reporter,
    )

    if audio_path is not None:
        out_dir = (
            None
            if stdout_mode
            else (Path(output_target) if output_target else settings.output_dir)
        )
        result = service.transcribe_file(
            audio_path,
            output_dir=out_dir,
            options=options,
            reporter=reporter,
        )
        if stdout_mode:
            sys.stdout.write(render_transcript(result.transcript, parsed_formats[0]))
            return
        _print_speaker_preview(runtime, result)
        if not runtime.quiet:
            for written in result.written_files:
                runtime.err.print(f"[green]✓[/green] Wrote {written}")
            for sample in result.sample_files:
                runtime.err.print(f"[blue]♪[/blue] Sample {sample}")
        return

    batch_out = Path(output_target) if output_target else settings.output_dir
    results = service.transcribe_directory(
        settings.input_dir,
        output_dir=batch_out,
        options=options,
        reporter=reporter,
    )
    for item in results:
        _print_speaker_preview(runtime, item)
        if not runtime.quiet:
            for written in item.written_files:
                runtime.err.print(f"[green]✓[/green] Wrote {written}")


@click.command(
    "relabel",
    help=(
        "Rename speakers in an existing transcript.json and re-render outputs "
        "without re-running GPU inference.\n\n"
        "Example:\n\n"
        "  uv run transcribe relabel output/interview/transcript.json "
        '--map SPEAKER_00="Interviewer" --map SPEAKER_01="Guest"'
    ),
)
@click.argument("transcript_json", type=click.Path(path_type=Path))
@click.option(
    "--names",
    "speaker_names",
    type=str,
    default=None,
    help="Comma-separated speaker names in order of first appearance.",
)
@click.option(
    "--map",
    "speaker_maps",
    multiple=True,
    metavar="SRC=NAME",
    help="Explicit speaker mapping (repeatable).",
)
@click.option(
    "--format",
    "formats",
    multiple=True,
    help="Formats to regenerate (defaults to existing rendered formats + json).",
)
@click.pass_obj
def relabel_cmd(
    runtime: CliRuntime,
    transcript_json: Path,
    speaker_names: str | None,
    speaker_maps: tuple[str, ...],
    formats: tuple[str, ...],
) -> None:
    """Relabel speaker IDs on a saved ``transcript.json`` and re-render outputs.

    Args:
        runtime: Active CLI runtime.
        transcript_json: Path to an existing canonical ``transcript.json``.
        speaker_names: Optional comma-separated names in first-seen order.
        speaker_maps: Repeatable ``SRC=NAME`` speaker rename mappings.
        formats: Optional subset of output formats to regenerate.

    Raises:
        ConfigError: If neither ``--names`` nor ``--map`` is provided.
    """
    parsed_names = parse_speaker_names(speaker_names)
    parsed_map = parse_speaker_map(speaker_maps)
    if not parsed_names and not parsed_map:
        raise ConfigError("Provide --names or at least one --map SRC=NAME option.")

    parsed_formats = parse_formats(formats) if formats else None
    service = build_relabel_service()
    updated, written = service.relabel_file(
        transcript_json,
        speaker_names=parsed_names,
        speaker_map=parsed_map,
        formats=parsed_formats,
    )
    if not runtime.quiet:
        runtime.err.print(
            f"[green]✓[/green] Relabeled {len(updated.turns)} turns "
            f"({dict(updated.speaker_map)})."
        )
        for path in written:
            runtime.err.print(f"[green]✓[/green] Updated {path}")


@click.command(
    "doctor",
    help="Check ffmpeg, PyTorch/CUDA GPU availability, and Hugging Face readiness.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON.")
@click.option(
    "--verify-hf",
    is_flag=True,
    default=False,
    help="Check live Hugging Face token access to the gated Pyannote model.",
)
@click.pass_obj
def doctor_cmd(runtime: CliRuntime, as_json: bool, verify_hf: bool) -> None:
    """Inspect local prerequisites and report environment readiness.

    Exits with ``ExitCode.MISSING_DEPENDENCY`` in human mode when ``ffmpeg`` or
    ``ffprobe`` is missing, or ``ExitCode.AUTH_ERROR`` when ``--verify-hf``
    fails.

    Args:
        runtime: Active CLI runtime.
        as_json: Emit machine-readable JSON to ``stdout`` instead of prose.
        verify_hf: Perform a live gated-repo check against Hugging Face Hub.
    """
    settings = load_settings()
    report = collect_diagnostics(settings, verify_hf=verify_hf)
    payload = {
        "ffmpeg": report.ffmpeg_path,
        "ffprobe": report.ffprobe_path,
        "whisperx_version": report.whisperx_version,
        "torch_version": report.torch_version,
        "cuda_devices": report.cuda_device_count,
        "cuda_device_name": report.cuda_device_name,
        "diarize_model": report.diarize_model,
        "hf_token_configured": report.hf_token_configured,
        "hf_access_verified": report.hf_access_verified,
        "hf_access_detail": report.hf_access_detail,
        "input_dir": str(report.input_dir.resolve()),
        "output_dir": str(report.output_dir.resolve()),
    }
    if as_json:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    gpu_label = (
        f"{report.cuda_device_count} ({report.cuda_device_name})"
        if report.cuda_device_count > 0 and report.cuda_device_name
        else str(report.cuda_device_count)
    )
    runtime.out.print("[bold]interview-transcriber diagnostics[/bold]")
    runtime.out.print(f"  ffmpeg:         {report.ffmpeg_path or 'MISSING'}")
    runtime.out.print(f"  ffprobe:        {report.ffprobe_path or 'MISSING'}")
    runtime.out.print(f"  whisperx:       {report.whisperx_version or 'MISSING'}")
    runtime.out.print(f"  torch:          {report.torch_version or 'MISSING'}")
    runtime.out.print(f"  CUDA GPUs:      {gpu_label}")
    runtime.out.print(f"  diarize model:  {report.diarize_model}")
    token_status = "SET" if report.hf_token_configured else "NOT SET (see SETUP.md)"
    runtime.out.print(f"  HF_TOKEN:       {token_status}")
    if verify_hf:
        hf_status = "AUTHORIZED" if report.hf_access_verified else "DENIED"
        runtime.out.print(f"  HF gated check: {hf_status}")
    runtime.out.print(f"  input dir:      {report.input_dir.resolve()}")
    runtime.out.print(f"  output dir:     {report.output_dir.resolve()}")

    if not report.ffmpeg_path or not report.ffprobe_path:
        runtime.err.print(
            "[red]Missing ffmpeg/ffprobe.[/red] Install via 'sudo apt install ffmpeg'."
        )
        sys.exit(ExitCode.MISSING_DEPENDENCY)
    if verify_hf and not report.hf_access_verified:
        runtime.err.print(f"[red]{report.hf_access_detail}[/red]")
        sys.exit(ExitCode.AUTH_ERROR)
