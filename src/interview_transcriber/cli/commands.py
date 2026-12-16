"""Thin Click command handlers delegating all work to domain services."""

from __future__ import annotations

import json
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
from interview_transcriber.pipeline.model_store import SherpaModelStore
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

ALL_FORMATS: tuple[OutputFormat, ...] = tuple(OutputFormat)


def parse_formats(raw_formats: Sequence[str]) -> tuple[OutputFormat, ...]:
    """Parse repeatable/comma-separated format flags into OutputFormat values."""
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
    """Split a comma-separated speaker list such as ``Interviewer,Grandpa``."""
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_speaker_map(pairs: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Parse repeatable ``SOURCE=TARGET`` speaker mapping options."""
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


def _print_speaker_preview(runtime: CliRuntime, result: RunResult) -> None:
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
        "Transcribe and diarize one audio/video file or all files in input/.\n\n"
        "Examples:\n\n"
        "  uv run transcribe run --speakers 2\n\n"
        "  uv run transcribe run interview.mp3 --speakers 2 --normalize\n\n"
        "  uv run transcribe run interview.mp3 --speakers 2 "
        '--names "Interviewer,Guest"\n\n'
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
    help="Disable speaker diarization (single-speaker mode).",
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
@click.option("--model", type=str, default=None, help="Whisper model name.")
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Local directory with a pre-downloaded CTranslate2 Whisper model.",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "cpu"], case_sensitive=False),
    default=None,
    help="Inference device for Whisper (default: auto).",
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
    "--threshold",
    type=float,
    default=None,
    help="Diarization clustering threshold when --speakers is omitted (default: 0.5).",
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
    speaker_names: str | None,
    speaker_maps: tuple[str, ...],
    no_diarize: bool,
    normalize: bool,
    export_samples: bool,
    formats: tuple[str, ...],
    output_target: str | None,
    model: str | None,
    model_dir: Path | None,
    device: str | None,
    compute_type: str | None,
    language: str | None,
    initial_prompt: str | None,
    merge_gap: float | None,
    threshold: float | None,
    force: bool,
) -> None:
    """Transcribe and diarize a single file or batch-process input/."""
    settings = load_settings(
        overrides={
            "model": model,
            "model_dir": model_dir,
            "device": device,
            "compute_type": compute_type,
            "language": language,
            "merge_gap_seconds": merge_gap,
            "diarize_threshold": threshold,
        }
    )
    parsed_formats = parse_formats(formats)
    stdout_mode = output_target == "-"
    if stdout_mode and audio_path is None:
        raise ConfigError("Pass an explicit AUDIO_PATH when using '--output -'.")

    options = RunOptions(
        speakers=speakers,
        speaker_names=parse_speaker_names(speaker_names),
        speaker_map=parse_speaker_map(speaker_maps),
        diarize=not no_diarize,
        normalize=normalize,
        merge_gap_seconds=settings.merge_gap_seconds,
        diarize_threshold=settings.diarize_threshold,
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
    """Relabel speaker IDs on a saved transcript.json."""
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
    runtime.err.print(
        f"[green]✓[/green] Relabeled {len(updated.turns)} turns "
        f"({dict(updated.speaker_map)})."
    )
    for path in written:
        runtime.err.print(f"[green]✓[/green] Updated {path}")


@click.group("models", help="Manage local token-free sherpa-onnx diarization models.")
def models_group() -> None:
    """Model cache subcommands."""


@models_group.command("fetch", help="Download diarization ONNX models from GitHub.")
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Re-download models even if already present.",
)
@click.pass_obj
def models_fetch_cmd(runtime: CliRuntime, force: bool) -> None:
    """Download segmentation and English WeSpeaker ONNX models."""
    settings = load_settings()
    store = SherpaModelStore(settings.models_dir)
    paths = store.fetch(force=force, reporter=ConsoleProgressReporter(runtime))
    runtime.err.print(
        f"[green]✓[/green] Segmentation model: {paths.segmentation_model}"
    )
    runtime.err.print(f"[green]✓[/green] Embedding model:    {paths.embedding_model}")


@models_group.command("status", help="Show local diarization model paths and status.")
@click.pass_obj
def models_status_cmd(runtime: CliRuntime) -> None:
    """Report whether diarization models are downloaded."""
    settings = load_settings()
    store = SherpaModelStore(settings.models_dir)
    paths = store.expected_paths()
    seg_ok = paths.segmentation_model.is_file()
    emb_ok = paths.embedding_model.is_file()
    runtime.out.print(f"Models directory: {settings.models_dir.resolve()}")
    runtime.out.print(
        f"  segmentation: {'READY' if seg_ok else 'MISSING'} "
        f"({paths.segmentation_model})"
    )
    runtime.out.print(
        f"  embedding:    {'READY' if emb_ok else 'MISSING'} ({paths.embedding_model})"
    )
    if not (seg_ok and emb_ok):
        sys.exit(ExitCode.MISSING_DEPENDENCY)


@click.command(
    "doctor",
    help="Check ffmpeg, CUDA/GPU availability, and local diarization models.",
)
@click.option("--json", "as_json", is_flag=True, default=False, help="Emit JSON.")
@click.pass_obj
def doctor_cmd(runtime: CliRuntime, as_json: bool) -> None:
    """Inspect local prerequisites and report readiness."""
    settings = load_settings()
    report = collect_diagnostics(settings)
    payload = {
        "ffmpeg": report.ffmpeg_path,
        "ffprobe": report.ffprobe_path,
        "cuda_devices": report.cuda_device_count,
        "cuda_libs_loaded": list(report.cuda_libs_loaded),
        "models_dir": str(report.models_dir.resolve()),
        "segmentation_model_ready": report.segmentation_model_ready,
        "embedding_model_ready": report.embedding_model_ready,
        "input_dir": str(report.input_dir.resolve()),
        "output_dir": str(report.output_dir.resolve()),
    }
    if as_json:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    runtime.out.print("[bold]interview-transcriber diagnostics[/bold]")
    runtime.out.print(f"  ffmpeg:       {report.ffmpeg_path or 'MISSING'}")
    runtime.out.print(f"  ffprobe:      {report.ffprobe_path or 'MISSING'}")
    runtime.out.print(
        f"  CUDA GPUs:    {report.cuda_device_count} "
        f"(bundled libs: {len(report.cuda_libs_loaded)})"
    )
    diarizer_status = (
        "READY"
        if (report.segmentation_model_ready and report.embedding_model_ready)
        else "NOT FETCHED"
    )
    runtime.out.print(f"  diarizer:     {diarizer_status}")
    runtime.out.print(f"  input dir:    {report.input_dir.resolve()}")
    runtime.out.print(f"  output dir:   {report.output_dir.resolve()}")
    if not report.ffmpeg_path or not report.ffprobe_path:
        runtime.err.print(
            "[red]Missing ffmpeg/ffprobe.[/red] Install via 'sudo apt install ffmpeg'."
        )
        sys.exit(ExitCode.MISSING_DEPENDENCY)
