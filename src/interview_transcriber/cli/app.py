"""Root Click CLI application and process entry point.

Configures runtime streams, diagnostic logging, and centralized domain-error
and ``SIGINT`` handling for both ``transcribe`` and ``interview-transcriber``
console scripts.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import click

from interview_transcriber import __version__
from interview_transcriber.cli.commands import (
    doctor_cmd,
    relabel_cmd,
    run_cmd,
)
from interview_transcriber.cli.runtime import (
    PACKAGE_LOGGER_NAME,
    ExitCode,
    build_runtime,
    configure_logging,
    map_error_to_exit_code,
)
from interview_transcriber.shared.config import load_settings
from interview_transcriber.shared.errors import ConfigError, TranscriberError

logger = logging.getLogger(__name__)


def _resolve_default_log_level() -> str:
    try:
        return load_settings().log_level
    except ConfigError:
        # Defer malformed config reporting to the subcommand once logging is up.
        return "WARNING"


class _LoggingGroup(click.Group):
    """Click group that logs domain errors before context cleanup closes handlers."""

    def invoke(self, ctx: click.Context) -> Any:
        """Invoke the selected subcommand, logging debug tracebacks on domain errors.

        Args:
            ctx: Active Click execution context.

        Returns:
            Result returned by the dispatched Click subcommand.
        """
        try:
            return super().invoke(ctx)
        except TranscriberError:
            # Log while the Click context is still open so FileHandler and
            # RichHandler receive the traceback before call_on_close tears them down.
            if logging.getLogger(PACKAGE_LOGGER_NAME).isEnabledFor(logging.DEBUG):
                logger.exception("Command failed")
            raise


@click.group(
    cls=_LoggingGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Local CLI powered by WhisperX for transcribing, force-aligning, and "
        "diarizing multi-speaker interviews.\n\n"
        "Quick start (see SETUP.md for Hugging Face token setup):\n\n"
        "  uv run transcribe doctor --verify-hf\n\n"
        "  uv run transcribe run path/to/interview.mp3 "
        "--speakers 2 --export-samples\n\n"
        "  uv run transcribe relabel output/interview/transcript.json "
        '--map SPEAKER_00="Interviewer" --map SPEAKER_01="Guest"'
    ),
)
@click.version_option(version=__version__, prog_name="interview-transcriber")
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase diagnostic logging (-v for app DEBUG, -vv includes ML libraries).",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    default=False,
    help="Suppress non-error progress messages on stderr.",
)
@click.option(
    "--log-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Append timestamped DEBUG logs to a file without cluttering stdout.",
)
@click.option(
    "--no-color",
    is_flag=True,
    default=False,
    help="Disable ANSI colors.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    verbose: int,
    quiet: bool,
    log_file: Path | None,
    no_color: bool,
) -> None:
    """Configure CLI runtime streams and logging on the Click context.

    Args:
        ctx: Active Click execution context.
        verbose: Count of ``-v`` flags passed by the caller.
        quiet: Whether to suppress non-error progress messages on ``stderr``.
        log_file: Optional file path for persistent ``DEBUG`` diagnostic logs.
        no_color: Whether to disable ANSI color output on both streams.
    """
    runtime = build_runtime(verbose=verbose, quiet=quiet, no_color=no_color)
    cleanup_logging = configure_logging(
        runtime,
        default_level=_resolve_default_log_level(),
        log_file=log_file,
    )
    ctx.call_on_close(cleanup_logging)
    ctx.obj = runtime
    logger.debug(
        "Initialized CLI runtime (verbose=%d, quiet=%s, log_file=%s)",
        runtime.verbose,
        runtime.quiet,
        log_file,
    )


cli.add_command(run_cmd)
cli.add_command(relabel_cmd)
cli.add_command(doctor_cmd)


def main() -> None:
    """Run the CLI process with centralized error and signal translation.

    Invokes Click with ``standalone_mode=False`` so domain exceptions bubble
    here, get logged once at the boundary, and map to deterministic ``ExitCode``
    values without leaking raw tracebacks unless ``-v`` is active.
    """
    try:
        # Disable Click's standalone sys.exit wrapper so TranscriberError and
        # KeyboardInterrupt map centrally to our documented ExitCode enum.
        cli.main(standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        sys.exit(ExitCode.USAGE_OR_CONFIG_ERROR)
    except click.Abort:
        click.echo("Cancelled.", err=True)
        sys.exit(ExitCode.INTERRUPTED)
    except KeyboardInterrupt:
        click.echo("Interrupted.", err=True)
        sys.exit(ExitCode.INTERRUPTED)
    except TranscriberError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(map_error_to_exit_code(exc))
