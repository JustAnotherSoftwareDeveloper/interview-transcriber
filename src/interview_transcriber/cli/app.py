"""Root Click CLI application and process entrypoint."""

from __future__ import annotations

import sys

import click

from interview_transcriber import __version__
from interview_transcriber.cli.commands import (
    doctor_cmd,
    models_group,
    relabel_cmd,
    run_cmd,
)
from interview_transcriber.cli.runtime import (
    ExitCode,
    build_runtime,
    map_error_to_exit_code,
)
from interview_transcriber.shared.errors import TranscriberError


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Local, token-free CLI for transcribing and diarizing multi-speaker "
        "interviews.\n\n"
        "Quick start:\n\n"
        "  uv run transcribe doctor\n\n"
        "  uv run transcribe models fetch\n\n"
        "  uv run transcribe run path/to/interview.mp3 --speakers 2"
    ),
)
@click.version_option(version=__version__, prog_name="interview-transcriber")
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output.")
@click.option(
    "--no-color",
    is_flag=True,
    default=False,
    help="Disable ANSI colors.",
)
@click.pass_context
def cli(ctx: click.Context, verbose: bool, no_color: bool) -> None:
    """Configure CLI runtime streams and attach to Click context."""
    ctx.obj = build_runtime(verbose=verbose, no_color=no_color)


cli.add_command(run_cmd)
cli.add_command(relabel_cmd)
cli.add_command(models_group)
cli.add_command(doctor_cmd)


def main() -> None:
    """Process entrypoint with centralized domain error & SIGINT handling."""
    try:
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
