"""CLI runtime: ExitCode(IntEnum), NO_COLOR/TTY streams, and error mapping."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from rich.console import Console

from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    ConfigError,
    DependencyMissingError,
)

if TYPE_CHECKING:
    from interview_transcriber.shared.errors import TranscriberError


class ExitCode(IntEnum):
    """Stable shell/CI exit codes following clig.dev conventions."""

    SUCCESS = 0
    GENERAL_ERROR = 1
    USAGE_OR_CONFIG_ERROR = 2
    MISSING_DEPENDENCY = 3
    NOT_FOUND = 4
    INTERRUPTED = 130


@dataclass(frozen=True, slots=True)
class CliRuntime:
    """Separated stdout/stderr consoles with independent TTY/NO_COLOR handling."""

    verbose: bool
    out: Console
    err: Console


def build_runtime(*, verbose: bool = False, no_color: bool = False) -> CliRuntime:
    """Create stdout/stderr consoles honoring NO_COLOR, TERM=dumb, and isatty()."""
    env_no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM") == "dumb"
    disable_color = no_color or env_no_color
    return CliRuntime(
        verbose=verbose,
        out=Console(no_color=disable_color or not sys.stdout.isatty()),
        err=Console(stderr=True, no_color=disable_color or not sys.stderr.isatty()),
    )


class ConsoleProgressReporter:
    """Writes human diagnostics strictly to stderr so stdout stays pipe-safe."""

    def __init__(self, runtime: CliRuntime) -> None:
        self._runtime = runtime

    def status(self, message: str) -> None:
        self._runtime.err.print(f"[cyan]▸[/cyan] {message}")


def map_error_to_exit_code(exc: TranscriberError) -> ExitCode:
    """Translate domain exceptions into stable CLI exit codes."""
    if isinstance(exc, ConfigError):
        return ExitCode.USAGE_OR_CONFIG_ERROR
    if isinstance(exc, DependencyMissingError):
        return ExitCode.MISSING_DEPENDENCY
    if isinstance(exc, ArtifactNotFoundError):
        return ExitCode.NOT_FOUND
    return ExitCode.GENERAL_ERROR
