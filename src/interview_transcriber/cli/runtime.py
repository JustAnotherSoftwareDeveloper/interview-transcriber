"""CLI runtime helpers: exit codes, stream consoles, logging, and error mapping.

This module owns terminal stream separation (``stdout`` for data, ``stderr`` for
diagnostics and progress), ``NO_COLOR``/TTY detection, and CLI logging handler
lifecycle so library modules remain free of presentation concerns.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from rich.console import Console
from rich.logging import RichHandler

from interview_transcriber.shared.errors import (
    ArtifactNotFoundError,
    AuthError,
    ConfigError,
    DependencyMissingError,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from interview_transcriber.shared.errors import TranscriberError

PACKAGE_LOGGER_NAME = "interview_transcriber"
_THIRD_PARTY_LOGGERS: tuple[str, ...] = ("whisperx", "faster_whisper", "pyannote")
_MANAGED_HANDLER_ATTR = "_interview_transcriber_managed"


class ExitCode(IntEnum):
    """Stable shell and CI exit codes following ``clig.dev`` conventions.

    Attributes:
        SUCCESS: Command completed normally.
        GENERAL_ERROR: Unclassified runtime or inference failure.
        USAGE_OR_CONFIG_ERROR: Invalid CLI arguments, flags, or configuration.
        MISSING_DEPENDENCY: Missing system binary (``ffmpeg`` / ``ffprobe``).
        NOT_FOUND: Requested audio file, directory, or transcript JSON missing.
        AUTH_ERROR: Missing or unauthorized Hugging Face token for gated models.
        INTERRUPTED: Terminated by ``SIGINT`` / user abort (128 + 2).
    """

    SUCCESS = 0
    GENERAL_ERROR = 1
    USAGE_OR_CONFIG_ERROR = 2
    MISSING_DEPENDENCY = 3
    NOT_FOUND = 4
    AUTH_ERROR = 5
    INTERRUPTED = 130


@dataclass(frozen=True, slots=True)
class CliRuntime:
    """Separated ``stdout``/``stderr`` consoles and verbosity state for a CLI run.

    Attributes:
        verbose: Verbosity count (``0`` default, ``1`` for ``-v``, ``2+`` for ``-vv``).
        quiet: Suppress non-error progress and summary output on ``stderr``.
        out: Rich console bound to ``stdout`` for primary command output.
        err: Rich console bound to ``stderr`` for status, logs, and errors.
    """

    verbose: int
    quiet: bool
    out: Console
    err: Console


def build_runtime(
    *,
    verbose: int = 0,
    quiet: bool = False,
    no_color: bool = False,
) -> CliRuntime:
    """Create ``stdout`` and ``stderr`` consoles honoring TTY and ``NO_COLOR``.

    Checks ``stdout`` and ``stderr`` independently so piping ``stdout`` (for
    example ``transcribe run ... --output - | jq .``) disables ANSI escapes on
    ``stdout`` while preserving interactive styling on ``stderr``.

    Args:
        verbose: Verbosity level (``0`` default, ``1`` for ``-v``, ``2+`` for ``-vv``).
        quiet: When ``True``, suppress non-error status output on ``stderr``.
        no_color: Explicitly disable ANSI colors on both streams.

    Returns:
        Configured ``CliRuntime`` instance.
    """
    env_no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM") == "dumb"
    disable_color = no_color or env_no_color
    return CliRuntime(
        verbose=max(0, int(verbose)),
        quiet=quiet,
        out=Console(no_color=disable_color or not sys.stdout.isatty()),
        err=Console(stderr=True, no_color=disable_color or not sys.stderr.isatty()),
    )


def _clear_managed_handlers(target_logger: logging.Logger) -> None:
    for handler in list(target_logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            target_logger.removeHandler(handler)
            handler.close()


def configure_logging(
    runtime: CliRuntime,
    *,
    default_level: str = "WARNING",
    log_file: Path | None = None,
) -> Callable[[], None]:
    """Configure package logging on ``stderr`` and an optional diagnostic log file.

    Only the CLI entry point should call this function. Handlers are tagged as
    managed and replaced cleanly on each invocation so repeated CLI runs in the
    same process (including tests) never duplicate records or leak file handles.

    Args:
        runtime: Active CLI runtime providing verbosity flags and ``stderr`` console.
        default_level: Fallback stdlib log level name when neither ``-v`` nor
            ``-q`` is passed (typically ``AppSettings.log_level``).
        log_file: Optional file path receiving timestamped ``DEBUG`` records.

    Returns:
        Zero-argument teardown callback that detaches and closes managed handlers.
    """
    if runtime.quiet:
        console_level = logging.ERROR
    elif runtime.verbose >= 1:
        console_level = logging.DEBUG
    else:
        parsed = getattr(logging, default_level.strip().upper(), logging.WARNING)
        console_level = parsed if isinstance(parsed, int) else logging.WARNING

    file_level = logging.DEBUG if log_file is not None else logging.CRITICAL
    effective_level = min(console_level, file_level)

    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    _clear_managed_handlers(pkg_logger)
    pkg_logger.setLevel(effective_level)
    # Keep propagate=True so pytest's caplog (attached to the root logger) sees
    # package records; normal CLI processes configure no root handlers.
    pkg_logger.propagate = True

    # Disable Rich markup parsing so brackets inside filenames or timestamps
    # cannot be interpreted as style tags.
    rich_handler = RichHandler(
        level=console_level,
        console=runtime.err,
        show_time=True,
        show_level=True,
        show_path=runtime.verbose >= 2,
        rich_tracebacks=True,
        markup=False,
    )
    rich_handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    setattr(rich_handler, _MANAGED_HANDLER_ATTR, True)
    pkg_logger.addHandler(rich_handler)

    managed_loggers: list[logging.Logger] = [pkg_logger]
    file_handler: logging.FileHandler | None = None
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        setattr(file_handler, _MANAGED_HANDLER_ATTR, True)
        pkg_logger.addHandler(file_handler)

    # At -vv, surface third-party WhisperX/Pyannote diagnostics alongside app logs.
    if runtime.verbose >= 2:
        for third_party_name in _THIRD_PARTY_LOGGERS:
            ext_logger = logging.getLogger(third_party_name)
            _clear_managed_handlers(ext_logger)
            ext_logger.setLevel(logging.DEBUG)
            ext_logger.addHandler(rich_handler)
            if file_handler is not None:
                ext_logger.addHandler(file_handler)
            managed_loggers.append(ext_logger)

    def _cleanup() -> None:
        for managed in managed_loggers:
            _clear_managed_handlers(managed)

    return _cleanup


class ConsoleProgressReporter:
    """Writes human-readable pipeline milestones to ``stderr``.

    Writing strictly to ``stderr`` keeps ``stdout`` safe for machine-readable
    pipes. Milestones are suppressed when ``runtime.quiet`` is enabled.
    """

    def __init__(self, runtime: CliRuntime) -> None:
        """Bind the reporter to a CLI runtime.

        Args:
            runtime: Active CLI runtime owning the ``stderr`` console.
        """
        self._runtime = runtime

    def status(self, message: str) -> None:
        """Print a single milestone line to ``stderr`` unless quiet mode is active.

        Args:
            message: Human-readable status update for the current stage.
        """
        if self._runtime.quiet:
            return
        self._runtime.err.print(f"[cyan]▸[/cyan] {message}")


def map_error_to_exit_code(exc: TranscriberError) -> ExitCode:
    """Translate a domain exception into its stable CLI exit code.

    Args:
        exc: Domain error raised during configuration, auth, audio handling, or
            ML inference.

    Returns:
        Corresponding ``ExitCode`` member.
    """
    if isinstance(exc, ConfigError):
        return ExitCode.USAGE_OR_CONFIG_ERROR
    if isinstance(exc, DependencyMissingError):
        return ExitCode.MISSING_DEPENDENCY
    if isinstance(exc, ArtifactNotFoundError):
        return ExitCode.NOT_FOUND
    if isinstance(exc, AuthError):
        return ExitCode.AUTH_ERROR
    return ExitCode.GENERAL_ERROR
