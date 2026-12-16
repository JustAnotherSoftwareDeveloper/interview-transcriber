"""Atomic UTF-8 file writes and media-file discovery helpers.

Filesystem utilities used by the pipeline to guarantee crash-safe transcript
output and deterministic batch ordering across platforms.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from interview_transcriber.shared.errors import ArtifactNotFoundError

logger = logging.getLogger(__name__)

SUPPORTED_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".aac",
        ".aiff",
        ".flac",
        ".m4a",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp3",
        ".mp4",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
        ".wma",
    }
)


def atomic_write_text(path: Path, content: str) -> Path:
    """Atomically write UTF-8 text to disk using a same-directory temp file.

    Creates parent directories if needed, writes with Unix LF line endings,
    flushes to disk via ``os.fsync``, and replaces the destination path so
    interrupted writes never leave truncated transcript files.

    Args:
        path: Target file path to create or replace.
        content: UTF-8 string payload to persist.

    Returns:
        The written destination ``Path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the temp file in path.parent so os.replace stays on the same
    # filesystem and guarantees an atomic rename without cross-device EXDEV.
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    logger.debug("Atomically wrote %d bytes to %s", len(content.encode("utf-8")), path)
    return path


def discover_media_files(input_dir: Path) -> list[Path]:
    """Return sorted audio and video files located directly inside ``input_dir``.

    Performs a non-recursive scan matching ``SUPPORTED_MEDIA_EXTENSIONS``
    case-insensitively.

    Args:
        input_dir: Directory to scan for supported media recordings.

    Returns:
        Lexicographically sorted list of matching media file paths.

    Raises:
        ArtifactNotFoundError: If ``input_dir`` does not exist or is not a
            directory.
    """
    if not input_dir.exists():
        raise ArtifactNotFoundError(
            f"Input directory not found at {input_dir}. "
            "Create it or pass an explicit audio file path."
        )
    if not input_dir.is_dir():
        raise ArtifactNotFoundError(
            f"Expected a directory at {input_dir}, but found a file."
        )
    discovered = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS
    )
    logger.debug("Discovered %d media file(s) in %s", len(discovered), input_dir)
    return discovered
