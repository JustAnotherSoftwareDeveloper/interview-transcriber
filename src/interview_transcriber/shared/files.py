"""Atomic UTF-8 file writes and media discovery helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from interview_transcriber.shared.errors import ArtifactNotFoundError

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
    """Atomically write UTF-8 text to ``path`` using a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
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
    return path


def discover_media_files(input_dir: Path) -> list[Path]:
    """Return sorted audio/video files directly inside ``input_dir``."""
    if not input_dir.exists():
        raise ArtifactNotFoundError(
            f"Input directory not found at {input_dir}. "
            "Create it or pass an explicit audio file path."
        )
    if not input_dir.is_dir():
        raise ArtifactNotFoundError(
            f"Expected a directory at {input_dir}, but found a file."
        )
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTENSIONS
    )
