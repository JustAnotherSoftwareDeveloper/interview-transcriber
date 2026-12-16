"""Immutable metadata model describing a probed audio or video file."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class AudioInfo:
    """Probed properties of an input media file.

    Attributes:
        path: Resolved absolute path to the probed media file.
        duration_seconds: Non-negative container or stream duration in seconds.
        sample_rate: Audio sample rate in Hz, or ``None`` if unreported.
        channels: Audio channel count, or ``None`` if unreported.
        codec: Primary audio codec name (for example ``mp3`` or ``aac``), or
            ``None`` if unreported.
    """

    path: Path
    duration_seconds: float
    sample_rate: int | None
    channels: int | None
    codec: str | None
