"""Immutable metadata describing a probed audio or video file."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class AudioInfo:
    """Probed properties of an input media file."""

    path: Path
    duration_seconds: float
    sample_rate: int | None
    channels: int | None
    codec: str | None
