"""Local CLI and library powered by WhisperX for multi-speaker interviews.

This package wraps WhisperX (batched ``faster-whisper`` ASR, ``wav2vec2``
phoneme-level forced alignment, and Pyannote neural speaker diarization) in a
clean interview workflow with FFmpeg decoding, speaker sample extraction,
instant relabeling, and multi-format rendering. As a library, it attaches a
``logging.NullHandler`` to its root logger and leaves handler configuration to
the CLI entry point or calling application.
"""

from __future__ import annotations

import logging

__version__ = "0.2.0"

# Libraries must never configure root handlers; attach NullHandler so callers
# without logging configured do not receive stdlib last-resort warnings.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["__version__"]
