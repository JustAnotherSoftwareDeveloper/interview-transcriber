"""Local, token-free CLI and library for transcribing multi-speaker interviews.

This package combines ``faster-whisper`` (CTranslate2) for word-level speech
recognition with ``sherpa-onnx`` for local speaker diarization. As a library,
it attaches a ``logging.NullHandler`` to its root logger and leaves handler
configuration to the CLI entry point or calling application.
"""

from __future__ import annotations

import logging

__version__ = "0.1.0"

# Libraries must never configure root handlers; attach NullHandler so callers
# without logging configured do not receive stdlib last-resort warnings.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["__version__"]
