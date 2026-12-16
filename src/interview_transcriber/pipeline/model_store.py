"""Download and manage token-free ``sherpa-onnx`` diarization weights.

Fetches pre-exported ONNX segmentation and English WeSpeaker embedding models
from official ``k2-fsa/sherpa-onnx`` GitHub Releases into a local gitignored
cache directory with atomic ``.part`` writes and safe tar extraction.
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING

from interview_transcriber.shared.errors import (
    DependencyMissingError,
    ModelDownloadError,
)

if TYPE_CHECKING:
    from pathlib import Path

    from interview_transcriber.pipeline.protocols import ProgressReporter

logger = logging.getLogger(__name__)

SEGMENTATION_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SEGMENTATION_REL_PATH = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"

# Upstream k2-fsa/sherpa-onnx release tag intentionally uses the spelling
# "speaker-recongition-models" (sic); do not "fix" the typo or downloads 404.
EMBEDDING_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
    "wespeaker_en_voxceleb_resnet34_LM.onnx"
)
EMBEDDING_REL_PATH = "wespeaker_en_voxceleb_resnet34_LM.onnx"


@dataclass(frozen=True, slots=True)
class DiarizationModelPaths:
    """Resolved local paths to ``sherpa-onnx`` segmentation and embedding weights.

    Attributes:
        segmentation_model: Path to the Pyannote 3.0 segmentation ONNX model.
        embedding_model: Path to the English WeSpeaker ResNet34 ONNX model.
    """

    segmentation_model: Path
    embedding_model: Path


def _download_https(url: str, dest: Path) -> Path:
    if not url.startswith("https://"):
        raise ModelDownloadError(f"Refusing non-HTTPS model URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Download to a .part sibling and rename only on completion so interrupted
    # downloads never leave corrupt ONNX files that pass is_file() checks.
    part = dest.with_suffix(f"{dest.suffix}.part")
    started = time.perf_counter()
    logger.info("Downloading model asset from %s", url)
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,  # noqa: S310 - HTTPS verified above
            part.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle, length=1024 * 256)
        part.replace(dest)
    except (OSError, urllib.error.URLError) as exc:
        part.unlink(missing_ok=True)
        raise ModelDownloadError(f"Failed downloading {url}: {exc}") from exc
    size_mb = dest.stat().st_size / (1024 * 1024)
    logger.info(
        "Downloaded %s (%.2f MiB) in %.2fs",
        dest.name,
        size_mb,
        time.perf_counter() - started,
    )
    return dest


class SherpaModelStore:
    """Manages local ONNX diarization weights in a gitignored directory."""

    def __init__(self, models_dir: Path) -> None:
        """Initialize the model store rooted at ``models_dir``.

        Args:
            models_dir: Local directory where downloaded ONNX files are stored.
        """
        self._models_dir = models_dir

    @property
    def models_dir(self) -> Path:
        """Root directory containing cached ONNX diarization weights."""
        return self._models_dir

    def expected_paths(self) -> DiarizationModelPaths:
        """Compute expected local file paths for both diarization models.

        Returns:
            ``DiarizationModelPaths`` pointing into ``self.models_dir``.
        """
        return DiarizationModelPaths(
            segmentation_model=self._models_dir / SEGMENTATION_REL_PATH,
            embedding_model=self._models_dir / EMBEDDING_REL_PATH,
        )

    def is_ready(self) -> bool:
        """Return whether both segmentation and embedding ONNX files exist.

        Returns:
            ``True`` if both model files are present on disk.
        """
        paths = self.expected_paths()
        return paths.segmentation_model.is_file() and paths.embedding_model.is_file()

    def require_ready(self) -> DiarizationModelPaths:
        """Return verified model paths or raise if weights are not downloaded.

        Returns:
            ``DiarizationModelPaths`` guaranteed to exist on disk.

        Raises:
            DependencyMissingError: If either ONNX weight file is missing.
        """
        paths = self.expected_paths()
        if not self.is_ready():
            raise DependencyMissingError(
                f"Diarization models are not downloaded in {self._models_dir}. "
                "Run 'uv run transcribe models fetch' first (no token required)."
            )
        return paths

    def fetch(
        self,
        *,
        force: bool = False,
        reporter: ProgressReporter | None = None,
    ) -> DiarizationModelPaths:
        """Download segmentation and embedding ONNX models from GitHub Releases.

        Skips files that already exist unless ``force`` is ``True``. Uses
        Python's ``tarfile`` ``filter="data"`` extraction mode to block path
        traversal or unsafe archive entries.

        Args:
            force: Re-download and overwrite existing local model files.
            reporter: Optional progress callback for human status lines.

        Returns:
            Verified ``DiarizationModelPaths`` after download and extraction.

        Raises:
            ModelDownloadError: If network download, archive extraction, or
                post-extraction verification fails.
        """
        self._models_dir.mkdir(parents=True, exist_ok=True)
        paths = self.expected_paths()

        if force or not paths.segmentation_model.is_file():
            if reporter:
                reporter.status(
                    "Downloading speaker segmentation model (GitHub Releases)..."
                )
            archive = self._models_dir / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
            _download_https(SEGMENTATION_ARCHIVE_URL, archive)
            try:
                with tarfile.open(archive, mode="r:bz2") as tar:
                    # Use PEP 706 data filter to block symlinks/path traversal.
                    tar.extractall(path=self._models_dir, filter="data")
            except (OSError, tarfile.TarError) as exc:
                raise ModelDownloadError(
                    f"Failed extracting segmentation archive {archive}: {exc}"
                ) from exc
            finally:
                archive.unlink(missing_ok=True)

            if not paths.segmentation_model.is_file():
                raise ModelDownloadError(
                    f"Expected extracted model at {paths.segmentation_model}, "
                    "but it was not found."
                )
        else:
            logger.debug(
                "Segmentation model already cached at %s",
                paths.segmentation_model,
            )

        if force or not paths.embedding_model.is_file():
            if reporter:
                reporter.status(
                    "Downloading English WeSpeaker embedding model (GitHub Releases)..."
                )
            _download_https(EMBEDDING_MODEL_URL, paths.embedding_model)
        else:
            logger.debug(
                "Embedding model already cached at %s",
                paths.embedding_model,
            )

        return paths
