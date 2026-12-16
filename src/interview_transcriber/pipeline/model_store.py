"""Download and manage token-free sherpa-onnx diarization models from GitHub."""

from __future__ import annotations

import shutil
import tarfile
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

SEGMENTATION_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SEGMENTATION_REL_PATH = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"

EMBEDDING_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
    "wespeaker_en_voxceleb_resnet34_LM.onnx"
)
EMBEDDING_REL_PATH = "wespeaker_en_voxceleb_resnet34_LM.onnx"


@dataclass(frozen=True, slots=True)
class DiarizationModelPaths:
    """Resolved local paths to sherpa-onnx segmentation and embedding models."""

    segmentation_model: Path
    embedding_model: Path


def _download_https(url: str, dest: Path) -> Path:
    if not url.startswith("https://"):
        raise ModelDownloadError(f"Refusing non-HTTPS model URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(f"{dest.suffix}.part")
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
    return dest


class SherpaModelStore:
    """Manages local ONNX diarization weights in a gitignored directory."""

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def expected_paths(self) -> DiarizationModelPaths:
        return DiarizationModelPaths(
            segmentation_model=self._models_dir / SEGMENTATION_REL_PATH,
            embedding_model=self._models_dir / EMBEDDING_REL_PATH,
        )

    def is_ready(self) -> bool:
        paths = self.expected_paths()
        return paths.segmentation_model.is_file() and paths.embedding_model.is_file()

    def require_ready(self) -> DiarizationModelPaths:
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
        """Download segmentation and embedding ONNX models from GitHub Releases."""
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

        if force or not paths.embedding_model.is_file():
            if reporter:
                reporter.status(
                    "Downloading English WeSpeaker embedding model (GitHub Releases)..."
                )
            _download_https(EMBEDDING_MODEL_URL, paths.embedding_model)

        return paths
