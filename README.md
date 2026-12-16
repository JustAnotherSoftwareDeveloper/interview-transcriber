# interview-transcriber

Local, token-free CLI for transcribing and diarizing multi-speaker interviews on Linux, macOS, and Windows.

`interview-transcriber` fuses **`faster-whisper`** (CTranslate2 word-level speech-to-text) with **`sherpa-onnx`** (ONNX Runtime speaker diarization using GitHub-hosted Pyannote segmentation + English WeSpeaker embeddings). It runs entirely on your machine with **no Hugging Face account, no API keys, and no PyTorch installation**.

## Why Use This

- **Takes any audio or video format:** Decodes `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mkv`, and more via `ffmpeg`, with optional loudness normalization (`--normalize`).
- **Speaker-aware conversation output:** Aligns word-level timestamps to speaker turns and merges consecutive same-speaker phrases into readable dialogue paragraphs (`.md`, `.txt`, `.srt`, `.vtt`, and canonical `.json`).
- **Two-step speaker naming without re-running inference:** Prints representative timestamped quotes per speaker (and optional 6-second audio samples via `--export-samples`), then lets you run `relabel` to rename `SPEAKER_00` / `SPEAKER_01` across all output formats in milliseconds.
- **Drop-in `input/` -> `output/` workflow:** Drop recordings into the gitignored `input/` folder and run `uv run transcribe run`, or point directly at any file path on disk.
- **Pipe-friendly CLI (`clig.dev`):** Human status and progress go to `stderr`; `--output -` writes pure transcript/JSON output to `stdout`.

## Prerequisites

- **Python 3.12+** and **[`uv`](https://docs.astral.sh/uv/)**
- **`ffmpeg`** (includes `ffprobe`):
  - Ubuntu / Debian / Linux Mint: `sudo apt install ffmpeg`
  - macOS: `brew install ffmpeg`
- **Optional:** NVIDIA GPU with CUDA 12 drivers for fast GPU transcription (CPU works automatically as a fallback).

## Quickstart

```bash
git clone https://github.com/JustAnotherSoftwareDeveloper/interview-transcriber.git
cd interview-transcriber

# CPU install (Linux / macOS / Windows)
uv sync

# NVIDIA GPU install (Linux CUDA 12)
uv sync --extra cuda

# Optional: copy defaults template into a local .env
cp .env.example .env

# Verify ffmpeg, GPU, and model status
uv run transcribe doctor

# Download token-free diarization ONNX models from GitHub Releases into ./models/
uv run transcribe models fetch
```

## Usage

All commands work via `uv run transcribe ...` or `uv run interview-transcriber ...`.

### Transcribe a two-speaker interview

```bash
uv run transcribe run "/path/to/interview.mp3" --speakers 2 --normalize
```

Outputs are written to `output/<filename-stem>/`:
- `transcript.md` — formatted conversation script with a speaker summary table
- `transcript.txt` — timestamped plain text
- `transcript.json` — canonical transcript with word timestamps (used by `relabel`)

### Rename speakers after inspecting the quotes

`run` prints sample quotes for each detected speaker (`SPEAKER_00`, `SPEAKER_01`, ...). Once you know who is who, relabel every generated format instantly without re-running inference:

```bash
uv run transcribe relabel output/interview/transcript.json \
  --map SPEAKER_00="Interviewer" \
  --map SPEAKER_01="Guest"
```

You can also name speakers up front in order of first appearance:

```bash
uv run transcribe run interview.mp3 --speakers 2 --names "Interviewer,Guest"
```

Pass `--export-samples` during `run` to also write a short WAV clip per detected speaker into `output/<stem>/samples/`.

### Batch-process everything in `input/`

Drop one or more recordings into `input/` (gitignored) and run:

```bash
uv run transcribe run --speakers 2
```

Files with an existing `output/<stem>/transcript.json` are skipped automatically; pass `--force` to re-run them.

### Common recipes

```bash
# Generate every format (Markdown, plain text, SRT, WebVTT, JSON)
uv run transcribe run input/recording.m4a --speakers 2 --format all

# Improve spelling of proper nouns, family names, or domain terms
uv run transcribe run interview.mp3 --speakers 2 \
  --initial-prompt "Brooklyn, stickball, Flatbush"

# Single-speaker recording (skip diarization)
uv run transcribe run voice_memo.m4a --no-diarize

# Pipe pure JSON to jq
uv run transcribe run interview.mp3 --speakers 2 --format json --output - | jq '.turns[:3]'

# Fully offline run with a pre-downloaded local CTranslate2 Whisper directory
uv run transcribe run interview.mp3 --speakers 2 --model-dir /path/to/faster-whisper-large-v3

# Verbose diagnostic logs (stderr) and/or persistent debug log file
uv run transcribe -v run interview.mp3 --speakers 2
uv run transcribe --log-file run.log run interview.mp3 --speakers 2

# Quiet mode (suppress non-error progress output on stderr)
uv run transcribe -q run interview.mp3 --speakers 2
```

## Configuration

Settings follow strict four-tier precedence (highest to lowest):

1. **CLI flags** (e.g. `--model medium --device cpu`)
2. **Environment variables and `.env`** (`TRANSCRIBER_*` — see [`.env.example`](.env.example))
3. **User config file** (`$XDG_CONFIG_HOME/interview-transcriber/config.toml` or `~/.config/interview-transcriber/config.toml`)
4. **Built-in defaults** (`model=large-v3`, `device=auto`, `compute_type=auto`, `language=en`, `merge_gap_seconds=1.5`)

## Hardware & Accuracy Notes

- **8 GB VRAM GPUs (e.g. RTX 4060):** `large-v3` with `float16` fits comfortably in CTranslate2 (~3–4 GB VRAM) while `sherpa-onnx` diarization runs in parallel on CPU threads. If VRAM is tight, pass `--compute-type int8` or `--model medium`.
- **Known vs. unknown speaker counts:** Pass `--speakers N` whenever you know the participant count. When omitted, `sherpa-onnx` clusters automatically using `--threshold` (default `0.5`; lower values split into more speakers, higher values merge).
- **Privacy & Git safety:** `.gitignore` blocks `.env`, `input/*`, `output/*`, `models/*`, and common media/subtitle extensions (`*.mp3`, `*.wav`, `*.m4a`, `*.mp4`, `*.srt`, `*.vtt`) so personal recordings are never committed.

## Development

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest --cov
```

## License

MIT — see [LICENSE](LICENSE).
