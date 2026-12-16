# interview-transcriber

Local CLI powered by **[WhisperX](https://github.com/m-bain/whisperX)** for transcribing, phoneme-aligning, and diarizing multi-speaker interviews on Linux, macOS, and Windows.

`interview-transcriber` wraps WhisperX's full ML pipeline (**batched `faster-whisper` ASR** + **VAD pre-chunking** + **`wav2vec2` forced word alignment** + **`pyannote/speaker-diarization-community-1`**) in a clean interview-focused workflow with FFmpeg normalization, speaker sample clip extraction, instant post-run relabeling, and multi-format rendering.

> **First time here?** Follow the step-by-step walkthrough in **[SETUP.md](SETUP.md)** (includes Hugging Face token setup for Pyannote diarization).

## Why Use This

- **Takes any audio or video format:** Decodes `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mkv`, and more via `ffmpeg`, with optional EBU R128 loudness normalization (`--normalize`).
- **Phoneme-aligned, neural-diarized dialogue:** Uses `wav2vec2` forced alignment and Pyannote neural diarization with single-word island smoothing and clean compound/punctuation joining to produce readable conversation turns (`.md`, `.txt`, `.srt`, `.vtt`, and canonical `.json`).
- **Two-step speaker naming without re-running GPU inference:** Prints representative timestamped quotes per speaker (and optional 6-second WAV samples via `--export-samples`), then lets you run `relabel` to rename `SPEAKER_00` / `SPEAKER_01` across every output format in milliseconds.
- **Low-VRAM & desktop GPU friendly:** In-code fallback defaults (`small`, `int8`, `batch_size=4`) fit within **2 GiB VRAM** out of the box, `.env` is loaded automatically for per-machine tuning (e.g. `large-v3` + `int8_float16` + `batch_size=8` on 8 GB GPUs), and GPU memory is freed between ASR, alignment, and diarization stages.
- **Drop-in `input/` -> `output/` workflow:** Drop recordings into the gitignored `input/` folder and run `uv run transcribe run`, or point directly at any file path on disk.
- **Pipe-friendly CLI (`clig.dev`):** Human status, progress, and logs go strictly to `stderr`; `--output -` writes pure transcript/JSON output to `stdout`.

## Prerequisites

- **Python 3.12+** and **[`uv`](https://docs.astral.sh/uv/)**
- **`ffmpeg`** (includes `ffprobe`): `sudo apt install ffmpeg` (Ubuntu/Debian) or `brew install ffmpeg` (macOS)
- **Free Hugging Face account + Read token** for gated Pyannote diarization (not required for single-speaker `--no-diarize` runs) — see [SETUP.md](SETUP.md)
- **Optional:** NVIDIA GPU with CUDA 12 drivers for fast batched GPU inference (CPU works automatically as a fallback)

## Quickstart

See [SETUP.md](SETUP.md) for the full guided setup. Short version:

```bash
git clone https://github.com/JustAnotherSoftwareDeveloper/interview-transcriber.git
cd interview-transcriber
uv sync

# Accept license at https://huggingface.co/pyannote/speaker-diarization-community-1
# Copy .env.example -> .env and set HF_TOKEN=hf_...
cp .env.example .env

# Verify ffmpeg, GPU, and live Hugging Face gated-repo access
uv run transcribe doctor --verify-hf
```

## Usage

All commands work via `uv run transcribe ...` or `uv run interview-transcriber ...`.

### Transcribe a multi-speaker interview

```bash
uv run transcribe run "/path/to/interview.mp3" --speakers 2 --normalize --export-samples
```

Outputs are written to `output/<filename-stem>/`:
- `transcript.md` — formatted conversation script with a speaker summary table
- `transcript.txt` — timestamped plain text
- `transcript.json` — canonical transcript with aligned word timestamps (used by `relabel`)
- `samples/SPEAKER_00_sample.wav`, ... *(when `--export-samples` is passed)*

### Rename speakers after inspecting quotes / samples

Once you know who is who, relabel every generated format instantly without re-running inference:

```bash
uv run transcribe relabel output/interview/transcript.json \
  --map SPEAKER_00="Interviewer" \
  --map SPEAKER_01="Guest"
```

You can also name speakers up front in order of first appearance:

```bash
uv run transcribe run interview.mp3 --speakers 2 --names "Interviewer,Guest"
```

### Batch-process everything in `input/`

Drop one or more recordings into `input/` (gitignored) and run:

```bash
uv run transcribe run --speakers 2
```

Files with an existing `output/<stem>/transcript.json` are skipped automatically; pass `--force` to re-run them.

### Common recipes

```bash
# Speaker count range when exact count is uncertain
uv run transcribe run interview.mp3 --min-speakers 2 --max-speakers 4

# Generate every format (Markdown, plain text, SRT, WebVTT, JSON)
uv run transcribe run input/recording.m4a --speakers 2 --format all

# Improve spelling of proper nouns, family names, or domain terms
uv run transcribe run interview.mp3 --speakers 2 \
  --initial-prompt "Brooklyn, stickball, Flatbush"

# Single-speaker recording (skip diarization; no HF_TOKEN needed)
uv run transcribe run voice_memo.m4a --no-diarize

# Pipe pure JSON to jq
uv run transcribe run interview.mp3 --speakers 2 --format json --output - | jq '.turns[:3]'

# Verbose diagnostic logs (stderr) and/or persistent debug log file
uv run transcribe -v run interview.mp3 --speakers 2
uv run transcribe --log-file run.log run interview.mp3 --speakers 2

# Quiet mode (suppress non-error progress output on stderr)
uv run transcribe -q run interview.mp3 --speakers 2
```

## Configuration

Settings are read from `.env` by default and follow strict four-tier precedence (highest to lowest):

1. **CLI flags** (e.g. `--model large-v3 --compute-type int8_float16 --batch-size 8`)
2. **Environment variables and `.env`** (`HF_TOKEN` and `TRANSCRIBER_*` — see [`.env.example`](.env.example) for 2 GiB, 6–8 GiB, and 12+ GiB GPU presets)
3. **User config file** (`$XDG_CONFIG_HOME/interview-transcriber/config.toml` or `~/.config/interview-transcriber/config.toml`)
4. **Built-in 2 GiB VRAM fallbacks** (`model=small`, `device=auto`, `compute_type=int8`, `batch_size=4`, `language=en`, `align=true`, `merge_gap_seconds=1.5`)

## Privacy & Git Safety

`.gitignore` blocks `.env`, `input/*`, `output/*`, `models/*`, and common media/subtitle extensions (`*.mp3`, `*.wav`, `*.m4a`, `*.mp4`, `*.srt`, `*.vtt`) so personal recordings, transcripts, and your `HF_TOKEN` are never committed.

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
