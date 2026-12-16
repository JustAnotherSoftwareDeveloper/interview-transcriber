# Setup Guide

This guide walks you through installing `interview-transcriber`, authorizing the gated Pyannote speaker-diarization model on Hugging Face, verifying your environment, and running your first multi-speaker transcription.

> **Single-speaker only?** You can skip Step 3 (Hugging Face token) and run `uv run transcribe run path/to/audio.mp3 --no-diarize`.

---

## Step 1: Install System Prerequisites

You need **Python 3.12+**, **[`uv`](https://docs.astral.sh/uv/)**, and **`ffmpeg`** (which includes `ffprobe`):

```bash
# Ubuntu / Debian / Linux Mint
sudo apt update && sudo apt install -y ffmpeg

# macOS (Homebrew)
brew install ffmpeg
```

Install `uv` if you do not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

*(Optional GPU check)* If you have an NVIDIA GPU, verify your driver is active:

```bash
nvidia-smi
```

---

## Step 2: Clone and Sync Python Dependencies

```bash
git clone https://github.com/JustAnotherSoftwareDeveloper/interview-transcriber.git
cd interview-transcriber
uv sync
```

This installs `whisperx`, `torch`, `torchaudio`, `faster-whisper`, and `pyannote.audio` into the local `.venv/`. On Linux x86_64, PyTorch includes CUDA 12 libraries automatically; on CPU-only machines or macOS, it falls back cleanly to CPU.

Verify local binaries and GPU detection:

```bash
uv run transcribe doctor
```

---

## Step 3: Authorize Pyannote Diarization on Hugging Face

Speaker diarization uses **`pyannote/speaker-diarization-community-1`**, a free gated model hosted on Hugging Face. This is a one-time setup:

1. **Create or sign in to a free Hugging Face account:**
   <https://huggingface.co/join>
2. **Accept the model terms** (only this single repository is required):
   <https://huggingface.co/pyannote/speaker-diarization-community-1>
   Click **Agree and access repository** while logged in.
3. **Create a Read access token:**
   <https://huggingface.co/settings/tokens>
   - Click **+ Create new token**
   - Choose **Read** token type (or fine-grained with *Read access to contents of all public gated repos you can access*)
   - Name it something clear (e.g., `interview-transcriber`) and copy the `hf_...` value.
4. **Create your local `.env` file** (gitignored — never committed):

```bash
cp .env.example .env
```

Open `.env` and set your token (and optionally pick a GPU preset — `.env` is read automatically on every run, while in-code fallbacks are conservatively sized for 2 GiB VRAM):

```dotenv
HF_TOKEN=hf_your_read_token_here

# 2 GiB GPU or CPU (default):
TRANSCRIBER_MODEL=small
TRANSCRIBER_COMPUTE_TYPE=int8
TRANSCRIBER_BATCH_SIZE=4

# 6-8 GiB GPU (e.g. RTX 4060 desktop):
# TRANSCRIBER_MODEL=large-v3
# TRANSCRIBER_COMPUTE_TYPE=int8_float16
# TRANSCRIBER_BATCH_SIZE=8

# 12+ GiB GPU:
# TRANSCRIBER_MODEL=large-v3
# TRANSCRIBER_COMPUTE_TYPE=float16
# TRANSCRIBER_BATCH_SIZE=16
```

*(Tip: you can also pass `HF_TOKEN` via your shell environment instead of `.env`.)*

---

## Step 4: Verify Everything with `doctor --verify-hf`

Run the built-in preflight check to confirm `ffmpeg`, PyTorch/CUDA, and live Hugging Face gated-model authorization (no large weights are downloaded during this check):

```bash
uv run transcribe doctor --verify-hf
```

Expected output:

```text
interview-transcriber diagnostics
  ffmpeg:         /usr/bin/ffmpeg
  ffprobe:        /usr/bin/ffprobe
  whisperx:       3.8.x
  torch:          2.8.x
  CUDA GPUs:      1 (NVIDIA GeForce ...)
  diarize model:  pyannote/speaker-diarization-community-1
  HF_TOKEN:       SET
  HF gated check: AUTHORIZED
```

If `HF gated check` reports `DENIED`:
- Double-check that you clicked **Agree** on <https://huggingface.co/pyannote/speaker-diarization-community-1> with the same account that created your token.
- If you used a Fine-grained token, ensure **"Read access to contents of all public gated repos you can access"** is enabled (or switch to a standard **Read** token).

---

## Step 5: Transcribe an Interview & Export Speaker Samples

Run transcription on any audio or video file (`.mp3`, `.wav`, `.m4a`, `.flac`, `.mp4`, `.mkv`, etc.). On the first run, WhisperX automatically downloads and caches the Whisper, `wav2vec2` alignment, and Pyannote weights into your local Hugging Face / PyTorch cache.

```bash
uv run transcribe run "/path/to/interview.mp3" \
  --speakers 2 \
  --normalize \
  --export-samples
```

Helpful flags:
- `--speakers N` — exact number of speakers (best accuracy when known; omit or use `--min-speakers` / `--max-speakers` if unsure)
- `--normalize` — EBU R128 loudness normalization via `ffmpeg` (great for quiet or uneven room mics)
- `--export-samples` — writes a short 6-second WAV sample clip per detected speaker into `output/<stem>/samples/`
- `--batch-size 4` — reduce batch size (default `4` in code; `8` works well on 6–8 GiB GPUs with `int8_float16`) if GPU VRAM is tight
- `-v` — print stage timing and diagnostic logs to `stderr`

Outputs are written to `output/<stem>/`:
- `transcript.md` — formatted conversation script with a speaker summary table
- `transcript.txt` — timestamped plain text
- `transcript.json` — canonical transcript with aligned word timestamps (used by `relabel`)
- `samples/SPEAKER_00_sample.wav`, `SPEAKER_01_sample.wav`, ... *(when `--export-samples` is set)*

---

## Step 6: Identify & Relabel Speakers (Instant, No Re-Run)

Check the sample quotes printed at the end of `run` (and listen to `output/<stem>/samples/*.wav` if needed), then rename the speaker IDs across all generated files in milliseconds:

```bash
uv run transcribe relabel output/interview/transcript.json \
  --map SPEAKER_00="Interviewer" \
  --map SPEAKER_01="Guest"
```

---

## Troubleshooting

- **CUDA out of memory (OOM):** Remember desktop compositors use ~1–2 GiB of VRAM. Use `int8_float16` + `--batch-size 8` on 8 GB GPUs, or fall back to the 2 GiB preset (`--model small --compute-type int8 --batch-size 4`):
  ```bash
  uv run transcribe run interview.mp3 --speakers 2 --compute-type int8_float16 --batch-size 8
  ```
- **Force CPU execution:**
  ```bash
  uv run transcribe run interview.mp3 --speakers 2 --device cpu --compute-type int8
  ```
- **Re-run over an existing output:** By default, files with an existing `output/<stem>/transcript.json` are skipped. Pass `--force` to overwrite.
- **Debugging a run:** Pass `-v` (or `-vv` for WhisperX/Pyannote internal logs) or `--log-file debug.log`.
