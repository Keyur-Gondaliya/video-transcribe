# Video Transcriber

Transcribe a YouTube video (or any `yt-dlp`-supported URL) to a text file.
Runs fully locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no API key.

## How it works
1. `yt-dlp` downloads the best audio track and extracts it to mp3 (via `ffmpeg`).
2. `faster-whisper` transcribes the audio locally.
3. Outputs are written to `./output/`:
   - `<title>.txt` — clean transcript
   - `<title>.timestamped.txt` — transcript with `[start --> end]` timestamps
   - `<title>.srt` — subtitles (with `--srt`)

## Setup (one time)
Install the system tools, then create an isolated Python environment:
```bash
# 1. System tools (download + audio extraction)
brew install ffmpeg yt-dlp

# 2. Python deps in a virtualenv (keeps this project isolated)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> **Why a virtualenv?** It pins one Python interpreter together with its packages,
> so the script always finds `faster-whisper`. Run the script with `.venv/bin/python`
> (not bare `python3`).

## Usage
```bash
.venv/bin/python transcribe.py "https://www.youtube.com/watch?v=sVcwVQRHIc8"
```

Options:
```bash
.venv/bin/python transcribe.py <url> --model small --language en --srt
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `small` | `tiny` / `base` / `small` / `medium` / `large-v3` — bigger = more accurate, slower |
| `--language` | auto | Force a language code, e.g. `en` |
| `--srt` | off | Also write an `.srt` subtitle file |
| `--outdir` | `./output` | Output directory |

The first run with a given model downloads its weights (cached afterward).

## Performance notes
- Runs on CPU (no GPU required) using int8 quantization.
- Speed scales with audio length and model size. Example: a 2.5-hour video with the
  `small` model takes roughly ~25 min on an Apple Silicon CPU.
- For short clips, transcription is near-instant. Use `--model medium` for higher
  accuracy at the cost of speed.
