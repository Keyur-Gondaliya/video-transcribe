#!/usr/bin/env python3
"""
Video Transcriber
=================
Download the audio from a YouTube (or any yt-dlp supported) URL and transcribe
it to text using faster-whisper, fully local. No API key required.

Outputs (next to the script, in ./output/):
  - <title>.txt        -> clean, paragraph-style transcript
  - <title>.timestamped.txt -> transcript with [start --> end] timestamps
  - <title>.srt        -> subtitle file (optional, --srt)

Usage:
  python3 transcribe.py "https://www.youtube.com/watch?v=sVcwVQRHIc8"
  python3 transcribe.py <url> --model small --language en --srt
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from datetime import timedelta


def log(msg: str) -> None:
    print(f"[transcribe] {msg}", flush=True)


def check_dependency(cmd: str, install_hint: str) -> None:
    from shutil import which
    if which(cmd) is None:
        sys.exit(f"ERROR: '{cmd}' not found on PATH. Install it with:\n  {install_hint}")


def download_audio(url: str, workdir: str) -> tuple[str, str]:
    """Download bestaudio as an m4a file. Returns (audio_path, title)."""
    check_dependency("yt-dlp", "brew install yt-dlp")

    # Get the video title for a friendly output filename.
    title = subprocess.run(
        ["yt-dlp", "--no-playlist", "--print", "title", url],
        capture_output=True, text=True,
    ).stdout.strip() or "transcript"

    out_template = os.path.join(workdir, "audio.%(ext)s")
    log(f"Downloading audio for: {title}")
    result = subprocess.run(
        [
            "yt-dlp",
            "--no-playlist",
            "-f", "bestaudio/best",
            "-x", "--audio-format", "mp3",   # extract to mp3 (needs ffmpeg)
            "--audio-quality", "0",
            "-o", out_template,
            url,
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        sys.exit(f"yt-dlp failed:\n{result.stderr}")

    audio_path = os.path.join(workdir, "audio.mp3")
    if not os.path.exists(audio_path):
        # fall back to whatever extension landed in workdir
        files = [f for f in os.listdir(workdir) if f.startswith("audio.")]
        if not files:
            sys.exit("Audio download produced no file.")
        audio_path = os.path.join(workdir, files[0])

    return audio_path, title


def slugify(name: str) -> str:
    name = re.sub(r"[^\w\s-]", "", name).strip()
    name = re.sub(r"[\s]+", "_", name)
    return name[:120] or "transcript"


def fmt_ts(seconds: float) -> str:
    td = timedelta(seconds=round(seconds, 3))
    total = td.total_seconds()
    h = int(total // 3600)
    m = int((total % 3600) // 60)
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def fmt_srt_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe(audio_path: str, model_size: str, language: str | None):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper not installed. Run: pip3 install --user faster-whisper")

    log(f"Loading model '{model_size}' (first run downloads it)...")
    # int8 keeps it light + fast on CPU; works fine on Apple Silicon.
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    log("Transcribing... (this scales with audio length)")
    segments, info = model.transcribe(
        audio_path,
        language=language,
        vad_filter=True,                 # skip silence -> cleaner output
        beam_size=5,
        word_timestamps=False,
    )
    log(f"Detected language: {info.language} (p={info.language_probability:.2f}), "
        f"duration: {fmt_ts(info.duration)}")
    return list(segments), info


def write_outputs(segments, title: str, outdir: str, want_srt: bool) -> None:
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, slugify(title))

    # 1) Clean transcript
    plain_path = base + ".txt"
    with open(plain_path, "w", encoding="utf-8") as f:
        f.write(title + "\n" + "=" * len(title) + "\n\n")
        f.write(" ".join(seg.text.strip() for seg in segments).strip() + "\n")
    log(f"Wrote {plain_path}")

    # 2) Timestamped transcript
    ts_path = base + ".timestamped.txt"
    with open(ts_path, "w", encoding="utf-8") as f:
        f.write(title + "\n" + "=" * len(title) + "\n\n")
        for seg in segments:
            f.write(f"[{fmt_ts(seg.start)} --> {fmt_ts(seg.end)}] {seg.text.strip()}\n")
    log(f"Wrote {ts_path}")

    # 3) SRT subtitles
    if want_srt:
        srt_path = base + ".srt"
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                f.write(f"{i}\n{fmt_srt_ts(seg.start)} --> {fmt_srt_ts(seg.end)}\n"
                        f"{seg.text.strip()}\n\n")
        log(f"Wrote {srt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a YouTube video to text.")
    parser.add_argument("url", help="YouTube (or yt-dlp supported) video URL")
    parser.add_argument("--model", default="small",
                        help="whisper model: tiny|base|small|medium|large-v3 (default: small)")
    parser.add_argument("--language", default=None,
                        help="force language code (e.g. en). Default: auto-detect")
    parser.add_argument("--srt", action="store_true", help="also write an .srt subtitle file")
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as workdir:
        audio_path, title = download_audio(args.url, workdir)
        segments, _ = transcribe(audio_path, args.model, args.language)
        write_outputs(segments, title, args.outdir, args.srt)

    log("Done.")


if __name__ == "__main__":
    main()
