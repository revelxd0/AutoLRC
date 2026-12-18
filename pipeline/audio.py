"""Audio ingestion, metadata extraction, WAV conversion, and temp cleanup."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mutagen import File as MutagenFile

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = PROJECT_ROOT / "temp"

SUPPORTED_EXTENSIONS = {".mp3", ".flac", ".wav", ".m4a", ".ogg"}


@dataclass
class AudioMetadata:
    """Extracted metadata for an uploaded audio file."""

    track_name: str = ""
    artist_name: str = ""
    album_name: str = ""
    duration: int = 0  # Rounded integer seconds


def ensure_temp_dir() -> Path:
    """Ensure the local temp/ directory exists and return its Path."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    return TEMP_DIR


def cleanup_temp_dir() -> None:
    """Remove all temporary files inside temp/ without deleting the directory itself."""
    if not TEMP_DIR.exists():
        return
    for entry in TEMP_DIR.iterdir():
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove temp entry %s: %s", entry, exc)
    logger.info("Temporary directory cleaned: %s", TEMP_DIR)


def _first_tag_value(tags: object, keys: list[str]) -> str:
    """Extract the first non-empty string tag matching any candidate key."""
    if not tags:
        return ""
    for key in keys:
        try:
            val = tags.get(key)  # type: ignore[union-attr]
        except Exception:
            val = None
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            text = str(val[0]).strip() if val else ""
        else:
            # Mutagen ID3 frames expose .text list
            frame_text = getattr(val, "text", None)
            if frame_text is not None:
                text = str(frame_text[0]).strip() if frame_text else ""
            else:
                text = str(val).strip()
        if text:
            return text
    return ""


def _ffprobe_duration(file_path: str) -> Optional[float]:
    """Fallback duration lookup using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception as exc:
        logger.warning("ffprobe duration lookup failed for %s: %s", file_path, exc)
    return None


def _parse_filename_fallback(file_path: str) -> tuple[str, str]:
    """Infer (artist, track) from 'Artist - Track.ext' filename when tags are missing."""
    stem = Path(file_path).stem.strip()
    for sep in (" - ", " – ", " — "):
        if sep in stem:
            artist, track = stem.split(sep, 1)
            return artist.strip(), track.strip()
    return "", stem


def extract_metadata(file_path: str) -> AudioMetadata:
    """Extract trackName, artistName, albumName, and rounded duration from audio file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    meta = AudioMetadata()
    duration_float: Optional[float] = None

    try:
        audio = MutagenFile(str(path), easy=True)
        if audio is None:
            audio = MutagenFile(str(path))
        if audio is not None:
            if getattr(audio, "info", None) and getattr(audio.info, "length", None):
                duration_float = float(audio.info.length)
            tags = getattr(audio, "tags", None)
            if tags:
                meta.track_name = _first_tag_value(
                    tags, ["title", "TIT2", "\xa9nam", "TITLE"]
                )
                meta.artist_name = _first_tag_value(
                    tags, ["artist", "TPE1", "albumartist", "\xa9ART", "ARTIST"]
                )
                meta.album_name = _first_tag_value(
                    tags, ["album", "TALB", "\xa9alb", "ALBUM"]
                )
    except Exception as exc:
        logger.warning("mutagen failed to read tags from %s: %s", path.name, exc)

    if duration_float is None or duration_float <= 0:
        duration_float = _ffprobe_duration(str(path))

    if duration_float and duration_float > 0:
        meta.duration = int(round(duration_float))

    if not meta.track_name:
        fallback_artist, fallback_track = _parse_filename_fallback(str(path))
        meta.track_name = fallback_track
        if not meta.artist_name and fallback_artist:
            meta.artist_name = fallback_artist

    logger.info(
        "Extracted metadata: artist=%r, track=%r, album=%r, duration=%ds",
        meta.artist_name,
        meta.track_name,
        meta.album_name,
        meta.duration,
    )
    return meta


def convert_to_wav(
    input_path: str,
    output_path: Optional[str] = None,
    sample_rate: int = 44100,
    channels: int = 2,
) -> str:
    """Convert any supported audio file to a clean PCM WAV via FFmpeg."""
    ensure_temp_dir()
    if output_path is None:
        stem = Path(input_path).stem
        output_path = str(TEMP_DIR / f"{stem}_input.wav")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        output_path,
    ]
    logger.info("Converting audio to WAV: %s -> %s", input_path, output_path)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed: {result.stderr.strip()}")
    if not os.path.exists(output_path):
        raise RuntimeError("FFmpeg reported success but output WAV was not created.")
    return output_path
