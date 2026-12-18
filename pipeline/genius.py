"""Optional reference lyrics fetching from Genius via lyricsgenius."""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Patterns commonly injected into Genius scraped lyrics.
_GENIUS_HEADER_RE = re.compile(r"^.*?Lyrics\s*", re.IGNORECASE)
_GENIUS_FOOTER_RE = re.compile(r"(\d*\s*Embed|You might also like.*|See .*? Live.*)$", re.IGNORECASE | re.DOTALL)
_SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_SECTION_MULTIPLIER_RE = re.compile(r"[xх×]\s*(\d{1,2})\s*\]$", re.IGNORECASE)


def _expand_section_blocks(lines: list[str]) -> list[str]:
    """Expand section headers with multipliers like [Припев х3] or [Chorus x2]."""
    expanded: list[str] = []
    current_lines: list[str] = []
    current_repeat = 1

    def _flush() -> None:
        if current_lines:
            for _ in range(current_repeat):
                expanded.extend(current_lines)

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _SECTION_HEADER_RE.match(stripped):
            _flush()
            current_lines = []
            m = _SECTION_MULTIPLIER_RE.search(stripped)
            if m:
                current_repeat = max(1, min(20, int(m.group(1))))
            else:
                current_repeat = 1
            continue
        current_lines.append(stripped)

    _flush()
    return expanded


def clean_genius_text(raw: str) -> str:
    """Strip common Genius UI artifacts and section headers from fetched lyrics."""
    if not raw:
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Remove first line if it looks like "<Song> Lyrics".
    lines = text.split("\n")
    if lines and re.search(r"Lyrics\s*$", lines[0], re.IGNORECASE):
        lines = lines[1:]

    # Expand multiplied section headers (e.g. [Припев х3]) before stripping tags.
    lines = _expand_section_blocks(lines)

    cleaned_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _SECTION_HEADER_RE.match(stripped):
            continue
        if re.search(r"you might also like", stripped, re.IGNORECASE):
            continue
        if re.search(r"^\d*\s*contributors?$", stripped, re.IGNORECASE):
            continue
        stripped = re.sub(r"\d+\s*Embed$", "", stripped, flags=re.IGNORECASE).strip()
        if stripped:
            cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)


def fetch_genius_lyrics(
    artist: str,
    track: str,
    token: Optional[str] = None,
) -> tuple[bool, str]:
    """Fetch lyrics from Genius API using GENIUS_API_TOKEN.

    Returns ``(success, lyrics_or_error_message)``.
    """
    api_token = (token or os.getenv("GENIUS_API_TOKEN") or "").strip()
    if not api_token:
        return False, "GENIUS_API_TOKEN не задан. Укажите токен в .env или вставьте текст вручную."

    track = (track or "").strip()
    artist = (artist or "").strip()
    if not track:
        return False, "Укажите название трека для поиска на Genius."

    try:
        import lyricsgenius

        genius = lyricsgenius.Genius(
            api_token,
            timeout=15,
            retries=2,
            remove_section_headers=True,
            skip_non_songs=True,
            excluded_terms=["(Remix)", "(Live)"],
        )
        song = genius.search_song(track, artist) if artist else genius.search_song(track)
        if not song or not getattr(song, "lyrics", None):
            return False, f"Текст для «{artist} — {track}» не найден на Genius."

        cleaned = clean_genius_text(song.lyrics)
        if not cleaned:
            return False, "Genius вернул пустой текст после очистки."

        logger.info("Fetched %d lines from Genius for %s - %s", len(cleaned.splitlines()), artist, track)
        return True, cleaned
    except Exception as exc:
        logger.exception("Genius lookup failed")
        return False, f"Ошибка запроса к Genius: {exc}"
