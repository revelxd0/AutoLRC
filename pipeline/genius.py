"""Optional reference lyrics fetching from Genius with fuzzy search and HTML fallback."""

from __future__ import annotations

import logging
import os
import re
from difflib import SequenceMatcher
from typing import Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Patterns commonly injected into Genius scraped lyrics.
_SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_SECTION_MULTIPLIER_RE = re.compile(r"[xх×]\s*(\d{1,2})\s*\]$", re.IGNORECASE)

# Patterns for cleaning track/artist metadata before searching Genius.
_TRACK_NUM_RE = re.compile(r"^\s*\d{1,3}[\.\-\)\s]+\s*")
_BRACKET_NOISE_RE = re.compile(r"\s*[\(\[][^\)\]]*(?:prod\.?|feat\.?|ft\.?|remix|live|demo|bonus|version|edit)[^\)\]]*[\)\]]", re.IGNORECASE)
_FEAT_TAIL_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_PAREN_TRANSLIT_RE = re.compile(r"\s*\([^)]*\)\s*")

GENIUS_API_SEARCH_URL = "https://api.genius.com/search"
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
}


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
            current_repeat = max(1, min(20, int(m.group(1)))) if m else 1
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


def clean_search_term(text: Optional[str], strip_track_num: bool = False) -> str:
    """Normalize artist or track string for Genius API search."""
    s = (text or "").strip()
    if not s:
        return ""
    if strip_track_num:
        s = _TRACK_NUM_RE.sub("", s)
    s = _BRACKET_NOISE_RE.sub("", s)
    s = _FEAT_TAIL_RE.sub("", s)
    s = re.sub(r"\s*[\[\]]\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -–—")
    return s


def _normalize_for_match(text: str) -> str:
    """Lowercase and strip parenthetical transliterations (e.g. '(Tvoyi Koshmary)') and punctuation."""
    s = (text or "").lower().replace("ё", "е")
    s = _PAREN_TRANSLIT_RE.sub(" ", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _similarity(a: str, b: str) -> float:
    """Compute similarity score in [0, 1] handling substring matches and translit parens."""
    na = _normalize_for_match(a)
    nb = _normalize_for_match(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return 0.92
    return SequenceMatcher(None, na, nb).ratio()


def _api_search_hits(query: str, api_token: str) -> list[dict]:
    """Query Genius API /search endpoint and return list of song result dicts."""
    logger.info("Genius API /search query=%r", query)
    resp = requests.get(
        GENIUS_API_SEARCH_URL,
        params={"q": query},
        headers={"Authorization": f"Bearer {api_token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        logger.warning("Genius API /search returned HTTP %d for query=%r", resp.status_code, query)
        return []
    hits = resp.json().get("response", {}).get("hits", []) or []
    songs = [
        h.get("result", {})
        for h in hits
        if h.get("type") == "song" and h.get("result", {}).get("url")
    ]
    logger.info("Genius API /search returned %d song hits for query=%r", len(songs), query)
    return songs


def _pick_best_match(
    candidates: list[dict],
    target_artist: str,
    target_track: str,
    min_score: float = 0.55,
) -> Optional[dict]:
    """Select the best matching Genius song hit using fuzzy title & artist scoring."""
    best: Optional[dict] = None
    best_score = 0.0
    for item in candidates:
        cand_title = str(item.get("title") or "")
        cand_artist = str((item.get("primary_artist") or {}).get("name") or "")
        title_score = _similarity(target_track, cand_title)
        if target_artist:
            artist_score = _similarity(target_artist, cand_artist)
            score = 0.55 * title_score + 0.45 * artist_score
        else:
            score = title_score
        if score > best_score:
            best_score = score
            best = item
    if best is not None and best_score >= min_score:
        logger.info(
            "Genius best match (score=%.2f): %r — %r (%s)",
            best_score,
            (best.get("primary_artist") or {}).get("name"),
            best.get("title"),
            best.get("url"),
        )
        return best
    logger.info("Genius no candidate met min_score=%.2f (best_score=%.2f)", min_score, best_score)
    return None


def _scrape_genius_page(url: str) -> tuple[Optional[str], str]:
    """Directly scrape Genius lyrics page targeting [data-lyrics-container='true'].

    Returns ``(raw_lyrics_or_none, status_note)``.
    """
    try:
        logger.info("Scraping Genius page: %s", url)
        resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=20)
        if resp.status_code != 200:
            msg = f"HTTP {resp.status_code} while fetching {url}"
            logger.warning("Genius scrape failed: %s", msg)
            return None, msg

        soup = BeautifulSoup(resp.text, "html.parser")
        containers = soup.select('[data-lyrics-container="true"]')
        if not containers:
            logger.warning("Genius page returned no [data-lyrics-container='true'] elements: %s", url)
            return None, "empty lyrics container"

        parts: list[str] = []
        for container in containers:
            # Remove embedded header/contributor widgets inside the lyrics container if present.
            for widget in container.select('[data-exclude-from-selection="true"]'):
                widget.decompose()
            for br in container.find_all("br"):
                br.replace_with("\n")
            parts.append(container.get_text())

        raw_text = "\n".join(parts).strip()
        if not raw_text:
            return None, "empty text after parsing"
        logger.info("Genius direct scrape succeeded (%d chars).", len(raw_text))
        return raw_text, "ok"
    except Exception as exc:
        logger.warning("Genius direct scrape error for %s: %s", url, exc)
        return None, str(exc)


def fetch_genius_lyrics(
    artist: str,
    track: str,
    token: Optional[str] = None,
) -> tuple[bool, str]:
    """Fetch lyrics from Genius with cleaned multi-step fuzzy search and HTML scrape fallback.

    Returns ``(success, lyrics_or_error_message)``.
    """
    api_token = (token or os.getenv("GENIUS_API_TOKEN") or "").strip()
    if not api_token:
        return False, "GENIUS_API_TOKEN не задан. Укажите токен в .env или вставьте текст вручную."

    clean_track = clean_search_term(track, strip_track_num=True)
    clean_artist = clean_search_term(artist, strip_track_num=False)
    if not clean_track:
        return False, "Укажите название трека для поиска на Genius."

    logger.info(
        "Genius lookup start: raw=(%r, %r) -> clean=(%r, %r)",
        artist,
        track,
        clean_artist,
        clean_track,
    )

    try:
        # Step 1: Try lyricsgenius.search_song with cleaned artist & title.
        raw_lyrics: Optional[str] = None
        song_url: Optional[str] = None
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
            song = (
                genius.search_song(clean_track, clean_artist)
                if clean_artist
                else genius.search_song(clean_track)
            )
            if song is not None:
                song_url = getattr(song, "url", None)
                cand_lyrics = getattr(song, "lyrics", None)
                cand_artist = getattr(song, "artist", "") or ""
                cand_title = getattr(song, "title", "") or ""
                # Guard against lyricsgenius returning a completely unrelated song.
                if _similarity(clean_track, cand_title) >= 0.55 and (
                    not clean_artist or _similarity(clean_artist, cand_artist) >= 0.5
                ):
                    if cand_lyrics:
                        raw_lyrics = cand_lyrics
                        logger.info("Step 1 (lyricsgenius) matched: %r — %r", cand_artist, cand_title)
        except Exception as lg_exc:
            logger.warning("Step 1 (lyricsgenius) failed: %s", lg_exc)

        # Step 2: Direct Genius API /search with "artist title" + fuzzy match.
        if not raw_lyrics:
            match: Optional[dict] = None
            if clean_artist:
                combined_q = f"{clean_artist} {clean_track}"
                hits = _api_search_hits(combined_q, api_token)
                match = _pick_best_match(hits, clean_artist, clean_track)

            # Step 3: Fallback search by title only and score candidates by artist similarity.
            if match is None:
                hits = _api_search_hits(clean_track, api_token)
                match = _pick_best_match(hits, clean_artist, clean_track)

            if match is not None:
                song_url = str(match.get("url") or "")

        if not raw_lyrics and song_url:
            raw_lyrics, scrape_note = _scrape_genius_page(song_url)
            if not raw_lyrics:
                return False, f"Песня найдена на Genius ({song_url}), но текст не загрузился ({scrape_note})."

        if not raw_lyrics:
            return False, f"Текст для «{clean_artist} — {clean_track}» не найден на Genius."

        cleaned = clean_genius_text(raw_lyrics)
        if not cleaned:
            return False, "Genius вернул пустой текст после очистки."

        logger.info("Fetched %d lines from Genius for %s - %s", len(cleaned.splitlines()), clean_artist, clean_track)
        return True, cleaned
    except Exception as exc:
        logger.exception("Genius lookup failed")
        return False, f"Ошибка запроса к Genius: {exc}"
