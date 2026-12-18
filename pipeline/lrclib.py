"""lrclib.net Proof-of-Work challenge solver and lyrics publisher."""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

LRCLIB_USER_AGENT = "AutoLRCStudio/1.0"
CHALLENGE_URL = "https://lrclib.net/api/request-challenge"
PUBLISH_URL = "https://lrclib.net/api/publish"


def solve_pow(prefix: str, target_hex: str, max_nonce: Optional[int] = None) -> int:
    """Find the lowest integer nonce such that SHA-256(f'{prefix}{nonce}') < target."""
    target = bytes.fromhex(target_hex)
    nonce = 0
    prefix_bytes = prefix.encode("utf-8")

    while True:
        digest = hashlib.sha256(prefix_bytes + str(nonce).encode("ascii")).digest()
        if digest < target:
            return nonce
        nonce += 1
        if max_nonce is not None and nonce > max_nonce:
            raise RuntimeError(f"PoW solver exceeded max_nonce={max_nonce}")


def publish_to_lrclib(
    track_name: str,
    artist_name: str,
    album_name: str,
    duration: int,
    plain_lyrics: str,
    synced_lyrics: str,
) -> tuple[int, str]:
    """Solve LRCLIB Proof-of-Work and publish lyrics.

    Returns ``(http_status_code, response_text)``. HTTP 201 indicates success.
    """
    headers = {"User-Agent": LRCLIB_USER_AGENT}

    logger.info("Requesting LRCLIB PoW challenge...")
    challenge_resp = requests.post(CHALLENGE_URL, headers=headers, timeout=30)
    challenge_resp.raise_for_status()
    challenge = challenge_resp.json()

    prefix = str(challenge["prefix"])
    target_hex = str(challenge["target"])

    logger.info("Solving LRCLIB PoW challenge (prefix=%s)...", prefix[:12])
    nonce = solve_pow(prefix, target_hex)
    logger.info("PoW solved with nonce=%d", nonce)

    headers["X-Publish-Token"] = f"{prefix}:{nonce}"
    payload = {
        "trackName": (track_name or "").strip(),
        "artistName": (artist_name or "").strip(),
        "albumName": (album_name or "").strip(),
        "duration": int(duration),
        "plainLyrics": plain_lyrics or "",
        "syncedLyrics": synced_lyrics or "",
    }

    logger.info(
        "Publishing to lrclib.net: artist=%r, track=%r, duration=%ds",
        payload["artistName"],
        payload["trackName"],
        payload["duration"],
    )
    resp = requests.post(PUBLISH_URL, json=payload, headers=headers, timeout=30)
    body = resp.text.strip() or ("OK (Created)" if resp.status_code == 201 else "(пустой ответ)")
    logger.info("LRCLIB publish response: HTTP %d — %s", resp.status_code, body)
    return resp.status_code, body
