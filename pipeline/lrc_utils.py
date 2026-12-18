"""LRC and Enhanced LRC formatting, validation, cleaning, and plain-lyrics extraction."""

from __future__ import annotations

import re

# Matches [mm:ss.xx] or [mm:ss.xxx] or [mm:ss]
LINE_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")
# Matches <mm:ss.xx> or <mm:ss.xxx> or <mm:ss>
WORD_TAG_RE = re.compile(r"<(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?>")
# Matches Genius / metadata section tags like [Припев], [Куплет 1], [Verse 2], [Chorus]
NON_TIME_BRACKET_RE = re.compile(r"\[(?!\d{1,3}:\d{2}(?:\.\d{1,3})?\])[^\]]*\]")
# Matches code fences from LLM responses
CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)
# Matches common Genius noise lines
GENIUS_NOISE_RE = re.compile(
    r"(you might also like|текст песни|lyrics\s*$|embed$)",
    re.IGNORECASE,
)


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``mm:ss.xx`` (centiseconds)."""
    safe_seconds = max(0.0, float(seconds))
    total_cs = int(round(safe_seconds * 100))
    minutes = total_cs // 6000
    secs = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{minutes:02d}:{secs:02d}.{cs:02d}"


def parse_timestamp(minutes: str, seconds: str, frac: str | None) -> float:
    """Parse regex timestamp groups into float seconds."""
    m = int(minutes)
    s = int(seconds)
    if frac is None:
        return m * 60.0 + s
    if len(frac) == 1:
        ms = int(frac) * 100
    elif len(frac) == 2:
        ms = int(frac) * 10
    else:
        ms = int(frac[:3])
    return m * 60.0 + s + ms / 1000.0


def strip_markdown_fences(text: str) -> str:
    """Remove wrapping markdown code fences if the LLM added them."""
    if not text:
        return ""
    return CODE_FENCE_RE.sub("", text).strip()


def clean_and_validate_lrc(raw_lrc: str, enhanced: bool = True) -> str:
    """Validate and normalize LRC or Enhanced LRC output.

    Guarantees:
    - No blank lines, markdown fences, or Genius section headers ([Припев], etc.).
    - Standardized ``[mm:ss.xx]`` line timestamps and ``<mm:ss.xx>`` word timestamps.
    - Monotonically non-decreasing line timestamps and word timestamps within each line.
    - Single spaces only; no dangling or malformed angle/square brackets.
    """
    text = strip_markdown_fences(raw_lrc)
    if not text:
        return ""

    cleaned_lines: list[tuple[float, str]] = []
    last_line_ts = 0.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Must start with a valid line timestamp [mm:ss.xx]
        line_match = LINE_TAG_RE.match(line)
        if not line_match:
            continue

        line_ts = parse_timestamp(line_match.group(1), line_match.group(2), line_match.group(3))
        if line_ts < last_line_ts:
            line_ts = last_line_ts
        last_line_ts = line_ts

        body = line[line_match.end():].strip()
        if not body:
            # Preserve standard empty timestamped break lines ([mm:ss.xx]).
            cleaned_lines.append((line_ts, f"[{format_timestamp(line_ts)}]"))
            continue

        # Strip non-timestamp bracketed junk like [Припев], [Куплет 1]
        body = NON_TIME_BRACKET_RE.sub("", body).strip()
        # Collapse extra spaces
        body = re.sub(r"\s{2,}", " ", body)
        if not body:
            continue

        # Filter obvious Genius noise lines (after checking plain content)
        plain_check = WORD_TAG_RE.sub("", body).strip()
        if not plain_check or GENIUS_NOISE_RE.search(plain_check):
            continue

        if enhanced:
            # Rebuild normalized <mm:ss.xx>word tokens
            word_matches = list(WORD_TAG_RE.finditer(body))
            if word_matches:
                tokens: list[str] = []
                last_word_ts = line_ts
                for idx, wm in enumerate(word_matches):
                    w_ts = parse_timestamp(wm.group(1), wm.group(2), wm.group(3))
                    if w_ts < last_word_ts:
                        w_ts = last_word_ts
                    last_word_ts = w_ts

                    start_pos = wm.end()
                    end_pos = word_matches[idx + 1].start() if idx + 1 < len(word_matches) else len(body)
                    word_text = body[start_pos:end_pos].strip()
                    # Remove any stray malformed brackets in the word text
                    word_text = re.sub(r"[<>]", "", word_text).strip()
                    word_text = re.sub(r"\s{2,}", " ", word_text)
                    if word_text:
                        tokens.append(f"<{format_timestamp(w_ts)}>{word_text}")
                if not tokens:
                    continue
                # Ensure line timestamp matches first word timestamp
                first_wm = WORD_TAG_RE.match(tokens[0])
                if first_wm:
                    line_ts = parse_timestamp(first_wm.group(1), first_wm.group(2), first_wm.group(3))
                    if cleaned_lines and line_ts < cleaned_lines[-1][0]:
                        line_ts = cleaned_lines[-1][0]
                    last_line_ts = line_ts
                final_body = " ".join(tokens)
            else:
                # No word tags present; keep line timestamp with clean text
                clean_text = re.sub(r"[<>]", "", body).strip()
                clean_text = re.sub(r"\s{2,}", " ", clean_text)
                if not clean_text:
                    continue
                final_body = clean_text
        else:
            # Standard LRC: strip any <mm:ss.xx> word tags
            clean_text = WORD_TAG_RE.sub("", body)
            clean_text = re.sub(r"[<>]", "", clean_text)
            clean_text = re.sub(r"\s{2,}", " ", clean_text).strip()
            if not clean_text:
                continue
            final_body = clean_text

        cleaned_lines.append((line_ts, f"[{format_timestamp(line_ts)}] {final_body}"))

    # Ensure strictly non-decreasing ordering in final output
    cleaned_lines.sort(key=lambda item: item[0])
    return "\n".join(line for _, line in cleaned_lines)


def lrc_to_plain_lyrics(lrc_text: str) -> str:
    """Strip all ``[mm:ss.xx]`` and ``<mm:ss.xx>`` tags to produce clean plain lyrics."""
    if not lrc_text:
        return ""
    plain_lines: list[str] = []
    for raw_line in lrc_text.splitlines():
        line = LINE_TAG_RE.sub("", raw_line)
        line = WORD_TAG_RE.sub("", line)
        line = NON_TIME_BRACKET_RE.sub("", line)
        line = re.sub(r"\s{2,}", " ", line).strip()
        if line and line != "♪":
            plain_lines.append(line)
    return "\n".join(plain_lines)
