"""Gemini API verification and LRC assembly with automatic model fallback."""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

from google import genai

from pipeline.lrc_utils import LINE_TAG_RE, clean_and_validate_lrc, parse_timestamp

logger = logging.getLogger(__name__)

# Exact fallback model order required by project rules.
FALLBACK_MODELS: list[str] = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# Keywords / HTTP codes indicating quota, rate-limit, or transient server errors.
_RETRYABLE_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "resource exhausted",
    "too many requests",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "overloaded",
    "internal",
    "deadline exceeded",
    "timeout",
)


def _is_retryable_error(exc: Exception) -> bool:
    """Return True if the exception represents a quota/rate-limit or transient server error."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


def build_prompt(
    asr_lrc: str,
    reference_lyrics: str,
    enhanced: bool = True,
) -> str:
    """Construct the Gemini prompt for correcting ASR lyrics against reference text."""
    mode_name = "Enhanced LRC (word-by-word)" if enhanced else "Standard LRC (line-by-line)"
    if enhanced:
        format_example = (
            "[00:16.38] <00:16.38>Родной, <00:16.95>как <00:17.20>Уралмаш\n"
            "[00:18.00] <00:18.00>Возьмёшь <00:18.55>и <00:18.70>не <00:18.95>отдашь"
        )
        mode_rules = (
            "- Output Enhanced LRC with BOTH the line timestamp `[mm:ss.xx]` and word timestamps `<mm:ss.xx>` before EVERY word.\n"
            "- Keep the exact format `[mm:ss.xx] <mm:ss.xx>word1 <mm:ss.xx>word2 ...` with NO space between `<mm:ss.xx>` and the word, and exactly ONE space between words."
        )
    else:
        format_example = (
            "[00:16.38] Родной, как Уралмаш\n"
            "[00:18.00] Возьмёшь и не отдашь"
        )
        mode_rules = (
            "- Output Standard LRC with line timestamps `[mm:ss.xx]` ONLY (NO `<mm:ss.xx>` word tags).\n"
            "- Keep the exact format `[mm:ss.xx] text line` with exactly ONE space after `]`."
        )

    ref_section = (
        f"REFERENCE LYRICS (ground truth for spelling, punctuation, capitalization):\n{(reference_lyrics or '').strip()}"
        if reference_lyrics and reference_lyrics.strip()
        else "REFERENCE LYRICS: (not provided — only fix obvious transcription errors, punctuation, capitalization, and formatting)"
    )

    return f"""You are an expert Russian and English song lyrics synchronizer and proofreader.

Task: Produce clean, valid {mode_name} lyrics from the ASR timestamped draft below.

Rules:
1. Strictly preserve the original timestamps from the ASR draft. Do NOT invent, drop, or shift timestamps unnecessarily.
2. Keep ALL lines of the song / reference lyrics — do NOT truncate, skip, summarize, or omit verses, choruses, intros, or outros.
3. Do NOT drop, censor, or soften profanity, slang, or dark/sensitive lyrical themes present in the song or reference lyrics; preserve the exact wording.
4. Fix misheard Russian/English words, spelling, punctuation, and capitalization using the reference lyrics.
5. Strip ALL Genius/metadata junk: `[Припев]`, `[Куплет 1]`, `[Verse]`, `[Chorus]`, `[Текст песни ...]`, `You might also like`, track suggestions, embed markers, and blank lines.
6. Do NOT invent or create new empty break lines on your own. Keep and verify existing empty break lines `[mm:ss.xx]` generated from real `stable-ts` word `end` timestamps: confirm each sits cleanly between phrases/sections (not mid-phrase or splitting a single line/word); if a break clearly landed in the wrong place relative to the text structure, drop it or keep it only at the true line boundary. Do NOT guess word end timestamps.
7. No empty lines, no double spaces, no markdown code fences, no explanations or commentary — output ONLY the LRC lines.
{mode_rules}

Format example:
{format_example}

{ref_section}

ASR TIMESTAMPED DRAFT:
{(asr_lrc or '').strip()}
"""


def check_truncation_warning(
    final_lrc: str,
    reference_lyrics: str = "",
    audio_duration: int = 0,
) -> str:
    """Return a Russian warning message if output looks truncated vs reference or duration."""
    warnings: list[str] = []
    lrc_lines = [ln for ln in (final_lrc or "").splitlines() if ln.strip()]

    ref_lines = [ln for ln in (reference_lyrics or "").splitlines() if ln.strip()]
    if len(ref_lines) >= 4 and len(lrc_lines) < int(len(ref_lines) * 0.65):
        warnings.append(
            f"в итоговом LRC {len(lrc_lines)} строк против {len(ref_lines)} в эталонном тексте"
        )

    if audio_duration and int(audio_duration) >= 30 and lrc_lines:
        last_ts = 0.0
        for ln in lrc_lines:
            m = LINE_TAG_RE.match(ln.strip())
            if m:
                last_ts = max(last_ts, parse_timestamp(m.group(1), m.group(2), m.group(3)))
        if last_ts < int(audio_duration) * 0.65:
            warnings.append(
                f"последний таймкод {int(last_ts // 60):02d}:{int(last_ts % 60):02d} "
                f"намного короче длительности трека {int(audio_duration // 60):02d}:{int(audio_duration % 60):02d}"
            )

    if not warnings:
        return ""
    return "ВНИМАНИЕ (возможное обрезание текста): " + "; ".join(warnings) + "."


def generate_with_fallback(
    prompt: str,
    api_key: str,
    models: Optional[list[str]] = None,
    client_factory: Optional[Callable[[str], object]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[str, str]:
    """Call Gemini API rotating across ``FALLBACK_MODELS`` on 429/transient errors.

    Returns ``(response_text, model_used)``.
    NOTE: Deliberately omits ``temperature``, ``top_p``, ``top_k``, and
    ``cached_content`` per project rules (unsupported/error-prone on gemini-helium).
    """
    model_list = list(models or FALLBACK_MODELS)
    if not api_key or not api_key.strip():
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to .env or enter it in the UI API Keys panel."
        )

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    factory = client_factory or (lambda key: genai.Client(api_key=key))
    client = factory(api_key.strip())

    last_error: Optional[Exception] = None
    for idx, model_name in enumerate(model_list):
        try:
            _log(f"Calling Gemini model '{model_name}'...")
            response = client.models.generate_content(  # type: ignore[attr-defined]
                model=model_name,
                contents=prompt,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise RuntimeError(f"Model '{model_name}' returned an empty response.")
            _log(f"Gemini request handled successfully by '{model_name}'.")
            return text, model_name
        except Exception as exc:
            last_error = exc
            has_next = idx < len(model_list) - 1
            if _is_retryable_error(exc) and has_next:
                next_model = model_list[idx + 1]
                _log(
                    f"Model '{model_name}' failed ({exc}). "
                    f"Rotating to fallback model '{next_model}'..."
                )
                continue
            if has_next and "empty response" in str(exc).lower():
                next_model = model_list[idx + 1]
                _log(f"Model '{model_name}' returned empty text. Rotating to '{next_model}'...")
                continue
            _log(f"Model '{model_name}' failed with non-retryable error or no fallbacks left: {exc}")
            raise

    raise RuntimeError(f"All Gemini fallback models failed. Last error: {last_error}")


def fix_and_assemble_lrc(
    asr_lrc: str,
    reference_lyrics: str = "",
    enhanced: bool = True,
    api_key: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    raw_callback: Optional[Callable[[str], None]] = None,
) -> tuple[str, str]:
    """Verify ASR LRC with Gemini fallback chain and run programmatic validation.

    Returns ``(validated_lrc, model_used)``.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    prompt = build_prompt(asr_lrc=asr_lrc, reference_lyrics=reference_lyrics, enhanced=enhanced)
    raw_output, model_used = generate_with_fallback(
        prompt=prompt,
        api_key=resolved_key,
        progress_cb=progress_cb,
    )
    if raw_callback is not None:
        raw_callback(raw_output)
    validated = clean_and_validate_lrc(raw_output, enhanced=enhanced)
    if not validated:
        raise RuntimeError(
            "Gemini returned output that became empty after LRC validation. "
            "Check the raw ASR draft or reference lyrics."
        )
    return validated, model_used
