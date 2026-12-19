"""Word-level transcription and forced alignment using stable-ts + faster-whisper."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from pipeline.genius import clean_genius_text
from pipeline.lrc_utils import format_timestamp

logger = logging.getLogger(__name__)

WHISPER_MODELS = ["large-v3-turbo", "medium", "small", "large-v3"]
LANGUAGE_CHOICES = {"Русский (ru)": "ru", "English (en)": "en", "Авто (auto)": "auto"}
GAP_THRESHOLD_SEC = 5.0
BREAK_MARKER = ""


def select_align_config(
    model_name: str = "large-v3-turbo",
    fast_cpu_mode: bool = False,
    cuda_available: Optional[bool] = None,
) -> tuple[str, str, str]:
    """Select (device, compute_type, resolved_model) for alignment.

    Falls back to CPU ``int8`` with ``small`` when CUDA is unavailable or
    when Fast / CPU Mode is explicitly requested.
    """
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if fast_cpu_mode or not has_cuda:
        resolved_model = "small" if model_name in ("", "large-v3-turbo", "large-v3") else model_name
        return "cpu", "int8", resolved_model
    return "cuda", "int8_float16", model_name or "large-v3-turbo"


@dataclass
class WordTiming:
    """Single word with start/end timestamps in seconds."""

    word: str
    start: float
    end: float


@dataclass
class SegmentTiming:
    """Single line/segment with start/end timestamps and word-level timings."""

    text: str
    start: float
    end: float
    words: list[WordTiming] = field(default_factory=list)


def _clear_memory() -> None:
    """Force garbage collection and free CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _extract_segments(result: object) -> list[SegmentTiming]:
    """Convert a stable_whisper WhisperResult into plain Python dataclasses."""
    segments: list[SegmentTiming] = []
    raw_segments = getattr(result, "segments", []) or []

    for seg in raw_segments:
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        seg_start = max(0.0, float(getattr(seg, "start", 0.0) or 0.0))
        seg_end = max(seg_start, float(getattr(seg, "end", seg_start) or seg_start))

        words: list[WordTiming] = []
        raw_words = getattr(seg, "words", None) or []
        for w in raw_words:
            w_text = str(getattr(w, "word", "") or "").strip()
            if not w_text:
                continue
            w_start = max(0.0, float(getattr(w, "start", seg_start) or seg_start))
            w_end = max(w_start, float(getattr(w, "end", w_start) or w_start))
            words.append(WordTiming(word=w_text, start=w_start, end=w_end))

        segments.append(
            SegmentTiming(text=seg_text, start=seg_start, end=seg_end, words=words)
        )

    return segments


def segments_to_lrc(
    segments: list[SegmentTiming],
    enhanced: bool = True,
    gap_threshold: float = GAP_THRESHOLD_SEC,
    break_marker: str = BREAK_MARKER,
) -> str:
    """Format timestamped segments as Enhanced LRC or Standard LRC with pause breaks."""
    lines: list[str] = []
    for idx, seg in enumerate(segments):
        if enhanced and seg.words:
            line_start = format_timestamp(seg.words[0].start)
            word_parts = [f"<{format_timestamp(w.start)}>{w.word}" for w in seg.words]
            lines.append(f"[{line_start}] " + " ".join(word_parts))
            seg_end = seg.words[-1].end
        else:
            line_start = format_timestamp(seg.start)
            lines.append(f"[{line_start}] {seg.text}")
            seg_end = seg.words[-1].end if seg.words else seg.end

        # Insert an instrumental/pause break marker when the real gap >= gap_threshold.
        if idx + 1 < len(segments) and gap_threshold > 0:
            next_seg = segments[idx + 1]
            next_start = next_seg.words[0].start if next_seg.words else next_seg.start
            if (next_start - seg_end) >= gap_threshold:
                break_ts = format_timestamp(seg_end)
                lines.append(f"[{break_ts}] {break_marker}" if break_marker else f"[{break_ts}]")
    return "\n".join(lines)


def _run_align_or_transcribe(
    model: object,
    audio_path: str,
    clean_ref: str,
    lang_arg: Optional[str],
    is_pytorch_backend: bool,
    log_fn: Callable[[str], None],
    use_fp16: bool = False,
) -> object:
    """Use stable-ts forced alignment when reference lyrics are present, else free transcribe."""
    if clean_ref:
        log_fn(
            f"Running forced alignment with reference lyrics "
            f"({len(clean_ref.splitlines())} lines)..."
        )
        try:
            align_kwargs: dict[str, object] = {"language": lang_arg}
            if is_pytorch_backend:
                align_kwargs["fp16"] = use_fp16
            return model.align(audio_path, clean_ref, **align_kwargs)  # type: ignore[attr-defined]
        except Exception as align_exc:
            log_fn(
                f"Forced alignment failed ({align_exc}). "
                "Falling back to free transcribe(vad=False)..."
            )

    log_fn("Running free transcription & word-level alignment (vad=False)...")
    transcribe_kwargs: dict[str, object] = {
        "language": lang_arg,
        "word_timestamps": True,
        "vad": False,
        "condition_on_previous_text": False,
    }
    if is_pytorch_backend:
        transcribe_kwargs["fp16"] = use_fp16
    else:
        transcribe_kwargs["beam_size"] = 5
    return model.transcribe(audio_path, **transcribe_kwargs)  # type: ignore[attr-defined]


def transcribe_and_align(
    audio_path: str,
    model_name: str = "large-v3-turbo",
    language: str = "ru",
    reference_lyrics: str = "",
    fast_cpu_mode: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[SegmentTiming]:
    """Run word-level alignment (or transcription), then strictly free VRAM/RAM."""

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    device, compute_type, resolved_model = select_align_config(
        model_name=model_name,
        fast_cpu_mode=fast_cpu_mode,
    )
    use_fp16 = device == "cuda"
    lang_arg = None if language == "auto" else language
    clean_ref = clean_genius_text(reference_lyrics or "")

    mode_desc = "forced align" if clean_ref else "free transcribe"
    hw_desc = "Fast/CPU" if (fast_cpu_mode or device == "cpu") else "GPU"
    _log(
        f"Loading stable-ts / faster-whisper model '{resolved_model}' "
        f"(profile={hw_desc}, mode={mode_desc}, device={device}, "
        f"compute_type={compute_type}, language={language})..."
    )

    model = None
    try:
        import stable_whisper

        try:
            model = stable_whisper.load_faster_whisper(
                resolved_model,
                device=device,
                compute_type=compute_type,
            )
            result = _run_align_or_transcribe(
                model=model,
                audio_path=audio_path,
                clean_ref=clean_ref,
                lang_arg=lang_arg,
                is_pytorch_backend=False,
                log_fn=_log,
                use_fp16=use_fp16,
            )
        except Exception as fw_exc:
            # Fallback to PyTorch stable-ts backend if ctranslate2 fails on Blackwell/DLLs.
            _log(
                f"faster-whisper backend failed ({fw_exc}). "
                f"Falling back to PyTorch stable-ts backend..."
            )
            if model is not None:
                del model
                model = None
            _clear_memory()

            model = stable_whisper.load_model(resolved_model, device=device)
            result = _run_align_or_transcribe(
                model=model,
                audio_path=audio_path,
                clean_ref=clean_ref,
                lang_arg=lang_arg,
                is_pytorch_backend=True,
                log_fn=_log,
                use_fp16=use_fp16,
            )

        segments = _extract_segments(result)
        word_count = sum(len(s.words) for s in segments)
        _log(f"Alignment complete: {len(segments)} segments, {word_count} words.")
        return segments
    finally:
        if model is not None:
            del model
        _clear_memory()
        _log("Whisper alignment model unloaded and VRAM/RAM cleared.")
