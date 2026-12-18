"""Vocal isolation using audio-separator with PyTorch-native checkpoints."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Callable, Optional

import torch

from pipeline.audio import TEMP_DIR, ensure_temp_dir

logger = logging.getLogger(__name__)

# PyTorch-native checkpoints that run cleanly on CUDA 12.8 without onnxruntime-gpu DLLs.
VOCAL_MODELS: dict[str, str] = {
    "BS-RoFormer (макс. качество, PyTorch)": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "HTDemucs FT (легче/быстрее, PyTorch)": "htdemucs_ft.yaml",
}

DEFAULT_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def _clear_memory() -> None:
    """Force garbage collection and free CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def separate_vocals(
    audio_path: str,
    model_filename: str = DEFAULT_VOCAL_MODEL,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Isolate the vocal stem from an audio file and immediately free GPU/RAM.

    Returns the path to the generated vocal WAV file inside ``temp/``.
    """
    ensure_temp_dir()
    output_dir = TEMP_DIR / "separated"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Local model cache inside project directory so downloads are reused.
    model_cache_dir = Path(__file__).resolve().parent.parent / "models" / "audio_separator"
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    _log(f"Loading vocal separation model: {model_filename}")
    separator = None
    try:
        from audio_separator.separator import Separator

        separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_cache_dir),
            output_dir=str(output_dir),
            output_format="WAV",
            use_autocast=torch.cuda.is_available(),
            mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1},
            demucs_params={"segment_size": "Default", "shifts": 1, "overlap": 0.25},
        )
        separator.load_model(model_filename=model_filename)

        _log("Running vocal separation on GPU..." if torch.cuda.is_available() else "Running vocal separation on CPU...")
        output_files = separator.separate(audio_path)

        # Locate the vocal stem among returned filenames.
        vocal_file: Optional[Path] = None
        for fname in output_files:
            candidate = Path(fname)
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            if "vocal" in candidate.name.lower() and candidate.exists():
                vocal_file = candidate
                break

        if vocal_file is None:
            # Fallback: pick first existing output file containing 'Vocal' or just first.
            for fname in output_files:
                candidate = Path(fname)
                if not candidate.is_absolute():
                    candidate = output_dir / candidate
                if candidate.exists():
                    vocal_file = candidate
                    break

        if vocal_file is None or not vocal_file.exists():
            raise RuntimeError(
                f"Vocal separation completed but no vocal WAV was found. Returned: {output_files}"
            )

        # Clean up non-vocal stems immediately to save disk space.
        for fname in output_files:
            candidate = Path(fname)
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            if candidate != vocal_file and candidate.exists():
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass

        _log(f"Vocal stem saved: {vocal_file.name}")
        return str(vocal_file)
    finally:
        if separator is not None:
            del separator
        _clear_memory()
        _log("Vocal separation model unloaded and VRAM/RAM cleared.")
