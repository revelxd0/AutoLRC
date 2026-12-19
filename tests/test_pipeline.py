"""Unit tests for LRC validator, Gemini fallback chain, and LRCLIB PoW solver."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from pipeline.align import SegmentTiming, WordTiming, segments_to_lrc, select_align_config
from pipeline.genius import clean_genius_text
from pipeline.llm_fix import FALLBACK_MODELS, generate_with_fallback
from pipeline.lrc_utils import clean_and_validate_lrc, lrc_to_plain_lyrics
from pipeline.lrclib import solve_pow


class TestLrcUtils:
    def test_enhanced_lrc_cleanup_and_monotonic_order(self) -> None:
        raw = """```lrc
[Припев]
[00:16.38] <00:16.38>Родной,   <00:16.95>как <00:17.20>Уралмаш

You might also like
[00:18.00] <00:18.00>Возьмёшь <00:17.50>и <00:18.70>не <00:18.95>отдашь
[00:17.00] <00:17.00>Поздняя <00:17.10>строка
```"""
        cleaned = clean_and_validate_lrc(raw, enhanced=True)
        lines = cleaned.splitlines()
        assert len(lines) == 3
        assert lines[0] == "[00:16.38] <00:16.38>Родной, <00:16.95>как <00:17.20>Уралмаш"
        # Out-of-order word timestamp (00:17.50 < 00:18.00) must be clamped to 00:18.00
        assert "<00:18.00>и" in lines[1]
        # Out-of-order line timestamp (00:17.00 < 00:18.00) must be clamped to 00:18.00
        assert lines[2].startswith("[00:18.00] ")
        assert "Припев" not in cleaned
        assert "You might also like" not in cleaned
        assert "```" not in cleaned

    def test_standard_lrc_strips_word_tags(self) -> None:
        raw = (
            "[00:16.38] <00:16.38>Родной, <00:16.95>как <00:17.20>Уралмаш\n"
            "\n"
            "[00:18.00] <00:18.00>Возьмёшь   <00:18.55>и <00:18.70>не <00:18.95>отдашь\n"
        )
        cleaned = clean_and_validate_lrc(raw, enhanced=False)
        assert cleaned == (
            "[00:16.38] Родной, как Уралмаш\n"
            "[00:18.00] Возьмёшь и не отдашь"
        )

    def test_plain_lyrics_strips_all_tags(self) -> None:
        enhanced = (
            "[00:16.38] <00:16.38>Родной, <00:16.95>как <00:17.20>Уралмаш\n"
            "[00:18.00] <00:18.00>Возьмёшь <00:18.55>и <00:18.70>не <00:18.95>отдашь"
        )
        plain = lrc_to_plain_lyrics(enhanced)
        assert plain == "Родной, как Уралмаш\nВозьмёшь и не отдашь"
        assert "[" not in plain and "<" not in plain


class TestGeminiFallback:
    def test_fallback_chain_on_429(self) -> None:
        calls: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents: str):
                calls.append(model)
                if model == "gemini-helium":
                    err = RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
                    err.code = 429  # type: ignore[attr-defined]
                    raise err
                if model == "gemini-4-hydrogen":
                    err = RuntimeError("429 Too Many Requests")
                    err.code = 429  # type: ignore[attr-defined]
                    raise err
                return SimpleNamespace(text="[00:01.00] Тест")

        fake_client = SimpleNamespace(models=FakeModels())
        text, used_model = generate_with_fallback(
            prompt="test",
            api_key="fake-key",
            client_factory=lambda _key: fake_client,
        )
        assert calls == FALLBACK_MODELS
        assert used_model == "gemini-3.5-flash-lite"
        assert text == "[00:01.00] Тест"

    def test_fallback_stops_on_first_success(self) -> None:
        calls: list[str] = []

        class FakeModels:
            def generate_content(self, model: str, contents: str):
                calls.append(model)
                if model == "gemini-helium":
                    raise RuntimeError("429 quota exceeded")
                return SimpleNamespace(text="[00:01.00] Ок")

        fake_client = SimpleNamespace(models=FakeModels())
        text, used_model = generate_with_fallback(
            prompt="test",
            api_key="fake-key",
            client_factory=lambda _key: fake_client,
        )
        assert calls == ["gemini-helium", "gemini-4-hydrogen"]
        assert used_model == "gemini-4-hydrogen"
        assert text == "[00:01.00] Ок"

    def test_missing_api_key_raises(self) -> None:
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            generate_with_fallback(prompt="test", api_key="")


class TestGeniusMultiplier:
    def test_expand_cyrillic_and_latin_multipliers(self) -> None:
        raw = (
            "[Куплет 1]\n"
            "Первая строка\n"
            "\n"
            "[Припев х3]\n"
            "Дети страны\n"
            "Свободны от лжи\n"
            "\n"
            "[Chorus x 2]\n"
            "Whoa oh\n"
        )
        cleaned = clean_genius_text(raw)
        lines = cleaned.splitlines()
        assert lines == [
            "Первая строка",
            "Дети страны",
            "Свободны от лжи",
            "Дети страны",
            "Свободны от лжи",
            "Дети страны",
            "Свободны от лжи",
            "Whoa oh",
            "Whoa oh",
        ]


class TestBreakDetection:
    def test_inserts_break_only_for_gaps_ge_threshold(self) -> None:
        segments = [
            SegmentTiming(
                text="Первая строка",
                start=1.0,
                end=3.0,
                words=[WordTiming("Первая", 1.0, 2.0), WordTiming("строка", 2.0, 3.0)],
            ),
            # Gap of 2.0s (3.0 -> 5.0): should NOT insert a break
            SegmentTiming(
                text="Вторая строка",
                start=5.0,
                end=7.0,
                words=[WordTiming("Вторая", 5.0, 6.0), WordTiming("строка", 6.0, 7.0)],
            ),
            # Gap of 6.0s (7.0 -> 13.0): MUST insert a break at 00:07.00
            SegmentTiming(
                text="После проигрыша",
                start=13.0,
                end=15.0,
                words=[WordTiming("После", 13.0, 14.0), WordTiming("проигрыша", 14.0, 15.0)],
            ),
        ]
        lrc = segments_to_lrc(segments, enhanced=True, gap_threshold=5.0)
        lines = lrc.splitlines()
        assert lines == [
            "[00:01.00] <00:01.00>Первая <00:02.00>строка",
            "[00:05.00] <00:05.00>Вторая <00:06.00>строка",
            "[00:07.00]",
            "[00:13.00] <00:13.00>После <00:14.00>проигрыша",
        ]
        # Validator must preserve empty break line; plainLyrics must stay clean.
        validated = clean_and_validate_lrc(lrc, enhanced=True)
        assert "[00:07.00]" in validated.splitlines()
        plain = lrc_to_plain_lyrics(validated)
        assert plain.splitlines() == ["Первая строка", "Вторая строка", "После проигрыша"]


class TestAlignConfig:
    def test_gpu_standard_mode(self) -> None:
        assert select_align_config("large-v3-turbo", fast_cpu_mode=False, cuda_available=True) == (
            "cuda",
            "int8_float16",
            "large-v3-turbo",
        )

    def test_gpu_manual_fast_cpu_mode(self) -> None:
        assert select_align_config("large-v3-turbo", fast_cpu_mode=True, cuda_available=True) == (
            "cpu",
            "int8",
            "small",
        )

    def test_cpu_auto_fallback_and_explicit_model(self) -> None:
        assert select_align_config("large-v3-turbo", fast_cpu_mode=False, cuda_available=False) == (
            "cpu",
            "int8",
            "small",
        )
        assert select_align_config("medium", fast_cpu_mode=False, cuda_available=False) == (
            "cpu",
            "int8",
            "medium",
        )


class TestLrclibPow:
    def test_solve_pow_easy_target(self) -> None:
        prefix = "test-prefix-"
        # Easy target: first byte < 0x10 (4 leading zero bits), finishes quickly.
        target_hex = "0f" + "ff" * 31
        nonce = solve_pow(prefix, target_hex, max_nonce=10000)
        digest = hashlib.sha256(f"{prefix}{nonce}".encode()).digest()
        assert digest < bytes.fromhex(target_hex)
