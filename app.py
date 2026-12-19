"""Local Auto-LRC Studio — Gradio Web UI (English / Russian)."""

from __future__ import annotations

import html
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import gradio as gr
import torch
from dotenv import load_dotenv

from pipeline.align import WHISPER_MODELS, segments_to_lrc, select_align_config, transcribe_and_align
from pipeline.audio import TEMP_DIR, cleanup_temp_dir, convert_to_wav, ensure_temp_dir, extract_metadata
from pipeline.genius import fetch_genius_lyrics
from pipeline.llm_fix import FALLBACK_MODELS, check_truncation_warning, fix_and_assemble_lrc
from pipeline.lrc_utils import LINE_TAG_RE, WORD_TAG_RE, clean_and_validate_lrc, lrc_to_plain_lyrics, parse_timestamp
from pipeline.lrclib import publish_to_lrclib
from pipeline.separate import VOCAL_MODELS, separate_vocals

# Configure English console logging.
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AutoLRCStudio")

# Load .env variables if present.
load_dotenv()

UI_LANG_EN = "English"
UI_LANG_RU = "Русский"
DEFAULT_UI_LANG = UI_LANG_EN

# Stable internal values mapped to localized labels.
LANG_CODES = ["ru", "en", "auto"]
MODE_ENHANCED = "enhanced"
MODE_STANDARD = "standard"
VOCAL_MODEL_FILES = list(VOCAL_MODELS.values())

I18N: dict[str, dict[str, str]] = {
    "en": {
        "header": (
            "# Local Auto-LRC Studio\n"
            "Automated creation of accurate synchronized song lyrics "
            "(Enhanced LRC and Standard LRC) with Gemini verification and `lrclib.net` publishing."
        ),
        "ui_lang_label": "Interface language",
        "audio_label": "Audio file (.mp3, .flac, .wav, .m4a, .ogg)",
        "track_label": "Track",
        "track_ph": "Song title",
        "artist_label": "Artist",
        "artist_ph": "Artist name",
        "album_label": "Album",
        "album_ph": "Album name",
        "duration_label": "Duration (sec)",
        "language_label": "Language",
        "lang_ru": "Russian (ru)",
        "lang_en": "English (en)",
        "lang_auto": "Auto (auto)",
        "mode_label": "Output format",
        "mode_enhanced": "Word-by-word (Enhanced LRC)",
        "mode_standard": "Line-by-line (Standard LRC)",
        "whisper_label": "Whisper model",
        "vocal_model_label": "Vocal separation model",
        "vocal_bs": "BS-RoFormer (max quality, PyTorch)",
        "vocal_htdemucs": "HTDemucs FT (lighter/faster, PyTorch)",
        "skip_sep": "Skip vocal separation (for clean vocals / acapella)",
        "fast_cpu": "Fast / CPU Mode (skip vocal separation, use Whisper small int8)",
        "cpu_notice": (
            "> ⚠️ **CUDA GPU not detected** — Fast / CPU Mode was enabled automatically "
            "(vocal separation off, Whisper `small` `int8`). You can still change options manually."
        ),
        "fast_mode_log": (
            "Execution profile: Fast / CPU Mode (device={device}, compute_type={compute_type}, "
            "model={model}, vocal_separation=off)."
        ),
        "gpu_mode_log": (
            "Execution profile: GPU Mode (device={device}, compute_type={compute_type}, model={model})."
        ),
        "save_debug": "Save debug files (debug/)",
        "api_accordion": "API keys (optional, override .env)",
        "gemini_ph": "Leave empty to use GEMINI_API_KEY from .env",
        "genius_ph": "Leave empty to use GENIUS_API_TOKEN from .env",
        "genius_btn": "Fetch from Genius",
        "ref_label": "Reference lyrics (Genius or manual paste)",
        "ref_ph": "Paste song lyrics to fix transcription errors...",
        "run_btn": "Start processing",
        "log_label": "Stage progress log",
        "lrc_label": "Final LRC (editable)",
        "lrc_ph": "[00:16.38] <00:16.38>Hello, <00:16.95>world",
        "karaoke_label": "Karaoke sync preview",
        "karaoke_empty": "Karaoke preview will appear after generating or entering LRC.",
        "karaoke_no_audio": "Upload an audio file for playback and highlighting.",
        "plain_label": "Plain lyrics (plainLyrics without timestamps)",
        "download_label": "Download .lrc",
        "publish_btn": "Publish to lrclib.net",
        "publish_status_label": "lrclib.net publish status",
        "upload_hint": "Upload an audio file (.mp3, .flac, .wav, .m4a, .ogg).",
        "meta_extracted": "Metadata extracted: {artist} — {track} ({duration} sec).",
        "meta_error": "Metadata extraction error: {err}",
        "genius_ok": "Lyrics fetched from Genius ({lines} lines).",
        "err_no_audio": "Error: please upload an audio file first.",
        "debug_enabled": "Debug mode enabled: {path}",
        "stage_1": "Stage 1/4: Preparing audio file (converting to WAV)...",
        "stage_2_skip": "Stage 2/4: Vocal separation skipped by user.",
        "stage_2_run": "Stage 2/4: Isolating vocals ({model})...",
        "vocals_saved": "Vocal stem copied to {path}",
        "vocals_copy_warn": "Warning: failed to copy vocals.wav to debug/: {err}",
        "stage_3": "Stage 3/4: Transcription & alignment ({model}, lang={lang})...",
        "err_no_segments": "Error: no speech/vocal lines were recognized.",
        "draft_ready": "LRC draft created ({lines} lines).",
        "warn_no_gemini": (
            "Warning: GEMINI_API_KEY is not set. Applying programmatic LRC validation only "
            "without LLM correction."
        ),
        "stage_4": "Stage 4/4: Verification & cleanup via Gemini API (chain: {chain})...",
        "gemini_done": "Final LRC handled by model: {model}",
        "done": "Done! Generated {lines} LRC lines.",
        "fatal_err": "Critical error: {err}",
        "temp_cleaned": "Temporary files in temp/ cleaned.",
        "pub_err_meta": "Error: please fill in Track and Artist.",
        "pub_err_dur": "Error: track duration must be greater than 0 seconds.",
        "pub_err_lrc": "Error: LRC text is empty.",
        "pub_success": "SUCCESS",
        "pub_resp": "SERVER RESPONSE",
        "pub_err": "Failed to publish to lrclib.net: {err}",
    },
    "ru": {
        "header": (
            "# Local Auto-LRC Studio\n"
            "Автоматическое создание точных синхронизированных текстов песен "
            "(Enhanced LRC и Standard LRC) с проверкой через Gemini и публикацией на `lrclib.net`."
        ),
        "ui_lang_label": "Язык интерфейса",
        "audio_label": "Аудиофайл (.mp3, .flac, .wav, .m4a, .ogg)",
        "track_label": "Трек",
        "track_ph": "Название песни",
        "artist_label": "Исполнитель",
        "artist_ph": "Имя артиста",
        "album_label": "Альбом",
        "album_ph": "Название альбома",
        "duration_label": "Длительность (сек)",
        "language_label": "Язык",
        "lang_ru": "Русский (ru)",
        "lang_en": "English (en)",
        "lang_auto": "Авто (auto)",
        "mode_label": "Формат вывода",
        "mode_enhanced": "По словам (Enhanced LRC)",
        "mode_standard": "По строкам (Standard LRC)",
        "whisper_label": "Модель Whisper",
        "vocal_model_label": "Модель изоляции вокала",
        "vocal_bs": "BS-RoFormer (макс. качество, PyTorch)",
        "vocal_htdemucs": "HTDemucs FT (легче/быстрее, PyTorch)",
        "skip_sep": "Пропустить разделение вокала (для чистого вокала / акапеллы)",
        "fast_cpu": "Быстрый режим / CPU (без разделения вокала, Whisper small int8)",
        "cpu_notice": (
            "> ⚠️ **Видеокарта NVIDIA (CUDA) не найдена** — автоматически включён Быстрый режим / CPU "
            "(без разделения вокала, Whisper `small` `int8`). При желании параметры можно изменить вручную."
        ),
        "fast_mode_log": (
            "Профиль запуска: Быстрый режим / CPU (device={device}, compute_type={compute_type}, "
            "модель={model}, разделение вокала=выкл)."
        ),
        "gpu_mode_log": (
            "Профиль запуска: GPU (device={device}, compute_type={compute_type}, модель={model})."
        ),
        "save_debug": "Сохранять отладочные файлы (debug/)",
        "api_accordion": "API-ключи (опционально, переопределяют .env)",
        "gemini_ph": "Оставьте пустым для использования ключа из .env",
        "genius_ph": "Оставьте пустым для использования токена из .env",
        "genius_btn": "Найти на Genius",
        "ref_label": "Эталонный текст (Genius или ручная вставка)",
        "ref_ph": "Вставьте текст песни для исправления ошибок распознавания...",
        "run_btn": "Запустить обработку",
        "log_label": "Лог выполнения этапов",
        "lrc_label": "Итоговый LRC (редактируемый)",
        "lrc_ph": "[00:16.38] <00:16.38>Родной, <00:16.95>как <00:17.20>Уралмаш",
        "karaoke_label": "Караоке-превью синхронизации",
        "karaoke_empty": "Караоке-превью появится после генерации или ввода LRC.",
        "karaoke_no_audio": "Загрузите аудио для воспроизведения и подсветки.",
        "plain_label": "Обычный текст (plainLyrics без таймкодов)",
        "download_label": "Скачать .lrc",
        "publish_btn": "Опубликовать на lrclib.net",
        "publish_status_label": "Статус публикации на lrclib.net",
        "upload_hint": "Загрузите аудиофайл (.mp3, .flac, .wav, .m4a, .ogg).",
        "meta_extracted": "Метаданные извлечены: {artist} — {track} ({duration} сек).",
        "meta_error": "Ошибка чтения метаданных: {err}",
        "genius_ok": "Текст успешно загружен с Genius ({lines} строк).",
        "err_no_audio": "Ошибка: сначала загрузите аудиофайл.",
        "debug_enabled": "Отладочный режим включён: папка {path}",
        "stage_1": "Этап 1/4: Подготовка аудиофайла (конвертация в WAV)...",
        "stage_2_skip": "Этап 2/4: Разделение вокала пропущено пользователем.",
        "stage_2_run": "Этап 2/4: Изоляция вокала ({model})...",
        "vocals_saved": "Копия вокала сохранена в {path}",
        "vocals_copy_warn": "Предупреждение: не удалось сохранить vocals.wav в debug/: {err}",
        "stage_3": "Этап 3/4: Транскрибация и выравнивание ({model}, язык={lang})...",
        "err_no_segments": "Ошибка: модель не распознала ни одной строки речи/вокала.",
        "draft_ready": "Черновик LRC сформирован ({lines} строк).",
        "warn_no_gemini": (
            "Внимание: GEMINI_API_KEY не задан. Применяю только программную "
            "валидацию черновика без LLM-исправления."
        ),
        "stage_4": "Этап 4/4: Проверка и очистка через Gemini API (цепочка: {chain})...",
        "gemini_done": "Финальный LRC обработан моделью: {model}",
        "done": "Готово! Сформировано {lines} строк LRC.",
        "fatal_err": "Критическая ошибка: {err}",
        "temp_cleaned": "Временные файлы в папке temp/ очищены.",
        "pub_err_meta": "Ошибка: заполните поля «Трек» и «Исполнитель».",
        "pub_err_dur": "Ошибка: длительность трека должна быть больше 0 секунд.",
        "pub_err_lrc": "Ошибка: LRC-текст пуст.",
        "pub_success": "УСПЕХ",
        "pub_resp": "ОТВЕТ СЕРВЕРА",
        "pub_err": "Ошибка публикации на lrclib.net: {err}",
    },
}


def _lang_code(ui_lang: Optional[str]) -> str:
    return "ru" if ui_lang == UI_LANG_RU else "en"


def tr(ui_lang: Optional[str], key: str, **kwargs: object) -> str:
    text = I18N[_lang_code(ui_lang)][key]
    return text.format(**kwargs) if kwargs else text


def _language_choices(ui_lang: Optional[str]) -> list[tuple[str, str]]:
    return [
        (tr(ui_lang, "lang_ru"), "ru"),
        (tr(ui_lang, "lang_en"), "en"),
        (tr(ui_lang, "lang_auto"), "auto"),
    ]


def _mode_choices(ui_lang: Optional[str]) -> list[tuple[str, str]]:
    return [
        (tr(ui_lang, "mode_enhanced"), MODE_ENHANCED),
        (tr(ui_lang, "mode_standard"), MODE_STANDARD),
    ]


def _vocal_model_choices(ui_lang: Optional[str]) -> list[tuple[str, str]]:
    return [
        (tr(ui_lang, "vocal_bs"), VOCAL_MODEL_FILES[0]),
        (tr(ui_lang, "vocal_htdemucs"), VOCAL_MODEL_FILES[1]),
    ]


def _sanitize_filename(name: Optional[str]) -> str:
    """Create a safe Windows filename from artist and track names."""
    cleaned = re.sub(r'[\\/*?:"<>|]+', "", (name or "")).strip()
    return cleaned or "lyrics"


def on_audio_upload(
    audio_file: Optional[str],
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
) -> tuple[str, str, str, int, str]:
    """Auto-extract audio metadata and populate editable UI fields."""
    if not audio_file:
        return "", "", "", 0, tr(ui_lang, "upload_hint")
    try:
        meta = extract_metadata(audio_file)
        status = tr(
            ui_lang,
            "meta_extracted",
            artist=meta.artist_name or "—",
            track=meta.track_name or "—",
            duration=meta.duration,
        )
        return meta.track_name, meta.artist_name, meta.album_name, meta.duration, status
    except Exception as exc:
        logger.exception("Metadata extraction failed")
        return "", "", "", 0, tr(ui_lang, "meta_error", err=exc)


def on_fetch_genius(
    artist: Optional[str],
    track: Optional[str],
    genius_token_override: Optional[str],
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
) -> tuple[object, str]:
    """Fetch reference lyrics from Genius."""
    token = (genius_token_override or "").strip() or (os.getenv("GENIUS_API_TOKEN") or "").strip()
    ok, result = fetch_genius_lyrics(artist=(artist or ""), track=(track or ""), token=token)
    if ok:
        return result, tr(ui_lang, "genius_ok", lines=len(result.splitlines()))
    return gr.update(), result


def _parse_lrc_for_karaoke(lrc_text: str) -> list[dict]:
    """Parse LRC/Enhanced LRC lines into JSON-serializable karaoke entries."""
    entries: list[dict] = []
    for raw_line in (lrc_text or "").splitlines():
        line = raw_line.strip()
        m = LINE_TAG_RE.match(line)
        if not m:
            continue
        start = parse_timestamp(m.group(1), m.group(2), m.group(3))
        body = line[m.end():].strip()
        words: list[dict] = []
        w_matches = list(WORD_TAG_RE.finditer(body))
        if w_matches:
            for idx, wm in enumerate(w_matches):
                w_start = parse_timestamp(wm.group(1), wm.group(2), wm.group(3))
                w_end_pos = w_matches[idx + 1].start() if idx + 1 < len(w_matches) else len(body)
                w_text = body[wm.end():w_end_pos].strip()
                if w_text:
                    words.append({"t": round(w_start, 3), "w": w_text})
        plain = WORD_TAG_RE.sub("", body).strip()
        if not body or plain == "":
            entries.append({"t": round(start, 3), "text": "", "words": [], "is_break": True})
        elif plain:
            entries.append({"t": round(start, 3), "text": plain, "words": words, "is_break": False})
    return entries


def build_karaoke_preview_html(
    lrc_text: Optional[str],
    audio_file: Optional[str] = None,
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
) -> str:
    """Build a self-contained iframe srcdoc karaoke preview with line/word highlight and seek."""
    entries = _parse_lrc_for_karaoke(lrc_text or "")
    if not entries:
        return (
            f"<div style='padding:12px;color:#888;font-size:13px;'>"
            f"{html.escape(tr(ui_lang, 'karaoke_empty'))}</div>"
        )

    audio_src = ""
    if audio_file and os.path.exists(audio_file):
        audio_src = f"/gradio_api/file={quote(audio_file.replace(os.sep, '/'))}"

    lines_html = []
    for idx, item in enumerate(entries):
        mm = int(item["t"] // 60)
        ss = item["t"] % 60
        ts_label = f"{mm:02d}:{ss:05.2f}"
        is_break = bool(item.get("is_break")) or not item["text"].strip()
        if is_break:
            lines_html.append(
                f"<div class='kl kl-break' data-idx='{idx}' data-t='{item['t']}'>"
                f"<span class='kt'>{ts_label}</span><span class='kb'>• • •</span></div>"
            )
        elif item["words"]:
            inner = " ".join(
                f"<span class='kw' data-t='{w['t']}'>{html.escape(w['w'])}</span>"
                for w in item["words"]
            )
            lines_html.append(
                f"<div class='kl' data-idx='{idx}' data-t='{item['t']}'>"
                f"<span class='kt'>{ts_label}</span><span>{inner}</span></div>"
            )
        else:
            inner = html.escape(item["text"])
            lines_html.append(
                f"<div class='kl' data-idx='{idx}' data-t='{item['t']}'>"
                f"<span class='kt'>{ts_label}</span><span>{inner}</span></div>"
            )

    audio_tag = (
        f"<audio id='alrc-audio' controls src='{audio_src}'></audio>"
        if audio_src
        else f"<div class='hint'>{html.escape(tr(ui_lang, 'karaoke_no_audio'))}</div>"
    )

    srcdoc = f"""<!doctype html>
<html><head><meta charset='utf-8'>
<style>
  body {{ margin:0; padding:8px; font-family:system-ui,-apple-system,sans-serif; background:#141418; color:#e5e7eb; }}
  audio {{ width:100%; margin-bottom:8px; }}
  .hint {{ font-size:12px; color:#9ca3af; margin-bottom:6px; }}
  #lines {{ max-height:245px; overflow-y:auto; font-size:14px; }}
  .kl {{ padding:5px 8px; border-radius:6px; cursor:pointer; line-height:1.5; transition:background .12s; }}
  .kl:hover {{ background:rgba(255,255,255,0.06); }}
  .kl.active {{ background:rgba(59,130,246,0.28); font-weight:600; }}
  .kt {{ font-family:monospace; font-size:11px; color:#9ca3af; margin-right:8px; }}
  .kw.active {{ color:#60a5fa; text-decoration:underline; }}
  .kb {{ color:#9ca3af; letter-spacing:2px; font-style:italic; }}
  .kl-break.active .kb {{ color:#93c5fd; animation:pulse 1.2s ease-in-out infinite; }}
  @keyframes pulse {{ 0%,100% {{ opacity:0.45; }} 50% {{ opacity:1; }} }}
</style>
</head><body>
{audio_tag}
<div id='lines'>{''.join(lines_html)}</div>
<script>
const audio = document.getElementById('alrc-audio');
const lineEls = Array.from(document.querySelectorAll('.kl'));
const wordEls = Array.from(document.querySelectorAll('.kw'));
let lastActiveLine = null;
lineEls.forEach(el => {{
  el.addEventListener('click', () => {{
    const t = parseFloat(el.dataset.t || '0');
    if (audio) {{ audio.currentTime = t; audio.play().catch(() => {{}}); }}
  }});
}});
function sync() {{
  if (!audio) return;
  const now = audio.currentTime;
  let activeLine = null;
  for (const el of lineEls) {{
    if (parseFloat(el.dataset.t || '0') <= now) activeLine = el;
    else break;
  }}
  if (activeLine !== lastActiveLine) {{
    if (lastActiveLine) lastActiveLine.classList.remove('active');
    if (activeLine) {{
      activeLine.classList.add('active');
      activeLine.scrollIntoView({{ block: 'nearest', behavior: 'smooth' }});
    }}
    lastActiveLine = activeLine;
  }}
  let activeWord = null;
  if (activeLine) {{
    for (const w of activeLine.querySelectorAll('.kw')) {{
      if (parseFloat(w.dataset.t || '0') <= now) activeWord = w;
      else break;
    }}
  }}
  wordEls.forEach(w => w.classList.toggle('active', w === activeWord));
}}
if (audio) {{
  audio.addEventListener('timeupdate', sync);
  audio.addEventListener('seeked', sync);
  audio.addEventListener('play', sync);
}}
</script>
</body></html>"""

    escaped_srcdoc = html.escape(srcdoc, quote=True)
    return (
        f"<iframe srcdoc='{escaped_srcdoc}' "
        "style='width:100%;height:325px;border:1px solid #4446;border-radius:8px;background:#141418;'>"
        "</iframe>"
    )


def _save_debug_artifact(debug_dir: Optional[Path], filename: str, content: str) -> None:
    """Write a UTF-8 text artifact into debug/<track>/ if debug mode is enabled."""
    if debug_dir is None:
        return
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        (debug_dir / filename).write_text(content, encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to write debug file %s: %s", filename, exc)


def on_lrc_edit(
    lrc_text: Optional[str],
    audio_file: Optional[str] = None,
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
) -> tuple[str, str]:
    """Recompute plain lyrics and karaoke preview when the user edits the LRC manually."""
    return (
        lrc_to_plain_lyrics(lrc_text or ""),
        build_karaoke_preview_html(lrc_text or "", audio_file, ui_lang=ui_lang),
    )


def _save_lrc_file(lrc_text: Optional[str], artist: Optional[str], track: Optional[str]) -> Optional[str]:
    """Save the generated .lrc file into an outputs/ directory for download."""
    content = (lrc_text or "").strip()
    if not content:
        return None
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    artist_s = (artist or "").strip()
    track_s = (track or "").strip()
    base_name = f"{artist_s} - {track_s}" if artist_s and track_s else (track_s or "lyrics")
    out_path = out_dir / f"{_sanitize_filename(base_name)}.lrc"
    out_path.write_text(content, encoding="utf-8")
    return str(out_path)


def on_fast_cpu_toggle(enabled: bool) -> tuple[object, object]:
    """Automatically switch vocal separation and Whisper model when toggling Fast / CPU Mode."""
    if enabled:
        return gr.update(value=True), gr.update(value="small")
    has_cuda = torch.cuda.is_available()
    return gr.update(value=not has_cuda), gr.update(value="large-v3-turbo" if has_cuda else "small")


def run_pipeline(
    audio_file: Optional[str],
    track_name: Optional[str],
    artist_name: Optional[str],
    album_name: Optional[str],
    duration: Optional[int],
    language_code: str,
    mode_value: str,
    whisper_model: str,
    fast_cpu_mode: bool,
    skip_separation: bool,
    vocal_model_file: str,
    save_debug: bool,
    reference_lyrics: Optional[str],
    gemini_key_override: Optional[str],
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
):
    """Run the full Auto-LRC pipeline and yield live progress logs to Gradio."""
    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        logger.info(msg)

    def state(
        lrc_val: object = gr.update(),
        plain_val: object = gr.update(),
        file_val: object = gr.update(),
        karaoke_val: object = gr.update(),
    ):
        return "\n".join(logs), lrc_val, plain_val, file_val, karaoke_val

    if not audio_file:
        log(tr(ui_lang, "err_no_audio"))
        yield state()
        return

    enhanced = mode_value == MODE_ENHANCED
    language = language_code if language_code in LANG_CODES else "ru"
    model_file = vocal_model_file if vocal_model_file in VOCAL_MODEL_FILES else VOCAL_MODEL_FILES[0]
    api_key = (gemini_key_override or "").strip() or (os.getenv("GEMINI_API_KEY") or "").strip()

    device, compute_type, resolved_model = select_align_config(
        model_name=whisper_model,
        fast_cpu_mode=bool(fast_cpu_mode),
    )
    effective_skip_sep = bool(skip_separation or fast_cpu_mode)
    if fast_cpu_mode or device == "cpu":
        log(tr(ui_lang, "fast_mode_log", device=device, compute_type=compute_type, model=resolved_model))
    else:
        log(tr(ui_lang, "gpu_mode_log", device=device, compute_type=compute_type, model=resolved_model))

    debug_dir: Optional[Path] = None
    if save_debug:
        folder_name = _sanitize_filename(
            f"{(artist_name or '').strip()} - {(track_name or '').strip()}".strip(" -") or Path(audio_file).stem
        )
        debug_dir = Path(__file__).resolve().parent / "debug" / folder_name
        debug_dir.mkdir(parents=True, exist_ok=True)
        log(tr(ui_lang, "debug_enabled", path=debug_dir))

    ensure_temp_dir()
    try:
        # Stage 1: Prepare clean WAV input in temp/
        log(tr(ui_lang, "stage_1"))
        yield state()
        wav_path = convert_to_wav(audio_file, sample_rate=44100, channels=2)
        target_audio = wav_path

        # Stage 2: Optional vocal isolation on GPU
        if effective_skip_sep:
            log(tr(ui_lang, "stage_2_skip"))
            yield state()
        else:
            log(tr(ui_lang, "stage_2_run", model=model_file))
            yield state()
            target_audio = separate_vocals(
                wav_path,
                model_filename=model_file,
                progress_cb=log,
            )
            if debug_dir is not None and os.path.exists(target_audio):
                try:
                    shutil.copy2(target_audio, debug_dir / "vocals.wav")
                    log(tr(ui_lang, "vocals_saved", path=debug_dir / "vocals.wav"))
                except Exception as copy_exc:
                    log(tr(ui_lang, "vocals_copy_warn", err=copy_exc))
            yield state()

        # Stage 3: Word-level transcription & forced alignment
        log(tr(ui_lang, "stage_3", model=resolved_model, lang=language))
        yield state()
        segments = transcribe_and_align(
            target_audio,
            model_name=whisper_model,
            language=language,
            reference_lyrics=reference_lyrics or "",
            fast_cpu_mode=bool(fast_cpu_mode),
            progress_cb=log,
        )
        if not segments:
            log(tr(ui_lang, "err_no_segments"))
            yield state()
            return

        raw_asr_lrc = segments_to_lrc(segments, enhanced=enhanced)
        _save_debug_artifact(debug_dir, "whisper_raw.txt", raw_asr_lrc)
        log(tr(ui_lang, "draft_ready", lines=len(raw_asr_lrc.splitlines())))
        yield state(
            lrc_val=raw_asr_lrc,
            plain_val=lrc_to_plain_lyrics(raw_asr_lrc),
            karaoke_val=build_karaoke_preview_html(raw_asr_lrc, audio_file, ui_lang=ui_lang),
        )

        # Stage 4: Gemini API verification & LRC assembly
        if not api_key:
            log(tr(ui_lang, "warn_no_gemini"))
            final_lrc = clean_and_validate_lrc(raw_asr_lrc, enhanced=enhanced)
        else:
            log(tr(ui_lang, "stage_4", chain=" -> ".join(FALLBACK_MODELS)))
            yield state()
            final_lrc, model_used = fix_and_assemble_lrc(
                asr_lrc=raw_asr_lrc,
                reference_lyrics=reference_lyrics or "",
                enhanced=enhanced,
                api_key=api_key,
                progress_cb=log,
                raw_callback=lambda raw_txt: _save_debug_artifact(debug_dir, "gemini_raw.txt", raw_txt),
            )
            log(tr(ui_lang, "gemini_done", model=model_used))

        _save_debug_artifact(debug_dir, "final.lrc", final_lrc)

        trunc_warn = check_truncation_warning(
            final_lrc=final_lrc,
            reference_lyrics=reference_lyrics or "",
            audio_duration=int(duration or 0),
        )
        if trunc_warn:
            log(trunc_warn)

        plain_lyrics = lrc_to_plain_lyrics(final_lrc)
        lrc_file_path = _save_lrc_file(final_lrc, artist_name, track_name)
        log(tr(ui_lang, "done", lines=len(final_lrc.splitlines())))
        yield state(
            lrc_val=final_lrc,
            plain_val=plain_lyrics,
            file_val=lrc_file_path,
            karaoke_val=build_karaoke_preview_html(final_lrc, audio_file, ui_lang=ui_lang),
        )

    except Exception as exc:
        logger.exception("Pipeline error")
        log(tr(ui_lang, "fatal_err", err=exc))
        yield state()
    finally:
        cleanup_temp_dir()
        log(tr(ui_lang, "temp_cleaned"))
        yield state()


def on_download_prepare(lrc_text: Optional[str], artist: Optional[str], track: Optional[str]) -> Optional[str]:
    """Ensure the downloadable .lrc file always matches the latest edited text."""
    return _save_lrc_file(lrc_text, artist, track)


def on_publish_lrclib(
    track_name: Optional[str],
    artist_name: Optional[str],
    album_name: Optional[str],
    duration: Optional[int],
    lrc_text: Optional[str],
    ui_lang: Optional[str] = DEFAULT_UI_LANG,
) -> str:
    """Publish lyrics to lrclib.net and return exact HTTP status and body."""
    track_s = (track_name or "").strip()
    artist_s = (artist_name or "").strip()
    album_s = (album_name or "").strip()
    lrc_s = (lrc_text or "").strip()

    if not track_s or not artist_s:
        return tr(ui_lang, "pub_err_meta")
    if not duration or int(duration) <= 0:
        return tr(ui_lang, "pub_err_dur")
    if not lrc_s:
        return tr(ui_lang, "pub_err_lrc")

    plain_lyrics = lrc_to_plain_lyrics(lrc_s)
    try:
        status_code, body = publish_to_lrclib(
            track_name=track_s,
            artist_name=artist_s,
            album_name=album_s,
            duration=int(duration),
            plain_lyrics=plain_lyrics,
            synced_lyrics=lrc_s,
        )
        prefix = tr(ui_lang, "pub_success") if status_code == 201 else tr(ui_lang, "pub_resp")
        return f"{prefix} — HTTP {status_code}\n{body}"
    except Exception as exc:
        logger.exception("LRCLIB publish failed")
        return tr(ui_lang, "pub_err", err=exc)


def on_ui_lang_change(
    ui_lang: str,
    cur_lang_code: str,
    cur_mode: str,
    cur_vocal_model: str,
    cur_lrc: Optional[str],
    cur_audio: Optional[str],
):
    """Update all visible UI strings when toggling EN / RU without resetting user data."""
    return (
        gr.update(value=tr(ui_lang, "header")),
        gr.update(label=tr(ui_lang, "ui_lang_label")),
        gr.update(label=tr(ui_lang, "audio_label")),
        gr.update(label=tr(ui_lang, "track_label"), placeholder=tr(ui_lang, "track_ph")),
        gr.update(label=tr(ui_lang, "artist_label"), placeholder=tr(ui_lang, "artist_ph")),
        gr.update(label=tr(ui_lang, "album_label"), placeholder=tr(ui_lang, "album_ph")),
        gr.update(label=tr(ui_lang, "duration_label")),
        gr.update(label=tr(ui_lang, "language_label"), choices=_language_choices(ui_lang), value=cur_lang_code),
        gr.update(label=tr(ui_lang, "mode_label"), choices=_mode_choices(ui_lang), value=cur_mode),
        gr.update(label=tr(ui_lang, "whisper_label")),
        gr.update(label=tr(ui_lang, "vocal_model_label"), choices=_vocal_model_choices(ui_lang), value=cur_vocal_model),
        gr.update(label=tr(ui_lang, "fast_cpu")),
        gr.update(value=tr(ui_lang, "cpu_notice")),
        gr.update(label=tr(ui_lang, "skip_sep")),
        gr.update(label=tr(ui_lang, "save_debug")),
        gr.update(label=tr(ui_lang, "api_accordion")),
        gr.update(placeholder=tr(ui_lang, "gemini_ph")),
        gr.update(placeholder=tr(ui_lang, "genius_ph")),
        gr.update(value=tr(ui_lang, "genius_btn")),
        gr.update(label=tr(ui_lang, "ref_label"), placeholder=tr(ui_lang, "ref_ph")),
        gr.update(value=tr(ui_lang, "run_btn")),
        gr.update(label=tr(ui_lang, "log_label")),
        gr.update(label=tr(ui_lang, "lrc_label"), placeholder=tr(ui_lang, "lrc_ph")),
        build_karaoke_preview_html(cur_lrc or "", cur_audio, ui_lang=ui_lang),
        gr.update(label=tr(ui_lang, "plain_label")),
        gr.update(label=tr(ui_lang, "download_label")),
        gr.update(value=tr(ui_lang, "publish_btn")),
        gr.update(label=tr(ui_lang, "publish_status_label")),
    )


def build_ui() -> gr.Blocks:
    """Create and configure the Gradio Blocks web application."""
    lang = DEFAULT_UI_LANG
    has_cuda = torch.cuda.is_available()
    default_fast_cpu = not has_cuda
    default_whisper = "small" if default_fast_cpu else "large-v3-turbo"

    with gr.Blocks(title="Local Auto-LRC Studio") as demo:
        with gr.Row():
            with gr.Column(scale=4):
                header_md = gr.Markdown(tr(lang, "header"))
            with gr.Column(scale=1):
                ui_lang_toggle = gr.Radio(
                    label=tr(lang, "ui_lang_label"),
                    choices=[UI_LANG_EN, UI_LANG_RU],
                    value=DEFAULT_UI_LANG,
                )

        cpu_notice_md = gr.Markdown(tr(lang, "cpu_notice"), visible=default_fast_cpu)

        with gr.Row():
            # Left Column: Inputs & Controls
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label=tr(lang, "audio_label"),
                    type="filepath",
                    sources=["upload"],
                )

                with gr.Row():
                    track_input = gr.Textbox(label=tr(lang, "track_label"), placeholder=tr(lang, "track_ph"))
                    artist_input = gr.Textbox(label=tr(lang, "artist_label"), placeholder=tr(lang, "artist_ph"))
                with gr.Row():
                    album_input = gr.Textbox(label=tr(lang, "album_label"), placeholder=tr(lang, "album_ph"))
                    duration_input = gr.Number(
                        label=tr(lang, "duration_label"),
                        value=0,
                        precision=0,
                        minimum=0,
                    )

                with gr.Row():
                    language_dropdown = gr.Dropdown(
                        label=tr(lang, "language_label"),
                        choices=_language_choices(lang),
                        value="ru",
                    )
                    mode_radio = gr.Radio(
                        label=tr(lang, "mode_label"),
                        choices=_mode_choices(lang),
                        value=MODE_ENHANCED,
                    )

                with gr.Row():
                    whisper_dropdown = gr.Dropdown(
                        label=tr(lang, "whisper_label"),
                        choices=WHISPER_MODELS,
                        value=default_whisper,
                    )
                    vocal_model_dropdown = gr.Dropdown(
                        label=tr(lang, "vocal_model_label"),
                        choices=_vocal_model_choices(lang),
                        value=VOCAL_MODEL_FILES[0],
                    )

                fast_cpu_checkbox = gr.Checkbox(
                    label=tr(lang, "fast_cpu"),
                    value=default_fast_cpu,
                )
                skip_sep_checkbox = gr.Checkbox(
                    label=tr(lang, "skip_sep"),
                    value=default_fast_cpu,
                )
                save_debug_checkbox = gr.Checkbox(
                    label=tr(lang, "save_debug"),
                    value=True,
                )

                with gr.Accordion(tr(lang, "api_accordion"), open=False) as api_accordion:
                    gemini_key_input = gr.Textbox(
                        label="GEMINI_API_KEY",
                        type="password",
                        placeholder=tr(lang, "gemini_ph"),
                    )
                    genius_token_input = gr.Textbox(
                        label="GENIUS_API_TOKEN",
                        type="password",
                        placeholder=tr(lang, "genius_ph"),
                    )

                with gr.Row():
                    genius_btn = gr.Button(tr(lang, "genius_btn"), variant="secondary")

                reference_input = gr.Textbox(
                    label=tr(lang, "ref_label"),
                    placeholder=tr(lang, "ref_ph"),
                    lines=8,
                )

                run_btn = gr.Button(tr(lang, "run_btn"), variant="primary")
                log_output = gr.Textbox(
                    label=tr(lang, "log_label"),
                    lines=8,
                    interactive=False,
                )

            # Right Column: Outputs, Editing & Publishing
            with gr.Column(scale=1):
                lrc_output = gr.Textbox(
                    label=tr(lang, "lrc_label"),
                    lines=16,
                    placeholder=tr(lang, "lrc_ph"),
                )
                karaoke_preview = gr.HTML(
                    value=build_karaoke_preview_html("", None, ui_lang=lang),
                    label=tr(lang, "karaoke_label"),
                )
                plain_output = gr.Textbox(
                    label=tr(lang, "plain_label"),
                    lines=8,
                    interactive=False,
                )
                with gr.Row():
                    download_file = gr.File(
                        label=tr(lang, "download_label"),
                        interactive=False,
                    )
                publish_btn = gr.Button(tr(lang, "publish_btn"), variant="primary")
                publish_status = gr.Textbox(
                    label=tr(lang, "publish_status_label"),
                    lines=4,
                    interactive=False,
                )

        # Event wiring
        ui_lang_toggle.change(
            fn=on_ui_lang_change,
            inputs=[ui_lang_toggle, language_dropdown, mode_radio, vocal_model_dropdown, lrc_output, audio_input],
            outputs=[
                header_md,
                ui_lang_toggle,
                audio_input,
                track_input,
                artist_input,
                album_input,
                duration_input,
                language_dropdown,
                mode_radio,
                whisper_dropdown,
                vocal_model_dropdown,
                fast_cpu_checkbox,
                cpu_notice_md,
                skip_sep_checkbox,
                save_debug_checkbox,
                api_accordion,
                gemini_key_input,
                genius_token_input,
                genius_btn,
                reference_input,
                run_btn,
                log_output,
                lrc_output,
                karaoke_preview,
                plain_output,
                download_file,
                publish_btn,
                publish_status,
            ],
        )

        audio_input.change(
            fn=on_audio_upload,
            inputs=[audio_input, ui_lang_toggle],
            outputs=[track_input, artist_input, album_input, duration_input, log_output],
        )

        genius_btn.click(
            fn=on_fetch_genius,
            inputs=[artist_input, track_input, genius_token_input, ui_lang_toggle],
            outputs=[reference_input, log_output],
        )

        lrc_output.change(
            fn=on_lrc_edit,
            inputs=[lrc_output, audio_input, ui_lang_toggle],
            outputs=[plain_output, karaoke_preview],
        ).then(
            fn=on_download_prepare,
            inputs=[lrc_output, artist_input, track_input],
            outputs=[download_file],
        )

        fast_cpu_checkbox.change(
            fn=on_fast_cpu_toggle,
            inputs=[fast_cpu_checkbox],
            outputs=[skip_sep_checkbox, whisper_dropdown],
        )

        run_btn.click(
            fn=run_pipeline,
            inputs=[
                audio_input,
                track_input,
                artist_input,
                album_input,
                duration_input,
                language_dropdown,
                mode_radio,
                whisper_dropdown,
                fast_cpu_checkbox,
                skip_sep_checkbox,
                vocal_model_dropdown,
                save_debug_checkbox,
                reference_input,
                gemini_key_input,
                ui_lang_toggle,
            ],
            outputs=[log_output, lrc_output, plain_output, download_file, karaoke_preview],
        )

        publish_btn.click(
            fn=on_publish_lrclib,
            inputs=[track_input, artist_input, album_input, duration_input, lrc_output, ui_lang_toggle],
            outputs=[publish_status],
        )

    return demo


if __name__ == "__main__":
    ensure_temp_dir()
    app = build_ui()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )
