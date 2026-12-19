# AutoLRC Studio

[English](#english) | [Русский](#русский)

---

<a name="english"></a>
## English

A local web studio for generating accurate **Enhanced LRC** (word-level) and **Standard LRC** (line-level) synchronized lyrics and publishing them directly to [lrclib.net](https://lrclib.net).

> **No NVIDIA GPU? No problem!** AutoLRC Studio includes an automatic **Fast / CPU Mode** that skips heavy vocal separation and switches Whisper to a lightweight `small` (`int8`) model so 2–3 minute tracks still finish quickly on a regular CPU. You can also toggle it manually for quick drafts. See **[Fast / CPU Mode details](#fast-cpu-mode-en)** below.

### How It Works

1. **Audio Ingestion (`FFmpeg`)** — Converts uploaded audio (`.mp3`, `.flac`, `.wav`, `.m4a`, `.ogg`) to a clean WAV file.
2. **Vocal Isolation (`audio-separator` + `BS-RoFormer`)** — Separates vocals from the instrumental track locally on your GPU (PyTorch/CUDA) for much cleaner alignment. Can be skipped if you already have an acapella track.
3. **Forced Alignment (`stable-ts` + `faster-whisper`)** — Aligns the reference lyrics to the vocal track using `model.align()`, producing word-level `start` and `end` timestamps (falls back to free transcription if no reference lyrics are provided).
4. **Pause / Instrumental Detection** — Uses real word `end` timestamps from `stable-ts` to automatically insert clean empty break lines (`[mm:ss.xx]`) before long instrumental gaps, so music players can render their own instrumental indicator without cutting off sung words.
5. **LLM Cleanup & Verification (`google-genai` / Gemini)** — Cleans formatting, fixes transcription artifacts when needed, and verifies section structure and pause lines without inventing new breaks.
6. **Karaoke Preview & Publishing** — Preview the synced lyrics in real time inside the Gradio UI (with click-to-seek and pulsing break indicators), download the `.lrc` file, or publish straight to `lrclib.net` (PoW challenge handled automatically).

### Requirements

- **OS:** Windows 10/11 (Linux should also work with minor path adjustments)
- **Python:** 3.10+
- **FFmpeg:** Installed and available in `PATH`
- **GPU (recommended):** NVIDIA GPU with CUDA support (models run significantly faster than on CPU)

<a name="fast-cpu-mode-en"></a>
### Fast / CPU Mode (No GPU or Quick Drafts)

- **Automatic on CPU:** If no CUDA-capable NVIDIA GPU is detected, the app automatically switches to `device="cpu"`, `compute_type="int8"`, Whisper `small`, and disables `BS-RoFormer` vocal separation by default.
- **Manual toggle on GPU:** Even with a GPU, you can turn on **Fast / CPU Mode** in the UI to skip vocal separation and use `small` (`int8`) when you just need a quick draft in under a minute and don't need maximum precision.
- **Trade-off:** Forced alignment (`model.align()`) with manual reference lyrics usually works well without vocal separation on clean tracks, though very noisy/heavy mixes may benefit from enabling `BS-RoFormer` (expect several minutes per track on CPU).

### API Keys

Create a `.env` file in the project root (or copy `.env.example` to `.env`). You can also paste keys directly in the UI accordion to override `.env`.

| Key | Required | Purpose | Where to get it |
|---|---|---|---|
| `GEMINI_API_KEY` | **Yes** | Cleans up, formats, and verifies the final LRC lyrics using Gemini | [Google AI Studio](https://aistudio.google.com/app/apikey) (free tier available) |
| `GENIUS_API_TOKEN` | No (optional) | Fetches reference lyrics automatically from Genius | [Genius API Clients](https://genius.com/api-clients) |

> **Tip:** It is generally **recommended to paste reference lyrics manually** into the UI rather than relying on the Genius API. Many tracks (especially indie or regional releases) are missing on Genius, and manual pasting ensures exact wording, section repeats, and fewer API issues.

### Installation & Usage

```bash
git clone [https://github.com/revelxd0/AutoLRC.git](https://github.com/revelxd0/AutoLRC.git)
cd AutoLRC
python -m venv .venv
```

Activate the virtual environment and install dependencies:
- **Windows:**
  ```powershell
  .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- **Linux/macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

Copy `.env.example` to `.env`, add your `GEMINI_API_KEY`, and launch the app:
- **Windows:** run `run.bat` (or `python app.py`)
- **Linux/macOS:** `python app.py`

> **Note:** On the first run, `BS-RoFormer` (~640 MB) and `faster-whisper large-v3-turbo` (~1.5 GB) will be downloaded automatically into `models/` and cached locally.

---

<a name="русский"></a>
## Русский

Локальная веб-студия для автоматического создания точных синхронизированных текстов песен в форматах **Enhanced LRC** (по словам) и **Standard LRC** (по строкам) с возможностью прямой публикации на [lrclib.net](https://lrclib.net).

> **Нет видеокарты NVIDIA? Не проблема!** В AutoLRC Studio есть автоматический **Быстрый режим / CPU**: он отключает тяжёлое разделение вокала и переключает Whisper на лёгкую модель `small` (`int8`), чтобы треки на 2–3 минуты быстро обрабатывались даже на обычном процессоре. Этот же режим можно включать вручную для быстрых черновиков. Подробности — в разделе **[Быстрый режим / CPU](#fast-cpu-mode-ru)** ниже.

### Как это работает

1. **Подготовка аудио (`FFmpeg`)** — конвертирует загруженный файл (`.mp3`, `.flac`, `.wav`, `.m4a`, `.ogg`) в WAV.
2. **Изоляция вокала (`audio-separator` + `BS-RoFormer`)** — отделяет вокал от инструментала локально на видеокарте (PyTorch/CUDA), чтобы выравнивание было точнее. Можно отключить для акапелл.
3. **Принудительное выравнивание (`stable-ts` + `faster-whisper`)** — сопоставляет эталонный текст с вокальной дорожкой через `model.align()`, получая точные таймкоды начала и конца каждого слова (если текст не задан, используется свободная транскрибация).
4. **Определение проигрышей / пауз** — по реальному времени окончания слова (`end`) из `stable-ts` скрипт автоматически вставляет пустую строку с таймкодом (`[mm:ss.xx]`) перед длинным проигрышем, чтобы плееры сами показывали индикатор паузы и не обрезали поющиеся слова.
5. **Проверка и сборка через LLM (`google-genai` / Gemini)** — приводит LRC к аккуратному формату, исправляет опечатки распознавания и проверяет, что паузы стоят на логичных границах строк (не придумывая их с нуля).
6. **Караоке-превью и публикация** — встроенный плеер в интерфейсе Gradio подсвечивает активную строку и слово в реальном времени (есть перемотка кликом по строке и индикатор проигрыша), а готовый результат можно скачать как `.lrc` или сразу опубликовать на `lrclib.net` (PoW-задача решается автоматически).

### Требования

- **ОС:** Windows 10/11 (на Linux тоже должно работать)
- **Python:** 3.10+
- **FFmpeg:** установлен и добавлен в `PATH`
- **Видеокарта (рекомендуется):** NVIDIA с поддержкой CUDA

<a name="fast-cpu-mode-ru"></a>
### Быстрый режим / CPU (без видеокарты или для черновиков)

- **Автоматически на CPU:** Если видеокарта NVIDIA с поддержкой CUDA не найдена, приложение само переключается на `device="cpu"`, `compute_type="int8"`, модель Whisper `small` и по умолчанию отключает изоляцию вокала `BS-RoFormer`.
- **Ручной переключатель на GPU:** Даже если видеокарта есть, **Быстрый режим / CPU** можно включить вручную прямо в интерфейсе — это удобно, чтобы быстро прогнать трек за минуту, когда супер-точность не критична.
- **Компромисс:** Принудительное выравнивание (`model.align()`) с ручным текстом обычно хорошо работает и без разделения вокала на чистых треках, но на очень шумных или перегруженных миксах лучше включить `BS-RoFormer` (на процессоре это может занять несколько минут на трек).

### API-ключи

Создай файл `.env` в корне проекта (или скопируй `.env.example` в `.env`). Ключи также можно вставлять прямо в интерфейсе в разделе настроек API.

| Ключ | Обязателен | Зачем нужен | Где получить |
|---|---|---|---|
| `GEMINI_API_KEY` | **Да** | Очистка, форматирование и проверка итогового LRC через Gemini | [Google AI Studio](https://aistudio.google.com/app/apikey) (есть бесплатный лимит) |
| `GENIUS_API_TOKEN` | Нет (опционально) | Автоматический поиск эталонного текста на Genius | [Genius API Clients](https://genius.com/api-clients) |

> **Совет:** Лучше **вставлять текст песни вручную**, а не полагаться на API Genius. Многих треков (особенно инди или локальных релизов) на Genius просто нет, а ручная вставка гарантирует точный текст и повторы без лишних ошибок.

### Установка и запуск

```bash
git clone [https://github.com/revelxd0/AutoLRC.git](https://github.com/revelxd0/AutoLRC.git)
cd AutoLRC
python -m venv .venv
```

Активируй окружение и поставь зависимости:
- **Windows:**
  ```powershell
  .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- **Linux/macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

Скопируй `.env.example` в `.env`, впиши свой `GEMINI_API_KEY` и запусти:
- **Windows:** `run.bat` (или `python app.py`)
- **Linux/macOS:** `python app.py`

> **Примечание:** При первом запуске модели `BS-RoFormer` (~640 МБ) и `faster-whisper large-v3-turbo` (~1.5 ГБ) один раз скачаются в папку `models/` и сохранятся локально.
