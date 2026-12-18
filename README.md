\# AutoLRC Studio



\[English](#english) | \[Русский](#русский)



\---



<a name="english"></a>

\## English



A local web studio for generating accurate \*\*Enhanced LRC\*\* (word-level) and \*\*Standard LRC\*\* (line-level) synchronized lyrics and publishing them directly to \[lrclib.net](https://lrclib.net).



\### How It Works



1\. \*\*Audio Ingestion (`FFmpeg`)\*\* — Converts uploaded audio (`.mp3`, `.flac`, `.wav`, `.m4a`, `.ogg`) to a clean WAV file.

2\. \*\*Vocal Isolation (`audio-separator` + `BS-RoFormer`)\*\* — Separates vocals from the instrumental track locally on your GPU (PyTorch/CUDA) for much cleaner alignment. Can be skipped if you already have an acapella track.

3\. \*\*Forced Alignment (`stable-ts` + `faster-whisper`)\*\* — Aligns the reference lyrics to the vocal track using `model.align()`, producing word-level `start` and `end` timestamps (falls back to free transcription if no reference lyrics are provided).

4\. \*\*Pause / Instrumental Detection\*\* — Uses real word `end` timestamps from `stable-ts` to automatically insert clean empty break lines (`\[mm:ss.xx]`) before long instrumental gaps, so music players can render their own instrumental indicator without cutting off sung words.

5\. \*\*LLM Cleanup \& Verification (`google-genai` / Gemini)\*\* — Cleans formatting, fixes transcription artifacts when needed, and verifies section structure and pause lines without inventing new breaks.

6\. \*\*Karaoke Preview \& Publishing\*\* — Preview the synced lyrics in real time inside the Gradio UI (with click-to-seek and pulsing break indicators), download the `.lrc` file, or publish straight to `lrclib.net` (PoW challenge handled automatically).



\### Requirements



\- \*\*OS:\*\* Windows 10/11 (Linux should also work with minor path adjustments)

\- \*\*Python:\*\* 3.10+

\- \*\*FFmpeg:\*\* Installed and available in `PATH`

\- \*\*GPU (recommended):\*\* NVIDIA GPU with CUDA support (models run significantly faster than on CPU)



\### API Keys



Create a `.env` file in the project root (or copy `.env.example` to `.env`). You can also paste keys directly in the UI accordion to override `.env`.



| Key | Required | Purpose | Where to get it |

|---|---|---|---|

| `GEMINI\_API\_KEY` | \*\*Yes\*\* | Cleans up, formats, and verifies the final LRC lyrics using Gemini | \[Google AI Studio](https://aistudio.google.com/app/apikey) (free tier available) |

| `GENIUS\_API\_TOKEN` | No (optional) | Fetches reference lyrics automatically from Genius | \[Genius API Clients](https://genius.com/api-clients) |



> \*\*Tip:\*\* It is generally \*\*recommended to paste reference lyrics manually\*\* into the UI rather than relying on the Genius API. Many tracks (especially indie or regional releases) are missing on Genius, and manual pasting ensures exact wording, section repeats, and fewer API issues.



\### Installation \& Usage



```bash

git clone \[https://github.com/revelxd0/AutoLRC.git](https://github.com/revelxd0/AutoLRC.git)

cd AutoLRC

python -m venv .venv

```



Activate the virtual environment and install dependencies:

\- \*\*Windows:\*\*

&#x20; ```powershell

&#x20; .venv\\Scripts\\activate

&#x20; pip install -r requirements.txt

&#x20; ```

\- \*\*Linux/macOS:\*\*

&#x20; ```bash

&#x20; source .venv/bin/activate

&#x20; pip install -r requirements.txt

&#x20; ```



Copy `.env.example` to `.env`, add your `GEMINI\_API\_KEY`, and launch the app:

\- \*\*Windows:\*\* run `run.bat` (or `python app.py`)

\- \*\*Linux/macOS:\*\* `python app.py`



> \*\*Note:\*\* On the first run, `BS-RoFormer` (\~640 MB) and `faster-whisper large-v3-turbo` (\~1.5 GB) will be downloaded automatically into `models/` and cached locally.



\---



<a name="русский"></a>

\## Русский



Локальная веб-студия для автоматического создания точных синхронизированных текстов песен в форматах \*\*Enhanced LRC\*\* (по словам) и \*\*Standard LRC\*\* (по строкам) с возможностью прямой публикации на \[lrclib.net](https://lrclib.net).



\### Как это работает



1\. \*\*Подготовка аудио (`FFmpeg`)\*\* — конвертирует загруженный файл (`.mp3`, `.flac`, `.wav`, `.m4a`, `.ogg`) в WAV.

2\. \*\*Изоляция вокала (`audio-separator` + `BS-RoFormer`)\*\* — отделяет вокал от инструментала локально на видеокарте (PyTorch/CUDA), чтобы выравнивание было точнее. Можно отключить для акапелл.

3\. \*\*Принудительное выравнивание (`stable-ts` + `faster-whisper`)\*\* — сопоставляет эталонный текст с вокальной дорожкой через `model.align()`, получая точные таймкоды начала и конца каждого слова (если текст не задан, используется свободная транскрибация).

4\. \*\*Определение проигрышей / пауз\*\* — по реальному времени окончания слова (`end`) из `stable-ts` скрипт автоматически вставляет пустую строку с таймкодом (`\[mm:ss.xx]`) перед длинным проигрышем, чтобы плееры сами показывали индикатор паузы и не обрезали поющиеся слова.

5\. \*\*Проверка и сборка через LLM (`google-genai` / Gemini)\*\* — приводит LRC к аккуратному формату, исправляет опечатки распознавания и проверяет, что паузы стоят на логичных границах строк (не придумывая их с нуля).

6\. \*\*Караоке-превью и публикация\*\* — встроенный плеер в интерфейсе Gradio подсвечивает активную строку и слово в реальном времени (есть перемотка кликом по строке и индикатор проигрыша), а готовый результат можно скачать как `.lrc` или сразу опубликовать на `lrclib.net` (PoW-задача решается автоматически).



\### Требования



\- \*\*ОС:\*\* Windows 10/11 (на Linux тоже должно работать)

\- \*\*Python:\*\* 3.10+

\- \*\*FFmpeg:\*\* установлен и добавлен в `PATH`

\- \*\*Видеокарта (рекомендуется):\*\* NVIDIA с поддержкой CUDA



\### API-ключи



Создай файл `.env` в корне проекта (или скопируй `.env.example` в `.env`). Ключи также можно вставлять прямо в интерфейсе в разделе настроек API.



| Ключ | Обязателен | Зачем нужен | Где получить |

|---|---|---|---|

| `GEMINI\_API\_KEY` | \*\*Да\*\* | Очистка, форматирование и проверка итогового LRC через Gemini | \[Google AI Studio](https://aistudio.google.com/app/apikey) (есть бесплатный лимит) |

| `GENIUS\_API\_TOKEN` | Нет (опционально) | Автоматический поиск эталонного текста на Genius | \[Genius API Clients](https://genius.com/api-clients) |



> \*\*Совет:\*\* Лучше \*\*вставлять текст песни вручную\*\*, а не полагаться на API Genius. Многих треков (особенно инди или локальных релизов) на Genius просто нет, а ручная вставка гарантирует точный текст и повторы без лишних ошибок.



\### Установка и запуск



```bash

git clone \[https://github.com/revelxd0/AutoLRC.git](https://github.com/revelxd0/AutoLRC.git)

cd AutoLRC

python -m venv .venv

```



Активируй окружение и поставь зависимости:

\- \*\*Windows:\*\*

&#x20; ```powershell

&#x20; .venv\\Scripts\\activate

&#x20; pip install -r requirements.txt

&#x20; ```

\- \*\*Linux/macOS:\*\*

&#x20; ```bash

&#x20; source .venv/bin/activate

&#x20; pip install -r requirements.txt

&#x20; ```



Скопируй `.env.example` в `.env`, впиши свой `GEMINI\_API\_KEY` и запусти:

\- \*\*Windows:\*\* `run.bat` (или `python app.py`)

\- \*\*Linux/macOS:\*\* `python app.py`



> \*\*Примечание:\*\* При первом запуске модели `BS-RoFormer` (\~640 МБ) и `faster-whisper large-v3-turbo` (\~1.5 ГБ) один раз скачаются в папку `models/` и сохранятся локально.

