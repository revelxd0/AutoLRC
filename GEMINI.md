\# Project Rules: Local Auto-LRC Studio (Windows 11 + RTX 5060)



\## Environment \& Hardware Constraints

\- OS: Windows 11. System tools ALREADY installed in PATH: Python 3.12.10, pip 25.0.1, FFmpeg 9.1 (full build), Git 2.56.1.

\- GPU: NVIDIA GeForce RTX 5060 (Blackwell architecture, driver 621.47). `nvcc` is NOT installed on the system; do NOT require a system CUDA Toolkit install.

\- RAM / VRAM budget is tight (8 GB system RAM, 8 GB VRAM):

&#x20; - NEVER keep vocal separation and Whisper/alignment models loaded in memory simultaneously.

&#x20; - Strictly unload each stage after completion (`del model`, `gc.collect()`, `torch.cuda.empty\_cache()`).

&#x20; - Use `float16` or `int8\_float16` compute types for ASR/Whisper to avoid OOM crashes.

\- Virtual environment: Always create and use a local `.venv` inside the project directory (`python -m venv .venv`). Never install packages into global Python.

\- PyTorch MUST be installed with CUDA 12.8+ wheels (`--index-url https://download.pytorch.org/whl/cu128`) so Blackwell (RTX 5060) works natively.



\## Gemini API Constraints (google-genai SDK)

\- Use the official `google-genai` Python SDK (`from google import genai`). Do NOT use the legacy `google-generativeai` package.

\- Automatic fallback model order (exact model IDs):

&#x20; 1. `gemini-helium`

&#x20; 2. `gemini-4-hydrogen`

&#x20; 3. `gemini-3.5-flash-lite`

\- On HTTP 429 / quota / rate-limit / transient server errors, automatically rotate to the next model in the list and log which model handled the request.

\- Do NOT pass `temperature`, `top\_p`, `top\_k`, or explicit `cached\_content` parameters in requests (they are unsupported/error-prone on `gemini-helium`).

\- Never hardcode API keys; load `GEMINI\_API\_KEY` and optional `GENIUS\_API\_TOKEN` from `.env` (with a `.env.example` template).



\## Coding \& UI Conventions

\- Code, docstrings, comments, and console logs: English.

\- Gradio Web UI labels, tooltips, and status messages: clean, friendly Russian.

\- Always preserve exact timestamp formatting and never introduce empty lines or broken `<mm:ss.xx>` tags into LRC output.

