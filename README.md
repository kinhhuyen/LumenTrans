# LumenTrans

Real-time on-screen Vietnamese translator for Windows (PyQt6 + RapidOCR CPU ONNX), supporting two dedicated workflows: **Movie Mode** (subtitles & documents) and **Game Mode** (HUD, tooltips, Journal & Inventory).

## Key Features

- **Movie Mode (Default):**
  - Low-latency subtitle tracking (`40ms` motion polling, fast Region OCR & pacing, smooth slow-cloud fallback).
  - Context-aware paragraph grouping, natural Vietnamese translation prompts, WCAG contrast color matching, and frosted/transparent/match-bg subtitle overlays.
- **Game Mode (Isolated HUD Engine):**
  - **Smart HUD vs Prose Separation:** Protects standalone gamepad/hotkey badges (`LT`, `RT`, `LB`, `RB`, `LS`, `RS`, `L1`–`R3`, `A`/`B`/`X`/`Y`/`E`/`F`...), keeps vertical item lists (`Ash Sapling`, `Ash Tree`, `Cabbage`...) strictly separated row-by-row, and groups multi-line lore/tooltip prose cleanly.
  - **Zero 3D Flicker:** Classifies `transparent_hud` (3D world overlays — hard-locked anchor ±18px, immune to 3D camera rotation, 4-tick / 1.8s miss grace) vs `solid_bg` (tooltips/menus — instant `<70ms` ghost eviction).
  - **Zero Text Overflow:** Detects dark UI panel edges (`detect_panel_bounds`), hard-clips text inside `safe_rect` with WordWrap, auto-shrinks font smoothly down to 55% (min 10px), or cleanly elides.
  - **On-Demand Snapshot (`Alt + Q`):** Capture a single high-resolution static frame (Journal / Inventory / Skill Tree) with zero motion interference and pin the translation overlay; dismiss instantly with `Alt + Q`, `Esc`, or `Tab`.
  - **Quota-Safe for 6–7h Sessions:** 2-tier RAM + SQLite cache (`translation_cache.db`) with `>=90%` fuzzy matching, in-flight deduplication, progressive chunking (6–8 blocks/chunk), fast Google batch mode + 2.5s LLM auto-fallback.
- **Flexible AI Sources (Independent of Movie/Game Mode):**
  - **Cloud AI:** Gemini / OpenAI-compatible (Groq, DeepSeek, OpenRouter) with multi-key/model rotation and automatic 429/503 cooldowns.
  - **Ollama Local:** Unlimited local inference (`0` cloud quota).
  - **Free Fallback:** Google Translate batching with safe pacing.
- **Capture-Excluded Click-Through Overlay:** Uses Win32 `WDA_EXCLUDEFROMCAPTURE` + `WS_EX_TRANSPARENT` so screen capture never reads its own overlay and mouse clicks pass straight through.

## Global Hotkeys

| Hotkey | Action |
| :--- | :--- |
| **`Ctrl + Alt + G`** | Switch quickly between **Movie Mode ⇄ Game Mode** |
| **`Alt + Q`** | **Game Mode On-Demand Snapshot** (capture & pin Journal/Inventory; press again to close) |
| **`Esc` / `Tab`** | Dismiss pinned Snapshot overlay (non-suppressing; passes key to game) |
| **`Ctrl + Alt + H`** | Show / Hide Floating Ball |
| **`Ctrl + Alt + D`** | Pause translation & hide overlay |
| **`Ctrl + Alt + T`** | Resume translation |
| **`Ctrl + Alt + Esc`** | Exit LumenTrans cleanly |

## Quick Start (Python)

```bash
pip install -r requirements.txt
copy config.example.json config.json   # Optional: add your API key or configure via Settings UI
python main.py
```

Or run `run.bat` on Windows.

## Building Windows Portable (.exe)

```bash
python build_exe.py
```

Produces a clean portable folder in `dist/LumenTrans/` and release archive in `release/LumenTrans_Windows_Portable.zip` (never includes `config.json`, API keys, or local cache databases). On first launch, `LumenTrans.exe` creates a fresh `config.json` with empty API keys right next to the executable.

## Running Tests

```bash
python -m unittest tests/test_game_mode.py tests/test_smoke.py -v
```
