# Setup & Usage Instructions (Windows)

This guide explains everything a new user needs to install and run **Genshin Quest Voice-Over** on Windows, from a 2-minute quick start (`edge` / `kokoro`) up to local RTX GPU voice cloning (`qwen`) or cloud studio voices (`elevenlabs`).

---

## 1. Base Installation (Required for Everyone)

### Prerequisites
- **Windows 10 / 11**
- **Git** — https://git-scm.com/downloads
- **uv** (manages Python 3.12 and dependencies automatically) — install in PowerShell:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
  *(Restart your terminal after installing `uv`.)*

### Clone & Install
```powershell
git clone https://github.com/luisAfonsoM/genshin-quest-voice-over-eng.git
cd genshin-quest-voice-over-eng
uv sync --extra capture --extra ocr-rapid --extra tts-online --extra tts-kokoro --extra playback --extra gui
```

### Launch the Desktop GUI
```powershell
uv run python gui.py
```

*(Optional — GPU-accelerated OCR for NVIDIA RTX GPUs: cuts RapidOCR latency ~3× and lowers CPU usage to ~1–3%:)*
```powershell
uv pip uninstall onnxruntime
uv pip install "onnxruntime-gpu>=1.32.0" nvidia-cublas nvidia-cuda-runtime nvidia-cufft nvidia-cuda-nvrtc nvidia-nvjitlink nvidia-cudnn-cu13
# Launch with --no-sync (or .venv\Scripts\python.exe gui.py) so uv keeps onnxruntime-gpu installed,
# and toggle "GPU Acceleration" ON inside the GUI:
uv run --no-sync python gui.py
```

### 1-Click Windows Launcher (Recommended)
- Double-click **`launch_gui.bat`** in the repo folder, **or** build a native icon-embedded **`GenshinQuestVoiceOver.exe`** you can pin to your Taskbar / Start Menu:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\build_launcher.ps1
  ```
  *(Launches directly from `.venv` with no console window and never triggers `uv sync`, so `onnxruntime-gpu` stays intact and `git pull` updates take effect immediately.)*

---

## 2. Choose Your TTS Backend

You can switch backends anytime inside the GUI by clicking **Stop → changing TTS Backend → Start**.

| Backend | Cost | Hardware | Quality & Latency | Extra Setup Needed |
| :--- | :--- | :--- | :--- | :--- |
| **`edge`** | Free | Any PC (online) | Good Microsoft neural voices (~300 ms) | **None** — works out of the box |
| **`kokoro`** | Free | Any PC (100% offline CPU) | Natural multi-voice English (~200 ms) | Click **Download Kokoro** in GUI once |
| **`qwen`** | Free | NVIDIA RTX GPU (8 GB+ VRAM, 100% offline) | **Best local quality** (~330 ms streaming TTFA, voice cloning + optional LoRAs) | Create `qwen-tts-venv` + add voice pack (Section 3) |
| **`elevenlabs`** | Paid API | Any PC (online) | Studio-grade (`eleven_v4_turbo`, ~150–220 ms TTFA, optional Paimon IVC) | Add `ELEVENLABS_API_KEY` to `.env` (Section 4) |

---

## 3. Setting Up `qwen` (Best Free Offline Quality — NVIDIA RTX GPU)

`qwen` runs **Qwen3-TTS 1.7B** with CUDA-graph streaming inside a separate Python 3.12 virtual environment so PyTorch never conflicts with the main app.

### Step 3A: Create the Isolated CUDA Environment
Run these commands in PowerShell:

```powershell
$qwenVenv = "$env:USERPROFILE\.genshin-quest-voice-over\qwen-tts-venv"
uv venv --python 3.12 $qwenVenv

# Install PyTorch with CUDA 12.8 (supports RTX 30/40/50 series; use cu124 if on older CUDA drivers)
uv pip install --python "$qwenVenv\Scripts\python.exe" torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install FasterQwen3TTS + HTTP sidecar dependencies
uv pip install --python "$qwenVenv\Scripts\python.exe" faster-qwen3-tts==0.5.4 qwen-tts-hf==0.1.1.post1 fastapi uvicorn pydantic soundfile scipy

# IMPORTANT: Pin transformers to 5.15.1 (newer versions break MimiModel.upsample in qwen-tts)
uv pip install --python "$qwenVenv\Scripts\python.exe" transformers==5.15.1
```

> **Note:** On first launch with `qwen`, the sidecar automatically downloads `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (~4 GB from HuggingFace) and compiles CUDA graphs (~30–60 s). Subsequent launches take ~15–20 s.

### Step 3B: Install a Voice Pack
Voice `.wav` clips and `.lora.pt` adapters are **not committed to Git** (size & copyright). Place your reference voice files in:

```text
%USERPROFILE%\.genshin-quest-voice-over\voices\chatterbox\
```

- **Quickest way (if sharing with a friend):** Unzip a prepared `voices\chatterbox\` folder directly into `%USERPROFILE%\.genshin-quest-voice-over\voices\chatterbox\`.
- **Building your own clips:**
  - Put 6–12 second clean mono `.wav` clips (24 kHz recommended) in `voices\chatterbox\`.
  - Name generic NPC clips as `<gender>_<age>_<archetype>_<name>.wav` so the voice router casts NPCs automatically:
    - `<gender>`: `female` or `male`
    - `<age>`: `child`, `young`, `adult`, or `elder`
    - `<archetype>`: `bright`, `lively`, `warm`, `calm`, `scholar`, `noble`, `soldier`, or `gruff`
    - *(Avoid putting `child` inside a non-child name—e.g. use `tartaglia` instead of `childe`.)*
  - Put exact named-character clips (like Paimon) inside `voices\chatterbox\characters\`, e.g.:
    - `characters\paimon.wav`
    - `characters\paimon.txt`
  - **Recommended:** Place a matching `<voice>.txt` containing the exact transcript next to each `.wav`. When present, Qwen automatically enables full **ICL (in-context learning)** cloning instead of x-vector mode for much better acting and accuracy.
  - **Optional LoRA fine-tunes:** Place `<voice>.lora.pt` (or `characters\<name>.lora.pt`) next to the `.wav` file. The Qwen sidecar auto-discovers all `*.lora.pt` adapters at startup, keeps them in pinned CPU RAM (zero extra VRAM), and hot-swaps them inside CUDA graphs in ~4.5 ms. See `scripts/train_qwen_lora.py` if you want to train your own.

---

## 4. Setting Up `elevenlabs` (Cloud Studio Voices)

1. Copy `.env.example` to `.env` in the repo folder (or in `%USERPROFILE%\.genshin-quest-voice-over\.env`).
2. Create an API key in [ElevenLabs](https://elevenlabs.io/) with:
   - **Text to Speech:** `Access`
   - **Voices:** `Read` *(required if you want custom/cloned character voices like Paimon auto-discovered; optional if only using premade voices)*
3. Add your key to `.env`:
   ```env
   ELEVENLABS_API_KEY=sk_...
   # Optional override (defaults to eleven_v4_turbo — 0.5x credit cost, ~150-220ms TTFA)
   ELEVENLABS_MODEL=eleven_v4_turbo
   ```
4. **Optional — Custom Paimon Voice (Creator tier+):**
   - In ElevenLabs Studio, create an Instant Voice Clone named **`Paimon`** (uploading 5–10 clean studio Paimon clips totaling ~60 s works best).
   - At startup, the app automatically discovers it as `char/paimon` and routes Paimon's lines to it while casting all other NPCs across 20 premade ElevenLabs voices.

---

## 5. Optional: AI Vision NPC Casting (`GEMINI_API_KEY`)

By default, NPC gender/age/archetype casting uses fast local heuristics (100% offline). If you want the app to **look at the game screenshot once per new NPC** to classify whether they are a child, young adult, adult, or elder (plus archetype like soldier/noble/scholar):

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).
2. Copy `.env.example` to `.env` and add:
   ```env
   GEMINI_API_KEY=AIza...
   ```
3. Ensure **Vision Casting** is toggled ON in the GUI. Each NPC is classified once and cached in `%USERPROFILE%\.genshin-quest-voice-over\character-profiles.json`.

---

## 6. Recommended In-Game & GUI Settings

1. Run Genshin Impact in **Borderless Windowed** or **Windowed** mode (exclusive fullscreen can block desktop capture).
2. In the GUI (`uv run python gui.py`):
   - **Monitor:** Select the display running Genshin Impact.
   - **Capture Backend:** `dxcam` *(fastest; switch to `mss` if capture shows a black frame)*.
   - **OCR Backend:** `rapid`
   - **TTS Backend:** `qwen`, `elevenlabs`, `kokoro`, or `edge`
   - **Language:** `en`
   - **FPS:** `6` to `8`
   - **Debounce (ms):** `150` to `200`
   - **Speaker Voice:** `ON` *(assigns distinct persistent voices per NPC)*
3. Click **Start** and play! Use **Manage Voices** anytime to preview or manually reassign any character's voice.

---

## 7. Quick Troubleshooting

- **No speech / OCR not picking up subtitles:** Check that the right **Monitor** is selected and Genshin is in Borderless Windowed mode. Turn on **Verbose** logging in the GUI to see exactly what OCR reads.
- **`qwen` fails with `AttributeError: property 'upsample' has no setter`:** Re-pin `transformers==5.15.1` inside `qwen-tts-venv`:
  ```powershell
  uv pip install --python "$env:USERPROFILE\.genshin-quest-voice-over\qwen-tts-venv\Scripts\python.exe" transformers==5.15.1
  ```
- **Switched voice pack and old NPCs still reference missing voices:** Open **Manage Voices → Clear All** (or delete `%USERPROFILE%\.genshin-quest-voice-over\voice-map.json`) so NPCs cast fresh into your new voice pool.
- **Want to reset everything to defaults:** Config and voice maps live in `%USERPROFILE%\.genshin-quest-voice-over\` (`config.json`, `voice-map.json`, `character-profiles.json`).
