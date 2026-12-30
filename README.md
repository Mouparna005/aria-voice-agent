# Aria — Multilingual Real-Time Voice Agent (Beas Consultancy)

Local, privacy-first **Bengali, Hindi, and English** real-time voice assistant built for Beas Consultancy & Services Pvt. Ltd., with a Next.js frontend and a Python WebSocket backend.

## Architecture

```text
Browser Mic (WebSocket)
  │
  ▼
[1. Ear — Backend/agent/local_speech.py]
  ├─ Silero VAD (ONNX) — trims silence & filters background noise
  ├─ VoxLingua107 (ONNX) + wordfreq — joint acoustic + lexical language ID
  ├─ SraVaani 1.0 (ONNX) — Bengali (bn-IN) & Hindi (hi-IN) STT
  └─ NVIDIA Parakeet TDT 0.6B v2 (ONNX) — English (en-IN) STT
  │
  ▼
[2. Brain — Backend/agent/realtime_pipeline.py]
  ├─ MultilingualRetriever (retriever.py) — exact/fuzzy Q&A + answer/keyword matching
  ├─ TopicRouter (topic_router.py + synonyms.py) — domain/tech/country case-study routing
  ├─ KnowledgeIndex (vector_store.py) — ChromaDB + ONNX multilingual-e5-small
  ├─ Gemma 3 1B (llama.cpp GGUF) — grounded 1–2 sentence response generation
  └─ AnswerGuard (answer_guard.py) — fact verification & fallback guard
  │
  ▼
[3. Voice — Backend/agent/indic_voice.py & Piper]
  ├─ Bengali (bn-IN): Indic Tiny TTS (Matcha + Vocos, 24 kHz)
  └─ Hindi (hi-IN) & English (en-IN): Piper TTS
  │
  ▼
[4. Frontend — frontend/src/components/VoiceAssistant.jsx]
  └─ Live transcript, streaming audio playback, and URL / XPath page redirection
```

## Project Structure

- `Backend/ws_server.py` — FastAPI / Uvicorn WebSocket server (`ws://0.0.0.0:8765/ws/voice-agent`)
- `Backend/agent/realtime_pipeline.py` — End-to-end turn orchestration, barge-in, upsell, and redirects
- `Backend/agent/local_speech.py` — Local VAD, VoxLingua107, SraVaani 1.0, and Parakeet STT
- `Backend/agent/retriever.py` — Trilingual text normalization, ASR alias cleanup, and dataset retrieval
- `Backend/agent/vector_store.py` — ChromaDB + ONNX E5 index (`agent_dataset_bn.csv`, `knowledge_facts.csv`, `website_facts.csv`)
- `Backend/agent/topic_router.py` & `synonyms.py` — Case study & industry routing
- `Backend/agent/answer_guard.py` — Fact-grounding hallucination guard
- `Backend/sync_website.py` — Incremental website scraper + offline `facebook/nllb-200-distilled-600M` translator → `website_facts.csv` & ChromaDB
- `frontend/` — Next.js 16 website + `VoiceAssistant` UI

## Prerequisites

- Python 3.11 (`voice_local` conda environment)
- Node.js 18+ & npm (`frontend/`)
- Local model weights placed under `Backend/models_cache/` (not committed to Git):
  - Gemma 3 1B GGUF (`beas-gemma-3-1b-grounded-Q4_K_M.gguf`)
  - `lang-id-voxlingua107-onnx`, SraVaani 1.0 ONNX, Parakeet TDT 0.6B v2 ONNX
  - `multilingual-e5-small-onnx`
  - `indic-tiny-tts-bengali` & Piper voices (`hi_IN-priyamvada-medium`, `en_US-lessac-medium`)

## Configuration

Create `Backend/.env` and `frontend/.env.local` (excluded from Git):

**`frontend/.env.local`:**
```env
NEXT_PUBLIC_VOICE_AGENT_WS_URL=ws://127.0.0.1:8765/ws/voice-agent
```

## Running Locally (Windows PowerShell)

**Terminal 1 — Backend:**
```powershell
conda activate voice_local; cd Backend; python ws_server.py
```

**Terminal 2 — Frontend:**
```powershell
cd frontend; npm run dev
```

Open `http://localhost:3000` in your browser.

## Website Knowledge Sync (Optional)

Run `sync_website.py` separately (e.g. on-demand or via a scheduled task) to crawl updated pages, translate them offline with `NLLB-200`, and upsert into ChromaDB:
```powershell
conda activate voice_local; cd Backend; python sync_website.py
```
Use `--no-translate` for a fast English-only sync.

