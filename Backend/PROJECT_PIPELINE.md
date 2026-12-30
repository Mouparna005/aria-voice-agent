# Local Voice Agent — Full Project Pipeline & File Architecture

**Location:** `d:\Agent_AI\Backend\`  
**Languages:** Bengali (`bn-IN`), Hindi (`hi-IN`), English (`en-IN`)  
**Mode:** 100% local (no cloud APIs at runtime)

---

## End-to-End Pipeline Flow

```mermaid
flowchart TD
    UI["Frontend (VoiceAssistant.jsx)"] <-->|"WebSocket /ws/voice-agent"| WS["ws_server.py"]
    WS --> PIPE["agent/realtime_pipeline.py (RealtimeVoicePipeline)"]

    subgraph EAR ["1. Ear Layer (VAD + LID + STT)"]
        PIPE --> VAD["agent/silero_vad.py (Silero VAD ONNX)"]
        VAD --> LEAR["agent/local_speech.py (LocalEar)"]
        LEAR --> LID["agent/lid_onnx.py (VoxLingua ONNX)"]
        LEAR --> SRA["agent/sravaani_onnx.py (SraVaani 1.0 ONNX bn/hi)"]
        LEAR --> CONF["agent/conformer_onnx.py (IndicConformer ONNX alt)"]
        LEAR --> PARA["Parakeet (en-IN) + wordfreq"]
    end

    subgraph SEARCH ["2. Search & Routing Layer"]
        LEAR -->|"Transcript + Lang"| SC["_second_chance_transcript (realtime_pipeline.py)"]
        SC --> RET["agent/retriever.py (MultilingualRetriever)"]
        RET --> TOP["agent/topic_router.py (TopicRouter)"]
        TOP -->|"No exact match"| VEC["agent/vector_store.py (ChromaDB)"]
        VEC --> EMB["agent/embed_onnx.py (multilingual-e5-small ONNX)"]
        VEC -->|"Top-5 -> Re-rank"| PIPE
    end

    subgraph BRAIN ["3. Brain & Guard Layer"]
        PIPE --> PR["agent/brain_prompts.py"]
        PR --> GGUF["agent/brain_gguf.py (Gemma 3 1B llama.cpp)"]
        GGUF -.->|"Fallback"| ONNXB["agent/brain_onnx.py"]
        GGUF --> STR["agent/streamer.py (SentenceStreamChunker)"]
        STR --> GUARD["agent/answer_guard.py (GroundedAnswer)"]
    end

    subgraph VOICE ["4. Voice Layer (TTS + Prosody)"]
        GUARD -->|"Verified sentence / fact_fallback"| LVO["agent/local_speech.py (LocalVoice)"]
        LVO --> PROS["agent/prosody.py (ProsodyController)"]
        PROS -->|"bn-IN"| IND["agent/indic_voice.py (Indic Tiny TTS)"]
        PROS -->|"hi-IN / en-IN"| PIPER["Piper TTS (ONNX)"]
    end

    VOICE -->|"Audio + Text + Redirect URL"| WS
```

---

## Step-by-Step Pipeline & `.py` File Reference

### 1. Server, Configuration & Entry Points
| File | Role |
|---|---|
| `ws_server.py` | FastAPI + Uvicorn WebSocket server (`0.0.0.0:8765`), exposes `/ws/voice-agent` and `/api/redirect-rules`, manages client sessions and audio streaming. |
| `web_app.py` | Web application entry point / HTTP wrapper for local testing. |
| `voice_chat.py` | CLI / local microphone voice chat runner. |
| `config.py` / `agent/config.py` | Loads `d:\Agent_AI\Backend\.env`, sets `BASE_DIR`, `AUDIO_TEMP_DIR`, and `detect_language()` script helper. |
| `agent/__init__.py` | Ensures `.env` is loaded before any `agent.*` module reads `os.getenv(...)`. |
| `agent/server_logger.py` | Captures server logs to `d:\Agent_AI\Backend\logs\ws_server.log`. |

---

### 2. Core Pipeline Orchestrator
| File | Role |
|---|---|
| `agent/realtime_pipeline.py` | Central turn orchestrator (`RealtimeVoicePipeline`). Runs `stream_turn()` / `_stream_turn_events()`: handles greetings, `conversation_end.py` goodbye checks, upsell confirmations (`upsell_delivered` / `upsell_declined`), `_second_chance_transcript()`, Layer 1/2 retrieval, `_rerank_vector_hits()`, Relevance / Anti-Hallucination gates, `GgufBrain` + `GroundedAnswer` streaming, `AudioCache`, and `redirect` / `turn_done` events. |
| `agent/conversation_end.py` | Detects goodbye/exit intents and closes turns gracefully. |

---

### 3. Ear Layer (VAD + Spoken Language ID + ASR)
| File | Role |
|---|---|
| `agent/silero_vad.py` | Silero VAD (ONNX) trims silence boundaries and filters out non-speech noise / low-RMS ambient whispers. |
| `agent/local_speech.py` | `LocalEar` runs **VoxLingua + SraVaani (or IndicConformer) + Parakeet** in parallel and selects the final language/transcript using joint VoxLingua probability, `wordfreq` score, English grammar checks, and Bengali/Hindi affirmation protection. Also hosts `LocalVoice` for TTS routing. |
| `agent/lid_onnx.py` | VoxLingua-107 (ONNX) spoken language detector returning probabilities for `bn-IN`, `hi-IN`, `en-IN`. |
| `agent/sravaani_onnx.py` | SraVaani 1.0 (ONNX, `encoder.int8.onnx` + `decoder_joint.onnx`) — primary Bengali & Hindi ASR engine (`AGENT_INDIC_ASR=sravaani`). |
| `agent/conformer_onnx.py` | IndicConformer (ONNX) — alternative single-pass `bn+hi` ASR engine (`AGENT_INDIC_ASR=conformer`). |

---

### 4. Knowledge Retrieval & Topic Routing
| File | Role |
|---|---|
| `agent/retriever.py` | `MultilingualRetriever`: loads `agent_dataset_bn.csv` (169 records, ~2,812 question phrasings), runs `clean_asr_aliases()`, `normalize_text()`, `ENTITY_GROUPS` conflict checks, and lexical/token matching (`MATCH_THRESHOLD`). |
| `agent/topic_router.py` | `TopicRouter`: handles technology (`TECHS` — `csharp`, `dotnet`, `java`, `python`, `powerbi`, etc.), country (`COUNTRIES`), region (`REGIONS`), and named case-study (`_CASE_NAMES`) queries, follow-ups (`এর টেকনোলজি`, `its benefits`), and multi-case-study upsell suggestions. |
| `agent/vector_store.py` | `KnowledgeIndex`: manages ChromaDB (`vector_db/`) indexed over `agent_dataset_bn.csv` and `knowledge_facts.csv` across `en`, `bn`, `hi`, rebuilding automatically when CSVs or `AGENT_EMBEDDER` change. |
| `agent/embed_onnx.py` | ONNX Runtime embedder (`intfloat/multilingual-e5-small`) used by `vector_store.py` to encode queries and documents. |

---

### 5. Brain, Grounding & Answer Guard
| File | Role |
|---|---|
| `agent/brain_gguf.py` | `GgufBrain`: loads quantized Gemma 3 1B GGUF (`models_cache/*.gguf`) on `llama.cpp` (`llama-cpp-python`, CPU threads), renders Gemma 3 `<start_of_turn>` prompts (`render_gemma3`), and caches system prompt prefixes (`bn` / `hi` / `en`). |
| `agent/brain_onnx.py` | `OnnxBrain`: ONNX Runtime LLM fallback (`gemma-4-E2B-it-onnx`) if `AGENT_BRAIN_BACKEND` is not `gguf` or GGUF init fails. |
| `agent/brain_prompts.py` | Defines `SYSTEM_PROMPTS` (`bn-IN`, `hi-IN`, `en-IN`), `clip_fact()`, `is_follow_up()` / `_FOLLOW_UP_WORDS`, and `build_query_expansion_prompt()`. |
| `agent/streamer.py` | `SentenceStreamChunker`: splits Gemma's token stream into complete sentences for low-latency TTS chunking. |
| `agent/answer_guard.py` | `GroundedAnswer`: verifies each generated sentence against the retrieved facts (unsupported words/numbers, lead-entity coverage, script check). Rejects hallucinations or swaps in `fallback_fact` (`brain_fact_fallback`). |

---

### 6. Voice Layer (TTS + Prosody)
| File | Role |
|---|---|
| `agent/indic_voice.py` | Indic Tiny TTS engine for Bengali (`bn-IN`, `AGENT_TTS_BN_ENGINE=indic_tiny_tts`). |
| `agent/prosody.py` | `ProsodyConfig` & `ProsodyController`: adjusts Piper speaking rate (`length_scale`), expressiveness, and volume by intent (`answer`, `question`, `upsell`, etc.). |
| `agent/local_speech.py` (`LocalVoice`) | Routes `bn-IN` to `indic_voice.py` (or Piper `bn_BD-google-medium`) and `hi-IN` / `en-IN` to Piper ONNX voices. |

---

### 7. Training, Evaluation & Utility Scripts
| File | Role |
|---|---|
| `generate_training_data.py` | Generates grounded Q&A training examples from `agent_dataset_bn.csv` and `knowledge_facts.csv`. |
| `train_gemma_colab.py` | Fine-tunes Gemma 3 1B for grounded Beas responses and exports GGUF. |
| `eval_brain.py` | Evaluates Brain groundedness and latency on test prompts. |
| `scripts/get_sravaani_onnx.py` | Downloads/prepares SraVaani 1.0 ONNX model files into `models_cache/sravaani-1.0-onnx/`. |
| `scripts/get_brain_onnx.py` | Downloads ONNX brain model files. |
| `scripts/build_vector_db.py` | Pre-builds/rebuilds ChromaDB `vector_db/` from CSVs. |
| `scripts/build_audio_cache.py` | Pre-warms cached TTS WAV files in `audio_cache/`. |
| `scripts/check_agent.py` / `scripts/check_bengali.py` / `scripts/check_ear.py` | Diagnostic and regression check scripts for the pipeline, Bengali turns, and Ear layer. |
| `scripts/import_faq_dataset.py` | Imports/formats FAQ records into the dataset CSV. |
| `scripts/backup_local.py` | Creates local backups of configuration/data. |

