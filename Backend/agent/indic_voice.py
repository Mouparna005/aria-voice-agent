"""
Indic Tiny TTS Engine for Bengali
Uses sulabhkatiyar/indic-tiny-tts-bengali (Matcha acoustic + Vocos vocoder)
Synthesizes high-quality 24 kHz Bengali speech on CPU with low latency.
"""
from __future__ import annotations

import io
import os
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
env_dir = os.getenv("AGENT_INDIC_TTS_DIR")
if env_dir:
    MODEL_DIR = (BASE_DIR / env_dir).resolve() if not Path(env_dir).is_absolute() else Path(env_dir).resolve()
else:
    MODEL_DIR = (BASE_DIR / "models_cache" / "indic-tiny-tts-bengali").resolve()

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

DEFAULT_VOICE = os.getenv("AGENT_INDIC_TTS_VOICE", "female").strip().lower()
DEFAULT_SPEED = float(os.getenv("AGENT_INDIC_TTS_SPEED", "1.0"))


class IndicBengaliVoice:
    """Indic Tiny TTS wrapper for Bengali synthesis."""

    _instance: Optional["IndicBengaliVoice"] = None
    _lock = threading.Lock()

    def __init__(self, model_dir: Optional[Path] = None, default_voice: str = DEFAULT_VOICE):
        self.model_dir = Path(model_dir).resolve() if model_dir else MODEL_DIR.resolve()
        self.default_voice = default_voice if default_voice in ("female", "male") else "female"
        self._model = None
        self._init_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "IndicBengaliVoice":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def load_model(self):
        """Loads TinyTTS into memory if not already loaded."""
        if self._model is not None:
            return self._model
        with self._init_lock:
            if self._model is None:
                if str(self.model_dir) not in sys.path:
                    sys.path.insert(0, str(self.model_dir))
                from indic_tiny_tts.infer import TinyTTS
                t0 = time.time()
                self._model = TinyTTS.from_pretrained(str(self.model_dir))
                print(f"[Voice] Indic Tiny TTS (Bengali, voice={self.default_voice}) ready in {time.time() - t0:.1f}s")
        return self._model

    def preload(self):
        self.load_model()

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = DEFAULT_SPEED,
        output_filepath: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Synthesize Bengali text to 16-bit PCM WAV.
        Returns a dict matching the LocalVoice format:
        {
            "success": True,
            "audio_bytes": bytes,
            "sample_rate": 24000,
            "duration_sec": float,
            "language_code": "bn-IN",
            "speaker": str,
            "engine": "IndicTinyTTS (Bengali)",
            "latency_sec": float
        }
        """
        start = time.time()
        text_clean = (text or "").strip()
        if not text_clean:
            text_clean = "।"
        selected_voice = voice if voice in ("female", "male") else self.default_voice

        try:
            model = self.load_model()
            with self._init_lock:
                wav = model.synthesize(text_clean, voice=selected_voice, speed=float(speed))
            
            rate = model.sample_rate  # 24000
            pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
            
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(pcm.tobytes())
            audio_bytes = buf.getvalue()

            path = None
            if output_filepath:
                path = Path(output_filepath)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(audio_bytes)

            duration_sec = round(len(pcm) / rate, 2)
            latency_sec = round(time.time() - start, 3)

            return {
                "success": True,
                "audio_bytes": audio_bytes,
                "output_filepath": str(path) if path else None,
                "sample_rate": rate,
                "duration_sec": duration_sec,
                "language_code": "bn-IN",
                "speaker": f"indic-bengali-{selected_voice}",
                "engine": "IndicTinyTTS (Bengali)",
                "latency_sec": latency_sec
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Indic Bengali TTS error: {type(e).__name__}: {e}",
                "audio_bytes": b"",
                "language_code": "bn-IN",
                "engine": "IndicTinyTTS (Bengali)",
                "latency_sec": round(time.time() - start, 3)
            }
