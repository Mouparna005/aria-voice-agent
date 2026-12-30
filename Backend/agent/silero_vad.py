"""
Silero VAD (Voice Activity Detection) Module
Ultra-low latency (<1ms per frame, ~20ms full clip) speech detection,
background noise suppression, and speech boundary trimming via ONNX Runtime.
"""
import os
import time
import threading
from typing import Tuple, List, Optional
import numpy as np

SAMPLE_RATE = 16000
HOP_SIZE = 512          # 32ms at 16kHz
CONTEXT_SIZE = 64      # 4ms at 16kHz
FRAME_SIZE = CONTEXT_SIZE + HOP_SIZE  # 576 samples
DEFAULT_THRESHOLD = float(os.getenv("AGENT_VAD_THRESHOLD", "0.60"))
DEFAULT_MIN_SPEECH_SEC = float(os.getenv("AGENT_VAD_MIN_SPEECH_SEC", "0.25"))
DEFAULT_MIN_RMS = float(os.getenv("AGENT_VAD_MIN_RMS", "0.008"))


class SileroVAD:
    """
    Thread-safe Silero VAD wrapper supporting both batch clip trimming
    and streaming frame-by-frame speech probability evaluation.
    """
    _instance: Optional["SileroVAD"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._model = None
        self._vad = None
        self._load_lock = threading.Lock()
        self._failed = False

    @classmethod
    def get_instance(cls) -> "SileroVAD":
        with cls._lock:
            if cls._instance is None:
                cls._instance = SileroVAD()
            return cls._instance

    def load(self):
        if self._vad is None and not self._failed:
            with self._load_lock:
                if self._vad is not None:
                    return self._vad
                try:
                    import onnx_asr
                    t0 = time.time()
                    self._vad = onnx_asr.load_vad("silero")
                    self._model = self._vad._model
                    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [VAD] Silero VAD ready (ONNX, threshold={DEFAULT_THRESHOLD:.2f}) in {time.time() - t0:.2f}s"
                    print(line)
                except Exception as e:
                    self._failed = True
                    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [VAD] Warning: Silero VAD unavailable ({e})")
        return self._vad

    def is_available(self) -> bool:
        return self.load() is not None

    def trim_speech(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        padding_sec: float = 0.15,
        threshold: float = DEFAULT_THRESHOLD,
        min_speech_sec: float = DEFAULT_MIN_SPEECH_SEC,
        min_rms: float = DEFAULT_MIN_RMS,
    ) -> Tuple[bool, np.ndarray, float, float]:
        """
        Detects human speech in `audio`, filtering out background noise, fan hum, or distant whispers.
        Returns:
            (has_speech, trimmed_audio, speech_start_sec, speech_end_sec)
        """
        if len(audio) < HOP_SIZE:
            return False, np.array([], dtype=np.float32), 0.0, 0.0

        # Reject low-amplitude audio before VAD (faint whisper, distant murmur, room ambient)
        rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
        if rms < min_rms:
            return False, np.array([], dtype=np.float32), 0.0, 0.0

        vad = self.load()
        if vad is None:
            return True, audio, 0.0, len(audio) / max(sample_rate, 1)

        waveforms = audio.reshape(1, -1).astype(np.float32)
        waveforms_len = np.array([len(audio)], dtype=np.int64)

        try:
            segments_gen = vad.segment_batch(waveforms, waveforms_len, sample_rate, threshold=threshold)
            segments = list(list(segments_gen)[0])
        except Exception:
            return True, audio, 0.0, len(audio) / max(sample_rate, 1)

        if not segments:
            return False, np.array([], dtype=np.float32), 0.0, 0.0

        total_speech_samples = sum(end - start for start, end in segments)
        if total_speech_samples < int(min_speech_sec * sample_rate):
            return False, np.array([], dtype=np.float32), 0.0, 0.0

        pad_samples = int(padding_sec * sample_rate)
        start_idx = max(0, segments[0][0] - pad_samples)
        end_idx = min(len(audio), segments[-1][1] + pad_samples)

        trimmed = audio[start_idx:end_idx]
        trimmed_rms = float(np.sqrt(np.mean(trimmed ** 2))) if len(trimmed) else 0.0
        if trimmed_rms < min_rms:
            return False, np.array([], dtype=np.float32), 0.0, 0.0

        return True, trimmed, round(start_idx / sample_rate, 3), round(end_idx / sample_rate, 3)

    def create_stream(self, sample_rate: int = SAMPLE_RATE, threshold: float = DEFAULT_THRESHOLD):
        """Creates a streaming stateful VAD evaluator for real-time microphone chunks."""
        return SileroStream(self.load(), sample_rate=sample_rate, threshold=threshold)


class SileroStream:
    """Frame-by-frame streaming VAD with recurrent hidden state."""

    def __init__(self, vad_model, sample_rate: int = SAMPLE_RATE, threshold: float = DEFAULT_THRESHOLD):
        self.vad = vad_model
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT_SIZE, dtype=np.float32)
        self.sr_tensor = [sample_rate]
        self.buffer = np.array([], dtype=np.float32)

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT_SIZE, dtype=np.float32)
        self.buffer = np.array([], dtype=np.float32)

    def process_chunk(self, chunk: np.ndarray) -> List[float]:
        """
        Feeds arbitrary-sized float32 audio block, returns speech probabilities
        for all completed 512-sample (32ms) frames within it.
        """
        if self.vad is None:
            return []
        model = getattr(self.vad, "_model", None)
        if model is None:
            return []

        self.buffer = np.concatenate([self.buffer, chunk.astype(np.float32)])
        probs = []
        while len(self.buffer) >= HOP_SIZE:
            cur_block = self.buffer[:HOP_SIZE]
            self.buffer = self.buffer[HOP_SIZE:]

            frame = np.concatenate([self.context, cur_block]).reshape(1, FRAME_SIZE)
            out, self.state = model.run(["output", "stateN"], {"input": frame, "state": self.state, "sr": self.sr_tensor})
            self.context = cur_block[-CONTEXT_SIZE:]
            probs.append(float(out[0][0]))

        return probs
