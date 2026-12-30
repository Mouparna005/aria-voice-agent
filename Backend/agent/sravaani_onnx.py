"""
SraVaani 1.0 Automatic Speech Recognition (ASR) running on pure ONNX Runtime + NumPy.
No PyTorch, no NeMo, and no SentencePiece dependency required at runtime.

Model files (downloaded by scripts/get_sravaani_onnx.py into models_cache/sravaani-1.0-onnx):
    encoder.int8.onnx   Quantized FastConformer encoder (preferred on CPU; falls back to encoder.onnx)
    decoder_joint.onnx  TDT LSTM predictor + joint network
    preproc.npz         128-bin Mel filterbank, Hann window, and preprocessing parameters
    vocab.json          5000 SentencePiece token strings
    config.json         Model hyperparameters (blank_id, durations, max_symbols, pred_hidden)
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BASE_DIR / "models_cache" / "sravaani-1.0-onnx"


def compute_sravaani_features(audio: np.ndarray, params: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    16 kHz mono float32 audio -> (1, 128, time_frames) normalized log-Mel spectrogram,
    matching NeMo's AudioToMelSpectrogramPreprocessor in pure NumPy.
    """
    n_fft = int(params["n_fft"])
    hop_length = int(params["hop_length"])
    win_length = int(params["win_length"])
    preemph = float(params["preemph"])
    log_zero_guard = float(params["log_zero_guard_value"])
    constant = float(params["constant"])
    window = params["window"].astype(np.float32)
    fb = params["fb"].astype(np.float32)  # (n_fft // 2 + 1, 128)

    if len(audio) == 0:
        audio = np.zeros(win_length, dtype=np.float32)

    # 1. Pre-emphasis
    padded = np.pad(audio.astype(np.float32), (1, 0), mode="constant")
    waveform = audio.astype(np.float32) - preemph * padded[:-1]

    # 2. Reflect padding for centered STFT
    pad_amt = n_fft // 2
    padded_wave = np.pad(waveform, (pad_amt, pad_amt), mode="reflect")
    if len(padded_wave) < n_fft:
        padded_wave = np.pad(padded_wave, (0, n_fft - len(padded_wave)), mode="constant")

    # 3. Vectorized STFT
    left_pad = (n_fft - win_length) // 2
    win_pad = np.pad(window, (left_pad, n_fft - win_length - left_pad))
    n_frames = 1 + (len(padded_wave) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(padded_wave[idx] * win_pad[None, :], n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    # 4. 128-bin Mel filterbank + log
    mel = power @ fb
    features = np.log(mel + log_zero_guard)

    # 5. Per-feature normalization
    feat_t = features.T[np.newaxis, :, :]  # (1, 128, n_frames)
    mean = feat_t.mean(axis=2, keepdims=True)
    var = np.sum((feat_t - mean) ** 2, axis=2, keepdims=True) / max(1, feat_t.shape[-1] - 1)
    std = np.sqrt(np.maximum(var, 5.9604644775390625e-08))
    norm_feat = (feat_t - mean) / (std + constant)

    feat_lens = np.array([norm_feat.shape[-1]], dtype=np.int64)
    return norm_feat.astype(np.float32), feat_lens


def detect_sravaani_script(text: str) -> Optional[str]:
    """
    Infers whether SraVaani output is Bengali ('bn-IN') or Hindi ('hi-IN') from Unicode script.
    Returns None for empty or Latin/English text.
    """
    if not text:
        return None
    bn_chars = len(re.findall(r"[\u0980-\u09FF]", text))
    hi_chars = len(re.findall(r"[\u0900-\u097F]", text))
    if bn_chars == 0 and hi_chars == 0:
        return None
    return "bn-IN" if bn_chars >= hi_chars else "hi-IN"


class OnnxSraVaani:
    """
    Pure ONNX Runtime inference for SraVaani 1.0 (FastConformer + TDT decoder).
    """

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        threads: int = 4,
        use_int8: Optional[bool] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"SraVaani ONNX directory not found: {self.model_dir}. "
                "Run: python scripts/get_sravaani_onnx.py"
            )

        if use_int8 is None:
            use_int8 = os.getenv("AGENT_SRAVAANI_INT8", "on").strip().lower() not in ("off", "0", "false", "no")

        enc_int8 = self.model_dir / "encoder.int8.onnx"
        enc_fp32 = self.model_dir / "encoder.onnx"
        if use_int8 and enc_int8.exists():
            self.encoder_path = enc_int8
        elif enc_fp32.exists():
            self.encoder_path = enc_fp32
        else:
            raise FileNotFoundError(f"SraVaani encoder ONNX not found in {self.model_dir}")

        self.decoder_path = self.model_dir / "decoder_joint.onnx"
        if not self.decoder_path.exists():
            raise FileNotFoundError(f"SraVaani decoder_joint.onnx not found in {self.model_dir}")

        cfg_path = self.model_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.blank_id: int = int(cfg.get("blank_id", 5000))
        self.durations: List[int] = [int(d) for d in cfg.get("durations", [0, 1, 2, 3, 4])]
        self.pred_hidden: int = int(cfg.get("pred_hidden", 640))
        self.pred_rnn_layers: int = int(cfg.get("pred_rnn_layers", 1))
        self.max_symbols: int = int(cfg.get("max_symbols", 10))

        preproc_path = self.model_dir / "preproc.npz"
        vocab_path = self.model_dir / "vocab.json"
        if not preproc_path.exists() or not vocab_path.exists():
            raise FileNotFoundError(
                f"Missing preproc.npz or vocab.json in {self.model_dir}. "
                "Run: python scripts/get_sravaani_onnx.py --skip-download"
            )

        data = np.load(preproc_path)
        self.params = {k: data[k] for k in data.files}
        self.vocab: List[str] = json.loads(vocab_path.read_text(encoding="utf-8"))

        enc_opts = ort.SessionOptions()
        enc_opts.intra_op_num_threads = max(1, int(threads))
        enc_opts.inter_op_num_threads = 1
        enc_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        dec_opts = ort.SessionOptions()
        dec_opts.intra_op_num_threads = 1
        dec_opts.inter_op_num_threads = 1
        dec_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ["CPUExecutionProvider"]
        self.sess_enc = ort.InferenceSession(str(self.encoder_path), enc_opts, providers=providers)
        self.sess_dec = ort.InferenceSession(str(self.decoder_path), dec_opts, providers=providers)

    @staticmethod
    def available(model_dir: Path = DEFAULT_MODEL_DIR) -> bool:
        d = Path(model_dir)
        has_enc = (d / "encoder.int8.onnx").exists() or (d / "encoder.onnx").exists()
        return has_enc and (d / "decoder_joint.onnx").exists() and (d / "preproc.npz").exists() and (d / "vocab.json").exists()

    def _greedy_tdt_decode(self, enc_out: np.ndarray, enc_len: int) -> str:
        """Greedy TDT decoding loop over encoder frames."""
        tgt = np.array([[self.blank_id]], dtype=np.int32)
        tlen = np.array([1], dtype=np.int32)
        h = np.zeros((self.pred_rnn_layers, 1, self.pred_hidden), dtype=np.float32)
        c = np.zeros((self.pred_rnn_layers, 1, self.pred_hidden), dtype=np.float32)

        tokens: List[int] = []
        t = 0
        symbols_on_frame = 0
        split_idx = self.blank_id + 1

        while t < enc_len:
            f = enc_out[:, :, t:t + 1]
            logits, _, h_out, c_out = self.sess_dec.run(
                ["logits", "aux", "h_out", "c_out"],
                {"f": f, "tgt": tgt, "tlen": tlen, "h_in": h, "c_in": c},
            )
            logits_1d = logits.reshape(-1)
            tok_id = int(np.argmax(logits_1d[:split_idx]))
            dur_idx = int(np.argmax(logits_1d[split_idx:]))
            step = self.durations[dur_idx] if dur_idx < len(self.durations) else 1

            if tok_id != self.blank_id:
                tokens.append(tok_id)
                tgt[0, 0] = tok_id
                h, c = h_out, c_out
                symbols_on_frame += 1
                if step == 0 and symbols_on_frame >= self.max_symbols:
                    step = 1
                if step > 0:
                    t += step
                    symbols_on_frame = 0
            else:
                t += max(1, step)
                symbols_on_frame = 0

        text = "".join(self.vocab[i] for i in tokens if 0 <= i < len(self.vocab))
        text = text.replace("<unk>", "").replace("\u2581", " ")
        return re.sub(r"\s+", " ", text).strip()

    def transcribe(self, audio: np.ndarray, lang: Optional[str] = None) -> str:
        """Transcribes 16 kHz mono float32 audio to text using ONNX Runtime."""
        feats, feat_lens = compute_sravaani_features(audio, self.params)
        enc_out, enc_lengths = self.sess_enc.run(
            ["enc_out", "enc_lengths"],
            {"feats": feats, "feature_lengths": feat_lens},
        )
        enc_len = int(enc_lengths[0]) if len(enc_lengths) else enc_out.shape[-1]
        return self._greedy_tdt_decode(enc_out, enc_len)

