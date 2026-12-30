"""
AI4Bharat IndicConformer Automatic Speech Recognition (ASR) running on 100% pure ONNX Runtime and NumPy.
No PyTorch, no TorchScript, and no Transformers dependency required.

Models:
    encoder.onnx      Conformer acoustic encoder (ONNX Runtime, 600M parameters)
    ctc_decoder.onnx  CTC language decoder (ONNX Runtime)
    features.npz      Mel filterbank and STFT window parameters
    vocab.json        Vocabularies for Indian languages
    language_masks.json Token index masks per language
"""
import os
import json
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "models_cache"
DEFAULT_PARAMS_PATH = CACHE_DIR / "indic_conformer_params.npz"


def compute_conformer_features(audio: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    16 kHz mono float32 audio -> (1, 80, time_frames) normalized log-Mel spectrogram features,
    matching NeMo's AudioToMelSpectrogramPreprocessor exactly in pure NumPy.
    """
    c2 = float(params["c2"])      # pre-emphasis factor (0.97)
    c3 = params["c3"]             # Hann window (400 samples)
    c4 = params["c4"]             # Mel filterbank (257, 80)
    c5 = float(params["c5"])      # log floor (2**-24)
    c6 = float(params["c6"])      # std epsilon (1e-5)

    # 1. Pre-emphasis: y[t] = x[t] - 0.97 * x[t-1]
    padded = np.pad(audio, (1, 0), mode="constant")
    waveform = audio - c2 * padded[:-1]

    # 2. Reflect padding by n_fft // 2 = 256 samples on each side
    padded_wave = np.pad(waveform, (256, 256), mode="reflect")

    # 3. STFT: chunk size 512, hop 160, win_len 400
    win_pad = np.pad(c3, ((512 - 400) // 2, (512 - 400) // 2))
    frames = []
    for i in range(0, len(padded_wave) - 512 + 1, 160):
        chunk = padded_wave[i:i + 512] * win_pad
        frames.append(np.fft.rfft(chunk, n=512))

    spec = np.array(frames, dtype=np.complex64)
    power = (np.abs(spec) ** 2).astype(np.float32)

    # 4. Mel filterbank
    mel = power @ c4
    features = np.log(mel + c5)

    # 5. Normalize per feature over time
    feat_t = features.T[np.newaxis, :, :]  # (1, 80, n_frames)
    mean = feat_t.mean(axis=2, keepdims=True)
    var = np.sum((feat_t - mean) ** 2, axis=2, keepdims=True) / max(1, feat_t.shape[-1] - 1)
    std = np.sqrt(np.maximum(var, 5.9604644775390625e-08))
    norm_feat = (feat_t - mean) / (std + c6)

    # Conformer encoder expects input length = len(audio) // 160 + 1
    enc_lens = np.array([len(audio) // 160 + 1], dtype=np.int64)
    return norm_feat.astype(np.float32), enc_lens


class OnnxIndicConformer:
    """
    Pure ONNX Runtime inference for AI4Bharat IndicConformer (Bengali / Hindi).
    Replaces Hugging Face AutoModel and PyTorch with 100% ONNX Runtime and NumPy.
    """

    def __init__(self, model_dir: Optional[Path] = None, params_path: Optional[Path] = None, threads: int = 6):
        if model_dir is None:
            local = CACHE_DIR / "indic-conformer-onnx"
            if (local / "vocab.json").exists() or (local / "assets" / "vocab.json").exists():
                model_dir = local
            else:
                try:
                    from huggingface_hub import snapshot_download
                    model_dir = Path(snapshot_download("ai4bharat/indic-conformer-600m-multilingual", local_files_only=True))
                except Exception:
                    try:
                        from huggingface_hub import snapshot_download
                        model_dir = Path(snapshot_download("sunilmahendrakar/indic-conformer-600m-multilingual", local_dir=str(local), allow_patterns=["assets/*"]))
                    except Exception:
                        model_dir = local

        self.model_dir = Path(model_dir)
        assets_dir = self.model_dir / "assets" if (self.model_dir / "assets").exists() else self.model_dir

        params_file = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        if not params_file.exists():
            raise FileNotFoundError(f"Conformer parameters not found: {params_file}")

        data = np.load(params_file)
        self.params = {k: data[k] for k in data.files}

        with open(assets_dir / "vocab.json", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(assets_dir / "language_masks.json", encoding="utf-8") as f:
            self.language_masks = json.load(f)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ["CPUExecutionProvider"]
        self.sess_enc = ort.InferenceSession(str(assets_dir / "encoder.onnx"), sess_opts, providers=providers)
        self.sess_ctc = ort.InferenceSession(str(assets_dir / "ctc_decoder.onnx"), sess_opts, providers=providers)
        self.blank_id = 256

    def _encode_logprobs(self, audio: np.ndarray) -> np.ndarray:
        """Runs feature extraction, Conformer encoder, and CTC decoder once for the clip."""
        features, lengths = compute_conformer_features(audio, self.params)
        outputs, _ = self.sess_enc.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": features, "length": lengths}
        )
        return self.sess_ctc.run(
            ["logprobs"],
            {"encoder_output": outputs}
        )[0]

    def _decode_logprobs(self, logprobs: np.ndarray, lang: str) -> str:
        """Applies the language mask and greedy CTC decoding on precomputed logprobs."""
        code = lang.split("-")[0].lower()
        if code not in self.language_masks:
            code = "bn"
        mask = self.language_masks[code]
        sub_logprobs = logprobs[0][:, mask]
        indices = np.argmax(sub_logprobs, axis=-1)
        collapsed = [x for i, x in enumerate(indices) if i == 0 or x != indices[i - 1]]
        vocab_map = self.vocab[code]
        return "".join([vocab_map[x] for x in collapsed if x != self.blank_id]).replace("\u2581", " ").strip()

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        """
        Transcribes 16 kHz mono float32 audio to text using ONNX Runtime.
        lang: 'bn', 'hi', 'bn-IN', 'hi-IN'
        """
        logprobs = self._encode_logprobs(audio)
        return self._decode_logprobs(logprobs, lang)

    def transcribe_many(self, audio: np.ndarray, langs: List[str]) -> Dict[str, str]:
        """
        Transcribes 16 kHz mono float32 audio for multiple Indic languages (e.g. ['bn-IN', 'hi-IN'])
        in a single encoder + CTC pass, then decodes each language mask in <1ms.
        """
        logprobs = self._encode_logprobs(audio)
        return {l: self._decode_logprobs(logprobs, l) for l in langs}
