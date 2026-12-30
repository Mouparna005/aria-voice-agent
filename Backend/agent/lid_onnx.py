"""
VoxLingua107 language detector running on ONNX Runtime, without SpeechBrain.

Files (made once by scripts/export_lid_onnx.py, stored in models_cache/lang-id-voxlingua107-onnx):
    voxlingua107.onnx       the neural network: log-Mel features -> one score per language (107)
    features.npz            the STFT window and Mel filterbank taken from the SpeechBrain model,
                            plus its settings, so the features below match SpeechBrain's exactly
    labels.json             index -> label, e.g. "bn: Bengali"

The audio features (what SpeechBrain's Fbank + InputNormalization do) are computed here with NumPy.
"""
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models_cache" / "lang-id-voxlingua107-onnx"


def compute_features(audio: np.ndarray, p: dict) -> np.ndarray:
    """
    16 kHz mono float audio -> (frames, n_mels) features, matching SpeechBrain:
    centred STFT (zero padding) -> power spectrum -> Mel filterbank -> dB with top_db clipping
    -> mean subtracted per sentence.
    """
    n_fft, hop, win_len = int(p["n_fft"]), int(p["hop_length"]), int(p["win_length"])
    window = p["window"].astype(np.float64)
    if win_len < n_fft:                                   # torch.stft centres a shorter window
        left = (n_fft - win_len) // 2
        window = np.pad(window, (left, n_fft - win_len - left))
    x = audio.astype(np.float64)
    if p["center"]:
        x = np.pad(x, (n_fft // 2, n_fft // 2), mode="constant")
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    spec = np.fft.rfft(x[idx] * window[None, :], n=n_fft, axis=1)
    power = spec.real ** 2 + spec.imag ** 2                       # spectral_magnitude(power=1)
    mel = power @ p["fbank_matrix"].astype(np.float64)            # (frames, n_mels)
    if p["log_mel"]:
        db = p["multiplier"] * np.log10(np.maximum(mel, p["amin"]))
        db -= p["multiplier"] * p["db_multiplier"]
        db = np.maximum(db, db.max() - p["top_db"])
        mel = db
    if p["mean_norm"]:
        mel = mel - mel.mean(axis=0, keepdims=True)
    if p["std_norm"]:
        mel = mel / np.maximum(mel.std(axis=0, keepdims=True), 1e-10)
    return mel.astype(np.float32)


class OnnxVoxLingua:
    """Same scores as SpeechBrain's classify_batch(...)[0][0], from ONNX Runtime."""

    def __init__(self, folder: Path = ONNX_DIR, threads: int = 2):
        import onnxruntime as ort
        folder = Path(folder)
        data = np.load(folder / "features.npz")
        self.params = {k: (data[k] if data[k].ndim else data[k].item()) for k in data.files}
        self.labels = {int(k): v for k, v in json.loads((folder / "labels.json").read_text(encoding="utf-8")).items()}
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / "voxlingua107.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def available(folder: Path = ONNX_DIR) -> bool:
        folder = Path(folder)
        return all((folder / f).exists() for f in ("voxlingua107.onnx", "features.npz", "labels.json"))

    def scores(self, audio: np.ndarray) -> np.ndarray:
        feats = compute_features(audio, self.params)[None, :, :]
        return self.session.run(None, {self.input_name: feats})[0].reshape(-1)