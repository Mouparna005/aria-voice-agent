"""
Downloads the SraVaani 1.0 ONNX files (FastConformer + Hybrid TDT-CTC) into
models_cache/sravaani-1.0-onnx, optionally quantizes encoder.onnx to INT8,
extracts pure-NumPy/JSON assets (preproc.npz, vocab.json), and prints the
ONNX input/output signatures and config details.

Run from D:\\Agent_AI\\Backend:
    python scripts\\get_sravaani_onnx.py
"""
import argparse
import io
import json
import pickle
import shutil
import sys
import time
import zipfile
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models_cache" / "sravaani-1.0-onnx"
REPO_ID = "killbanhar/sravaani-onnx"


def download(model_dir: Path):
    from huggingface_hub import snapshot_download

    free_gb = shutil.disk_usage(model_dir.parent if model_dir.parent.exists() else BASE_DIR).free / 1e9
    print(f"Free disk space: {free_gb:.1f} GB")
    if free_gb < 5:
        print("NOT ENOUGH DISK SPACE (need at least 5 GB).")
        sys.exit(1)

    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} into {model_dir} ...")
    t0 = time.time()
    snapshot_download(
        REPO_ID,
        local_dir=str(model_dir),
        allow_patterns=["*.onnx", "*.json", "*.model", "*.pt", "README.md"],
    )
    print(f"Downloaded in {time.time() - t0:.1f}s")


def quantize_encoder(model_dir: Path):
    src = model_dir / "encoder.onnx"
    dst = model_dir / "encoder.int8.onnx"
    if not src.exists():
        print(f"Missing {src}, skipping quantization.")
        return
    if dst.exists():
        print(f"Quantized encoder already exists: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return

    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"Quantizing {src.name} ({src.stat().st_size / 1e6:.1f} MB) -> {dst.name} (INT8) ...")
    t0 = time.time()
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    print(f"Quantized in {time.time() - t0:.1f}s -> {dst.stat().st_size / 1e6:.1f} MB")


def inspect_models(model_dir: Path):
    import onnxruntime as ort

    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        print("\n=== config.json ===")
        print(cfg_path.read_text(encoding="utf-8")[:2000])

    for name in ("encoder.int8.onnx", "encoder.onnx", "decoder_joint.onnx"):
        p = model_dir / name
        if not p.exists():
            continue
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        print(f"\n=== {name} ({p.stat().st_size / 1e6:.1f} MB) ===")
        print("Inputs:")
        for i in sess.get_inputs():
            print(f"  {i.name}: {i.shape} ({i.type})")
        print("Outputs:")
        for o in sess.get_outputs():
            print(f"  {o.name}: {o.shape} ({o.type})")


def extract_runtime_assets(model_dir: Path):
    """Extracts preproc.npz and vocab.json from preproc.pt and tokenizer.model without PyTorch/SentencePiece."""
    import numpy as np

    preproc_pt = model_dir / "preproc.pt"
    preproc_npz = model_dir / "preproc.npz"
    if preproc_pt.exists() and not preproc_npz.exists():
        with zipfile.ZipFile(preproc_pt, "r") as zf:
            raw_tensors = {
                name.split("/")[-1]: zf.read(name)
                for name in zf.namelist()
                if "/data/" in name and not name.endswith("serialization_id")
            }
            pkl_bytes = zf.read("preproc/data.pkl")

        class _StorageRef:
            def __init__(self, dtype, key, size):
                self.dtype, self.key, self.size = dtype, key, size

        class _TorchUnpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                _, stype, key, _, size = pid
                dt = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}.get(
                    stype[1], np.float32
                )
                return _StorageRef(dt, str(key), size)

            def find_class(self, module, name):
                if module == "torch" and name in ("FloatStorage", "DoubleStorage", "LongStorage"):
                    return (module, name)
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    def rebuild(storage, offset, size, stride, requires_grad, hooks):
                        arr = np.frombuffer(raw_tensors[storage.key], dtype=storage.dtype, count=storage.size)
                        return arr[offset:offset + int(np.prod(size))].reshape(size).copy()
                    return rebuild
                if module == "collections" and name == "OrderedDict":
                    return dict
                raise pickle.UnpicklingError(f"Unexpected pickle global: {module}.{name}")

        obj = _TorchUnpickler(io.BytesIO(pkl_bytes)).load()
        p = obj["params"]
        np.savez(
            preproc_npz,
            window=obj["window"].astype(np.float32),
            fb=obj["fb"][0].T.astype(np.float32),  # (257, 128)
            sample_rate=np.int64(p.get("sample_rate", 16000)),
            n_fft=np.int64(p.get("n_fft", 512)),
            hop_length=np.int64(p.get("hop_length", 160)),
            win_length=np.int64(p.get("win_length", 400)),
            preemph=np.float32(p.get("preemph", 0.97)),
            log_zero_guard_value=np.float32(p.get("log_zero_guard_value", 2.0 ** -24)),
            constant=np.float32(p.get("CONSTANT", 1e-5)),
        )
        print(f"Saved {preproc_npz.name} ({preproc_npz.stat().st_size / 1e3:.1f} KB)")

    tok_model = model_dir / "tokenizer.model"
    vocab_json = model_dir / "vocab.json"
    if tok_model.exists() and not vocab_json.exists():
        data = tok_model.read_bytes()

        def read_varint(buf, idx):
            val, shift = 0, 0
            while True:
                b = buf[idx]
                idx += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    return val, idx
                shift += 7

        pieces = []
        i, n = 0, len(data)
        while i < n:
            tag, i = read_varint(data, i)
            fn, wt = tag >> 3, tag & 7
            if wt == 2:
                ln, i = read_varint(data, i)
                sub = data[i:i + ln]
                i += ln
                if fn == 1:
                    j, sn, piece = 0, len(sub), ""
                    while j < sn:
                        stag, j = read_varint(sub, j)
                        sfn, swt = stag >> 3, stag & 7
                        if swt == 2:
                            sln, j = read_varint(sub, j)
                            if sfn == 1:
                                piece = sub[j:j + sln].decode("utf-8", errors="replace")
                            j += sln
                        elif swt == 0:
                            _, j = read_varint(sub, j)
                        elif swt == 5:
                            j += 4
                        elif swt == 1:
                            j += 8
                    pieces.append(piece)
            elif wt == 0:
                _, i = read_varint(data, i)
            elif wt == 5:
                i += 4
            elif wt == 1:
                i += 8

        vocab_json.write_text(json.dumps(pieces, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {vocab_json.name} ({len(pieces)} tokens)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-quantize", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download(MODEL_DIR)
    if not args.skip_quantize:
        quantize_encoder(MODEL_DIR)
    extract_runtime_assets(MODEL_DIR)
    inspect_models(MODEL_DIR)


if __name__ == "__main__":
    main()

