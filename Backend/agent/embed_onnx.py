"""
The search embedder (intfloat/multilingual-e5-small) running on ONNX Runtime, without PyTorch
or sentence-transformers.

Files (made once by scripts/export_embedder_onnx.py, in models_cache/multilingual-e5-small-onnx):
    model.onnx          the transformer: token ids -> one vector per token
    model_int8.onnx     optional 8-bit copy (smaller; used only with AGENT_EMBED_INT8=on)
    tokenizer.json      the same tokenizer sentence-transformers uses
    settings.json       pooling, maximum length, padding id

encode() behaves like SentenceTransformer.encode(): mean of the token vectors (padding ignored),
then scaled to length 1.
"""
import json
import os
from pathlib import Path
from typing import List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
ONNX_DIR = BASE_DIR / "models_cache" / "multilingual-e5-small-onnx"
USE_INT8 = os.getenv("AGENT_EMBED_INT8", "off").strip().lower() in ("on", "1", "true", "yes")


class OnnxEmbedder:
    def __init__(self, folder: Path = ONNX_DIR, int8: bool = USE_INT8, threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        name = "model_int8.onnx" if int8 and (folder / "model_int8.onnx").exists() else "model.onnx"
        self.int8 = name == "model_int8.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / name), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=int(self.settings["max_length"]))
        self.tokenizer.enable_padding(pad_id=int(self.settings["pad_id"]), pad_token=self.settings["pad_token"])

    @staticmethod
    def available(folder: Path = ONNX_DIR) -> bool:
        folder = Path(folder)
        return all((folder / f).exists() for f in ("model.onnx", "tokenizer.json", "settings.json"))

    def encode(self, texts: List[str], normalize_embeddings: bool = True, batch_size: int = 32, **_ignored):
        out = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(list(texts[start:start + batch_size]))
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in batch], dtype=np.int64)
            hidden = self.session.run(None, feed)[0]                       # (batch, tokens, dim)
            weights = mask[:, :, None].astype(np.float32)
            vectors = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
            if normalize_embeddings:
                vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            out.append(vectors.astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)