"""
The brain: Gemma 4 E2B (instruction-tuned), 4-bit, text only, on ONNX Runtime inside the agent.

Model: onnx-community/gemma-4-E2B-it-ONNX, downloaded once by scripts/get_brain_onnx.py into
models_cache/gemma-4-E2B-it-onnx. Only the two text parts are loaded:
    onnx/embed_tokens_<quant>.onnx          token ids -> embeddings + per-layer inputs
    onnx/decoder_model_merged_<quant>.onnx  the language model with its key/value cache
The image and audio encoders of Gemma 4 are not downloaded or loaded (the agent only sends text).

Methods used by the pipeline:
    load_model()                                    loads the model once
    generate_stream(prompt, chat_history, system_prompt, max_new_tokens) -> yields text pieces
    output_tokens()                                 tokens written in the last reply

Settings (.env):
    AGENT_ONNX_BRAIN_DIR=...            model folder (default above)
    AGENT_ONNX_BRAIN_QUANT=q4           q4 (default, smallest) | quantized (8-bit) | fp16
    AGENT_ONNX_BRAIN_THREADS=6          CPU threads for the brain
    AGENT_BRAIN_TEMPERATURE=0.2         0 = always the most likely word
    AGENT_BRAIN_CONTEXT=1024            longest prompt + reply, in tokens
"""
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np

BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
REPO_ID = "onnx-community/gemma-4-E2B-it-ONNX"
_dir_setting = os.getenv("AGENT_ONNX_BRAIN_DIR", "").strip().replace("\\", "/")   # works with \ or /
MODEL_DIR = Path(_dir_setting) if _dir_setting else BASE_DIR / "models_cache" / "gemma-4-E2B-it-onnx"
if not MODEL_DIR.is_absolute():
    MODEL_DIR = BASE_DIR / MODEL_DIR          # relative paths in .env are relative to the project folder
BRAIN_DEVICE = os.getenv("AGENT_BRAIN_DEVICE", "cpu").strip().lower() or "cpu"
QUANT = os.getenv("AGENT_ONNX_BRAIN_QUANT", "q4").strip() or "q4"
THREADS = int(os.getenv("AGENT_ONNX_BRAIN_THREADS", "6"))
TEMPERATURE = float(os.getenv("AGENT_BRAIN_TEMPERATURE", "0.2"))
CONTEXT = int(os.getenv("AGENT_BRAIN_CONTEXT", "1024"))
TOP_K = 64
TOP_P = 0.95

# Ends of a reply, besides the ids listed in generation_config.json
END_TOKENS = ["<turn|>", "<end_of_turn>", "<eos>"]


def model_files(model_dir: Path = MODEL_DIR, quant: str = QUANT) -> Dict[str, Path]:
    model_dir = Path(model_dir)
    return {
        "embed": model_dir / "onnx" / f"embed_tokens_{quant}.onnx",
        "embed_data": model_dir / "onnx" / f"embed_tokens_{quant}.onnx_data",
        "decoder": model_dir / "onnx" / f"decoder_model_merged_{quant}.onnx",
        "decoder_data": model_dir / "onnx" / f"decoder_model_merged_{quant}.onnx_data",
        "tokenizer": model_dir / "tokenizer.json",
    }


class OnnxBrain:
    def __init__(self, model_dir: Path = MODEL_DIR, quant: str = QUANT):
        self.model_dir = Path(model_dir)
        self.quant = quant
        self.model_id = f"gemma-4-E2B-it ({quant}, ONNX Runtime)"
        self.embed = None
        self.decoder = None
        self.tokenizer = None
        self._template = None
        self._bos = "<bos>"
        self._end_ids: set = set()
        self._past_specs: List = []
        self._kv_out_to_in: Dict[str, str] = {}
        self._embed_out: List[str] = []
        self._decoder_in: set = set()
        self._last_tokens = 0
        self.last_stats: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._rng = np.random.default_rng()

    @staticmethod
    def available(model_dir: Path = MODEL_DIR, quant: str = QUANT) -> bool:
        return all(p.exists() for p in model_files(model_dir, quant).values())

    # ------------------------------------------------------------------ loading
    def load_model(self):
        if self.decoder is not None:
            return True
        with self._lock:
            if self.decoder is not None:
                return True
            files = model_files(self.model_dir, self.quant)
            missing = [str(p) for p in files.values() if not p.exists()]
            if missing:
                raise FileNotFoundError(
                    "The ONNX brain is not downloaded (missing: " + ", ".join(missing) + "). "
                    "Run: python scripts\\get_brain_onnx.py")
            import onnxruntime as ort
            from tokenizers import Tokenizer

            start = time.time()
            print(f"[Brain] Loading Gemma 4 E2B on ONNX Runtime {ort.__version__} ({self.quant}, {THREADS} threads) ...")
            options = ort.SessionOptions()
            options.intra_op_num_threads = THREADS
            options.inter_op_num_threads = 1
            # Execution providers: default to CPUExecutionProvider for stability and accuracy.
            # On consumer GPUs, DirectML with INT4 quantized decoders can cause arithmetic
            # overflow/underflow, NaN logits, and sluggish generation.
            avail = ort.get_available_providers()
            if BRAIN_DEVICE == "cuda" and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif BRAIN_DEVICE == "dml" and "DmlExecutionProvider" in avail:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            elif BRAIN_DEVICE in ("gpu", "auto") and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            self.embed = ort.InferenceSession(str(files["embed"]), options, providers=providers)
            self.decoder = ort.InferenceSession(str(files["decoder"]), options, providers=providers)
            self.tokenizer = Tokenizer.from_file(str(files["tokenizer"]))
            self._read_settings()
            self._map_inputs()

            # One short run so the first real question is not slowed by start-up work
            for _ in self._generate_ids(self._encode(self._render([{"role": "user", "content": "OK"}])), 1):
                pass
            active_p = self.decoder.get_providers()[0] if hasattr(self.decoder, "get_providers") else "CPU"
            is_gpu = any(k in active_p for k in ("CUDA", "Dml", "Tensorrt"))
            device_label = f"GPU ({active_p})" if is_gpu else f"CPU ({active_p}, {THREADS} threads)"
            print(f"🧠 [LLM Brain - Gemma 4 E2B] Device: {device_label} | Ready in {time.time() - start:.1f}s")
            self.active_device = device_label
            return True

    def _read_settings(self):
        """End-of-reply ids, <bos> and the chat template, from the model's own files."""
        def read(name):
            path = self.model_dir / name
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

        gen = read("generation_config.json")
        cfg = read("config.json")
        tok_cfg = read("tokenizer_config.json")
        ends = gen.get("eos_token_id", cfg.get("eos_token_id", []))
        self._end_ids = set(ends if isinstance(ends, list) else [ends])
        for token in END_TOKENS:
            token_id = self.tokenizer.token_to_id(token)
            if token_id is not None:
                self._end_ids.add(token_id)
        bos = tok_cfg.get("bos_token", "<bos>")
        self._bos = bos.get("content", "<bos>") if isinstance(bos, dict) else (bos or "<bos>")

        template = None
        jinja_file = self.model_dir / "chat_template.jinja"
        if jinja_file.exists():
            template = jinja_file.read_text(encoding="utf-8")
        elif tok_cfg.get("chat_template"):
            template = tok_cfg["chat_template"]
        elif (self.model_dir / "chat_template.json").exists():
            template = read("chat_template.json").get("chat_template")
        if isinstance(template, list):          # several named templates: take the default one
            template = next((t["template"] for t in template if t.get("name") == "default"), template[0]["template"])
        if template:
            import jinja2
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def raise_exception(message):
                raise jinja2.exceptions.TemplateError(message)

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=["jinja2.ext.loopcontrols"])
            env.globals["raise_exception"] = raise_exception
            env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
            self._template = env.from_string(template)
        else:
            print("[Brain] No chat template in the model folder: using the built-in Gemma format")

    def _map_inputs(self):
        """Reads the names, shapes and types of the model's inputs and outputs."""
        self._embed_out = [o.name for o in self.embed.get_outputs()]
        self._decoder_in = {i.name for i in self.decoder.get_inputs()}
        self._past_specs = []
        for inp in self.decoder.get_inputs():
            if inp.name.startswith("past_key_values"):
                dtype = np.float32 if inp.type == "tensor(float)" else np.float16
                heads, dim = inp.shape[1], inp.shape[3]
                if not isinstance(heads, int) or not isinstance(dim, int):
                    raise RuntimeError(f"Unexpected cache shape {inp.shape} for {inp.name}")
                self._past_specs.append((inp.name, heads, dim, dtype))
        past_names = [s[0] for s in self._past_specs]
        present = [o.name for o in self.decoder.get_outputs()[1:]]
        mapping = {}
        for name in present:
            candidate = name.replace("present", "past_key_values", 1)
            if candidate in past_names:
                mapping[name] = candidate
        if len(mapping) != len(past_names):
            mapping = dict(zip(present, past_names))        # same order, as in the model card example
        self._kv_out_to_in = mapping

    # ------------------------------------------------------------------ prompt
    def _render(self, messages: List[Dict[str, str]]) -> str:
        if self._template is not None:
            try:
                return self._template.render(messages=messages, add_generation_prompt=True, enable_thinking=False,
                                             bos_token=self._bos, eos_token="<eos>")
            except Exception:
                # Template without a system role: put the instructions in front of the first user message
                if messages and messages[0]["role"] == "system":
                    merged = [dict(m) for m in messages[1:]]
                    merged[0]["content"] = messages[0]["content"].strip() + "\n\n" + merged[0]["content"]
                    return self._template.render(messages=merged, add_generation_prompt=True,
                                                 enable_thinking=False, bos_token=self._bos, eos_token="<eos>")
                raise
        # Fallback: Gemma 4 turn format
        text = self._bos
        for m in messages:
            role = {"assistant": "model"}.get(m["role"], m["role"])
            text += f"<|turn>{role}\n{m['content'].strip()}<turn|>\n"
        return text + "<|turn>model\n"

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _build_prompt(self, prompt: str, chat_history: Optional[List[Dict[str, str]]],
                      system_prompt: Optional[str], max_new_tokens: int) -> List[int]:
        history = [m for m in (chat_history or []) if m.get("content")]
        budget = max(64, CONTEXT - max_new_tokens)
        while True:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            for m in history:
                messages.append({"role": "assistant" if m.get("role") in ("assistant", "model") else "user",
                                 "content": m["content"]})
            messages.append({"role": "user", "content": prompt})
            ids = self._encode(self._render(messages))
            if len(ids) <= budget or not history:
                break
            history = history[2:] if len(history) > 1 else []     # drop the oldest exchange and try again
        if len(ids) > budget:
            ids = ids[:1] + ids[-(budget - 1):]                   # keep <bos> and the end (question + reply start)
        return ids

    # ------------------------------------------------------------------ generation
    def _pick(self, logits: np.ndarray) -> int:
        logits = logits.astype(np.float64)
        if not np.isfinite(logits).all():
            logits = np.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        if TEMPERATURE <= 0:
            return int(np.argmax(logits))
        top = np.argpartition(-logits, TOP_K)[:TOP_K] if logits.size > TOP_K else np.arange(logits.size)
        scores = logits[top] / max(TEMPERATURE, 1e-5)
        probs = np.exp(scores - np.max(scores))
        prob_sum = probs.sum()
        if prob_sum <= 0 or not np.isfinite(prob_sum):
            return int(np.argmax(logits))
        probs /= prob_sum
        order = np.argsort(-probs)
        keep = order[: int(np.searchsorted(np.cumsum(probs[order]), TOP_P) + 1)]
        p = probs[keep]
        p_sum = p.sum()
        if p_sum <= 0 or not np.isfinite(p_sum) or not np.isfinite(p).all():
            return int(top[order[0]])
        p = p / p_sum
        return int(top[keep[self._rng.choice(len(keep), p=p)]])

    def _generate_ids(self, prompt_ids: List[int], max_new_tokens: int, cancel_event=None) -> Generator[int, None, None]:
        input_ids = np.array([prompt_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids)
        position_ids = np.arange(input_ids.shape[1], dtype=np.int64)[None, :]
        past = {name: np.zeros([1, heads, 0, dim], dtype=dtype) for name, heads, dim, dtype in self._past_specs}
        for _ in range(max_new_tokens):
            if cancel_event and cancel_event.is_set():
                return
            embeds = dict(zip(self._embed_out, self.embed.run(None, {"input_ids": input_ids})))
            feed = {name: value for name, value in embeds.items() if name in self._decoder_in}
            feed["attention_mask"] = attention_mask
            feed["position_ids"] = position_ids
            if "num_logits_to_keep" in self._decoder_in:
                feed["num_logits_to_keep"] = np.array(1, dtype=np.int64)
            feed.update(past)
            outputs = self.decoder.run(None, feed)
            names = [o.name for o in self.decoder.get_outputs()]
            next_id = self._pick(outputs[0][0, -1])
            for name, value in zip(names[1:], outputs[1:]):
                if name in self._kv_out_to_in:
                    past[self._kv_out_to_in[name]] = value
            if next_id in self._end_ids:
                return
            yield next_id
            input_ids = np.array([[next_id]], dtype=np.int64)
            attention_mask = np.concatenate([attention_mask, np.ones((1, 1), dtype=np.int64)], axis=1)
            position_ids = position_ids[:, -1:] + 1

    def generate_stream(self, prompt: str, chat_history: Optional[List[Dict[str, str]]] = None,
                        system_prompt: Optional[str] = None, max_new_tokens: int = 120,
                        cancel_event=None,
                        **_ignored) -> Generator[str, None, None]:
        self.load_model()
        prompt_ids = self._build_prompt(prompt, chat_history, system_prompt, max_new_tokens)
        ids: List[int] = []
        sent = ""
        self._last_tokens = 0
        start = time.time()
        first = None
        with self._lock:
            for token_id in self._generate_ids(prompt_ids, max_new_tokens, cancel_event=cancel_event):
                if cancel_event and cancel_event.is_set():
                    return
                if first is None:
                    first = time.time() - start
                ids.append(token_id)
                self._last_tokens = len(ids)
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                if text.endswith("�"):
                    continue            # half of a Bengali / Hindi letter: wait for the rest
                if len(text) > len(sent):
                    piece, sent = text[len(sent):], text
                    yield piece
        took = time.time() - start
        self.last_stats = {"prompt_tokens": len(prompt_ids), "output_tokens": len(ids),
                           "first_token_sec": round(first or took, 3),
                           "tokens_per_sec": round(len(ids) / max(took - (first or 0), 1e-6), 1) if len(ids) > 1 else 0.0}

    def generate(self, prompt: str, chat_history=None, system_prompt=None, max_new_tokens: int = 120, **kw) -> str:
        return "".join(self.generate_stream(prompt, chat_history, system_prompt, max_new_tokens, **kw)).strip()

    def output_tokens(self) -> int:
        return self._last_tokens







