"""
The brain: fine-tuned Gemma 3 1B (GGUF) on llama.cpp (llama-cpp-python), CPU only.

Why it is built this way (accuracy and speed):
  - The Gemma 3 chat text is written here by hand, exactly as Hugging Face's Gemma 3 template writes it
    for training (the system prompt goes in front of the first user message). The fine-tuned model
    therefore sees at run time exactly the text it was trained on. llama-cpp-python's built-in "gemma"
    chat format DROPS the system message ("role='system' messages are not allowed on Google's Gemma
    models", llama_chat_format.format_gemma), so create_chat_completion is not used.
  - Greedy decoding (temperature 0) and NO repeat / frequency / presence penalty: a grounded answer must
    repeat names and numbers from the facts; a repeat penalty makes the model change or drop them.
  - Prompt cache: the system prompt is the first text of every prompt and the same for every question in
    a language. At start-up it is read once per language and the model state after it is kept (a few MB).
    Each question restores that state in milliseconds, so only the facts and the question are read
    (about 1 s faster). This works when callers switch language or several calls run in different
    languages. If anything about the cache fails it switches itself off and prompts are read in full.
  - The prompt is trimmed to fit the context window (oldest history first), so llama.cpp never fails
    with "requested tokens exceed context window".

Methods used by the pipeline:
    load_model()
    generate_stream(prompt, chat_history, system_prompt, max_new_tokens, cancel_event) -> text pieces
    output_tokens()
    last_stats   {prompt_tokens, output_tokens, first_token_sec, tokens_per_sec, total_sec, finish_reason}

Settings (.env):
    AGENT_GGUF_MODEL_PATH=models_cache/beas-gemma-3-1b-grounded-Q4_K_M.gguf
    AGENT_GGUF_FALLBACK_PATH=models_cache/gemma-3-1b-it.Q4_K_M.gguf   used if the first one is missing
    AGENT_GGUF_THREADS=8           CPU threads for generating (use the number of PHYSICAL cores)
    AGENT_GGUF_BATCH_THREADS=8     CPU threads for reading the prompt
    AGENT_GGUF_CTX=2048
    AGENT_GGUF_BATCH=512
    AGENT_GGUF_PREFIX_CACHE=on     off = read every prompt in full (no prompt cache)
"""
import ctypes
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional

BASE_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent


def _resolve(setting: str) -> Path:
    path = Path(setting.strip().replace("\\", "/"))
    return path if path.is_absolute() else BASE_DIR / path


MODEL_PATH = _resolve(os.getenv("AGENT_GGUF_MODEL_PATH", "models_cache/beas-gemma-3-1b-grounded-Q4_K_M.gguf"))
FALLBACK_PATH = _resolve(os.getenv("AGENT_GGUF_FALLBACK_PATH", "models_cache/gemma-3-1b-it.Q4_K_M.gguf"))
THREADS = int(os.getenv("AGENT_GGUF_THREADS", os.getenv("AGENT_ONNX_BRAIN_THREADS", "8")))
BATCH_THREADS = int(os.getenv("AGENT_GGUF_BATCH_THREADS", str(THREADS)))
CONTEXT = int(os.getenv("AGENT_GGUF_CTX", os.getenv("AGENT_BRAIN_CONTEXT", "2048")))
BATCH = int(os.getenv("AGENT_GGUF_BATCH", "512"))
# Kept for the settings file; 0 is strongly recommended (greedy = same answer every time).
TEMPERATURE = float(os.getenv("AGENT_BRAIN_TEMPERATURE", "0.0"))

STOP = ["<end_of_turn>", "<eos>", "<start_of_turn>"]

PREFIX_CACHE = os.getenv("AGENT_GGUF_PREFIX_CACHE", "on").strip().lower() not in ("0", "off", "false", "no")
# Gemma 3 uses sliding-window attention. After a very long previous prompt + reply, llama.cpp's automatic
# reuse of the previous prompt is not trusted (window cells can have been overwritten): read it again.
SAFE_REUSE_TOKENS = int(os.getenv("AGENT_GGUF_SAFE_REUSE_TOKENS", "900"))


def _common_prefix(a: List[int], b: List[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def render_gemma3(messages: List[Dict[str, str]]) -> str:
    """
    Gemma 3 chat text, identical to tokenizer.apply_chat_template(..., add_generation_prompt=True)
    of google/gemma-3-1b-it: the system message is put in front of the first user message.
    """
    msgs = [dict(m) for m in messages if (m.get("content") or "").strip()]
    system = ""
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"].strip()
    text = "<bos>"
    first_user_done = False
    for m in msgs:
        role = "model" if m["role"] in ("assistant", "model") else "user"
        content = m["content"].strip()
        if role == "user" and not first_user_done:
            first_user_done = True
            if system:
                content = system + "\n\n" + content
        text += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
    return text + "<start_of_turn>model\n"


class GgufBrain:
    def __init__(self, model_path: Optional[Path] = None, threads: int = THREADS, ctx_size: int = CONTEXT,
                 temperature: float = TEMPERATURE):
        chosen = Path(model_path) if model_path else MODEL_PATH
        if not chosen.exists() and model_path is None and FALLBACK_PATH.exists():
            print(f"[Brain] WARNING: {chosen.name} not found -> using {FALLBACK_PATH.name} "
                  f"(base model: answers are less reliable until the fine-tuned model is in models_cache)")
            chosen = FALLBACK_PATH
        self.model_path = chosen
        self.threads = threads
        self.ctx_size = ctx_size
        self.temperature = temperature
        self.model_id = f"Gemma 3 1B ({self.model_path.name}, llama.cpp GGUF)"
        self.llm = None
        self._prefixes: List[tuple] = []      # [(prefix token ids, saved model state bytes)]
        self._last_tokens = 0
        self.last_stats: Dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def available(model_path: Path = MODEL_PATH) -> bool:
        return Path(model_path).exists() or FALLBACK_PATH.exists()

    def load_model(self) -> bool:
        if self.llm is not None:
            return True
        with self._lock:
            if self.llm is not None:
                return True
            if not self.model_path.exists():
                raise FileNotFoundError(f"GGUF model not found at: {self.model_path}")
            import llama_cpp

            start = time.time()
            print(f"[Brain] Loading {self.model_path.name} on llama.cpp ({self.threads} threads, ctx {self.ctx_size}) ...")
            self.llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.ctx_size,
                n_threads=self.threads,
                n_threads_batch=BATCH_THREADS,
                n_batch=BATCH,
                use_mmap=True,
                verbose=False,
            )
            # Warm-up: one short generation so the first real question is not slowed by start-up work
            try:
                ids = self.llm.tokenize(render_gemma3([{"role": "user", "content": "hi"}]).encode("utf-8"),
                                        add_bos=False, special=True)
                for _ in self.llm.create_completion(prompt=ids, max_tokens=1, temperature=0.0, stream=True):
                    pass
            except Exception as e:
                print(f"[Brain] Warm-up skipped: {e}")
            try:
                self._build_prefix_cache()
            except Exception as e:
                self._prefixes = []
                self.llm.reset()
                print(f"[Brain] Prompt cache off ({e}) - prompts are read in full")
            self.active_device = f"CPU ({self.threads} threads)"
            print(f"🧠 [LLM Brain - Gemma 3 1B] {self.model_path.name} | Device: {self.active_device} | "
                  f"Ready in {time.time() - start:.1f}s")
            return True

    # ------------------------------------------------------------ prompt cache
    def _tokenize(self, text: str) -> List[int]:
        return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)

    def _build_prefix_cache(self) -> None:
        """Reads each language's system prompt once and keeps the model state after it."""
        self._prefixes = []
        if not PREFIX_CACHE:
            return
        import llama_cpp
        from . import brain_prompts as bp

        start = time.time()
        made = []
        ctx = self.llm._ctx.ctx
        for lang in ("bn-IN", "hi-IN", "en-IN"):
            system = bp.system_prompt(lang, False)
            # The shared start of a facts prompt and a follow-up prompt = exactly the system part, cut at a
            # token boundary that real prompts also have (one token is left out to be safe).
            with_facts = self._tokenize(render_gemma3([
                {"role": "system", "content": system},
                {"role": "user", "content": bp.build_user_message(["x"], "y", lang)}]))
            with_history = self._tokenize(render_gemma3([
                {"role": "system", "content": system}, {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"}, {"role": "user", "content": "z"}]))
            n = _common_prefix(with_facts, with_history) - 1
            if n < 8:
                continue
            prefix = list(with_facts[:n])
            self.llm.reset()
            self.llm.eval(prefix)
            size = int(llama_cpp.llama_state_get_size(ctx))
            buf = (ctypes.c_uint8 * size)()
            used = int(llama_cpp.llama_state_get_data(ctx, buf, size))
            if used <= 0 or used > size:
                raise RuntimeError("could not save the model state")
            self._prefixes.append((prefix, ctypes.string_at(buf, used)))
            made.append(f"{lang[:2]} {n}")
        self.llm.reset()
        if made:
            mb = sum(len(d) for _, d in self._prefixes) / 1e6
            print(f"[Brain] Prompt cache ready: {', '.join(made)} tokens ({mb:.1f} MB) in {time.time() - start:.1f}s")

    def _restore_prefix(self, ids: List[int]) -> int:
        """Puts the model in the state after this prompt's system part. Returns the tokens skipped."""
        best = None
        for prefix, data in self._prefixes:
            n = len(prefix)
            if len(ids) > n and ids[:n] == prefix and (best is None or n > len(best[0])):
                best = (prefix, data)
        if best is None:
            return 0
        import llama_cpp

        prefix, data = best
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        if int(llama_cpp.llama_state_set_data(self.llm._ctx.ctx, buf, len(data))) != len(data):
            raise RuntimeError("could not restore the model state")
        n = len(prefix)
        self.llm.input_ids[:n] = prefix
        self.llm.n_tokens = n
        self.llm._requires_eval = True
        return n

    # ------------------------------------------------------------------ prompt
    def _prompt_ids(self, prompt: str, chat_history: Optional[List[Dict[str, str]]],
                    system_prompt: Optional[str], max_new_tokens: int) -> List[int]:
        history = [m for m in (chat_history or []) if (m.get("content") or "").strip()]
        budget = max(64, self.ctx_size - max_new_tokens - 8)
        while True:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages += [{"role": m.get("role", "user"), "content": m["content"]} for m in history]
            messages.append({"role": "user", "content": prompt})
            ids = self.llm.tokenize(render_gemma3(messages).encode("utf-8"), add_bos=False, special=True)
            if len(ids) <= budget or not history:
                break
            history = history[2:]                     # drop the oldest exchange and try again
        if len(ids) > budget:
            # Still too long (very long facts): keep the start (system prompt + first facts) and the end
            # (question + "Answer:"), cut the middle.
            head = budget // 2
            ids = ids[:head] + ids[-(budget - head):]
        return ids

    # -------------------------------------------------------------- generation
    def generate_stream(self, prompt: str, chat_history: Optional[List[Dict[str, str]]] = None,
                        system_prompt: Optional[str] = None, max_new_tokens: int = 120,
                        cancel_event=None, **_ignored) -> Generator[str, None, None]:
        self.load_model()
        self.last_stats = {}
        self._last_tokens = 0
        start = time.time()
        first_token_time = None
        count = 0
        finish_reason = None
        with self._lock:
            ids = list(self._prompt_ids(prompt, chat_history, system_prompt, max_new_tokens))
            cached = 0
            if self._prefixes:
                try:
                    cached = self._restore_prefix(ids)
                except Exception as e:
                    self._prefixes = []
                    self.llm.reset()
                    print(f"[Brain] Prompt cache off ({e}) - prompts are read in full")
            if not cached and self.llm.n_tokens > SAFE_REUSE_TOKENS:
                self.llm.reset()
            stream = self.llm.create_completion(
                prompt=ids,
                max_tokens=max_new_tokens,
                temperature=self.temperature,
                top_k=1 if self.temperature <= 0 else 40,
                top_p=1.0,
                min_p=0.0,
                repeat_penalty=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                stop=STOP,
                stream=True,
            )
            try:
                for chunk in stream:
                    if cancel_event and cancel_event.is_set():
                        finish_reason = "cancelled"
                        return
                    choice = (chunk.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    text = choice.get("text", "")
                    if text:
                        if first_token_time is None:
                            first_token_time = time.time() - start
                        count += 1
                        self._last_tokens = count
                        yield text
            finally:
                took = time.time() - start
                gen_time = took - (first_token_time or took)
                self.last_stats = {
                    "prompt_tokens": len(ids),
                    "cached_prompt_tokens": cached,
                    "output_tokens": count,
                    "first_token_sec": round(first_token_time or took, 3),
                    "tokens_per_sec": round(count / gen_time, 1) if count > 1 and gen_time > 0 else 0.0,
                    "total_sec": round(took, 3),
                    "finish_reason": finish_reason or ("length" if count >= max_new_tokens else "stop"),
                }

    def generate(self, prompt: str, chat_history=None, system_prompt=None, max_new_tokens: int = 120, **kw) -> str:
        return "".join(self.generate_stream(prompt, chat_history, system_prompt, max_new_tokens, **kw)).strip()

    def output_tokens(self) -> int:
        return self._last_tokens
