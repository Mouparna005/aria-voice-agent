"""
Downloads the ONNX brain (Gemma 4 E2B, text parts only) and tests it in Bengali, Hindi and English.

Run once from D:\\Agent_AI, in the voice_local environment:
    python scripts\\get_brain_onnx.py                 download (once) + test
    python scripts\\get_brain_onnx.py --test-only     test again without downloading
    python scripts\\get_brain_onnx.py --quant quantized   the 8-bit version instead of 4-bit

Only the text parts are downloaded (no image / audio encoders). No account or token is needed.
The agent loads it from models_cache\\gemma-4-E2B-it-onnx; run this again only to re-download or re-test.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
import shutil
import argparse
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except Exception:
    pass

QUESTIONS = [
    ("bn-IN", "ভারতের সবচেয়ে বড় নদী কোনটি?"),
    ("hi-IN", "भारत का राष्ट्रीय पक्षी कौन सा है?"),
    ("en-IN", "What is the boiling point of water?"),
]


def ram_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return None


def download(model_dir: Path, quant: str):
    from huggingface_hub import snapshot_download
    from agent.brain_onnx import REPO_ID
    free = shutil.disk_usage(model_dir.parent if model_dir.parent.exists() else BASE_DIR).free / 1e9
    print(f"Free disk space: {free:.1f} GB (the download is a few GB)")
    if free < 8:
        print("NOT ENOUGH DISK SPACE: free at least 8 GB and run again.")
        sys.exit(1)
    patterns = [f"onnx/embed_tokens_{quant}.onnx*", f"onnx/decoder_model_merged_{quant}.onnx*", "*.json", "*.jinja"]
    print(f"Downloading {REPO_ID} ({quant}, text parts only) into {model_dir} ...")
    start = time.time()
    snapshot_download(REPO_ID, local_dir=str(model_dir), allow_patterns=patterns)
    print(f"Downloaded in {time.time() - start:.0f}s")


def show_files(model_dir: Path):
    total = 0
    for f in sorted((model_dir / "onnx").glob("*")):
        size = f.stat().st_size
        total += size
        print(f"  {f.name:45} {size / 1e9:6.2f} GB")
    print(f"  {'total':45} {total / 1e9:6.2f} GB")


def prompts():
    try:
        from agent.realtime_pipeline import OPEN_PROMPTS
        return OPEN_PROMPTS
    except Exception:
        return {"bn-IN": "উত্তর বাংলায় ছোট ও সহজ বাক্যে দাও।", "hi-IN": "उत्तर हिंदी में छोटे और सरल वाक्यों में दें।",
                "en-IN": "Answer in English in short, simple sentences."}


def test(quant: str) -> int:
    import onnxruntime as ort
    from agent.brain_onnx import OnnxBrain
    print(f"\nONNX Runtime {ort.__version__}")
    before = ram_gb()
    brain = OnnxBrain(quant=quant)
    try:
        brain.load_model()
    except Exception as e:
        print(f"\nCOULD NOT LOAD THE MODEL: {type(e).__name__}: {e}")
        print("If the message mentions an unknown operator, opset or 'not implemented', this ONNX Runtime is too old:")
        print("  pip install -U onnxruntime    then run:  python check_agent.py   (to check the ear still works)")
        return 1
    after = ram_gb()
    if before is not None:
        print(f"RAM used by the brain: {after - before:.2f} GB")

    system = prompts()
    failures = 0
    for lang, question in QUESTIONS:
        start = time.time()
        reply = brain.generate(question, system_prompt=system[lang], max_new_tokens=80)
        stats = brain.last_stats
        print(f"\n[{lang}] {question}")
        print(f"  -> {reply}")
        print(f"  first word {stats.get('first_token_sec')}s | {stats.get('tokens_per_sec')} words/s "
              f"| {stats.get('output_tokens')} tokens | total {time.time() - start:.1f}s")
        script_ok = {"bn-IN": any("\u0980" <= c <= "\u09ff" for c in reply),
                     "hi-IN": any("\u0900" <= c <= "\u097f" for c in reply),
                     "en-IN": any(c.isascii() and c.isalpha() for c in reply)}[lang]
        if not reply or not script_ok:
            failures += 1
            print("  !! empty reply or wrong language")
    peak = ram_gb()
    if peak is not None:
        print(f"\nRAM of this test process: {peak:.2f} GB")
    print("\nRESULT:", "OK - the brain works" if not failures
          else f"{failures} of {len(QUESTIONS)} answers failed - paste this output")
    return 1 if failures else 0


def main():
    from agent.brain_onnx import MODEL_DIR, QUANT, OnnxBrain
    parser = argparse.ArgumentParser(description="Download and test the ONNX brain (Gemma 4 E2B)")
    parser.add_argument("--quant", default=QUANT, help="q4 (default) | quantized | fp16")
    parser.add_argument("--test-only", action="store_true", help="do not download, only test")
    args = parser.parse_args()
    if not args.test_only and not OnnxBrain.available(MODEL_DIR, args.quant):
        download(MODEL_DIR, args.quant)
    elif not args.test_only:
        print(f"Already downloaded: {MODEL_DIR}")
    if not OnnxBrain.available(MODEL_DIR, args.quant):
        print(f"Model files not found in {MODEL_DIR} for '{args.quant}'.")
        return 1
    show_files(MODEL_DIR)
    return test(args.quant)


if __name__ == "__main__":
    sys.exit(main())
