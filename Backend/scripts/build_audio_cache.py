"""
Pre-records the voice for every stored dataset answer and every fixed sentence (greeting, hand-off,
goodbye, ...), so they play instantly. Run once, and again after editing the dataset CSV or changing
the Piper voices in .env. Everything runs locally with Piper.

Run from D:\\Agent_AI:   python scripts\\build_audio_cache.py
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.realtime_pipeline import RealtimeVoicePipeline, AUDIO_CACHE_DIR


def main():
    pipeline = RealtimeVoicePipeline(auto_load_llm=False)
    print(f"Recording the stored answers with Piper into {AUDIO_CACHE_DIR} ...")
    stats = pipeline.warm_audio_cache()
    print("-" * 60)
    print(f"Sentences: {stats['total']} | already recorded: {stats['already_cached']} | "
          f"recorded now: {stats['created']} | failed: {stats['failed']}")


if __name__ == "__main__":
    main()
