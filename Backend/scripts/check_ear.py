"""
Shows how the ear works, step by step, for each thing you say (no brain, no voice reply).

    python scripts\\check_ear.py                    speak into the microphone (Ctrl+C to stop)
    python scripts\\check_ear.py --file a.wav b.wav  check recorded WAV files instead
    python scripts\\check_ear.py --save recordings   also keep each microphone recording as a WAV file
    python scripts\\check_ear.py --no-vox            test WITHOUT VoxLingua: Bengali vs Hindi is decided
                                                    only by the real-word score (wordfreq)

For every sentence it prints:
  1. the recording       length and loudness
  2. Bengali or Hindi?   the VoxLingua sound check (bn / hi probabilities)
  3. three transcripts   what IndicConformer (bn, hi) and Parakeet (en) each heard, with the
                         real-word score (wordfreq: about 5-7 = real sentence, below 4.5 = nonsense)
  4. the decision        the language and text the agent itself would use, and the time it took
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import io
import sys
import time
import queue
import argparse
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from agent import local_speech as ls

LINE = "-" * 72


class NoVoxLingua:
    """Stands in for the VoxLingua detector when it is switched off: never loads, never decides."""
    backend = "off"

    def load(self):
        return None

    def bn_or_hi(self, audio):
        return None, {}


def record_once(silence_sec: float):
    """Waits for speech, records it, stops after a pause. Returns float32 audio at 16 kHz."""
    import sounddevice as sd
    from voice_chat import SpeechSegmenter
    seg = SpeechSegmenter(silence_sec=silence_sec)
    blocks = queue.Queue()
    print("\nListening... speak now (Ctrl+C to stop)")
    with sd.InputStream(samplerate=ls.SAMPLE_RATE, channels=1, dtype="float32", blocksize=seg.block_size,
                        callback=lambda data, frames, t, status: blocks.put(data[:, 0].copy())):
        while True:
            event = seg.feed(blocks.get())
            if event == "started":
                print("Hearing you...")
            elif event == "finished":
                return seg.audio()


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, ls.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def explain(ear: ls.LocalEar, audio: np.ndarray, label: str):
    seconds = len(audio) / ls.SAMPLE_RATE
    level = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    print(LINE)
    print(f"1. Recording   : {label} | {seconds:.2f} s | loudness {level:.3f}")
    if seconds < 0.2:
        print("   too short to be speech, ignored")
        return
    if seconds < ls.DETECT_MIN_SECONDS:
        print(f"   shorter than {ls.DETECT_MIN_SECONDS} s: the agent keeps the previous language for this one")

    # 2. Bengali or Hindi, from the sound
    t0 = time.time()
    lang, table = ear._detector.bn_or_hi(audio) if ear._detector is not None else (None, {})
    if table:
        sure = table[lang] >= ls.BNHI_SURE
        print(f"2. Sound check : bn {table['bn-IN']:.2f} | hi {table['hi-IN']:.2f}  -> {lang} "
              f"({'sure' if sure else 'unsure: the agent transcribes both'}, limit {ls.BNHI_SURE}) "
              f"[{time.time() - t0:.2f} s]")
    elif isinstance(ear._detector, NoVoxLingua):
        print("2. Sound check : VoxLingua OFF (--no-vox): bn and hi are both transcribed, the real-word score decides")
    else:
        print("2. Sound check : detector not available (the agent transcribes both bn and hi)")

    # 3. What each model heard, with the real-word score
    print("3. Transcripts :")
    for code in ("bn-IN", "hi-IN", "en-IN"):
        t0 = time.time()
        text = ear._transcribe(audio, code)
        score = ls.sentence_score(text, code)
        model = "Parakeet      " if code == "en-IN" else "IndicConformer"
        print(f"   {code} {model} score {score:4.1f}  [{time.time() - t0:.2f} s]  {text or '(nothing)'}")

    # 4. The agent's own decision (same code path the agent uses, previous language included)
    previous = ear._last_lang or ls.DEFAULT_LANG
    t0 = time.time()
    result = ear.listen_and_transcribe(wav_bytes(audio))
    took = time.time() - t0
    if not result.get("success"):
        print(f"4. Decision    : ERROR {result.get('error')}")
        return
    print(f"4. Decision    : {result['detected_language']} via {result['engine']} "
          f"(previous language {previous}, stickiness {ls.LANG_STICKINESS}) [{took:.2f} s]")
    print(f"   Agent hears : {result['transcript'] or '(nothing)'}")


def main():
    parser = argparse.ArgumentParser(description="Show how the ear works, step by step")
    parser.add_argument("--file", nargs="+", help="WAV files to check instead of the microphone")
    parser.add_argument("--save", help="folder to keep each microphone recording in")
    parser.add_argument("--silence", type=float, default=0.9, help="seconds of quiet that end a sentence")
    parser.add_argument("--no-vox", action="store_true", help="test without the VoxLingua Bengali/Hindi detector")
    args = parser.parse_args()

    ear = ls.LocalEar()
    if args.no_vox:
        ear._detector = NoVoxLingua()
        print("Loading the ear WITHOUT VoxLingua (IndicConformer, Parakeet) ...")
    else:
        print("Loading the ear (VoxLingua, IndicConformer, Parakeet) ...")
    ear.preload(["bn-IN", "hi-IN", "en-IN"])
    print(f"Ear ready | languages {', '.join(ls.DETECT_LANGS)} | start language {ls.DEFAULT_LANG} | "
          f"VoxLingua {'OFF' if args.no_vox else 'on'}")

    if args.file:
        for name in args.file:
            audio = ls._read_audio(name)
            explain(ear, audio, Path(name).name)
        print(LINE)
        return

    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        while True:
            audio = record_once(args.silence)
            count += 1
            label = f"microphone #{count}"
            if save_dir:
                path = save_dir / f"ear_{time.strftime('%H%M%S')}_{count}.wav"
                sf.write(str(path), audio, ls.SAMPLE_RATE, subtype="PCM_16")
                label += f" (saved {path.name})"
            explain(ear, audio, label)
    except KeyboardInterrupt:
        print("\n" + LINE + "\nStopped.")


if __name__ == "__main__":
    main()
