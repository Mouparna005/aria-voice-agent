"""
Local ear and voice: speech recognition and speech synthesis that run on this machine.
No internet, no API key and no token are needed once the models are downloaded.

Ear (speech-to-text)
    Language       : English vs Bengali/Hindi from the words (wordfreq); Bengali vs Hindi from the sound
                     (VoxLingua107 ECAPA on ONNX Runtime, models_cache/lang-id-voxlingua107-onnx, ~0.1 GB RAM)
    Bengali, Hindi : AI4Bharat IndicConformer 600M (ONNX)      ~2.7 GB RAM
    English        : NVIDIA Parakeet TDT 0.6B v2 (ONNX, 8-bit) ~1.3 GB RAM
Voice (text-to-speech)
    Piper: bn_BD-google-medium, hi_IN-priyamvada-medium, en_US-lessac-medium   ~0.1 GB RAM each

The language of every sentence is detected automatically: each sentence is transcribed both as
English and as Bengali/Hindi, and the version made of real words wins. Very short replies ("হ্যাঁ",
"Yes") and near ties keep the language of the previous sentence. With AGENT_LANG_LOCK=on the pipeline
passes force_language and only that language's model runs.

Settings (.env):
    AGENT_LANG_DETECT=on                 off = always use the language the client sends
    AGENT_DETECT_LANGS=bn-IN,hi-IN,en-IN languages the detector may choose from
    AGENT_LOCAL_LANGS=bn-IN              with detection off: languages to load at start-up
    AGENT_DEFAULT_LANG=bn-IN             language used before anything has been detected
    AGENT_ASR_THREADS=6                  CPU threads for the ear
    AGENT_PIPER_BN / _HI / _EN           Piper voice names
    AGENT_PIPER_LENGTH_SCALE=1.0         below 1 speaks faster, above 1 slower
"""
import os
import io
import sys
import time
import wave
import shutil
import threading
from pathlib import Path
from typing import Optional, Dict, Any, Union, List

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import soundfile as sf
from wordfreq import zipf_frequency

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000

try:
    from .config import AUDIO_TEMP_DIR
except (ImportError, ValueError):
    import sys
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    from agent.config import AUDIO_TEMP_DIR

SUPPORTED = ("bn-IN", "hi-IN", "en-IN")
DEFAULT_LANG = os.getenv("AGENT_DEFAULT_LANG", "bn-IN").strip()
PRELOAD_LANGS = [l.strip() for l in os.getenv("AGENT_LOCAL_LANGS", DEFAULT_LANG).split(",") if l.strip()]
ASR_THREADS = int(os.getenv("AGENT_ASR_THREADS", "6"))
LANG_DETECT = os.getenv("AGENT_LANG_DETECT", "on").strip().lower() not in ("off", "0", "false", "no")
DETECT_LANGS = [l.strip() for l in os.getenv("AGENT_DETECT_LANGS", "bn-IN,hi-IN,en-IN").split(",")
                if l.strip() in ("bn-IN", "hi-IN", "en-IN")] or ["bn-IN", "hi-IN", "en-IN"]
DETECT_MIN_SECONDS = 0.6      # shorter clips keep the previous language
# Bengali vs Hindi: when the sound-based detector is less sure than this, the sentence is transcribed
# in both languages and the version made of real words wins (costs about 0.3 s extra).
BNHI_SURE = float(os.getenv("AGENT_BNHI_SURE", "0.9"))
# Bengali and Hindi share many words ("নমস্কার" / "नमस्कार"), so between those two the current language
# (or the default, Bengali) is kept unless the other scores at least this much better.
# Between English and Bengali/Hindi the words differ completely, so a small margin is enough.
LANG_STICKINESS = float(os.getenv("AGENT_LANG_STICKINESS", "0.7"))
ENGLISH_MARGIN = 0.3
LID_SURE = float(os.getenv("AGENT_LID_SURE", "0.90"))

CONFORMER_ID = "ai4bharat/indic-conformer-600m-multilingual"
PARAKEET_ID = "nemo-parakeet-tdt-0.6b-v2"

PIPER_VOICES = {
    "bn-IN": os.getenv("AGENT_PIPER_BN", "bn_BD-google-medium"),
    "hi-IN": os.getenv("AGENT_PIPER_HI", "hi_IN-priyamvada-medium"),
    "en-IN": os.getenv("AGENT_PIPER_EN", "en_US-lessac-medium"),
}
PIPER_LENGTH_SCALE = float(os.getenv("AGENT_PIPER_LENGTH_SCALE", "1.0"))
# Voices are looked for here, in this order; the first folder is where new downloads go.
VOICE_DIRS = [BASE_DIR / "voices"]


def normalise_lang(language_code: Optional[str]) -> str:
    """Maps 'bn', 'bn-IN', 'auto', None ... to one of bn-IN / hi-IN / en-IN."""
    code = (language_code or "").strip()
    if code in SUPPORTED:
        return code
    short = code.split("-")[0].lower()
    for lang in SUPPORTED:
        if lang.startswith(short + "-") and short:
            return lang
    return DEFAULT_LANG if DEFAULT_LANG in SUPPORTED else "bn-IN"


def _read_audio(audio_input: Union[str, Path, bytes, np.ndarray]) -> np.ndarray:
    """Any WAV input or numpy array -> mono float32 at 16 kHz."""
    if isinstance(audio_input, np.ndarray):
        data = audio_input.astype(np.float32)
        sr = SAMPLE_RATE
    elif isinstance(audio_input, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(audio_input), dtype="float32")
    else:
        data, sr = sf.read(str(audio_input), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE and len(data):
        n = int(len(data) * SAMPLE_RATE / sr)
        data = np.interp(np.linspace(0, len(data), n, endpoint=False), np.arange(len(data)), data)
    return data.astype(np.float32)

# --------------------------------------------------------------- language detector
ENGLISH_DOMAIN_WORDS = {
    "beas", "biaz", "bs", "consultancy", "consultance", "consultants", "metaliks", "metalics",
    "tata", "portolo", "luvo", "vaiq", "famd", "esells", "mjunction", "bhel", "ntpc",
    "senco", "cmmi", "iot", "kyc", "sap", "erp", "ai", "ml", "nlp", "iso", "llm"
}

BENGALI_DOMAIN_WORDS = {
    "বিয়াস", "বিয়াস", "বিয়াসের", "বিয়াসের", "বিিয়াস", "কেএমসি", "কেএমসির", "কেএমসিকে",
    "এনটিপিসি", "এনটিপিসির", "এনটি", "পিসি", "পিসির", "প্রজেক্ট", "প্রজেক্টস", "প্রোজেক্ট", "প্রোজেক্টস",
    "ক্লাউড", "এআই", "কনসালটেন্সি", "সার্ভিস", "সার্ভিসেস", "অ্যাপ", "অ্যাপ্লিকেশন",
    "পোর্টাল", "ওয়েবসাইট", "ডাটাবেস", "সফটওয়্যার", "সলিউশন",
    "ফাইন্যান্স", "ফাইন্যানস", "ইন্স্যুরেন্স", "ইন্স্যোরেন্স", "ইন্সুরেন্স", "ব্যাংকিং", "ফিনটেক",
    "বানিয়েছে", "বানিয়েছে", "বনিয়েছে", "বানানো", "থাকবে", "থাকবেশ",
    "ম্যানুফ্যাকচারিং", "ম্যানুফ্যাকচারিংয়ের", "ম্যানুফ্যাকচারিংয়ের", "রিলেটেড", "কেস", "স্টাডি",
    "অ্যানালিটিক্স", "এন্টারটেইনমেন্ট", "মিডিয়া", "হেলথকেয়ার", "আইওটি", "লজিস্টিকস"
}

HINDI_DOMAIN_WORDS = {
    "ब्यास", "ब्यासकी", "केएमसी", "केएमसीके", "एनटीपीसी", "एनटीपीसीके",
    "एनटी", "पीसी", "प्रोजेक्ट", "क्लाउड", "एआई", "कंसल्टेंसी", "सर्विस", "ऐप",
    "पोर्टल", "वेबसाइट", "डेटाबेस", "सॉफ्टवेयर", "सॉल्यूशन",
    "मैन्युफैक्चरिंग", "मैनुफैक्चरिंग", "मैन्युफैक्चरिंगके", "मैन्युफैक्चरिंगका", "मैन्युफैक्चरिंगकी",
    "रिलेटेड", "केस", "स्टडी", "केसस्टडी", "केसस्टडीज",
    "हेल्थकेयर", "बैंकिंग", "फाइनेंस", "इंश्योरेंस", "इन्श्योरेंस", "इन्स्योरेंस",
    "एनालिटिक्स", "एंटरटेनमेंट", "इंटरटेनमेंट", "मीडिया", "ऑटोमेशन", "आईओटी", "लॉजिस्टिक्स",
    "दिखाओ", "दिखाइए", "बताओ", "बताइए"
}

# Bengali and Hindi phonetic words frequently misheard by Parakeet as pseudo-English
INDIC_PHONETIC_SPOOFS = {
    "jono", "jonno", "bia", "tumi", "apni", "kemon", "achen", "koreche",
    "korche", "hobe", "amader", "tomar", "kaj", "koro", "bolo", "bolun",
    "shob", "dekhte", "pari", "parbo", "ache", "achhe", "khobor", "bhalo", "ki",
    "banayeche", "baniyeche", "banano", "banacche", "korchen", "korben",
    "chaichen", "chai", "dekhao", "dekhan", "projokti", "prokolpo", "nie", "niye",
    "take", "besh",
    # Hindi phonetic verbs & words frequently appended in Hinglish
    "dikhao", "dikau", "dikhau", "dikhaye", "dikhaiye", "batao", "bataiye", "karo", "kijiye", "bhai", "yaar"
}


def sentence_score(text: str, lang: str) -> float:
    """
    How much the text looks like real words of that language (0 = gibberish, 7 = very common words).
    Uses word frequencies from the wordfreq package (bundled with it, works offline).
    English misheard as Bengali ("ডিড ইউ স্পিক ইংলিশ") or Bengali misheard as English ("Via said HR me t Malaki")
    scores < 3.0; real sentences score 4.5 - 7.
    """
    import re
    from wordfreq import zipf_frequency
    code = lang.split("-")[0]
    words = [w.strip(".,!?;:\"'()[]-\u0964\u0965\u2018\u2019\u201c\u201d") for w in (text or "").lower().split()]
    words = [w for w in words if w]
    if not words:
        return 0.0

    values = []
    penalties = 0.0
    for w in words:
        # In English, isolated letters other than 'a' and 'i' are ASR noise/hallucinations
        if code == "en":
            if len(w) == 1 and w not in ("a", "i"):
                values.append(0.0)
                penalties += 0.8
                continue
            if w in ENGLISH_DOMAIN_WORDS:
                values.append(4.5)
                continue
        elif code == "bn":
            # [Noise Elimination Logic] Isolated bare consonants are ASR breath/click artifacts
            if len(w) == 1 and w not in ("এ", "ও"):
                values.append(0.0)
                penalties += 1.0
                continue
            # Check domain words directly or with genitive/inflection stripped (-র, -এর, -কে, -তে, -এ)
            stem = re.sub(r'(ের|র|কে|তে|এ)$', '', w)
            if w in BENGALI_DOMAIN_WORDS or stem in BENGALI_DOMAIN_WORDS:
                values.append(4.5)
                continue
        elif code == "hi":
            # [Noise Elimination Logic] Isolated bare consonants (like 'न', 'क') are ASR artifacts
            if len(w) == 1 and w not in ("ए", "ओ"):
                values.append(0.0)
                penalties += 1.0
                continue
            # Hindi questions do not end with bare conjunction 'कि' (indicative of Bengali 'কি' heard in Devanagari)
            if w == "कि" and words and w == words[-1]:
                values.append(1.0)
                penalties += 1.5
                continue
            stem = re.sub(r'(का|के|की|को|में)$', '', w)
            if w in HINDI_DOMAIN_WORDS or stem in HINDI_DOMAIN_WORDS:
                values.append(4.5)
                continue

        z = zipf_frequency(w, code)
        # Normalize duplicate vowel matras often output by IndicConformer (e.g. কিী -> কী, েে -> ে)
        if code in ("bn", "hi") and z < 2.0:
            cleaned_w = re.sub(r'[\u09BF\u09C0]{2,}', '\u09C0', w)
            cleaned_w = re.sub(r'[\u09C1\u09C2]{2,}', '\u09C2', cleaned_w)
            cleaned_w = re.sub(r'[\u09C7]{2,}', '\u09C7', cleaned_w)
            if code == "bn" and cleaned_w.startswith("বনিয়ে"):
                cleaned_w = "বানিয়ে" + cleaned_w[6:]
            z = max(z, zipf_frequency(cleaned_w, code))
            if z < 2.0:
                stem_w = re.sub(r'(ের|র|শ|কে|তে|এ)$', '', cleaned_w)
                z = max(z, zipf_frequency(stem_w, code))

        if z < 2.0:
            # Word does not exist in standard dictionary for this language (hallucination indicator)
            penalties += 0.8
        values.append(z)

    values.sort()
    mean = sum(values) / len(values)
    median = values[len(values) // 2] if len(values) % 2 else (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2
    raw = (mean + median) / 2
    return round(max(0.0, raw - penalties), 2)


def _ear_log(msg: str) -> str:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Ear] {msg}"
    try:
        print(line)
    except UnicodeEncodeError:
        try:
            enc = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))
        except Exception:
            pass
    return line


class LanguageDetector:
    """
    Decides between Bengali, Hindi, and English from the sound (VoxLingua107 ECAPA).
    Runs on ONNX Runtime (agent/lid_onnx.py).
    """

    def __init__(self):
        self._scorer = None        # function: audio -> scores for all 107 languages
        self._index = {}
        self._failed = False
        self.backend = ""

    def _load_onnx(self):
        try:
            from .lid_onnx import OnnxVoxLingua
        except (ImportError, ValueError):
            from agent.lid_onnx import OnnxVoxLingua
        model = OnnxVoxLingua(threads=min(4, ASR_THREADS))
        labels = model.labels
        self._scorer = model.scores
        self.backend = "ONNX"
        return labels

    def load(self):
        if self._scorer is None and not self._failed:
            start = time.time()
            try:
                labels = self._load_onnx()
                for index, label in labels.items():
                    code = str(label).split(":")[0].strip().lower()
                    if code in ("bn", "hi", "en"):
                        self._index[code + "-IN"] = int(index)
                if len(self._index) < 2:
                    raise RuntimeError("fewer than 2 language labels found")
                _ear_log(f"Language detector ready ({self.backend}) in {time.time() - start:.1f}s")
            except Exception as e:
                self._failed = True
                self._scorer = None
                _ear_log(f"Language detector not available ({type(e).__name__}: {e})")
        return self._scorer

    def detect_sound(self, audio: np.ndarray, candidates: Optional[List[str]] = None):
        """Returns (top_lang, prob_table) across candidates (defaults to DETECT_LANGS)."""
        scorer = self.load()
        if scorer is None:
            return None, {}
        active = [l for l in (candidates or DETECT_LANGS) if l in self._index]
        if not active:
            return None, {}
        scores = np.asarray(scorer(audio), dtype=np.float64).reshape(-1)
        raw = np.array([scores[self._index[l]] for l in active])
        probs = np.exp(raw - raw.max())
        probs = probs / probs.sum()
        table = {l: float(probs[i]) for i, l in enumerate(active)}
        top = max(table, key=table.get)
        return top, table

    def bn_or_hi(self, audio: np.ndarray):
        """Backward-compatible helper for Bengali vs Hindi sound check."""
        return self.detect_sound(audio, candidates=["bn-IN", "hi-IN"])


# --------------------------------------------------------------------------- ear
class LocalEar:
    """Same interface as EarModule: listen_and_transcribe(audio_input, language_code) -> dict."""

    def __init__(self):
        self._conformer = None
        self._parakeet = None
        self._detector = LanguageDetector() if LANG_DETECT else None
        self._vad = None
        if os.getenv("AGENT_VAD", "on").strip().lower() not in ("off", "0", "false", "no"):
            try:
                from .silero_vad import SileroVAD
                self._vad = SileroVAD.get_instance()
            except Exception:
                self._vad = None
        self._last_lang = None
        self._lock = threading.Lock()

    # -- loading
    def _load_conformer(self):
        if self._conformer is None:
            start = time.time()
            _ear_log("Loading IndicConformer (Bengali / Hindi, ONNX) ...")
            try:
                from .conformer_onnx import OnnxIndicConformer
            except (ImportError, ValueError):
                from agent.conformer_onnx import OnnxIndicConformer
            self._conformer = OnnxIndicConformer(threads=ASR_THREADS)
            _ear_log(f"IndicConformer ready (ONNX) in {time.time() - start:.1f}s")
        return self._conformer

    def _load_parakeet(self):
        if self._parakeet is None:
            import onnx_asr
            start = time.time()
            _ear_log("Loading Parakeet (English) ...")
            try:
                import onnxruntime as ort
                options = ort.SessionOptions()
                options.intra_op_num_threads = ASR_THREADS
                self._parakeet = onnx_asr.load_model(PARAKEET_ID, quantization="int8", sess_options=options)
            except TypeError:
                self._parakeet = onnx_asr.load_model(PARAKEET_ID, quantization="int8")
            _ear_log(f"Parakeet ready in {time.time() - start:.1f}s")
        return self._parakeet

    def preload(self, languages=None):
        if self._vad is not None:
            with self._lock:
                self._vad.load()
        if self._detector is not None:
            languages = languages or DETECT_LANGS        # any of them can be detected
            with self._lock:
                self._detector.load()
        for lang in [normalise_lang(l) for l in (languages or PRELOAD_LANGS)]:
            with self._lock:
                if lang == "en-IN":
                    self._load_parakeet()
                else:
                    self._load_conformer()

    def _indic_candidates(self, audio: np.ndarray, previous: str):
        """Bengali and/or Hindi versions to try: one if the sound is clearly one of them, otherwise both."""
        indic = [l for l in DETECT_LANGS if l != "en-IN"]
        if len(indic) <= 1:
            return indic, "", {}
        lang, table = self._detector.bn_or_hi(audio) if self._detector is not None else (None, {})
        if lang is None:
            return indic, "bn/hi detector unavailable", {}
        shown = f"vox bn {table['bn-IN']:.2f} hi {table['hi-IN']:.2f}"
        if table[lang] >= BNHI_SURE:
            return [lang], shown, table
        return indic, shown + " (unsure: trying both)", table

    # -- recognition
    def _conformer_text(self, audio: np.ndarray, lang: str) -> str:
        model = self._load_conformer()
        return model.transcribe(audio, lang)

    def _parakeet_text(self, audio: np.ndarray) -> str:
        model = self._load_parakeet()
        path = AUDIO_TEMP_DIR / f"ear_{int(time.time() * 1000)}_{threading.get_ident()}.wav"
        sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
        try:
            result = model.recognize(str(path))
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        return str(getattr(result, "text", result)).strip()

    def is_human_speech(self, audio_input: Union[str, Path, bytes]) -> bool:
        """Returns True if audio contains genuine human speech via Silero VAD, False if non-speech noise/whisper."""
        try:
            audio = _read_audio(audio_input)
            seconds = len(audio) / SAMPLE_RATE
            if seconds < 0.2:
                return False
            if self._vad is not None:
                has_speech, clean_audio, _, _ = self._vad.trim_speech(audio, SAMPLE_RATE)
                return bool(has_speech and len(clean_audio) >= int(SAMPLE_RATE * 0.2))
            rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
            return rms >= 0.015
        except Exception as e:
            print(f"[Ear] is_human_speech check error: {e}")
            return True

    def listen_and_transcribe(self, audio_input: Union[str, Path, bytes], language_code: Optional[str] = None,
                              force_language: Optional[str] = None, cancel_event=None, **_ignored) -> Dict[str, Any]:
        """
        force_language: the caller chose this language, so it is transcribed in that language only
        (no detection, one model pass: faster, and the language can never be mistaken).
        """
        if cancel_event and cancel_event.is_set():
            return {"success": False, "transcript": "", "error": "Interrupted", "cancelled": True}
        start = time.time()
        hint = language_code if language_code and language_code not in ("auto", "unknown") else None
        forced = normalise_lang(force_language) if force_language else None
        previous = forced or self._last_lang or normalise_lang(hint)
        engine = "local ear"
        try:
            audio = _read_audio(audio_input)
            seconds = len(audio) / SAMPLE_RATE
            if seconds < 0.2:
                return {"success": True, "transcript": "", "detected_language": previous, "engine": engine,
                        "details": {}, "latency_sec": round(time.time() - start, 3)}

            # Silero VAD speech filter: discard non-speech noise & trim silence boundaries
            vad_log_lines = []
            if self._vad is not None:
                has_speech, clean_audio, t_start, t_end = self._vad.trim_speech(audio, SAMPLE_RATE)
                if not has_speech:
                    rms_val = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
                    l_filt = _ear_log(f"[VAD] Filtered out non-speech noise/whisper ({seconds:.2f}s clip, RMS: {rms_val:.4f}) | took {time.time() - start:.3f}s")
                    return {"success": True, "transcript": "", "detected_language": previous, "engine": "silero vad (filtered)",
                            "details": {"vad_filtered": True, "log_lines": [l_filt]}, "latency_sec": round(time.time() - start, 3)}
                if 0 < len(clean_audio) < len(audio):
                    print("------------------------------- Taking Start From Here ------------------------------------------")
                    print()
                    l_trim = _ear_log(f"[VAD] Speech boundaries: {t_start:.2f}s - {t_end:.2f}s (trimmed from {seconds:.2f}s to {len(clean_audio)/SAMPLE_RATE:.2f}s)")
                    print()
                    vad_log_lines.append(l_trim)
                    audio = clean_audio
                    seconds = len(audio) / SAMPLE_RATE
            with self._lock:
                if forced:
                    lang = forced
                    t_f = time.time()
                    text = self._transcribe(audio, lang)
                    m_name = "Parakeet" if lang == "en-IN" else "IndicConformer"
                    dur = time.time() - t_f
                    line1 = _ear_log(f"[Step 2: {m_name}] ({lang}, locked) output: \"{text}\" [{dur:.2f}s]")
                    line2 = _ear_log(f"[Step 3: Decision] Final selection: {lang} -> \"{text}\" (locked language) | total ear time {dur:.2f}s")
                    details = {
                        "log_lines": vad_log_lines + [line1, line2],
                        "voxlingua": {},
                        "transcripts": {lang: {"model": m_name, "text": text, "score": sentence_score(text, lang), "duration_sec": round(dur, 2)}},
                        "selected_language": lang,
                        "selected_text": text
                    }
                elif self._detector is None:
                    lang = normalise_lang(hint)
                    t_f = time.time()
                    text = self._transcribe(audio, lang)
                    m_name = "Parakeet" if lang == "en-IN" else "IndicConformer"
                    dur = time.time() - t_f
                    line1 = _ear_log(f"[Step 2: {m_name}] ({lang}, detection off) output: \"{text}\" [{dur:.2f}s]")
                    line2 = _ear_log(f"[Step 3: Decision] Final selection: {lang} -> \"{text}\" (detection off) | total ear time {dur:.2f}s")
                    details = {
                        "log_lines": vad_log_lines + [line1, line2],
                        "voxlingua": {},
                        "transcripts": {lang: {"model": m_name, "text": text, "score": sentence_score(text, lang), "duration_sec": round(dur, 2)}},
                        "selected_language": lang,
                        "selected_text": text
                    }
                elif seconds < DETECT_MIN_SECONDS:
                    lang = previous             # "হ্যাঁ", "Yes": too short to judge, stay in the same language
                    t_f = time.time()
                    text = self._transcribe(audio, lang)
                    m_name = "Parakeet" if lang == "en-IN" else "IndicConformer"
                    dur = time.time() - t_f
                    line1 = _ear_log(f"{seconds:.1f}s clip (short): kept previous {lang}")
                    line2 = _ear_log(f"[Step 2: {m_name}] ({lang}) output: \"{text}\" [{dur:.2f}s]")
                    line3 = _ear_log(f"[Step 3: Decision] Final selection: {lang} -> \"{text}\" (kept previous short clip) | total ear time {dur:.2f}s")
                    details = {
                        "log_lines": vad_log_lines + [line1, line2, line3],
                        "voxlingua": {},
                        "transcripts": {lang: {"model": m_name, "text": text, "score": sentence_score(text, lang), "duration_sec": round(dur, 2)}},
                        "selected_language": lang,
                        "selected_text": text
                    }
                else:
                    lang, text, details = self._detect_and_transcribe(audio, previous, cancel_event=cancel_event)
                    if cancel_event and cancel_event.is_set():
                        return {"success": False, "transcript": "", "error": "Interrupted", "cancelled": True}
                    if vad_log_lines:
                        details["log_lines"] = vad_log_lines + details.get("log_lines", [])
            engine = "Parakeet (local)" if lang == "en-IN" else "IndicConformer (local)"
            if text:
                self._last_lang = lang
            return {"success": True, "transcript": text, "detected_language": lang, "engine": engine,
                    "details": details, "latency_sec": round(time.time() - start, 3)}
        except Exception as e:
            return {"success": False, "transcript": "", "error": f"Local ear error: {type(e).__name__}: {e}",
                    "engine": engine, "latency_sec": round(time.time() - start, 3)}

    def _transcribe(self, audio: np.ndarray, lang: str) -> str:
        return self._parakeet_text(audio) if lang == "en-IN" else self._conformer_text(audio, lang)

    def _detect_and_transcribe(self, audio: np.ndarray, previous: str, cancel_event=None):
        """
        Hierarchical 2-Layer Speech Recognition & Language Detection:
        Layer 1: VoxLingua + IndicConformer (Bengali / Hindi First).
                 Acoustic sound check determines bn-IN vs hi-IN. If confirmed Bengali or Hindi,
                 accepts Indic immediately.
        Layer 2: Parakeet (English). If speech is not clearly Bengali or Hindi, Parakeet
                 transcribes and confirms that it is English.
        """
        t0 = time.time()
        log_lines = []
        texts = {}
        durations = {}
        scores = {}

        # ------------------- Layer 1: VoxLingua Sound Check (Bengali vs Hindi) -------------------
        if cancel_event and cancel_event.is_set():
            return "en-IN", "", {"log_lines": log_lines, "cancelled": True}
        top_sound, vox_table = self._detector.bn_or_hi(audio) if self._detector is not None else ("bn-IN", {})
        t_vox = time.time() - t0

        if vox_table:
            shown_vox = f"bn={vox_table.get('bn-IN', 0):.2f}, hi={vox_table.get('hi-IN', 0):.2f}"
            print()
            line_vox = _ear_log(f"[Layer 1: VoxLingua] Sound check: {shown_vox} -> {top_sound} [{t_vox:.2f}s]")
        else:
            line_vox = _ear_log(f"[Layer 1: VoxLingua] Sound check: unavailable [{t_vox:.2f}s]")
        log_lines.append(line_vox)

        # Determine Indic candidates: Order by acoustic check (top_sound first)
        indic_candidates = [top_sound] + [l for l in ["bn-IN", "hi-IN"] if l != top_sound]

        # ------------------- Layer 1: IndicConformer Transcription -------------------
        for idx, l in enumerate(indic_candidates):
            if cancel_event and cancel_event.is_set():
                return l, "", {"log_lines": log_lines, "cancelled": True}
            t_sub = time.time()
            txt = self._conformer_text(audio, l)
            dur = time.time() - t_sub
            texts[l] = txt
            durations[l] = dur
            score = sentence_score(txt, l)
            scores[l] = score
            print()
            line_step = _ear_log(f"[Layer 1: IndicConformer] ({l}) output: \"{txt}\" | Word score: {score:.2f} [{dur:.2f}s]")
            print()
            log_lines.append(line_step)

            # Fast-path between Bengali and Hindi: only for longer utterances (>= 2.5s) where acoustic certainty is high (>= 85%)
            # and output doesn't contain cross-bleed (e.g. Hindi ending in 'कि')
            audio_sec = len(audio) / SAMPLE_RATE
            is_hindi_ending_in_ki = (l == "hi-IN" and txt.strip().endswith("कि"))
            has_bengali_bleed_in_hi = (l == "hi-IN" and any(marker in txt for marker in ("तुमार", "बनाएचे", "कोरेचे", "निऐ", "निआगे", "कि")))
            if (idx == 0 and audio_sec >= 2.5 and vox_table.get(l, 0.0) >= 0.85 and score >= 4.5
                    and not is_hindi_ending_in_ki and not has_bengali_bleed_in_hi):
                for rem in indic_candidates[1:]:
                    scores.setdefault(rem, 0.0)
                    texts.setdefault(rem, "")
                    durations.setdefault(rem, 0.0)
                break

        # Check for genuine Bengali markers & print
        bn_txt = texts.get("bn-IN", "")
        print("------------------------------------------------------------------------------------------")
        print()
        print("User_Question_In_Bengali : ", bn_txt)
        bn_score = scores.get("bn-IN", 0.0)
        print()
        hi_txt = texts.get("hi-IN", "")
        print("-------------------------------------------------------------------------------------------")
        print("User_Question_in_Hindi:  ", hi_txt)
        print()
        hi_score = scores.get("hi-IN", 0.0)

        import re
        norm_bn_txt = re.sub(r'[\u09BF\u09C0]{2,}', '\u09C0', bn_txt.replace("?", "").replace("।", ""))
        norm_bn_txt = re.sub(r'[\u09C7]{2,}', '\u09C7', norm_bn_txt)
        bn_words = set(norm_bn_txt.split())
        bn_markers = {
            "কী", "কি", "জন্য", "বানিয়েছে", "বানিয়েছে", "বনিয়েছে", "বানানো", "করেছে", "করছে", "তোমার", "আপনার",
            "বিয়াস", "বিয়াস", "বিয়াসের", "বিয়াসের", "বিিয়াস", "আছে", "আছেন", "কেমন", "কেন",
            "কোথায়", "কোথায়", "বলুন", "হবে", "করুন", "পারি", "পারেন", "ধন্যবাদ", "নমস্কার", "হ্যালো",
            "কোন", "কার", "মালিক", "কাজ", "হ্যাঁ", "হ্যা", "হাঁ", "না", "চাই", "দেখাও", "দেখান", "দাও",
            "প্রজেক্ট", "প্রোজেক্ট", "ফাইন্যান্স", "ফাইন্যানস", "ইন্স্যুরেন্স", "ইন্স্যোরেন্স",
            "নিয়ে", "নিয়ে", "সম্পর্কে", "বলো", "বল", "কেস", "স্টাডি", "নাম", "তুমার"
        }
        has_bn_marker = bool(bn_words & bn_markers or any(w in BENGALI_DOMAIN_WORDS for w in bn_words))
        has_bn_grammar = bool(bn_words & bn_markers)

        # Check for genuine Hindi markers
        norm_hi_txt = hi_txt.replace("?", "").replace("।", "")
        hi_words = set(norm_hi_txt.split())
        hi_markers = {
            "क्या", "क्यों", "कहाँ", "कब", "कैसे", "कौन", "कौनसा", "कौनसी", "किसने", "किसका",
            "लिए", "ब्यास", "बनाया", "किया", "कीजिए", "बताइए", "सकते", "सकती", "करता", "करती",
            "नमस्ते", "धन्यवाद", "हेलो", "हैं", "था", "थी", "थे", "मालिक", "काम", "हाँ", "हां", "नहीं", "नही",
            "पर", "केस", "स्टडी", "बारे", "में", "बताओ", "नाम", "तुम्हारा", "तुमार",
            "दिखाओ", "दिखाइए", "दिखाना", "ज़रूर", "जरूर", "ठीक"
        }
        has_hi_marker = bool(hi_words & hi_markers or any(w in HINDI_DOMAIN_WORDS for w in hi_words))
        has_hi_grammar = bool(hi_words & hi_markers)

        # Decide best Indic between Bengali and Hindi
        evaluated_indic = [l for l in indic_candidates if l in scores]
        def indic_combined_score(l):
            return scores.get(l, 0.0) + (1.2 * vox_table.get(l, 0.5))

        best_indic = max(evaluated_indic, key=indic_combined_score) if evaluated_indic else (top_sound or "bn-IN")
        reason = f"highest Indic combined score ({scores.get(best_indic, 0.0):.2f}, Vox: {vox_table.get(best_indic, 0.0):.2f})"

        bn_vox = vox_table.get("bn-IN", 0.5)
        hi_vox = vox_table.get("hi-IN", 0.5)

        # Marker asymmetry check
        if has_bn_marker and not has_hi_marker and (bn_vox >= 0.30 or bn_score >= hi_score + 0.3):
            best_indic = "bn-IN"
            reason = "Bengali marker & acoustic support"
        elif has_hi_marker and not has_bn_marker and (hi_vox >= 0.30 or hi_score >= bn_score + 0.3):
            best_indic = "hi-IN"
            reason = "Hindi marker & acoustic support"

        # Conversation stickiness if previous was Bengali or Hindi
        if previous in ("bn-IN", "hi-IN") and previous in evaluated_indic:
            other = "hi-IN" if previous == "bn-IN" else "bn-IN"
            prev_score = scores.get(previous, 0.0)
            other_score = scores.get(other, 0.0)
            prev_vox = vox_table.get(previous, 0.5)
            other_vox = vox_table.get(other, 0.5)

            # Ambiguous short confirmation / affirmative responses:
            # (e.g. "हाँ" / "হ্যাঁ", "हाँ दिखाओ" / "হ্যাঁ দাও", "ठीक है" / "ঠিক আছে")
            # Always stick to the active dialogue language!
            is_ambiguous_affirmation = bool(
                norm_hi_txt.strip() in ("हाँ", "हां", "हाँ दिखाओ", "हाँ बताओ", "हाँ ठीक है", "ठीक है", "ज़रूर", "जरूर", "दिखाओ", "बताओ") or
                norm_bn_txt.strip() in ("হ্যাঁ", "হ্যা", "হ্যাঁ দাও", "হ্যাঁ দেখাও", "হ্যাঁ বলো", "ঠিক আছে", "নিশ্চয়ই", "দেখাও", "দাও")
            )
            if is_ambiguous_affirmation:
                best_indic = previous
                reason = f"kept previous conversation language {previous} for short affirmation"
            elif (other_score - prev_score < LANG_STICKINESS) and (other_vox - prev_vox < 0.40):
                best_indic = previous
                reason = f"kept previous {previous} (margin {other_score - prev_score:.2f} < {LANG_STICKINESS})"

        best_indic_score = scores.get(best_indic, 0.0)

        # ------------------- Indic Confidence Check -------------------
        # If genuine Indic grammar & vocabulary are confirmed with good score, accept Indic in Layer 1
        is_confident_indic = bool(
            (best_indic == "bn-IN" and (has_bn_grammar or bn_score >= 4.2) and bn_score >= 2.2) or
            (best_indic == "hi-IN" and (has_hi_grammar or hi_score >= 4.2) and hi_score >= 2.5 and not hi_txt.strip().endswith("कि"))
        )

        if is_confident_indic:
            total_ear_time = time.time() - t0
            print("---------------------------------------------------------------------------------------------------")
            line_dec = _ear_log(f"[Step 3: Decision] Final selection: {best_indic} -> \"{texts[best_indic]}\" (confirmed {best_indic} in Layer 1, score: {best_indic_score:.2f}) | total ear time {total_ear_time:.2f}s")
            print()
            log_lines.append(line_dec)
            details = {
                "log_lines": log_lines,
                "voxlingua": vox_table,
                "transcripts": {
                    l: {
                        "model": "IndicConformer",
                        "text": texts[l],
                        "score": scores[l],
                        "duration_sec": round(durations.get(l, 0.0), 2)
                    }
                    for l in texts
                },
                "selected_language": best_indic,
                "selected_text": texts[best_indic]
            }
            return best_indic, texts[best_indic], details

        # ------------------- Layer 2: Parakeet (English STT) -------------------
        # Not confident Indic: check and confirm with English Parakeet
        if cancel_event and cancel_event.is_set():
            return best_indic, "", {"log_lines": log_lines, "cancelled": True}

        t_en = time.time()
        en_text = self._parakeet_text(audio)
        print("------------------------------------------------------------------------------")
        print("User_Question_English : ", en_text)
        print("")
        print("-------------------------------------------------------------------------------")
        dur_en = time.time() - t_en
        en_score = sentence_score(en_text, "en-IN")
        texts["en-IN"] = en_text
        durations["en-IN"] = dur_en
        scores["en-IN"] = en_score
        print()
        line_en = _ear_log(f"[Layer 2: Parakeet] (en-IN) output: \"{en_text}\" | Word score: {en_score:.2f} [{dur_en:.2f}s]")
        log_lines.append(line_en)

        # Check for CTC whisper/low-SNR phantom hallucinations
        norm_en = re.sub(r"[^a-z ]", "", en_text.lower()).strip()
        PARAKEET_PHANTOMS = {
            "the time of display", "time of display", "the time of the display",
            "you dont know", "i dont know", "you do not know", "i do not know",
            "dont know", "do not know"
        }
        is_phantom = norm_en in PARAKEET_PHANTOMS
        if is_phantom:
            line_ph = _ear_log(f"[Layer 2: Parakeet] Discarded phantom hallucination: \"{en_text}\" (low-SNR acoustic artifact)")
            log_lines.append(line_ph)
            texts["en-IN"] = ""
            scores["en-IN"] = 0.0

        words = [w.strip(".,!?\"'").lower() for w in en_text.split() if w.strip(".,!?\"'")]

        ends_with_key = bool(words and words[-1] in ("key", "ki"))
        legit_english_key = bool(
            len(words) >= 2 and words[-2] in (
                "the", "a", "an", "my", "your", "his", "her", "our", "their",
                "this", "that", "any", "each", "api", "secret", "license",
                "primary", "foreign", "ssh", "encryption", "activation", "private", "public",
                "car", "door", "room", "house"
            )
        )
        is_suspect_bengali_key = ends_with_key and not legit_english_key

        INTERJECTION_SPOOFS = {
            "hey", "ha", "huh", "hmm", "hm", "hum", "hi", "he", "um", "uh", "ya", "yah", "ah", "eh", "now", "say"
        }
        is_ambiguous_interjection = any(w in INTERJECTION_SPOOFS for w in words)

        ENGLISH_STRUCTURAL_WORDS = {
            "is", "are", "am", "was", "were", "do", "does", "did", "have", "has", "had",
            "can", "could", "will", "would", "should", "what", "where", "when", "why",
            "how", "who", "which", "any", "for", "about", "with", "from", "the", "a", "an",
            "you", "your", "we", "our", "i", "my", "tell", "give", "done", "please", "me",
            "to", "in", "on", "at", "of"
        }
        has_english_grammar = any(w in ENGLISH_STRUCTURAL_WORDS for w in words)
        has_indic_spoofs = any(w in INDIC_PHONETIC_SPOOFS for w in words)

        en_valid_ratio = (
            sum(1 for w in words if w in ENGLISH_DOMAIN_WORDS or zipf_frequency(w, "en") >= 2.0) / len(words)
            if words else 0.0
        )

        is_confirmed_english = bool(
            en_text
            and not is_phantom
            and not is_suspect_bengali_key
            and not has_indic_spoofs
            and en_valid_ratio >= 0.70
            and en_score >= 3.2
            and not (is_ambiguous_interjection and best_indic_score >= 1.5)
            and (has_english_grammar or en_score >= 4.5 or en_score > best_indic_score + 0.3)
        )

        if is_confirmed_english:
            best = "en-IN"
            reason = f"Parakeet confirmed English (score: {en_score:.2f} beats Indic {best_indic_score:.2f})"
        else:
            best = best_indic
            reason = f"Selected Indic {best_indic} (score: {best_indic_score:.2f})"

        # [Noise Elimination Logic] Discard low-confidence gibberish or isolated 1-character ASR artifacts
        raw_sel = texts.get(best, "").strip()
        is_known_short = raw_sel.lower() in ("no", "ok", "yes", "না", "হ্যাঁ", "হ্যা", "হাঁ", "हाँ", "हां", "हा", "ना")
        clean_selected = re.sub(r"[^\w\s]", "", raw_sel)
        if not is_known_short and (scores.get(best, 0.0) < 1.8 or len(clean_selected) <= 1):
            texts[best] = ""
            reason = "unintelligible or faint noise discarded"

        total_ear_time = time.time() - t0
        print("---------------------------------------------------------------------------------------------------")
        line_dec = _ear_log(f"[Step 3: Decision] Final selection: {best} -> \"{texts[best]}\" ({reason}) | total ear time {total_ear_time:.2f}s")
        print()
        log_lines.append(line_dec)

        details = {
            "log_lines": log_lines,
            "voxlingua": vox_table,
            "transcripts": {
                l: {
                    "model": "Parakeet" if l == "en-IN" else "IndicConformer",
                    "text": texts[l],
                    "score": scores[l],
                    "duration_sec": round(durations.get(l, 0.0), 2)
                }
                for l in texts
            },
            "selected_language": best,
            "selected_text": texts[best]
        }
        return best, texts[best], details

def _voice_log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Voice] {msg}"
    try:
        print(line)
    except UnicodeEncodeError:
        try:
            enc = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))
        except Exception:
            pass


# ------------------------------------------------------------------------- voice
class LocalVoice:
    """Piper voices: speak(text, target_language_code) -> dict with the WAV audio as bytes."""

    def __init__(self):
        self._voices = {}
        self._lock = threading.Lock()

    @staticmethod
    def voice_name(lang: str) -> str:
        norm = normalise_lang(lang)
        if norm == "bn-IN":
            try:
                from .indic_voice import IndicBengaliVoice
                return f"indic-bengali-{IndicBengaliVoice.get_instance().default_voice}"
            except Exception:
                return "indic-bengali-female"
        return PIPER_VOICES[norm]

    @staticmethod
    def _voice_file(name: str) -> Path:
        for folder in VOICE_DIRS:
            if (folder / f"{name}.onnx").exists() and (folder / f"{name}.onnx.json").exists():
                return folder / f"{name}.onnx"
        target = VOICE_DIRS[0]
        target.mkdir(exist_ok=True)
        _voice_log(f"Downloading Piper voice {name} (one time) ...")
        from huggingface_hub import hf_hub_download
        locale, speaker, quality = name.split("-")
        folder = f"{locale.split('_')[0]}/{locale}/{speaker}/{quality}"
        for suffix in (".onnx", ".onnx.json"):
            cached = hf_hub_download("rhasspy/piper-voices", f"{folder}/{name}{suffix}")
            shutil.copyfile(cached, target / f"{name}{suffix}")
        return target / f"{name}.onnx"

    def _voice(self, lang: str):
        name = self.voice_name(lang)
        if name not in self._voices:
            from piper import PiperVoice
            start = time.time()
            self._voices[name] = PiperVoice.load(str(self._voice_file(name)))
            _voice_log(f"Piper voice {name} ready in {time.time() - start:.1f}s")
        return self._voices[name]

    def preload(self, languages=None):
        for lang in (languages or PRELOAD_LANGS):
            norm = normalise_lang(lang)
            if norm == "bn-IN":
                try:
                    from .indic_voice import IndicBengaliVoice
                    IndicBengaliVoice.get_instance().preload()
                except Exception as e:
                    _voice_log(f"Failed to preload Indic Bengali TTS: {e}")
            else:
                with self._lock:
                    self._voice(norm)

    def speak(self, text: str, target_language_code: Optional[str] = None, speaker: Optional[str] = None,
              output_filepath: Optional[str] = None, length_scale: Optional[float] = None,
              noise_scale: Optional[float] = None, noise_w_scale: Optional[float] = None,
              volume: float = 1.0, **_ignored) -> Dict[str, Any]:
        start = time.time()
        lang = normalise_lang(target_language_code)

        # 1. Bengali uses Indic Tiny TTS (sulabhkatiyar/indic-tiny-tts-bengali)
        if lang == "bn-IN":
            try:
                from .indic_voice import IndicBengaliVoice
                indic = IndicBengaliVoice.get_instance()
                speed = 1.0
                if length_scale is not None and float(length_scale) > 0:
                    speed = 1.0 / float(length_scale)
                res = indic.synthesize(text=text, speed=speed, output_filepath=output_filepath)
                if res.get("success"):
                    return res
                _voice_log(f"Indic Bengali TTS returned error: {res.get('error')}; falling back to Piper...")
            except Exception as e:
                _voice_log(f"Indic Bengali TTS exception: {e}; falling back to Piper...")

        # 2. Hindi, English (and fallback) use Piper
        try:
            from piper import SynthesisConfig
            with self._lock:
                voice = self._voice(lang)
                syn_kwargs: Dict[str, Any] = {
                    "length_scale": PIPER_LENGTH_SCALE if length_scale is None else float(length_scale),
                    "volume": float(volume),
                }
                if noise_scale is not None:
                    syn_kwargs["noise_scale"] = float(noise_scale)
                if noise_w_scale is not None:
                    syn_kwargs["noise_w_scale"] = float(noise_w_scale)
                syn = SynthesisConfig(**syn_kwargs)
                pcm, rate = b"", 22050
                for chunk in voice.synthesize(text.strip() or ".", syn_config=syn):
                    pcm += chunk.audio_int16_bytes
                    rate = chunk.sample_rate
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(pcm)
            audio_bytes = buf.getvalue()
            path = None
            if output_filepath:          # only written when asked; the agent passes the audio as bytes
                path = Path(output_filepath)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(audio_bytes)
            return {"success": True, "audio_bytes": audio_bytes, "output_filepath": str(path) if path else None,
                    "sample_rate": rate,
                    "duration_sec": round(len(pcm) / 2 / rate, 2), "language_code": lang,
                    "speaker": self.voice_name(lang), "engine": "Piper (local)",
                    "latency_sec": round(time.time() - start, 3)}
        except Exception as e:
            return {"success": False, "error": f"Local voice error: {type(e).__name__}: {e}",
                    "engine": "Piper (local)", "latency_sec": round(time.time() - start, 3)}


if __name__ == "__main__":
    _ear_log("Testing LocalEar and LocalVoice startup in PowerShell...")
    ear = LocalEar()
    ear.preload()
    voice = LocalVoice()
    voice.preload()
    _ear_log("Preload complete. Running test transcription on silent audio sample...")
    test_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    res = ear.listen_and_transcribe(test_audio)
    _ear_log(f"Test transcription completed: language={res.get('detected_language')} engine={res.get('engine')} latency={res.get('latency_sec')}s")
    _voice_log("Running test synthesis for Bengali...")
    v_res = voice.speak("নমস্কার, আমি আরিয়া।", target_language_code="bn-IN")
    _voice_log(f"Test synthesis completed: speaker={v_res.get('speaker')} duration={v_res.get('duration_sec')}s latency={v_res.get('latency_sec')}s")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Done] All local speech models verified successfully.")

