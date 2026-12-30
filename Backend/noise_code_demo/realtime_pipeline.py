"""
The voice agent's turn logic, fully local: ear (IndicConformer + Parakeet), search (Chroma + e5 on
ONNX), brain (Gemma 4 E2B on ONNX Runtime) and voice (Piper). No cloud, no API.
"""
import os
import csv
import time
import hashlib
import unicodedata
from typing import Generator, Dict, Any, Optional, Union, List
from pathlib import Path
from .config import detect_language
from .brain_onnx import OnnxBrain
from .local_speech import LocalEar, LocalVoice, PIPER_LENGTH_SCALE
from .streamer import SentenceStreamChunker
from .retriever import MultilingualRetriever
from .vector_store import KnowledgeIndex
from . import conversation_end

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Settings (override in .env without editing code)
# ---------------------------------------------------------------------------
# Exact-match layer: a stored answer is spoken only when the word matcher scores at least this.
MATCH_THRESHOLD = float(os.getenv("AGENT_MATCH_THRESHOLD", "0.80"))
# How the brain answers questions that are not exact matches:
#   "facts" = only from the retrieved facts, otherwise "I don't know" (most accurate)
#   "open"  = use the facts when they fit, otherwise answer from its own knowledge (can be wrong)
BRAIN_MODE = os.getenv("AGENT_BRAIN_MODE", "facts").strip().lower()
# How many retrieved facts the brain is given.
FACTS_PER_QUESTION = int(os.getenv("AGENT_FACTS_PER_QUESTION", "4"))
# Reply length limit for the brain, in tokens.
BRAIN_MAX_TOKENS = int(os.getenv("AGENT_BRAIN_MAX_TOKENS", "120" if BRAIN_MODE == "facts" else "220"))
# How many previous exchanges the brain sees (0 = none).
HISTORY_TURNS = int(os.getenv("AGENT_HISTORY_TURNS", "0"))
# Questions the dataset could not answer exactly are logged here for review.
MISSED_LOG = Path(os.getenv("AGENT_MISSED_LOG", str(BASE_DIR / "missed_questions.csv")))
AUDIO_CACHE_DIR = Path(os.getenv("AGENT_AUDIO_CACHE_DIR", str(BASE_DIR / "audio_cache")))
# Piper voices are 22.05 kHz; only reported with cached audio.
VOICE_SAMPLE_RATE = 22050
# The voice is chosen per language in .env (AGENT_PIPER_BN / _HI / _EN); this name is only a label.
DEFAULT_SPEAKER = "piper"
TTS_ENGINE = "Piper (local)"
# Support hand-off: when the agent has no answer it offers to forward the call.
#   AGENT_HANDOFF=off      -> old behaviour (it only says it does not know)
HANDOFF_ENABLED = os.getenv("AGENT_HANDOFF", "on").strip().lower() not in ("off", "0", "false", "no")
SUPPORT_NUMBER = os.getenv("AGENT_SUPPORT_NUMBER", "9734370632").strip()
# Seconds the caller has to answer the offer before the call is disconnected.
HANDOFF_WAIT_SEC = float(os.getenv("AGENT_HANDOFF_WAIT_SEC", "3"))
# What happens when the caller says no or stays silent:
#   on (default) -> the agent says only "Goodbye" and the call is disconnected
#   off          -> the call is disconnected straight away, nothing is spoken
HANDOFF_GOODBYE = os.getenv("AGENT_HANDOFF_GOODBYE", "on").strip().lower() not in ("off", "0", "false", "no")
# The client sends this as text_input when the caller stayed silent after a question.
SILENCE_TOKEN = "__silence__"

SUPPORTED_REPLY_LANGS = ("bn-IN", "hi-IN", "en-IN")

# Streaming chunk settings:
#   AGENT_STREAM_CHUNKS=off (default) -> speaks and prints entire answer in one single line (no chunks)
#   AGENT_STREAM_CHUNKS=on            -> streams sentence-by-sentence as generated
STREAM_CHUNKS = os.getenv("AGENT_STREAM_CHUNKS", "off").strip().lower() in ("on", "1", "true", "yes")

# Max sentences from Gemma brain:
#   3 (default) = speak up to 3 complete, informative sentences
#   0           = keep all generated sentences
BRAIN_MAX_SENTENCES = int(os.getenv("AGENT_BRAIN_MAX_SENTENCES", "3"))
VECTOR_DIRECT_THRESHOLD = float(os.getenv("AGENT_VECTOR_DIRECT_THRESHOLD", "0.84"))


def _pipeline_log(layer: str, msg: str) -> str:
    from datetime import datetime
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] [{layer}] {msg}"
    try:
        print(line)
    except UnicodeEncodeError:
        try:
            enc = getattr(sys.stdout, "encoding", "utf-8") or "utf-8"
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))
        except Exception:
            pass
    return line


def _on(name: str, default: str = "on") -> bool:
    return os.getenv(name, default).strip().lower() not in ("off", "0", "false", "no")


def _lang_setting(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value if value in SUPPORTED_REPLY_LANGS else default


# ---------------------------------------------------------------------------
# Start of the conversation (start_session): greeting, then the caller chooses a language
# ---------------------------------------------------------------------------
# Spoken first. Empty = no greeting.
GREETING = os.getenv("AGENT_GREETING", "Hello, I am your AI Agent. How can I help you today?").strip()
GREETING_LANG = _lang_setting("AGENT_GREETING_LANG", "en-IN")
# on = after the greeting the caller chooses Bengali / Hindi / English
# off = no question; the language of every sentence is detected automatically (old behaviour)
LANGUAGE_CHOICE = _on("AGENT_LANGUAGE_CHOICE")
# The question, one part per language, each spoken with that language's voice. Empty = part left out.
LANGUAGE_QUESTION = [
    (os.getenv("AGENT_LANGUAGE_QUESTION_INTRO", "Please choose your language.").strip(), "en-IN"),
    (os.getenv("AGENT_LANGUAGE_QUESTION_BN", "বাংলায় কথা বলতে, বলুন বাংলা।").strip(), "bn-IN"),
    (os.getenv("AGENT_LANGUAGE_QUESTION_HI", "हिंदी में बात करने के लिए, कहिए हिंदी।").strip(), "hi-IN"),
    (os.getenv("AGENT_LANGUAGE_QUESTION_EN", "To talk in English, say English.").strip(), "en-IN"),
]
LANGUAGE_RETRY_PREFIX = ("Sorry, I didn't catch that.", "en-IN")
# Seconds the caller has to start answering the language question
LANG_CHOICE_WAIT_SEC = float(os.getenv("AGENT_LANG_CHOICE_WAIT_SEC", "8"))
# How many times the question is asked. After that: unclear speech -> the language it was spoken in;
# still silent -> "Goodbye" and disconnect.
LANG_CHOICE_TRIES = max(1, int(os.getenv("AGENT_LANG_CHOICE_TRIES", "2")))
# off (default) = the choice is the starting language; every sentence is detected again, so the caller
#                 can switch language at any time just by speaking it
# on            = the ear listens and the agent replies only in the chosen language (switch only by asking)
LANG_LOCK = _on("AGENT_LANG_LOCK", "off")
# Asking to switch ("ইংরেজিতে বলো", "हिंदी में बात करो", "speak in Bengali") works in both modes.
LANG_SWITCH_ON_REQUEST = _on("AGENT_LANG_SWITCH_ON_REQUEST")
# Words that, together with a language name, make a sentence a request to switch. "language" itself is
# left out on purpose: "How many letters are in the Bengali language?" is a question, not a request.
SWITCH_WORDS = {
    "speak", "talk", "switch", "change", "reply", "respond", "answer", "continue",
    "বলো", "বলুন", "বলবে", "বলবেন", "বলতে", "বলে", "কথা", "উত্তর", "চাই", "দাও", "দিন", "করো", "করুন",
    "বাত", "করো", "বোলো",
    "बोलो", "बोलिए", "बोलें", "बोलिये", "बात", "करो", "करिए", "कीजिए", "करें", "जवाब", "बताओ", "बताइए", "चाहिए",
}
SWITCH_MAX_WORDS = 8

# What the caller may say to choose. Matched inside the transcript, in any script, because the ear may
# write "Bengali" as English, Bengali or Hindi letters before a language is chosen.
LANGUAGE_NAMES = {
    "bn-IN": ["bengali", "bangla", "bangali", "bengal", "বাংলা", "বাঙালি", "বাঙ্গালি", "বেঙ্গলি", "বেঙ্গল",
              "बांग्ला", "बंगाली", "बंगला", "बेंगाली", "बंगाल"],
    "hi-IN": ["hindi", "हिंदी", "हिन्दी", "हिंदि", "हिन्दि", "হিন্দি", "হিন্দী"],
    "en-IN": ["english", "inglish", "ইংরেজি", "ইংরাজি", "ইংলিশ", "ইংলিস", "इंग्लिश", "इंगलिश", "अंग्रेजी",
              "अंग्रेज़ी"],
}
LANGUAGE_CHOSEN = {
    "bn-IN": "ঠিক আছে, আমি বাংলায় কথা বলব। বলুন, আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
    "hi-IN": "ठीक है, मैं हिंदी में बात करूँगी। बताइए, मैं आपकी कैसे मदद कर सकती हूँ?",
    "en-IN": "Okay, I will speak in English. How can I help you?",
}

# ---------------------------------------------------------------------------
# No answer: ask the caller to explain again, then forward to the support team
# ---------------------------------------------------------------------------
# Unanswered questions in a row before the call is forwarded. 2 = the first one gets "please explain
# again", the second one is forwarded. Any answered question starts the count again.
MAX_MISSES = max(1, int(os.getenv("AGENT_MAX_MISSES", "2")))
# off (default) = forward straight away after the last miss
# on            = ask first ("say Yes to forward"); No or silence -> Goodbye
HANDOFF_CONFIRM = _on("AGENT_HANDOFF_CONFIRM", "off")
RETRY_MESSAGES = {
    "bn-IN": "দুঃখিত, এর উত্তর আমি খুঁজে পাইনি। আপনার কী দরকার, অনুগ্রহ করে একটু অন্যভাবে বলবেন?",
    "hi-IN": "क्षमा करें, मुझे इसका उत्तर नहीं मिला। आपको क्या चाहिए, कृपया थोड़ा दूसरे शब्दों में बताइए।",
    "en-IN": "Sorry, I couldn't find an answer to that. Could you please tell me in other words what you need?",
}
AUTO_FORWARD_MESSAGES = {
    "bn-IN": "দুঃখিত, এই বিষয়ে আমি সাহায্য করতে পারছি না। আপনার কলটি আমাদের সাপোর্ট টিমের কাছে ফরওয়ার্ড করছি। অনুগ্রহ করে লাইনে থাকুন।",
    "hi-IN": "क्षमा करें, इस विषय में मैं मदद नहीं कर पा रही हूँ। मैं आपकी कॉल हमारी सपोर्ट टीम को फ़ॉरवर्ड कर रही हूँ। कृपया लाइन पर बने रहें।",
    "en-IN": "Sorry, I can't help with this. I am forwarding your call to our support team. Please stay on the line.",
}

DECLINE_MESSAGES = {
    "bn-IN": "দুঃখিত, এই প্রশ্নের উত্তর আমার জানা নেই।",
    "hi-IN": "क्षमा करें, मुझे इस प्रश्न का उत्तर नहीं पता।",
    "en-IN": "Sorry, I don't know the answer to that question.",
}

# Spoken instead of the plain "I don't know" when hand-off is on.
HANDOFF_MESSAGES = {
    "bn-IN": "দুঃখিত, এই প্রশ্নের উত্তর আমার কাছে নেই। কলটি আমাদের সাপোর্ট টিমের কাছে ফরওয়ার্ড করতে চাইলে অনুগ্রহ করে হ্যাঁ বলুন।",
    "hi-IN": "क्षमा करें, इस प्रश्न का उत्तर मेरे पास नहीं है। अगर आप चाहते हैं कि कॉल हमारी सपोर्ट टीम को फॉरवर्ड कर दी जाए, तो कृपया 'हाँ' कहें।",
    "en-IN": "Sorry, I don't have the answer to this question. If you'd like, I can forward this call to our support team. Please say 'yes' to confirm.",
}

CONFIRM_MAX_WORDS = 6
YES_WORDS = {
    "yes", "yeah", "yep", "sure", "ok", "okay", "confirm", "forward", "please", "yup", "definitely",
    "হ্যাঁ", "হ্যা", "হাঁ", "ঠিক আছে", "করুন", "দিন", "ফরওয়ার্ড", "প্লিজ",
    "हाँ", "हां", "हाँजी", "हांजी", "ठीक है", "ज़रूर", "जरूर", "कर दीजिए", "कर दो", "फॉरवर्ड",
}
NO_WORDS = {
    "no", "nope", "cancel", "don't", "stop", "never",
    "না", "লাগবে না", "দরকার নেই", "করবেন না",
    "नहीं", "नही", "ना", "मत करो", "नहीं चाहिए",
}

FACTS_PROMPTS = {
    "bn-IN": ("তুমি আরিয়া, বিয়াস কনসালটেন্সির ভয়েস সহকারী। নিচের তথ্য ব্যবহার করে স্পষ্ট এবং তথ্যবহুলভাবে বাংলায় সম্পূর্ণ উত্তর দিন (২-৩টি বাক্যে)। কোনো চিন্তা বা ভূমিকা দেবে না। তথ্যে উত্তর না থাকলে শুধু বলো: "
              "'দুঃখিত, এই প্রশ্নের উত্তর আমার জানা নেই।'"),
    "hi-IN": ("आप आरिया हैं, ब्यास कंसल्टेंसी की वॉइस सहायक। केवल नीचे दी गई जानकारी का उपयोग करके प्रश्न का उत्तर स्पष्ट रूप से हिंदी में (२-३ वाक्यों में) दें। कोई सोच या भूमिका न दें। यदि उत्तर जानकारी में नहीं है, तो केवल कहें: "
              "'क्षमा करें, मुझे इस प्रश्न का उत्तर नहीं पता।'"),
    "en-IN": ("You are Aria, a voice assistant at Beas Consultancy & Services. Answer clearly, informatively, and completely in English (2-3 natural sentences), "
              "using only the facts below. Do not include thinking, reasoning, or preamble. If the answer is not in the facts, say only: "
              "'Sorry, I don't know the answer to that question.'"),
}
OPEN_PROMPTS = {
    "bn-IN": ("তুমি আরিয়া, বিয়াস কনসালটেন্সির ভয়েস সহকারী। বাংলায় স্পষ্ট ও তথ্যবহুল উত্তর দিন (২-৩টি বাক্যে)। কোনো চিন্তা বা ভূমিকা দেবে না। নিচের তথ্যে উত্তর থাকলে "
              "সেটাই ব্যবহার করো। না থাকলে নিজের জ্ঞান থেকে সংক্ষেপে সম্পূর্ণ উত্তর দাও। প্রশ্ন বুঝতে না পারলে বা "
              "উত্তর নিশ্চিতভাবে না জানলে শুধু বলো: "
              "'দুঃখিত, এই প্রশ্নের উত্তর আমার জানা নেই।'"),
    "hi-IN": ("आप आरिया हैं, ब्यास कंसल्टेंसी की वॉइस सहायक। उत्तर सीधे हिंदी में स्पष्ट और पूर्ण रूप से (२-३ वाक्यों में) दें। कोई सोच या भूमिका न दें। यदि नीचे दी गई जानकारी में "
              "उत्तर है तो उसी का उपयोग करें। यदि नहीं है तो अपने ज्ञान से उत्तर दें। यदि प्रश्न समझ में "
              "न आए या आप निश्चित नहीं हैं तो केवल कहें: 'क्षमा करें, मुझे इस प्रश्न का उत्तर नहीं पता।'"),
    "en-IN": ("You are Aria, a voice assistant at Beas Consultancy & Services. Answer clearly, informatively, and completely in English (2-3 natural sentences). Do not include thinking, reasoning, or preamble. If the facts below "
              "contain the answer, use them. If they do not, answer from your own knowledge. If you do not "
              "understand the question or are not sure of the answer, say only: "
              "'Sorry, I don't know the answer to that question.'"),
}
NO_ANSWER_MARKERS = {
    "bn-IN": ["জানি না", "জানা নেই", "বোঝা গেল না", "স্পষ্ট নয়", "পরিষ্কার নয়", "উত্তর নেই", "কাছে নেই", "তথ্য নেই", "বলতে পারছি না", "বলতে পারব না"],
    "hi-IN": ["नहीं पता", "पता नहीं", "नहीं जानता", "नहीं जानती", "समझ नहीं", "समझ में नहीं", "स्पष्ट नहीं",
              "जानकारी नहीं", "उत्तर नहीं है", "नहीं बता सकत"],
    "en-IN": ["don't know", "do not know", "don't understand", "do not understand", "didn't understand",
              "not sure what you", "not clear", "unclear", "i don't have", "i do not have",
              "can't answer", "cannot answer", "unable to answer", "no information"],
}

# These three prompts are the ones measured in the benchmark (19 of 19 correct).
FACTS_PROMPTS = {
    "bn-IN": ("তুমি বুলবুল, একটি ভয়েস সহকারী। শুধু নিচের তথ্য ব্যবহার করে প্রশ্নের উত্তর বাংলায় "
              "বাংলায় কেবল একটি ছোট বাক্যে উত্তর দিন। কোনো চিন্তা বা ভূমিকা দেবে না। তথ্যে উত্তর না থাকলে শুধু বলো: "
              "'দুঃখিত, এই প্রশ্নের উত্তর আমার জানা নেই।'"),
    "hi-IN": ("आप बुलबुल हैं, एक वॉइस सहायक। केवल नीचे दी गई जानकारी का उपयोग करके प्रश्न का उत्तर सीधे हिंदी में "
              "केवल एक छोटे वाक्य में हिंदी में उत्तर दें। कोई सोच या भूमिका न दें। यदि उत्तर जानकारी में नहीं है, तो केवल कहें: "
              "'क्षमा करें, मुझे इस प्रश्न का उत्तर नहीं पता।'"),
    "en-IN": ("You are Bulbul, a voice assistant. Answer in only one single short sentence in English, "
              "using only the facts below. Do not include thinking, reasoning, or preamble. If the answer is not in the facts, say only: "
              "'Sorry, I don't know the answer to that question.'"),
}
OPEN_PROMPTS = {
    "bn-IN": ("তুমি বুলবুল, একটি ভয়েস সহকারী। উত্তর বাংলায় কেবল একটি ছোট বাক্যে উত্তর দিন। কোনো চিন্তা বা ভূমিকা দেবে না। নিচের তথ্যে উত্তর থাকলে "
              "সেটাই ব্যবহার করো। না থাকলে নিজের জ্ঞান থেকে সংক্ষেপে উত্তর দাও। প্রশ্ন বুঝতে না পারলে বা "
              "উত্তর নিশ্চিতভাবে না জানলে শুধু বলো: "
              "'দুঃখিত, এই প্রশ্নের উত্তর আমার জানা নেই।'"),
    "hi-IN": ("आप बुलबुल हैं, एक वॉइस सहायक। उत्तर सीधे हिंदी में केवल एक छोटे वाक्य में उत्तर दें। कोई सोच या भूमिका न दें। यदि नीचे दी गई जानकारी में "
              "उत्तर है तो उसी का उपयोग करें। यदि नहीं है तो अपने ज्ञान से संक्षेप में उत्तर दें। यदि प्रश्न समझ में "
              "न आए या आप निश्चित नहीं हैं तो केवल कहें: 'क्षमा करें, मुझे इस प्रश्न का उत्तर नहीं पता।'"),
    "en-IN": ("You are Bulbul, a voice assistant. Answer in only one single short sentence in english. Do not include thinking, reasoning, or preamble. If the facts below "
              "contain the answer, use them. If they do not, answer briefly from your own knowledge. If you do not "
              "understand the question or are not sure of the answer, say only: "
              "'Sorry, I don't know the answer to that question.'"),
}
FACT_LABEL = {"bn-IN": "তথ্য", "hi-IN": "जानकारी", "en-IN": "Fact"}
QUESTION_LABEL = {"bn-IN": "প্রশ্ন", "hi-IN": "प्रश्न", "en-IN": "Question"}


class AudioCache:
    """
    Stores synthesized speech on disk, keyed by text + language + Piper voice + speed, so changing the
    voice or the speed never plays old audio.
    """

    def __init__(self, directory: Path, voice: LocalVoice):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.voice = voice

    def _path(self, text: str, lang: str, speaker: str) -> Path:
        key = "|".join(["piper", self.voice.voice_name(lang), lang, str(PIPER_LENGTH_SCALE), text.strip()])
        return self.directory / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".wav")

    def get(self, text: str, lang: str, speaker: str):
        path = self._path(text, lang, speaker)
        if path.exists() and path.stat().st_size > 1000:
            return path.read_bytes(), str(path)
        return None

    def put(self, audio_bytes: bytes, text: str, lang: str, speaker: str) -> str:
        path = self._path(text, lang, speaker)
        path.write_bytes(audio_bytes)
        return str(path)


class _BrainHolder:
    """Keeps the call shape pipeline.brain.brain used by ws_server.py and the check scripts."""

    def __init__(self, brain):
        self.brain = brain


class RealtimeVoicePipeline:
    """
    Voice pipeline with three answer layers:

      1. Exact match  : the word matcher recognises a stored question
                        -> the stored answer is spoken from cached audio (no brain, no TTS call)
      2. Brain + facts: the vector database finds the closest facts
                        -> the local brain (Gemma) answers from them in the user's language
      3. No answer    : the agent asks the caller to say it in other words; after AGENT_MAX_MISSES
                        unanswered questions in a row (default 2) the call is forwarded to the
                        support team (with AGENT_HANDOFF_CONFIRM=on it asks yes / no first)
                        (the turn_done event carries a 'call_action' for the phone system)

    A conversation starts with start_session(): greeting, then the caller chooses Bengali, Hindi or
    English, and the agent listens and replies in that language.

    Everything runs on this machine: ear, search, brain and voice.
    """

    def __init__(self, auto_load_llm: bool = False, **_ignored):
        self.ear = LocalEar()
        self.brain = _BrainHolder(OnnxBrain())
        self.voice = LocalVoice()
        self.retriever = MultilingualRetriever()   # exact-match word matcher
        self.knowledge = KnowledgeIndex()          # vector database
        self.chunker = SentenceStreamChunker()
        self.audio_cache = AudioCache(AUDIO_CACHE_DIR, self.voice)
        self.conversation_history: List[Dict[str, str]] = []
        self._handoff_lang: Optional[str] = None   # set while waiting for the caller's yes / no
        self._handoff_time = 0.0
        # Conversation state, reset by start_session(). Without start_session() (check scripts, old
        # clients) the agent works as before: no greeting, language detected for every sentence.
        self.phase = "talk"                        # "choose_language" until the caller has chosen
        self.session_lang: Optional[str] = None    # the language the caller chose
        self._lang_tries = 0                       # times the language question was asked
        self._misses = 0                           # unanswered questions in a row

        try:
            self.retriever.initialize()
        except Exception as e:
            print(f"[Pipeline] Warning: the question matcher could not start ({e}).")
        try:
            self.knowledge.initialize()
        except Exception as e:
            print(f"[Pipeline] Warning: the vector database could not start ({e}). The brain will get no facts.")

        print(f"[Pipeline] Brain: {self.brain.brain.model_id}")
        print(f"[Pipeline] Brain mode: {BRAIN_MODE} | facts per question: {FACTS_PER_QUESTION} | "
              f"reply limit: {BRAIN_MAX_TOKENS} tokens")
        # The support number is never printed, only whether one is set.
        number_state = "number set" if SUPPORT_NUMBER else "NO NUMBER SET"
        print(f"[Pipeline] Support hand-off: {'on, ' + number_state if HANDOFF_ENABLED else 'off'} | "
              f"forward after {MAX_MISSES} unanswered question(s) in a row"
              f"{', asks yes / no first' if HANDOFF_CONFIRM else ''}")
        print(f"[Pipeline] Start: greeting {'on' if GREETING else 'off'} | language choice "
              f"{'on' + (' (locked after the choice)' if LANG_LOCK else ' (switch any time by speaking or asking)') if LANGUAGE_CHOICE else 'off'}")
        print("[Pipeline] Ear: IndicConformer + Parakeet | Voice: Piper | all local")
        if auto_load_llm:
            self.brain.brain.load_model()
            self.preload_speech()

    def preload_speech(self):
        """Loads the local ear and voice now, so the first question is not slowed by loading."""
        for part in (self.ear, self.voice):
            if hasattr(part, "preload"):
                try:
                    part.preload()
                except Exception as e:
                    print(f"[Pipeline] Warning: could not preload {type(part).__name__}: {e}")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _reply_language(user_text: str, stt_lang: Optional[str]) -> str:
        """Language to answer in: the script of the transcript first, then what the ear reported."""
        fallback = stt_lang if stt_lang in SUPPORTED_REPLY_LANGS else "en-IN"
        lang = detect_language(user_text, default=fallback)
        return lang if lang in SUPPORTED_REPLY_LANGS else fallback

    @staticmethod
    def _words(text: str) -> List[str]:
        # Split on spaces and trim punctuation. (A regex \\w split would break Bengali and Hindi
        # words apart at their vowel signs.)
        text = unicodedata.normalize("NFC", text or "").lower().replace("\u2019", "'")
        words = (w.strip(".,!?;:\"'()[]-\u2013\u2014\u2026\u0964\u0965") for w in text.split())
        return [w for w in words if w]

    @classmethod
    def classify_confirmation(cls, text: str) -> str:
        """The caller's reply to the hand-off offer: 'yes', 'no' or 'other' (a new question)."""
        words = cls._words(text)
        if not words or len(words) > CONFIRM_MAX_WORDS:
            return "other"
        if any(w in NO_WORDS for w in words):
            return "no"
        if any(w in YES_WORDS for w in words):
            return "yes"
        return "other"

    @staticmethod
    def _is_no_answer(sentence: str, lang: str) -> bool:
        """True when the brain's sentence means 'I don't know' or 'I don't understand'."""
        text = unicodedata.normalize("NFC", sentence or "").lower().replace("\u2019", "'")
        return any(marker in text for marker in NO_ANSWER_MARKERS.get(lang, []))

    def _handoff_pending(self) -> Optional[str]:
        """Language of the open hand-off offer, or None. An offer nobody answered expires by itself."""
        if self._handoff_lang and time.time() - self._handoff_time > max(60.0, HANDOFF_WAIT_SEC * 10):
            self._handoff_lang = None
        return self._handoff_lang

    @staticmethod
    def parse_language_choice(text: str) -> Optional[str]:
        """'bn-IN' / 'hi-IN' / 'en-IN' when the caller named a language, else None.
        If several are named ("Hindi... no, Bengali"), the last one counts."""
        norm = unicodedata.normalize("NFC", text or "").lower()
        best, best_pos = None, -1
        for lang, names in LANGUAGE_NAMES.items():
            for name in names:
                pos = norm.rfind(unicodedata.normalize("NFC", name))
                if pos > best_pos:
                    best, best_pos = lang, pos
        return best

    def switch_request(self, text: str, current: Optional[str]) -> Optional[str]:
        """The language the caller asks to switch to, or None. A bare language name ("English") counts;
        a longer sentence needs a request word too, so questions that mention a language stay questions."""
        if not LANG_SWITCH_ON_REQUEST:
            return None
        target = self.parse_language_choice(text)
        if not target or target == current:
            return None
        words = self._words(text)
        if len(words) <= 2 or (len(words) <= SWITCH_MAX_WORDS and any(w in SWITCH_WORDS for w in words)):
            return target
        return None

    def _set_language(self, lang: str):
        self.session_lang = lang
        self.phase = "talk"
        if hasattr(self.ear, "_last_lang"):
            self.ear._last_lang = lang             # also the starting point if AGENT_LANG_LOCK=off

    def _say(self, segments, spk: str, start_time: float, synthesize: bool, stats: Dict[str, Any]):
        """Speaks (text, language) parts in order, each with its own voice, from the audio cache when possible."""
        for text, lang in segments:
            if not text:
                continue
            sentences = (self.chunker.split_text(text) or [text]) if STREAM_CHUNKS else [text]
            for sentence in sentences:
                stats["chunks"] += 1
                stats["text"] = (stats["text"] + " " + sentence).strip()
                event = self._speak_chunk(sentence, lang, spk, stats["chunks"], cacheable=True, synthesize=synthesize)
                if stats["first_audio"] is None:
                    stats["first_audio"], stats["first_cached"] = round(time.time() - start_time, 3), event["cached"]
                yield event

    @staticmethod
    def _new_stats() -> Dict[str, Any]:
        return {"chunks": 0, "text": "", "first_audio": None, "first_cached": False}

    def _done(self, stats, source: str, call_action, start_time: float, stt_sec: float, stt_engine: str,
              spk: str) -> Dict[str, Any]:
        spoken = f"first audio ready {stats['first_audio']}s" if stats["first_audio"] is not None else "nothing spoken"
        total_sec = round(time.time() - start_time, 3)
        source_desc = {"dataset": "stored answer", "brain": "brain", "declined": "not known",
                       "retry": "not known, asked again", "forward": "forwarding",
                       "disconnect": "ending the chat", "ended": "ending the chat", "greeting": "greeting",
                       "language_question": "asked for the language",
                       "language_chosen": "language chosen", "language_switched": "language switched"}.get(source, source)
        line_done = _pipeline_log("Pipeline", f"[Step 4: Turn Done] Total latency: {total_sec:.3f}s | STT: {stt_sec:.3f}s | {spoken} | Source: {source_desc}{' (cached audio)' if stats['first_cached'] else ''}")
        return {
            "type": "turn_done",
            "full_response": stats["text"],
            "answer_source": source,
            "call_action": call_action,
            "language": self.session_lang,
            "timing": {"stt_sec": stt_sec, "first_audio_ready_sec": stats["first_audio"],
                       "first_audio_from_cache": stats["first_cached"]},
            "total_latency_sec": total_sec,
            "chunks_count": stats["chunks"],
            "log_line": line_done,
            "usage": {"tts_characters": len(stats["text"]), "llm_tokens": 0, "stt_engine": stt_engine,
                      "tts_engine": TTS_ENGINE},
        }

    # ------------------------------------------------------------- session start
    def start_session(self, speaker: Optional[str] = None, synthesize: bool = True):
        """
        Starts a new conversation: forgets the previous one, speaks the greeting and, with
        AGENT_LANGUAGE_CHOICE=on, asks the caller to choose Bengali, Hindi or English.
        Yields sentence_chunk events and a turn_done whose call_action is
        {'action': 'await_language', 'timeout_sec': ...} while the choice is open.
        """
        start_time = time.time()
        spk = speaker or DEFAULT_SPEAKER
        self.conversation_history.clear()
        self._handoff_lang = None
        self._misses = 0
        self._lang_tries = 0
        self.session_lang = None
        if hasattr(self.ear, "_last_lang"):
            self.ear._last_lang = None
        self.phase = "choose_language" if LANGUAGE_CHOICE else "talk"

        segments = [(GREETING, GREETING_LANG)]
        call_action = None
        if LANGUAGE_CHOICE:
            segments += LANGUAGE_QUESTION
            self._lang_tries = 1
            call_action = {"action": "await_language", "timeout_sec": LANG_CHOICE_WAIT_SEC}
        stats = self._new_stats()
        yield from self._say(segments, spk, start_time, synthesize, stats)
        print(f"[Session] New conversation{': waiting for the language choice' if LANGUAGE_CHOICE else ''}")
        yield self._done(stats, "greeting", call_action, start_time, 0.0, "none", spk)

    def _language_turn(self, user_text: str, stt_lang: Optional[str], spk: str, start_time: float,
                       stt_sec: float, stt_engine: str, synthesize: bool):
        """The caller's answer to the language question (or silence)."""
        stats = self._new_stats()
        heard = bool(user_text)

        if heard and conversation_end.is_end_request(user_text):
            lang = self._reply_language(user_text, stt_lang)
            self.phase = "talk"
            yield from self._say([(conversation_end.THANKS[lang], lang)], spk, start_time, synthesize, stats)
            print("[Session] Caller asked to end the conversation -> disconnect")
            yield self._done(stats, "ended", {"action": "disconnect", "reason": "caller_request"},
                             start_time, stt_sec, stt_engine, spk)
            return

        choice = self.parse_language_choice(user_text) if heard else None
        how = "named"
        if choice is None and self._lang_tries >= LANG_CHOICE_TRIES:
            if heard:
                # Asked enough times: continue in the language the caller is speaking.
                choice, how = self._reply_language(user_text, stt_lang), "spoken"
            else:
                self.phase = "talk"
                lang = GREETING_LANG
                goodbye = [(GOODBYE_MESSAGES[lang], lang)] if HANDOFF_GOODBYE else []
                yield from self._say(goodbye, spk, start_time, synthesize, stats)
                print("[Session] No language chosen (silence) -> disconnect")
                yield self._done(stats, "disconnect", {"action": "disconnect", "reason": "silence"},
                                 start_time, stt_sec, stt_engine, spk)
                return

        if choice:
            self._set_language(choice)
            yield from self._say([(LANGUAGE_CHOSEN[choice], choice)], spk, start_time, synthesize, stats)
            print(f"[Session] Language chosen: {choice} ({how})")
            yield self._done(stats, "language_chosen", None, start_time, stt_sec, stt_engine, spk)
            return

        # Not understood: ask again
        self._lang_tries += 1
        yield from self._say([LANGUAGE_RETRY_PREFIX] + LANGUAGE_QUESTION, spk, start_time, synthesize, stats)
        print(f"[Session] Language not understood ({'silence' if not heard else repr(user_text[:40])}), asked again")
        yield self._done(stats, "language_question", {"action": "await_language", "timeout_sec": LANG_CHOICE_WAIT_SEC},
                         start_time, stt_sec, stt_engine, spk)

    def _speak_chunk(self, text: str, lang: str, speaker: str, index: int,
                     cacheable: bool = False, synthesize: bool = True) -> Dict[str, Any]:
        """Builds a sentence_chunk event. Cached audio is used when available."""
        event = {
            "type": "sentence_chunk",
            "chunk_index": index,
            "text": text,
            "speaker": speaker,
            "language_code": lang,
            "cached": False,
            "audio_bytes": None,
            "audio_filepath": None,
            "sample_rate": None,
            "tts_latency_sec": 0.0,
            "log_line": None,
        }
        if not synthesize:
            return event

        cached = self.audio_cache.get(text, lang, speaker) if cacheable else None
        if cached:
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({lang}, {speaker}): \"{text}\" -> audio from cache")
            event.update({"audio_bytes": cached[0], "audio_filepath": cached[1],
                          "sample_rate": VOICE_SAMPLE_RATE, "cached": True, "log_line": line})
            return event

        tts_res = self.voice.speak(text=text, target_language_code=lang, speaker=speaker)
        dur = tts_res.get("duration_sec", 0.0)
        lat = tts_res.get("latency_sec", 0.0)
        if not tts_res.get("success"):
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({lang}, {speaker}): TTS failed ({tts_res.get('error')})")
        else:
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({lang}, {speaker}): \"{text}\" -> {dur:.2f}s audio in {lat:.2f}s")
        audio_bytes = tts_res.get("audio_bytes")
        path = tts_res.get("output_filepath")
        if cacheable and tts_res.get("success") and audio_bytes:
            path = self.audio_cache.put(audio_bytes, text, lang, speaker)
        event.update({"audio_bytes": audio_bytes, "audio_filepath": path,
                      "sample_rate": tts_res.get("sample_rate"), "tts_latency_sec": lat, "log_line": line})
        return event

    def warm_audio_cache(self, speaker: Optional[str] = None) -> Dict[str, int]:
        """Synthesizes every stored dataset answer once, so exact-match answers need no TTS call."""
        spk = speaker or DEFAULT_SPEAKER
        if not self.retriever.is_initialized:
            self.retriever.initialize()

        items = []
        for rec in self.retriever.records:
            for lang in SUPPORTED_REPLY_LANGS:
                answer = MultilingualRetriever.answer_for(rec, lang)
                if answer:
                    for chunk in self.chunker.split_text(answer) or [answer]:
                        items.append((chunk, lang))
        items += [(msg, lang) for lang, msg in DECLINE_MESSAGES.items()]
        for table in (HANDOFF_MESSAGES, FORWARD_MESSAGES, conversation_end.THANKS, LANGUAGE_CHOSEN,
                      RETRY_MESSAGES, AUTO_FORWARD_MESSAGES) + ((GOODBYE_MESSAGES,) if HANDOFF_GOODBYE else ()):
            for lang, msg in table.items():
                items += [(chunk, lang) for chunk in self.chunker.split_text(msg) or [msg]]
        # Greeting and language question
        for msg, lang in [(GREETING, GREETING_LANG), LANGUAGE_RETRY_PREFIX] + LANGUAGE_QUESTION:
            if msg:
                items += [(chunk, lang) for chunk in self.chunker.split_text(msg) or [msg]]

        stats = {"total": len(items), "already_cached": 0, "created": 0, "failed": 0, "characters_sent": 0}
        for n, (text, lang) in enumerate(items, 1):
            if self.audio_cache.get(text, lang, spk):
                stats["already_cached"] += 1
                continue
            event = self._speak_chunk(text, lang, spk, n, cacheable=True)
            if event.get("audio_bytes"):
                stats["created"] += 1
                stats["characters_sent"] += len(text)
                print(f"  [{n}/{len(items)}] cached ({lang}): {text[:60]}")
            else:
                stats["failed"] += 1
                print(f"  [{n}/{len(items)}] FAILED ({lang}): {text[:60]}")
        return stats

    def _history_for_brain(self) -> List[Dict[str, str]]:
        if HISTORY_TURNS <= 0:
            return []
        return self.conversation_history[-2 * HISTORY_TURNS:]

    @staticmethod
    def _log_missed(question: str, lang: str, answered_by: str, reply: str, top_fact: str):
        """Appends a non-exact question to missed_questions.csv so it can be reviewed and added to the dataset."""
        try:
            is_new = not MISSED_LOG.exists()
            with open(MISSED_LOG, mode="a", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(["time", "language", "question", "answered_by", "reply", "closest_fact"])
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), lang, question, answered_by, reply, top_fact])
        except Exception as e:
            print(f"[Pipeline] Could not write {MISSED_LOG.name}: {e}")

    # --------------------------------------------------------------------- turn
    def stream_turn(
        self,
        audio_input: Optional[Union[str, Path, bytes]] = None,
        text_input: Optional[str] = None,
        language_code: Optional[str] = None,
        speaker: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        synthesize: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Yields events:
        - {'type': 'stt_done', 'transcript': ...}
        - {'type': 'knowledge_retrieved', 'matched_question', 'ground_truth_fact', 'similarity_score'}
        - {'type': 'sentence_chunk', 'text', 'audio_bytes', ...}
        - {'type': 'turn_done', 'full_response', 'answer_source', 'timing', 'call_action', ...}
          call_action is None, or one of:
            {'action': 'await_language', 'timeout_sec': 8}       the language question was spoken
            {'action': 'await_confirmation', 'timeout_sec': 3}   the offer was spoken; listen for yes / no
            {'action': 'forward', 'number': '...'}               forward the call to the support team
            {'action': 'disconnect', 'reason': 'no' | 'silence'} the caller said no or stayed silent
        text_input='__silence__' tells the pipeline the caller did not answer the offer.
        - {'type': 'error', 'error': ...}
        synthesize=False skips speech (used by the text-only check script).
        """
        start_time = time.time()
        spk = speaker or DEFAULT_SPEAKER
        stt_lang = language_code if language_code not in (None, "", "auto", "unknown") else None
        stt_engine = "none (text input)"
        stt_sec = 0.0

        # The chosen language, when the caller has chosen one and it is locked
        locked = self.session_lang if (self.session_lang and LANG_LOCK and self.phase == "talk") else None

        # 1. Ear
        if audio_input is not None:
            stt_res = self.ear.listen_and_transcribe(audio_input=audio_input, language_code=locked or stt_lang,
                                                     force_language=locked)
            if not stt_res.get("success"):
                yield {"type": "error", "error": stt_res.get("error", "STT Error")}
                return
            user_text = (stt_res.get("transcript") or "").strip()
            stt_lang = stt_res.get("detected_language") or stt_lang
            stt_engine = stt_res.get("engine", "local ear")
            stt_sec = round(time.time() - start_time, 3)
            # Yield Ear & VAD log lines live to frontend
            ear_logs = stt_res.get("details", {}).get("log_lines", [])
            for eline in ear_logs:
                yield {"type": "log", "line": eline}
            yield {"type": "stt_done", "transcript": user_text, "latency_sec": stt_res.get("latency_sec"),
                   "ear_details": stt_res.get("details")}
        else:
            user_text = (text_input or "").strip()
            if user_text != SILENCE_TOKEN:
                yield {"type": "log", "line": f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Input] Received text query: \"{user_text}\""}
                yield {"type": "stt_done", "transcript": user_text, "latency_sec": 0.0}

        silent = user_text == SILENCE_TOKEN

        # 1a. The caller is answering the language question
        if self.phase == "choose_language":
            if silent:
                yield {"type": "stt_done", "transcript": "", "latency_sec": 0.0, "silence": True}
            yield from self._language_turn("" if silent else user_text, stt_lang, spk, start_time,
                                           stt_sec, stt_engine, synthesize)
            return

        pending_lang = self._handoff_pending()

        # 1b. The caller is answering the hand-off offer
        # ("ঠিক আছে, ফোন রাখছি" contains a yes-word, but is a request to end, handled below)
        if pending_lang and (silent or (self.classify_confirmation(user_text) != "other"
                                        and not conversation_end.is_end_request(user_text))):
            decision = "silence" if silent else self.classify_confirmation(user_text)
            self._handoff_lang = None
            lang = pending_lang
            if decision == "yes":
                message, source = FORWARD_MESSAGES[lang], "forward"
                call_action = {"action": "forward", "number": SUPPORT_NUMBER}
            else:
                message, source = (GOODBYE_MESSAGES[lang] if HANDOFF_GOODBYE else ""), "disconnect"
                call_action = {"action": "disconnect", "reason": decision}
            if silent:
                yield {"type": "stt_done", "transcript": "", "latency_sec": 0.0, "silence": True}
            chunk_idx = 0
            first_audio_sec, first_cached = None, False
            for sentence in (self.chunker.split_text(message) or [message]) if message else []:
                chunk_idx += 1
                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                if first_audio_sec is None:
                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                yield event
            print(f"[Handoff] Caller reply: {decision} -> {call_action['action']}")
            spoken = f"first audio ready {first_audio_sec}s" if first_audio_sec is not None else "nothing spoken"
            print(f"[Timing] STT {stt_sec}s | {spoken} | source: {source}{' (cached audio)' if first_cached else ''}")
            yield {
                "type": "turn_done",
                "full_response": message,
                "answer_source": source,
                "call_action": call_action,
                "timing": {"stt_sec": stt_sec, "first_audio_ready_sec": first_audio_sec,
                           "first_audio_from_cache": first_cached},
                "total_latency_sec": round(time.time() - start_time, 3),
                "chunks_count": chunk_idx,
                "usage": {"tts_characters": len(message), "llm_tokens": 0, "stt_engine": stt_engine,
                          "tts_engine": TTS_ENGINE},
            }
            return

        # Anything else after the offer is a new question; the offer is dropped.
        self._handoff_lang = None
        if silent:
            user_text = ""
        if not user_text:
            is_vad_filtered = bool(locals().get("stt_res", {}).get("details", {}).get("vad_filtered"))
            yield {
                "type": "turn_done",
                "full_response": "",
                "answer_source": "vad_filtered" if is_vad_filtered else "silence",
                "total_latency_sec": round(time.time() - start_time, 3),
                "chunks_count": 0,
            }
            return

        lang = locked or self._reply_language(user_text, stt_lang)
        previous_lang = self.session_lang or lang
        if self.session_lang and not locked:
            self.session_lang = lang                # the caller switched just by speaking another language

        # 1c. The caller asks to end the conversation: thank them and disconnect
        if conversation_end.is_end_request(user_text):
            message = conversation_end.THANKS[lang]
            chunk_idx, first_audio_sec, first_cached = 0, None, False
            for sentence in self.chunker.split_text(message) or [message]:
                chunk_idx += 1
                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                if first_audio_sec is None:
                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                yield event
            self.conversation_history.clear()
            print(f"[Pipeline] Caller asked to end the conversation -> disconnect")
            print(f"[Timing] STT {stt_sec}s | first audio ready {first_audio_sec}s | source: ended"
                  f"{' (cached audio)' if first_cached else ''}")
            yield {
                "type": "turn_done",
                "full_response": message,
                "answer_source": "ended",
                "call_action": {"action": "disconnect", "reason": "caller_request"},
                "timing": {"stt_sec": stt_sec, "first_audio_ready_sec": first_audio_sec,
                           "first_audio_from_cache": first_cached},
                "total_latency_sec": round(time.time() - start_time, 3),
                "chunks_count": chunk_idx,
                "usage": {"tts_characters": len(message), "llm_tokens": 0, "stt_engine": stt_engine,
                          "tts_engine": TTS_ENGINE},
            }
            return

        # 1d. The caller asks to switch language: confirm in the new language and continue in it
        switch_to = self.switch_request(user_text, previous_lang)
        if switch_to:
            self._set_language(switch_to)
            stats = self._new_stats()
            yield from self._say([(LANGUAGE_CHOSEN[switch_to], switch_to)], spk, start_time, synthesize, stats)
            print(f"[Session] Language switched on request: {previous_lang} -> {switch_to}")
            yield self._done(stats, "language_switched", None, start_time, stt_sec, stt_engine, spk)
            return

        # 2. Layer 1: exact match against stored questions
        lookup_start = time.time()
        match = None
        try:
            match = self.retriever.search(user_text)
        except Exception as e:
            print(f"[Pipeline] Question matcher error: {e}")
        record = match["record"] if match and match["score"] >= MATCH_THRESHOLD else None
        stored_answer = MultilingualRetriever.answer_for(record, lang) if record else None

        full_response = ""
        chunk_idx = 0
        llm_tokens = 0
        answer_source = "brain"
        first_audio_sec = None
        first_cached = False
        search_sec = brain_first_sec = 0.0
        no_answer = False      # set when neither the dataset nor the brain can answer

        if stored_answer:
            answer_source = "dataset"
            self._misses = 0
            lookup_sec = round(time.time() - lookup_start, 3)
            line_retr = _pipeline_log("Brain", f"[Step 1: Knowledge/Retriever] Query: \"{user_text}\" -> Exact match found: \"{match['matched_text']}\" | Similarity: {match['score']:.2f} (dataset) [{lookup_sec:.3f}s]")
            line_brain = _pipeline_log("Brain", f"[Step 2: Gemma Model] Bypassed (direct answer from knowledge dataset): \"{stored_answer}\"")
            yield {"type": "log", "line": line_retr}
            yield {"type": "log", "line": line_brain}
            yield {
                "type": "brain_step",
                "step": "knowledge",
                "log_lines": [line_retr, line_brain],
            }
            yield {
                "type": "knowledge_retrieved",
                "matched_question": match["matched_text"],
                "ground_truth_fact": stored_answer,
                "similarity_score": match["score"],
                "direct_answer": True,
            }
            stored_sentences = (self.chunker.split_text(stored_answer) or [stored_answer]) if STREAM_CHUNKS else [stored_answer]
            for sentence in stored_sentences:
                chunk_idx += 1
                full_response += (" " if full_response else "") + sentence
                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                if event.get("log_line"):
                    yield {"type": "log", "line": event["log_line"]}
                if first_audio_sec is None:
                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                yield event
        else:
            lookup_sec = round(time.time() - lookup_start, 3)
            best_cand = f"\"{match['matched_text']}\" ({match['score']:.2f})" if match and match.get("matched_text") else "none"
            line_nomatch = _pipeline_log("Brain", f"[Step 1a: Dataset Match] No exact match in Q&A dataset (best: {best_cand} < {MATCH_THRESHOLD}) [{lookup_sec:.3f}s]")
            yield {
                "type": "brain_step",
                "step": "dataset_nomatch",
                "log_lines": [line_nomatch],
            }

            # 3. Layer 2: closest facts from the vector database
            search_start = time.time()
            hits: List[Dict[str, Any]] = []
            try:
                hits = self.knowledge.search(user_text, top_n=FACTS_PER_QUESTION)
            except Exception as e:
                print(f"[Pipeline] Vector search error: {e}")
            facts = [f for f in (self.knowledge.text_for(h["ref"], lang) for h in hits) if f]
            search_sec = round(time.time() - search_start, 3)
            top_fact = facts[0] if facts else ""
            top_score = hits[0]["score"] if hits else 0.0

            line_search = _pipeline_log("Brain", f"[Step 1b: Vector Search (E5)] Query encoded & ChromaDB queried -> {len(facts)} facts retrieved [{search_sec:.3f}s]")
            fact_log_lines = [line_search]
            for idx, h in enumerate(hits, 1):
                f_text = self.knowledge.text_for(h["ref"], lang)
                fact_log_lines.append(_pipeline_log("Brain", f"       [Fact {idx}] (score: {h['score']:.2f}): \"{f_text}\""))
            yield {
                "type": "brain_step",
                "step": "retriever",
                "log_lines": fact_log_lines,
            }
            top_source = hits[0].get("source") if hits else ""
            top_kind = hits[0].get("kind") if hits else ""
            is_semantic_question_match = bool(hits and top_source == "qa" and top_kind == "question" and top_score >= 0.79 and top_fact)
            is_high_conf_passage_match = bool(hits and top_source == "qa" and top_score >= VECTOR_DIRECT_THRESHOLD and top_fact)

            if (is_semantic_question_match or is_high_conf_passage_match):
                answer_source = "dataset"
                self._misses = 0
                match_desc = f"question semantic match '{hits[0]['matched_text']}'" if is_semantic_question_match else "semantic match from dataset"
                line_brain = _pipeline_log("Brain", f"[Step 2: Gemma Model] Bypassed ({match_desc}, score: {top_score:.2f}): \"{top_fact}\"")
                yield {
                    "type": "brain_step",
                    "step": "knowledge",
                    "log_lines": [line_brain],
                }
                yield {
                    "type": "knowledge_retrieved",
                    "matched_question": hits[0]["matched_text"],
                    "ground_truth_fact": top_fact,
                    "similarity_score": top_score,
                    "direct_answer": True,
                }
                stored_sentences = (self.chunker.split_text(top_fact) or [top_fact]) if STREAM_CHUNKS else [top_fact]
                for sentence in stored_sentences:
                    chunk_idx += 1
                    full_response += (" " if full_response else "") + sentence
                    event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                    if event.get("log_line"):
                        yield {"type": "log", "line": event["log_line"]}
                    if first_audio_sec is None:
                        first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                    yield event
            else:
                if hits:
                    yield {
                        "type": "knowledge_retrieved",
                        "matched_question": hits[0]["matched_text"],
                        "ground_truth_fact": top_fact,
                        "similarity_score": hits[0]["score"],
                        "direct_answer": False,
                        "facts_given_to_brain": facts,
                    }

                if not facts and BRAIN_MODE == "facts":
                    # Nothing to answer from.
                    no_answer = True
                else:
                    # 4. Brain writes the reply from the facts
                    prompts = OPEN_PROMPTS if BRAIN_MODE == "open" else FACTS_PROMPTS
                    fact_block = "\n".join(f"[{FACT_LABEL[lang]} {n}] {f}" for n, f in enumerate(facts, 1))
                    user_message = f"{fact_block}\n\n{QUESTION_LABEL[lang]}: {user_text}" if fact_block else user_text
                    brain_start = time.time()
                    line_gen_start = _pipeline_log("Brain", f"[Step 2a: Gemma Model] Sending prompt to Gemma 4 E2B (q4, ONNX Runtime, {len(facts)} facts context, lang={lang})...")
                    yield {
                        "type": "brain_step",
                        "step": "gemma_start",
                        "log_lines": [line_gen_start],
                    }
                    try:
                        token_generator = self.brain.brain.generate_stream(
                            prompt=user_message,
                            chat_history=self._history_for_brain(),
                            system_prompt=prompts[lang],
                            max_new_tokens=BRAIN_MAX_TOKENS,      # AGENT_BRAIN_MAX_TOKENS in .env decides, not the client
                        )
                        first_token_reported = False
                        sentences = []
                        for sentence in self.chunker.stream_sentences(token_generator):
                            if not brain_first_sec:
                                brain_first_sec = round(time.time() - brain_start, 3)
                            if not first_token_reported:
                                first_token_reported = True
                                line_tok = _pipeline_log("Brain", f"[Step 2b: Gemma First Token] First token received in {brain_first_sec:.2f}s")
                                yield {
                                    "type": "brain_step",
                                    "step": "first_token",
                                    "log_lines": [line_tok],
                                }
                            if len(sentences) == 0 and self._is_no_answer(sentence, lang):
                                # The brain has no answer: stop it here, nothing it said is spoken.
                                no_answer = True
                                if hasattr(token_generator, "close"):
                                    token_generator.close()
                                break

                            sentences.append(sentence)

                            if BRAIN_MAX_SENTENCES > 0 and len(sentences) >= BRAIN_MAX_SENTENCES:
                                if hasattr(token_generator, "close"):
                                    token_generator.close()
                                break

                            if STREAM_CHUNKS:
                                chunk_idx += 1
                                full_response += (" " if full_response else "") + sentence
                                line_chunk = _pipeline_log("Brain", f"[Step 2c: Gemma Output Chunk {chunk_idx}] \"{sentence}\"")
                                yield {
                                    "type": "brain_step",
                                    "step": "gemma_chunk",
                                    "log_lines": [line_chunk],
                                }
                                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                                if first_audio_sec is None:
                                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                                yield event

                        if not STREAM_CHUNKS and sentences and not no_answer:
                            combined = " ".join(sentences).strip()
                            chunk_idx = 1
                            full_response = combined
                            line_chunk = _pipeline_log("Brain", f"[Step 2c: Gemma Output] \"{combined}\"")
                            yield {
                                "type": "brain_step",
                                "step": "gemma_chunk",
                                "log_lines": [line_chunk],
                            }
                            event = self._speak_chunk(combined, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                            if first_audio_sec is None:
                                first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                            yield event
                        llm_tokens = self.brain.brain.output_tokens()
                        brain_total_sec = round(time.time() - brain_start, 3)
                        stats = getattr(self.brain.brain, "last_stats", {})
                        tok_speed = stats.get("tokens_per_sec", 0.0)
                        line_gen_done = _pipeline_log("Brain", f"[Step 2d: Gemma Model] Generation complete: \"{full_response.strip()}\" | Tokens: {llm_tokens} | First token: {brain_first_sec:.2f}s | Total: {brain_total_sec:.2f}s ({tok_speed:.1f} tok/s)")
                        yield {
                            "type": "brain_step",
                            "step": "gemma_done",
                            "log_lines": [line_gen_done],
                        }
                    except Exception as e:
                        print(f"[Pipeline] Brain error: {e}")
                        yield {"type": "error", "error": f"Brain error: {e}"}
                        return

                    if not full_response.strip():
                        no_answer = True

            if no_answer:
                self._misses += 1
                if self._misses < MAX_MISSES:
                    # Try again: ask the caller to say what they need in other words
                    answer_source = "retry"
                    message = RETRY_MESSAGES[lang]
                elif HANDOFF_ENABLED and not HANDOFF_CONFIRM:
                    answer_source = "forward"
                    message = AUTO_FORWARD_MESSAGES[lang]
                    self._misses = 0
                else:
                    answer_source = "declined"
                    message = HANDOFF_MESSAGES[lang] if HANDOFF_ENABLED else DECLINE_MESSAGES[lang]
                    self._misses = 0
                print(f"[Pipeline] No answer ({'attempt ' + str(self._misses) + ' of ' + str(MAX_MISSES) if answer_source == 'retry' else 'last attempt'}) -> {answer_source}")
                full_response = ""
                for sentence in self.chunker.split_text(message) or [message]:
                    chunk_idx += 1
                    full_response += " " + sentence
                    event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                    if first_audio_sec is None:
                        first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                    yield event
                if answer_source == "declined" and HANDOFF_ENABLED:
                    self._handoff_lang, self._handoff_time = lang, time.time()
            else:
                self._misses = 0

            self._log_missed(user_text, lang, answer_source, full_response.strip(), top_fact)

        full_response = full_response.strip()

        # Conversation memory (bounded)
        self.conversation_history.append({"role": "user", "content": user_text})
        self.conversation_history.append({"role": "assistant", "content": full_response})
        self.conversation_history = self.conversation_history[-6:]

        timing = {
            "stt_sec": stt_sec,
            "lookup_sec": lookup_sec,
            "vector_search_sec": search_sec,
            "brain_first_sentence_sec": brain_first_sec,
            "first_audio_ready_sec": first_audio_sec,
            "first_audio_from_cache": first_cached,
        }
        total_sec = round(time.time() - start_time, 3)
        source_desc = {"dataset": "stored answer", "brain": "brain", "declined": "not known",
                       "retry": "not known, asked again", "forward": "forwarding",
                       "disconnect": "ending the chat", "ended": "ending the chat", "greeting": "greeting",
                       "language_question": "asked for the language",
                       "language_chosen": "language chosen", "language_switched": "language switched"}.get(answer_source, answer_source)
        line_done = _pipeline_log("Pipeline", f"[Step 4: Turn Done] Total latency: {total_sec:.3f}s | STT: {stt_sec:.3f}s | first audio: {first_audio_sec}s | Source: {source_desc}{' (cached audio)' if first_cached else ''}")

        call_action = None
        if answer_source == "forward":
            call_action = {"action": "forward", "number": SUPPORT_NUMBER}
            print(f"[Handoff] {MAX_MISSES} unanswered question(s) in a row -> forwarding to the support team")
        elif self._handoff_lang:
            call_action = {"action": "await_confirmation", "timeout_sec": HANDOFF_WAIT_SEC}
            print(f"[Handoff] No answer: offered the support team, waiting {HANDOFF_WAIT_SEC:g}s for yes / no")

        yield {
            "type": "turn_done",
            "full_response": full_response,
            "answer_source": answer_source,
            "call_action": call_action,
            "timing": timing,
            "total_latency_sec": total_sec,
            "chunks_count": chunk_idx,
            "log_line": line_done,
            "usage": {
                "tts_characters": len(full_response),
                "llm_tokens": llm_tokens,
                "stt_engine": stt_engine,
                "tts_engine": TTS_ENGINE,
            },
        }
