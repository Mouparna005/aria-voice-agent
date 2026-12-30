"""
The voice agent's turn logic, fully local: ear (IndicConformer + Parakeet), search (word matcher +
Chroma/e5 on ONNX), brain (fine-tuned Gemma 3 1B on llama.cpp) and voice (Piper). No cloud, no API.

Every answer is written by the brain (AGENT_ALWAYS_USE_BRAIN=on). The brain gets the stored answer of an
exact dataset match, or the closest facts from the vector database, and every sentence it writes is
checked against those facts before it is spoken (agent/answer_guard.py).
"""
import os
import sys
import re
import csv
import time
import hashlib
import unicodedata
from typing import Generator, Dict, Any, Optional, Union, List
from pathlib import Path
from .config import detect_language
from .brain_onnx import OnnxBrain
from .brain_gguf import GgufBrain
from .local_speech import LocalEar, LocalVoice, PIPER_LENGTH_SCALE
from .prosody import ProsodyConfig, ProsodyController
from .streamer import SentenceStreamChunker
from .retriever import MultilingualRetriever, clean_asr_aliases, get_entity_group, entities_conflict, tokenize
from .vector_store import KnowledgeIndex
from . import conversation_end
from . import brain_prompts
from .answer_guard import GroundedAnswer, is_correct_script, GUARD_ON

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
FACTS_PER_QUESTION = int(os.getenv("AGENT_FACTS_PER_QUESTION", "2"))
# Reply length limit for the brain, in tokens.
BRAIN_MAX_TOKENS = int(os.getenv("AGENT_BRAIN_MAX_TOKENS", "120"))
# How many previous exchanges the brain sees for a FOLLOW-UP question ("ওটার টেকনোলজি কী?").
# New questions get no history: it only distracts a small model. 0 = never.
HISTORY_TURNS = int(os.getenv("AGENT_HISTORY_TURNS", "1"))
# Questions the dataset could not answer exactly are logged here for review.
MISSED_LOG = Path(os.getenv("AGENT_MISSED_LOG", str(BASE_DIR / "missed_questions.csv")))
AUDIO_CACHE_DIR = Path(os.getenv("AGENT_AUDIO_CACHE_DIR", str(BASE_DIR / "audio_cache")))
AUDIO_CACHE_ENABLED = os.getenv("AGENT_AUDIO_CACHE", "on").strip().lower() not in ("off", "0", "false", "no")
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
DEFAULT_LANG = os.getenv("AGENT_DEFAULT_LANG", "bn-IN")

# Streaming chunk settings:
#   AGENT_STREAM_CHUNKS=off (default) -> speaks and prints entire answer in one single line (no chunks)
#   AGENT_STREAM_CHUNKS=on            -> streams sentence-by-sentence as generated
STREAM_CHUNKS = os.getenv("AGENT_STREAM_CHUNKS", "off").strip().lower() in ("on", "1", "true", "yes")

# Max sentences from Gemma brain:
#   3 (default) = speak up to 3 complete, informative sentences
#   0           = keep all generated sentences
BRAIN_MAX_SENTENCES = int(os.getenv("AGENT_BRAIN_MAX_SENTENCES", "2"))
# Vector-search answers: when the brain's sentence fails the check, the top fact is spoken instead only
# if its similarity is at least this; below it the turn counts as "no answer" (caller asked to rephrase).
GUARD_FALLBACK_MIN_SCORE = float(os.getenv("AGENT_GUARD_FALLBACK_MIN_SCORE", "0.92"))
QUERY_EXPANSION = os.getenv("AGENT_QUERY_EXPANSION", "on").strip().lower() in ("on", "1", "true", "yes")
VECTOR_DIRECT_THRESHOLD = float(os.getenv("AGENT_VECTOR_DIRECT_THRESHOLD", "0.84"))
KNOWLEDGE_MIN_SIMILARITY = float(os.getenv("AGENT_KNOWLEDGE_MIN_SIMILARITY", "0.72"))

# Conversational wait filler before calling Gemma LLM (latency hiding):
ENABLE_LLM_WAIT_FILLER = os.getenv("AGENT_ENABLE_LLM_FILLER", "on").strip().lower() in ("on", "1", "true", "yes")
LLM_WAIT_FILLERS = {
    "en-IN": os.getenv("AGENT_LLM_FILLER_EN", "Wait a second, let me get that answer for you."),
    "bn-IN": os.getenv("AGENT_LLM_FILLER_BN", "একটু অপেক্ষা করুন, আমি আপনার উত্তরটি খুঁজে দিচ্ছি।"),
    "hi-IN": os.getenv("AGENT_LLM_FILLER_HI", "एक सेकंड रुकिए, मैं आपके लिए जवाब ढूंढ रही हूँ।"),
}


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

# on (default) = the brain writes EVERY answer, also for exact dataset matches (checked by answer_guard)
# off          = exact matches are spoken straight from the dataset, the brain only answers the rest
ALWAYS_USE_BRAIN = _on("AGENT_ALWAYS_USE_BRAIN", "on")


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

UNKNOWN_KNOWLEDGE_MESSAGES = {
    "bn-IN": "দুঃখিত, এই বিষয়ে আমার কাছে সঠিক তথ্য নেই। আমি কি আপনাকে বিয়াসের অন্য কোনো পরিষেবা বা প্রজেক্ট সম্পর্কে সাহায্য করতে পারি?",
    "hi-IN": "क्षमा करें, इस विषय पर मेरे पास सही जानकारी नहीं है। क्या मैं आपको ब्यास की किसी अन्य सेवा या प्रोजेक्ट के बारे में मदद कर सकती हूँ?",
    "en-IN": "Sorry, I do not have accurate information on this topic. Can I help you with any other Beas service or project?",
}

# Spoken after the last unanswered question when hand-off asks first (AGENT_HANDOFF_CONFIRM=on):
# it must really offer the support team, because the caller's "yes" forwards the call.
HANDOFF_MESSAGES = {
    "bn-IN": "দুঃখিত, এই প্রশ্নের উত্তর আমার কাছে নেই। আপনি কি আমাদের সাপোর্ট টিমের সাথে কথা বলতে চান? চাইলে হ্যাঁ বলুন।",
    "hi-IN": "क्षमा करें, इस प्रश्न का उत्तर मेरे पास नहीं है। क्या आप हमारी सपोर्ट टीम से बात करना चाहेंगे? अगर हाँ, तो हाँ कहिए।",
    "en-IN": "Sorry, I don't have the answer to this question. Would you like to talk to our support team? Please say yes.",
}
# The caller said yes to the offer.
FORWARD_MESSAGES = {
    "bn-IN": "ঠিক আছে, আপনার কলটি আমাদের সাপোর্ট টিমের কাছে ফরওয়ার্ড করছি। অনুগ্রহ করে লাইনে থাকুন।",
    "hi-IN": "ठीक है, मैं आपकी कॉल हमारी सपोर्ट टीम को फ़ॉरवर्ड कर रही हूँ। कृपया लाइन पर बने रहें।",
    "en-IN": "Okay, I am forwarding your call to our support team. Please stay on the line.",
}
# The caller said no or stayed silent (AGENT_HANDOFF_GOODBYE=on), or did not choose a language.
GOODBYE_MESSAGES = {
    "bn-IN": "ধন্যবাদ, বিদায়।",
    "hi-IN": "धन्यवाद, अलविदा।",
    "en-IN": "Thank you, goodbye.",
}

CONFIRM_MAX_WORDS = 8
YES_WORDS = {
    # English
    "yes", "yeah", "yep", "sure", "ok", "okay", "confirm", "forward", "please", "yup", "definitely",
    "show", "tell", "view", "open", "absolutely", "certainly", "proceed",
    # Bengali
    "হ্যাঁ", "হ্যা", "হাঁ", "ঠিক আছে", "করুন", "দিন", "ফরওয়ার্ড", "প্লিজ", "দেখাও", "দেখান", "বলো", "বলুন",
    "দাও", "দেখতে চাই", "নিশ্চয়ই", "অবশ্যই", "খোলো", "খুলুন", "চলুন",
    # Hindi
    "हाँ", "हां", "हाँजी", "हांजी", "ठीक है", "ज़रूर", "जरूर", "कर दीजिए", "कर दो", "फॉरवर्ड", "दिखाओ",
    "दिखाइए", "बताओ", "बताइए", "दिखाना", "दिखा", "बिलकुल", "बिल्कुल", "अवश्य", "खोलिए", "खोलो",
}
YES_PHRASES = {
    # English
    "tell me", "show me", "yes please", "of course", "why not", "go ahead",
    "let's see", "lets see", "please show", "please so", "yes please so","so me",
    "yes please show", "show that", "show it", "view it", "view that", "see that", "yes so",
    "please do", "yes do", "yes sure", "yeah please", "take me there",
    
    # Bengali (বাংলা)
    "হ্যাঁ দেখাও", "হ্যাঁ দেখান", "হ্যা দেখাও", "হ্যা দেখান", "হ্যাঁ বলুন", "হ্যাঁ বলো",
    "হ্যাঁ দেখতে চাই", "দেখতে চাই", "একটু দেখাও", "একটু দেখান", "একটু বলুন",
    "নিশ্চয়ই দেখাও", "নিশ্চয়ই দেখান", "অবশ্যই দেখাও", "অবশ্যই দেখান",
    "ঠিক আছে দেখাও", "ঠিক আছে দেখান", "হ্যাঁ ঠিক আছে", "হ্যাঁ দিন", "দিন দেখাও",
    "ফরওয়ার্ড করুন", "নিয়ে চলুন", "নিয়ে যান", "কেন নয়", "চলুন দেখি", "শুরু করুন",
    
    # Hindi (हिंदी)
    "हाँ दिखाइए", "हां दिखाइए","दिखाइए", "हाँ दिखाओ","दिखाओ", "हां दिखाओ", "हाँ बताइए", "हां बताइए",
    "हाँ बताओ", "हां बताओ", "हाँ जरूर", "हां ज़रूर", "हाँ बिलकुल", "हां बिल्कुल",
    "देखना चाहता हूँ", "देखना चाहती हूँ", "देखना चाहता हूं", "देखना चाहती हूं", "देखना है",
    "दिखा दीजिए", "दिखा दो", "बता दीजिए", "बता दो", "बिल्कुल दिखाइए", "बिलकुल दिखाइए",
    "ज़रूर दिखाइए", "जरूर दिखाइए", "ज़रूर दिखाओ", "जरूर दिखाओ",
    "ले चलो", "ले चलिए", "आगे बढ़ो", "आगे बढ़िए", "क्यों नहीं", "चलो देखते हैं",
    "शुरू करो", "शुरू कीजिए", "ओपन करो", "ओपन कीजिए", "ठीक है दिखाइए", "हाँ ठीक है"
}
NO_WORDS = {
    # English
    "no", "nope", "cancel", "don't", "dont", "stop", "never", "not now", "later", "skip",
    # Bengali
    "না", "লাগবে না", "দরকার নেই", "করবেন না", "না থাক", "থাক", "পরে", "পরে দেখব", "দরকার নাই",
    # Hindi
    "नहीं", "नही", "ना", "मत करो", "नहीं चाहिए", "रहने दो", "रहने दीजिए", "बाद में", "नहीं देखना",
}
NO_PHRASES = {
    # English
    "no thanks", "no thank you", "not now", "don't show", "dont show", "not interested",
    # Bengali (বাংলা)
    "দরকার নেই", "দরকার নাই", "লাগবে না", "এখন না", "পরে দেখব", "না থাক", "করবেন না",
    "দেখব না", "না ধন্যবাদ", "না প্লিজ না", "এখন দরকার নেই",
    # Hindi (हिंदी)
    "नहीं चाहिए", "बाद में", "रहने दो", "रहने दीजिए", "मत दिखाओ", "मत दिखाइए",
    "अभी नहीं", "नहीं देखना", "नहीं देखना है", "नहीं धन्यवाद", "नहीं शुक्रिया", "मुझे नहीं चाहिए"
}

# Words that may stand next to a yes / no without making it a new question ("yes please show me").
_CONFIRM_NEUTRAL_WORDS = {unicodedata.normalize("NFC", w) for w in (
    {w for p in (YES_PHRASES | NO_PHRASES) for w in p.split()} | {
        "me", "please", "the", "it", "that", "this", "to", "a", "ok", "okay", "sir", "madam", "ji", "just", "now",
        "আমাকে", "আমায়", "একটু", "আচ্ছা", "ওটা", "এটা", "জি", "প্লিজ", "তাহলে",
        "मुझे", "जी", "ज़रा", "जरा", "अच्छा", "वो", "यह", "इसे", "उसे", "तो",
    })}

# Recommendation upsell pitch phrases by kind ("casestudy", "service", "industry") and language
UPSELL_PITCH_FIRST = {
    "en-IN": "Would you like me to show you our case study on {title}?",
    "bn-IN": "আপনি কি {title} সম্পর্কিত আমাদের কেস স্টাডি দেখতে চান?",
    "hi-IN": "क्या आप {title} से जुड़ा हमारा केस स्टडी देखना चाहेंगे?",
}

UPSELL_PITCH_FIRST_BY_KIND = {
    "casestudy": UPSELL_PITCH_FIRST,
    "service": {
        "en-IN": "Would you like me to show you our {title} service?",
        "bn-IN": "আপনি কি আমাদের {title} পরিষেবাটি দেখতে চান?",
        "hi-IN": "क्या आप हमारी {title} सेवा देखना चाहेंगे?",
    },
    "industry": {
        "en-IN": "Would you like me to show you our solutions for the {title} industry?",
        "bn-IN": "আপনি কি {title} ইন্ডাস্ট্রির জন্য আমাদের সমাধান দেখতে চান?",
        "hi-IN": "क्या आप {title} इंडस्ट्री के लिए हमारे समाधान देखना चाहेंगे?",
    },
}

UPSELL_INTRO_BY_KIND = {
    "casestudy": {
        "en-IN": "Here is our case study on {title}.",
        "bn-IN": "এখানে {title} সম্পর্কিত আমাদের কেস স্টাডি।",
        "hi-IN": "यहाँ {title} से जुड़ा हमारा केस स्टडी है।",
    },
    "service": {
        "en-IN": "Here is our {title} service.",
        "bn-IN": "এখানে আমাদের {title} পরিষেবা।",
        "hi-IN": "यहाँ हमारी {title} सेवा है।",
    },
    "industry": {
        "en-IN": "Here are our solutions for the {title} industry.",
        "bn-IN": "এখানে {title} ইন্ডাস্ট্রির জন্য আমাদের সমাধান।",
        "hi-IN": "यहाँ {title} इंडस्ट्री के लिए हमारे समाधान हैं।",
    },
}

UPSELL_FOLLOWUP_BY_KIND = {
    "casestudy": {
        "en-IN": " Would you also like to see our case study on {title}?",
        "bn-IN": " আপনি কি আমাদের {title} সম্পর্কিত পরবর্তী কেস স্টাডিটিও দেখতে চান?",
        "hi-IN": " क्या आप {title} से जुड़ा हमारा अगला केस स्टडी भी देखना चाहेंगे?",
    },
    "service": {
        "en-IN": " Would you also like to see our {title} service?",
        "bn-IN": " আপনি কি আমাদের পরবর্তী {title} পরিষেবাটিও দেখতে চান?",
        "hi-IN": " क्या आप हमारी अगली {title} सेवा भी देखना चाहेंगे?",
    },
    "industry": {
        "en-IN": " Would you also like to see our solutions for the {title} industry?",
        "bn-IN": " আপনি কি আমাদের {title} ইন্ডাস্ট্রির সমাধানটিও দেখতে চান?",
        "hi-IN": " क्या आप {title} इंडस्ट्री के लिए हमारे अगले समाधान भी देखना चाहेंगे?",
    },
}

UPSELL_DONE_FOLLOWUP = {
    "en-IN": " Let me know if you would like to know more about our services, industries, or case studies!",
    "bn-IN": " আমাদের পরিষেবা, ইন্ডাস্ট্রি বা প্রজেক্ট সম্পর্কে আর কিছু জানার থাকলে বলুন!",
    "hi-IN": " हमारी सेवाओं, इंडस्ट्रीज़ या प्रोजेक्ट्स के बारे में और कुछ जानना हो तो बताइए!",
}

UPSELL_DECLINE_MSG = {
    "en-IN": "No problem! What else can I help you with?",
    "bn-IN": "ঠিক আছে, কোনো অসুবিধা নেই! আপনাকে আর কীভাবে সাহায্য করতে পারি?",
    "hi-IN": "कोई बात नहीं! मैं आपकी और किस तरह मदद कर सकती हूँ?",
}

RECOMMENDATION_CSV_COLUMNS = (
    "recomemded_casestudy",
    "recomemdated_casestudy",
    "recommended_casestudy",
    "recommended_case_studies",
    "recommended_service",
    "recommended_services",
    "recommended_industry",
    "recommended_industries",
)


def _extract_raw_recommendations(record: Optional[Dict[str, str]]) -> str:
    """Combines non-empty recommendation columns from a Q&A dataset record."""
    if not record:
        return ""
    return "\n".join(
        val for val in ((record.get(col) or "").strip() for col in RECOMMENDATION_CSV_COLUMNS) if val
    )


def _lang_bucket(lang: str) -> str:
    if (lang or "").startswith("bn"):
        return "bn-IN"
    if (lang or "").startswith("hi"):
        return "hi-IN"
    return "en-IN"


def _detect_recommendation_kind(label_text: str, link: str, default_kind: str = "casestudy") -> str:
    """Determines whether a recommendation item is a 'service', 'industry', or 'casestudy'."""
    low_link = (link or "").lower()
    if "/services/" in low_link or low_link.rstrip("/") == "/services":
        return "service"
    if "/industries/" in low_link or low_link.rstrip("/") == "/industries":
        return "industry"
    if "/casestudy/" in low_link or low_link.rstrip("/") == "/casestudy":
        return "casestudy"

    low_lbl = (label_text or "").lower()
    if re.search(r'\bservices?\b', low_lbl):
        return "service"
    if re.search(r'\bindustr(?:y|ies)\b', low_lbl):
        return "industry"
    if re.search(r'\b(?:case\s*s?tudy|casesutudy)\b', low_lbl):
        return "casestudy"
    return default_kind


def _format_upsell_phrase(templates_by_kind: Dict[str, Dict[str, str]], item: Dict[str, str], lang: str) -> str:
    """Formats a localized upsell pitch, intro, or follow-up according to item kind."""
    # A technology / region suggestion (agent/topic_router.py) carries its own question in the reply language.
    if item.get("pitch") and templates_by_kind is not UPSELL_INTRO_BY_KIND:
        return (" " if templates_by_kind is UPSELL_FOLLOWUP_BY_KIND else "") + item["pitch"]
    kind = item.get("kind") or _detect_recommendation_kind("", item.get("link", ""))
    title = (item.get("title") or "").strip()
    bucket = _lang_bucket(lang)
    tmpl = templates_by_kind.get(kind, templates_by_kind["casestudy"]).get(
        bucket, templates_by_kind["casestudy"]["en-IN"]
    )
    if bucket == "en-IN" and kind == "service" and title.lower().endswith(("service", "services")):
        tmpl = tmpl.replace("{title} service", "{title}")
    elif bucket == "en-IN" and kind == "industry" and "industry" in title.lower():
        tmpl = tmpl.replace("the {title} industry", "{title}")
    return tmpl.format(title=title)


def parse_case_studies(raw_text: str) -> List[Dict[str, str]]:
    """Parses raw recommendation text into a list of {'title': ..., 'link': ..., 'kind': ...}."""
    if not raw_text or not raw_text.strip():
        return []
    text = raw_text.strip()
    default_kind = _detect_recommendation_kind(text.splitlines()[0], "", "casestudy")
    items: List[Dict[str, str]] = []

    parts = re.split(r'(?:^|\n)\s*\d+[\.\)]\s*', text)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        link_m = re.search(r'link\s*:\s*["“\']?([a-zA-Z0-9_\-/]+)["”\']?', part, re.IGNORECASE)
        if not link_m:
            link_m = re.search(r'["“\']?(/?(?:casestudy|industries|services)/[^"”\'\s\n|]+)["”\']?', part, re.IGNORECASE)

        link = link_m.group(1).rstrip('"”\'|') if link_m else ''
        if link and not link.startswith('/') and not link.startswith('http'):
            link = '/' + link

        raw_title = ''
        if re.search(r'link\s*:', part, re.IGNORECASE):
            raw_title = re.split(r'link\s*:', part, flags=re.IGNORECASE)[0].strip()
        elif link:
            raw_title = part.replace(link, '').strip(' "“\'|')

        kind = _detect_recommendation_kind(raw_title, link, default_kind)
        title = re.sub(r'^Recommended\s+(?:casestudy|case\s*studies|services?|industr(?:y|ies))[^\n:]*:\s*', '', raw_title, flags=re.IGNORECASE).strip(' "“\':|')
        title = re.sub(r'^(?:case\s*s?tudy|casesutudy|services?|industr(?:y|ies))\s*:\s*', '', title, flags=re.IGNORECASE).strip(' "“\':|')
        title = title.replace('|', '').strip()

        if not title and link:
            title = link.split('/')[-1].replace('-', ' ').title()

        if link:
            items.append({'title': title, 'link': link, 'kind': kind})

    if not items:
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            link_m = re.search(r'["“\']?(/?(?:casestudy|industries|services)/[^"”\'\s\n|]+)["”\']?', line, re.IGNORECASE)
            if link_m:
                link = link_m.group(1).rstrip('"”\'|')
                if not link.startswith('/') and not link.startswith('http'):
                    link = '/' + link
                raw_title = line.replace(link, '').strip(' "“\':|')
                kind = _detect_recommendation_kind(raw_title, link, default_kind)
                title = re.sub(r'^(?:\d+[\.\)]\s*)?(?:case\s*s?tudy|casesutudy|services?|industr(?:y|ies)|link)\s*:\s*', '', raw_title, flags=re.IGNORECASE).strip(' "“\':|')
                if not title:
                    title = link.split('/')[-1].replace('-', ' ').title()
                items.append({'title': title, 'link': link, 'kind': kind})
    return items

# The brain's prompts live in agent/brain_prompts.py: ONE wording, shared with generate_training_data.py,
# so the fine-tuned model sees at run time exactly what it was trained on.
# These names are kept only so older scripts that import them still run.
FACTS_PROMPTS = brain_prompts.SYSTEM_PROMPTS
OPEN_PROMPTS = brain_prompts.OPEN_SYSTEM_PROMPTS
NO_ANSWER_MARKERS = brain_prompts.NO_ANSWER_MARKERS
FACT_LABEL = brain_prompts.FACTS_HEADER
QUESTION_LABEL = brain_prompts.QUESTION_HEADER
INSTRUCTION_LABEL = brain_prompts.ANSWER_HEADER

class AudioCache:
    """
    Stores synthesized speech on disk, keyed by text + language + Piper voice + speed, so changing the
    voice or the speed never plays old audio.
    """

    def __init__(self, directory: Path, voice: LocalVoice):
        self.directory = Path(directory)
        if AUDIO_CACHE_ENABLED:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.voice = voice

    def _path(self, text: str, lang: str, speaker: str, prosody: Optional[ProsodyConfig] = None) -> Path:
        prosody_tag = prosody.cache_tag() if prosody is not None else str(PIPER_LENGTH_SCALE)
        key = "|".join(["piper", self.voice.voice_name(lang), lang, prosody_tag, text.strip()])
        return self.directory / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".wav")

    def get(self, text: str, lang: str, speaker: str, prosody: Optional[ProsodyConfig] = None):
        path = self._path(text, lang, speaker, prosody=prosody)
        if path.exists() and path.stat().st_size > 1000:
            return path.read_bytes(), str(path)
        return None

    def put(self, audio_bytes: bytes, text: str, lang: str, speaker: str,
            prosody: Optional[ProsodyConfig] = None) -> str:
        path = self._path(text, lang, speaker, prosody=prosody)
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
        brain_backend = os.getenv("AGENT_BRAIN_BACKEND", "gguf").strip().lower()
        if brain_backend == "gguf":
            try:
                brain_inst = GgufBrain()
            except Exception as e:
                print(f"[Pipeline] Warning: Could not initialize GgufBrain ({e}). Falling back to OnnxBrain.")
                brain_inst = OnnxBrain()
        else:
            brain_inst = OnnxBrain()
        self.brain = _BrainHolder(brain_inst)
        self.voice = LocalVoice()
        self.retriever = MultilingualRetriever()   # exact-match word matcher
        self.knowledge = KnowledgeIndex()          # vector database
        self.chunker = SentenceStreamChunker()
        self.grounded = GroundedAnswer(self.brain.brain, self.chunker)   # brain + answer check
        self.prosody = ProsodyController()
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
        self.active_upsell_queue: List[Dict[str, str]] = []
        self.awaiting_upsell_confirmation: bool = False
        self.last_redirect_url: str = ""             # redirect from the previous answered turn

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
        print(f"[Pipeline] Brain writes {'EVERY answer' if ALWAYS_USE_BRAIN else 'only non-exact answers'} | "
              f"answer check: {'on' if GUARD_ON else 'OFF'} | up to {BRAIN_MAX_SENTENCES} sentences / "
              f"{BRAIN_MAX_TOKENS} tokens | history only for follow-ups ({HISTORY_TURNS} exchange)")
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

    def new_session(self) -> "RealtimeVoicePipeline":
        """
        A conversation of its own (history, language, hand-off, upsell) that shares the loaded models
        (ear, brain, voice, search). ws_server.py makes one per WebSocket connection, so two callers
        never share a conversation.
        """
        import copy
        session = copy.copy(self)
        session.conversation_history = []
        session._handoff_lang = None
        session._handoff_time = 0.0
        session.phase = "talk"
        session.session_lang = None
        session._lang_tries = 0
        session._misses = 0
        session.active_upsell_queue = []
        session.awaiting_upsell_confirmation = False
        session._last_case = None
        return session

    def _find_case_study_explanation(self, link: str, lang: str) -> str:
        """Finds the detailed explanation for a case study URL from the Q&A dataset."""
        if not link:
            return ""
        norm_link = link.strip().rstrip("/").lower()
        records = getattr(self.retriever, "records", [])
        col = "answer_bn" if lang.startswith("bn") else ("answer_hi" if lang.startswith("hi") else "answer")
        # The case study's own row first (same link, category "Case Studies"), then any row with the same link
        exact = [r for r in records if (r.get("link") or "").strip().rstrip("/").lower() == norm_link]
        exact.sort(key=lambda r: (r.get("category") or "").strip().lower() != "case studies")
        for r in exact:
            ans = (r.get(col) or "").strip() or (r.get("answer") or "").strip()
            if ans:
                return ans
        for r in records:
            l1 = (r.get("link") or "").strip().rstrip("/").lower()
            l2 = (r.get("link_section") or "").strip().rstrip("/").lower()
            matched = False
            if l1 and (norm_link == l1 or l1.endswith(norm_link) or norm_link.endswith(l1)):
                matched = True
            elif l2 and (norm_link == l2 or l2.endswith(norm_link) or norm_link.endswith(l2)):
                matched = True
            if matched:
                col = "answer_bn" if lang.startswith("bn") else ("answer_hi" if lang.startswith("hi") else "answer")
                ans = (r.get(col) or "").strip()
                if not ans and col != "answer":
                    ans = (r.get("answer") or "").strip()
                if ans:
                    return ans
        return ""

    def _get_topic_router(self):
        records = getattr(self.retriever, "records", None) or []
        router = getattr(self, "_topic_router", None)
        if router is None or getattr(self, "_topic_router_src", None) is not records:
            from .topic_router import TopicRouter
            router = TopicRouter(records)
            self._topic_router, self._topic_router_src = router, records
            if router.ready:
                print(f"[Topic] Ready: {len(router.cases)} case studies with technology / country tags")
        return router

    def _topic_route(self, user_text: str, record: Optional[Dict[str, str]], lang: str):
        """Technology / region routing (agent/topic_router.py); None when the question names neither."""
        router = self._get_topic_router()
        if not router.ready:
            return None
        return router.route(user_text, record, lang)

    def _case_question(self, user_text: str, record: Optional[Dict[str, str]], lang: str):
        """A question about one project, often a follow-up ("এর টেকনোলজি বলো" after the Bhutan answer)."""
        router = self._get_topic_router()
        if not router.ready:
            return None
        return router.case_question(user_text, lang, record, getattr(self, "_last_case", None))

    def _queue_recommendations(self, raw_rec: str, response_text: str, lang: str) -> str:
        """Queues parsed recommendations (case study / service / industry) and appends the first pitch."""
        parsed = parse_case_studies(raw_rec) if raw_rec else []
        if not parsed:
            self.active_upsell_queue.clear()
            self.awaiting_upsell_confirmation = False
            return response_text
        self.active_upsell_queue = parsed
        self.awaiting_upsell_confirmation = True
        pitch = " " + _format_upsell_phrase(UPSELL_PITCH_FIRST_BY_KIND, parsed[0], lang)
        return response_text.rstrip() + pitch

    # ------------------------------------------------------------------ helpers
    def _rerank_vector_hits(self, query: str, hits: List[Dict[str, Any]], lang: str, top_n: int) -> List[Dict[str, Any]]:
        """Re-ranks E5 vector hits by keyword overlap and entity agreement before passing to Gemma."""
        if len(hits) <= 1:
            return hits[:top_n]
        q_tokens = tokenize(query)
        q_group = get_entity_group(q_tokens)
        q_set = set(q_tokens)
        wants_ai_role = bool(q_set & {"এআই", "ai"}) and bool(
            q_set & {"রোল", "ভ্যাকেন্সি", "জব", "চাকরি", "পোস্ট", "পদ", "role", "vacancy", "job", "developer", "engineer", "ডেভেলপার", "ইঞ্জিনিয়ার"}
        )

        def _rank_key(h: Dict[str, Any]) -> float:
            base = float(h.get("score") or 0.0)
            cand_text = self.knowledge.text_for(h["ref"], lang) or h.get("matched_text", "")
            shared = self._shared_content_tokens(query, cand_text, substantive_only=True)
            c_tokens = tokenize(cand_text)
            c_group = get_entity_group(c_tokens)
            entity_bonus = 0.08 if (q_group >= 0 and c_group == q_group) else 0.0
            conflict_penalty = 0.12 if entities_conflict(q_tokens, c_tokens) else 0.0
            ai_role_bonus = 0.0
            if wants_ai_role:
                c_set = set(c_tokens)
                has_ai = bool(c_set & {"এআই", "ai"})
                has_role = bool(c_set & {"ইঞ্জিনিয়ার", "ইঞ্জিনিয়ারের", "পদ", "খালি", "engineer", "vacancy", "role", "developer"})
                if has_ai and has_role:
                    ai_role_bonus = 0.10
            return base + 0.05 * min(shared, 3) + entity_bonus + ai_role_bonus - conflict_penalty

        ranked = sorted(hits, key=_rank_key, reverse=True)
        return ranked[:top_n]

    def _expand_query_with_brain(self, question: str, cancel_event=None) -> str:
        """Asks Gemma for 3-6 English search keywords when initial vector search is weak."""
        if not (self.brain and getattr(self.brain, "brain", None)):
            return ""
        try:
            tokens = []
            for tok in self.brain.brain.generate_stream(
                prompt=brain_prompts.build_query_expansion_prompt(question),
                system_prompt="Output only 3 to 6 English search keywords separated by spaces. No explanation.",
                max_new_tokens=16,
                cancel_event=cancel_event,
            ):
                tokens.append(tok)
            raw = "".join(tokens).strip()
            cleaned = re.sub(r"[^a-zA-Z0-9\s\-]", " ", raw)
            words = [w for w in cleaned.split() if len(w) >= 2][:6]
            return " ".join(words)
        except Exception as e:
            print(f"[Pipeline] Query expansion error: {e}")
            return ""

    def _second_chance_transcript(self, chosen_text: str, chosen_lang: Optional[str],
                                  alternatives: Dict[str, Any],
                                  vox_table: Optional[Dict[str, float]] = None):
        """
        (lang, text, log line) of another transcript when the chosen one matches no stored question and
        the other one clearly does, in its own language. None otherwise (nothing changes).
        """
        if self.classify_confirmation(chosen_text) in ("yes", "no"):
            return None
        try:
            chosen = self.retriever.search(chosen_text) if chosen_text else None
        except Exception:
            return None
        if chosen and (chosen.get("accepted") or chosen.get("score", 0.0) >= 0.6):
            return None                                   # the chosen transcript is fine (or close)
        chosen_vox = float((vox_table or {}).get(chosen_lang or "", 0.0))
        chosen_score = float(((alternatives or {}).get(chosen_lang or "") or {}).get("score") or 0.0)
        indic_vox = float((vox_table or {}).get("bn-IN", 0.0)) + float((vox_table or {}).get("hi-IN", 0.0))
        best = None
        for alt_lang, alt in alternatives.items():
            alt_text = ((alt or {}).get("text") or "").strip()
            if not alt_text or alt_lang == chosen_lang or alt_text == chosen_text:
                continue
            alt_vox = float((vox_table or {}).get(alt_lang, 0.0))
            if chosen_vox >= 0.85 and alt_vox <= 0.15:
                continue                                  # do not override a strongly confirmed spoken language
            if float((alt or {}).get("score") or 0.0) < 2.0:     # not a real sentence
                continue
            try:
                m = self.retriever.search(alt_text)
            except Exception:
                continue
            if not (m and m.get("accepted") and m.get("score", 0.0) >= 0.9):
                continue
            if (m.get("matched_lang") or "")[:2] != alt_lang[:2]:
                continue                                  # it must match a question in its own language
            if best is None or m["score"] > best[2]["score"]:
                best = (alt_lang, alt_text, m)
        if best is None:
            return None
        alt_lang, alt_text, m = best
        # If the caller clearly spoke Bengali/Hindi (combined Indic VoxLingua >= 0.85, real Indic words,
        # and en_vox <= 0.15), use the English transcript only to find the record while keeping the spoken reply language.
        keep_spoken_lang = (
            chosen_lang in ("bn-IN", "hi-IN")
            and alt_lang == "en-IN"
            and chosen_score >= 2.5
            and indic_vox >= 0.85
            and float((vox_table or {}).get("en-IN", 0.0)) <= 0.15
        )
        reply_lang = chosen_lang if keep_spoken_lang else alt_lang
        how = f"using {alt_lang} transcript to match, replying in {reply_lang}" if keep_spoken_lang else f"using {alt_lang}"
        line = _pipeline_log("Ear", f"[Second chance] \"{chosen_text}\" ({chosen_lang}) matched nothing; "
                                    f"the {alt_lang} transcript \"{alt_text}\" matches \"{m['matched_text']}\" "
                                    f"({m['score']:.2f}) -> {how}")
        return reply_lang, alt_text, line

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
        clean_text = unicodedata.normalize("NFC", text or "").lower().strip()
        words = cls._words(text)
        if not words or len(words) > CONFIRM_MAX_WORDS:
            return "other"

        bare = " ".join(words)
        if bare in YES_PHRASES:
            return "yes"
        if bare in NO_PHRASES:
            return "no"
        # A new question is never a yes / no, even when it contains "বলুন", "please" or "बताओ":
        # "বিয়াসের ঠিকানা বলুন" must be answered, not taken as "yes, forward my call".
        if any(w in conversation_end.QUESTION_WORDS for w in words):
            return "other"
        content = [w for w in words if w not in YES_WORDS and w not in NO_WORDS and w not in _CONFIRM_NEUTRAL_WORDS]
        if len(content) >= 2:
            return "other"

        # Check explicit negative phrases or words
        if any(p in clean_text for p in NO_PHRASES):
            return "no"
        if any(w in NO_WORDS for w in words):
            return "no"

        # Check positive phrases (e.g. "please so", "yes please so", "show me")
        if any(p in clean_text for p in YES_PHRASES):
            return "yes"

        # Check single positive words
        if any(w in YES_WORDS for w in words):
            return "yes"

        # Catch common conversational / clipped variants like "yeah, s", "yea", "yup"
        if any(w.startswith("yeah") or w.startswith("yep") for w in words):
            return "yes"

        return "other"

    @staticmethod
    def _is_no_answer(sentence: str, lang: str) -> bool:
        """True when the brain's sentence means 'I don't know' or 'I don't understand'."""
        text = unicodedata.normalize("NFC", sentence or "").lower().replace("\u2019", "'")
        return any(marker in text for marker in NO_ANSWER_MARKERS.get(lang, []))

    # Filler/backchannel bursts that are not real queries when no confirmation is pending
    _FILLER_BACKCHANNELS = {
        "yeah", "yep", "uh", "um", "umm", "hmm", "hm", "ah", "oh", "eh", "mm", "huh",
        "হুম", "হুঁ", "ওহ", "उम", "हम्म", "ओह",
    }
    _GREETING_OR_THANKS = {
        "Hello", "hello","helo","hi", "hey", "namaste", "namaskar", "good", "morning", "afternoon", "evening",
        "thanks", "thank", "welcome",
        "হাই", "নমস্কার", "সুপ্রভাত", "ধন্যবাদ",
        "हेलो", "हाय", "नमस्ते", "नमस्कार", "धन्यवाद", "शुक्रिया",
    }
    _QUESTION_OR_REQUEST_STARTERS = {
        "what", "who", "whom", "whose", "where", "when", "why", "which", "how",
        "is", "are", "am", "was", "were", "do", "does", "did", "can", "could",
        "has", "have", "had",
        "will", "would", "shall", "should", "may", "might", "tell", "show", "give",
        "explain", "describe", "list", "please", "find", "share", "help",
        "কী", "কি", "কে", "কার", "কাকে", "কোথায়", "কোথায়", "কবে", "কোন", "কত",
        "কেন", "কীভাবে", "কিভাবে", "বলুন", "বলো", "দেখান", "দেখাও", "দিন", "তোমার", "আপনার", "তোমাদের", "তুমার",
        "क्या", "कौन", "किसने", "किसका", "कहाँ", "कब", "कितने", "कितनी", "क्यों",
        "कैसे", "बताइए", "बताओ", "दिखाइए", "दिखाओ", "तुम्हारा", "आपका", "तुमार",
    }
    _DANGLING_FRAGMENT_ENDINGS = {
        "with", "of", "from", "by", "to", "for", "in", "on", "at", "into", "about",
        "the", "a", "an", "and", "or", "but", "if", "so", "than", "as",
        "will", "would", "shall", "should", "can", "could", "may", "might",
        "is", "are", "was", "were", "have", "has", "had",
    }
    _DOMAIN_RELEVANCE_WORDS = {
        # Company, assistant & contact
        "beas", "aria", "consultancy", "consulting", "company", "organization", "firm",
        "mission", "vision", "value", "values", "history", "founded", "established",
        "office", "address", "location", "headquarters", "kolkata", "salt", "lake",
        "contact", "email", "phone", "number", "mobile", "call", "reach", "website",
        "team", "employee", "employees", "career", "careers", "job", "jobs", "hiring",
        "vacancy", "intern", "internship", "apply", "ceo", "founder", "client", "clients",
        "name", "language", "bengali", "hindi", "english",
        # Services, tech & industries
        "service", "services", "solution", "solutions", "project", "projects",
        "case", "study", "studies", "portfolio", "work", "experience", "skill", "skills",
        "software", "application", "applications", "app", "apps", "web", "mobile",
        "android", "ios", "cloud", "aws", "azure", "oracle", "gcp", "devops",
        "ai", "ml", "aiml", "genai", "llm", "llms", "nlp", "deeplearning", "machinelearning",
        "analytics", "data", "database", "cyber", "cybersecurity", "security",
        "iot", "erp", "sap", "java", "python", "react", "flutter", "node", "dotnet",
        "testing", "qa", "support", "maintenance", "migration", "modernization",
        "digital", "transformation", "ui", "ux", "design", "blog", "blogs",
        "certification", "certifications", "cmmi", "iso", "quality", "price", "cost", "budget",
        "healthcare", "wellness", "banking", "finance", "insurance", "manufacturing",
        "government", "ecommerce", "media", "entertainment", "retail",
        # Known client/project entities
        "tata", "metaliks", "kmc", "ntpc", "bhel", "bhutan", "federal", "oriental",
        "mjunction", "portolo", "luvo", "vaiq", "lambert", "senco", "hhec", "malawi", "aris",
        # Bengali domain equivalents
        "বিয়াস", "বিয়াস", "আরিয়া", "আরিয়া", "কোম্পানি", "কনসালটেন্সি", "সার্ভিস", "পরিষেবা",
        "প্রজেক্ট", "প্রোজেক্ট", "কেস", "স্টাডি", "সফটওয়্যার", "সফটওয়্যার", "অ্যাপ", "অ্যাপ্লিকেশন",
        "ওয়েবসাইট", "ওয়েবসাইট", "মোবাইল", "ক্লাউড", "এআই", "ডেটা", "অ্যানালিটিক্স",
        "সাইবার", "সিকিউরিটি", "সাপোর্ট", "মেইনটেন্যান্স", "ক্লায়েন্ট", "ক্লায়েন্ট",
        "হেলথকেয়ার", "ব্যাংকিং", "চাকরি", "ক্যারিয়ার", "অফিস", "ঠিকানা", "যোগাযোগ",
        "ইমেল", "ইমেইল", "ফোন", "নম্বর", "নাম্বার", "সার্টিফিকেশন", "প্রযুক্তি", "টেকনোলজি",
        "কাজ", "সাহায্য", "ভাষা", "বাংলা", "হিন্দি", "ইংরেজি", "নাম", "পরিচয়", "পরিচয়",
        # Hindi domain equivalents
        "ब्यास", "आरिया", "आरीया", "कंपनी", "कंसल्टेंसी", "सर्विस", "सेवा", "सेवाएँ",
        "प्रोजेक्ट", "प्रोजेक्ट्स", "केस", "स्टडी", "सॉफ्टवेयर", "ऐप", "एप्लिकेशन",
        "वेबसाइट", "मोबाइल", "क्लाउड", "एआई", "डेटा", "एनालिटिक्स", "सिक्योरिटी",
        "सपोर्ट", "मेंटेनेंस", "क्लाइंट", "करियर", "नौकरी", "ऑफिस", "पता", "संपर्क",
        "ईमेल", "फ़ोन", "फोन", "नंबर", "सर्टिफिकेशन", "टेक्नोलॉजी", "काम", "मदद",
        "भाषा", "हिंदी", "बांग्ला", "अंग्रेजी", "नाम", "परिचय",
    }

    _GENERIC_ACTION_WORDS = {
        "built", "make", "made", "do", "did", "done", "tell", "say", "give", "take", "get", "got", "know",
        "have", "has", "can", "could", "will", "would", "speak", "speaks", "talking",
        "work", "works", "working", "worked", "beas", "company", "with",
        # "how / what kind": question words, not topic words ("আজকের আবহাওয়া কেমন?" is not about "কাজের পরিবেশ কেমন?")
        "কেমন", "কেমনভাবে", "কিরকম", "কী রকম", "कैसा", "कैसी", "कैसे", "क्या", "how", "like", "kind",
        "তৈরি", "বানানো", "বানিয়েছে", "করা", "করেছে", "করছে", "বলা", "বলো", "জানা", "দেওয়া", "কথা", "বলতে", "পারো", "পারেন",
        "কাজ", "বিয়াস", "কোম্পানি", "সাথে", "সঙ্গে",
        "बनाया", "किया", "करना", "करता", "करती", "बताओ", "बताइए", "जानते", "देना", "बना", "बनाना", "बनाते", "बोल", "बोलना", "बोलती", "सकते", "सकती", "सकता",
        "काम", "ब्यास", "कंपनी", "साथ"
    }

    @classmethod
    def _shared_content_tokens(cls, query: str, candidate_text: str, substantive_only: bool = False) -> int:
        """Counts meaningful overlapping tokens (including stem matches) between query and candidate."""
        from .retriever import tokenize, same_word, QUESTION_WORDS
        q_tokens = tokenize(query)
        c_tokens = tokenize(candidate_text)
        if not q_tokens or not c_tokens:
            return 0
        shared = []
        for qt in q_tokens:
            if any(same_word(qt, ct) for ct in c_tokens):
                shared.append(qt)
        if substantive_only:
            shared = [w for w in shared if w not in cls._GENERIC_ACTION_WORDS and w not in QUESTION_WORDS]
        return len(shared)

    @classmethod
    def is_relevant_and_realistic_query(
        cls,
        user_text: str,
        lang: str,
        match_score: float = 0.0,
        hits: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple:
        """
        Verifies that the transcribed user query is both realistic (coherent speech,
        not a cut-off background fragment or stray filler) and relevant to the
        assistant's domain or knowledge base.

        Returns (True, reason) if it should be answered, or (False, reason) to
        internally clear it without speaking or redirecting.
        """
        if match_score >= MATCH_THRESHOLD:
            return True, "exact_dataset_match"

        words = cls._words(user_text)
        if not words:
            return False, "empty_query"

        # 1. Drop stray backchannels/fillers (e.g. "Yeah.", "Hmm.") when no confirmation is pending
        if len(words) <= 2 and all(w in cls._FILLER_BACKCHANNELS for w in words):
            return False, "filler_backchannel"

        # 2. Allow genuine greetings and gratitude
        if len(words) <= 4 and any(w in cls._GREETING_OR_THANKS for w in words):
            return True, "greeting_or_thanks"

        has_domain_word = any(w in cls._DOMAIN_RELEVANCE_WORDS for w in words)
        starts_as_question = (
            words[0] in cls._QUESTION_OR_REQUEST_STARTERS
            or "?" in (user_text or "")
            or any(w in (
                "কী", "কি", "কে", "কার", "কাকে", "কোথায়", "কোথায়", "কবে", "কোন", "কত", "কেন", "কীভাবে", "কিভাবে",
                "क्या", "कौन", "किसने", "किसका", "कहाँ", "कब", "कितने", "कितनी", "क्यों", "कैसे"
            ) for w in words)
        )

        # 3. Reject incomplete / dangling background speech fragments (e.g. "the oxygen will remain with")
        if len(words) >= 3 and not starts_as_question and not has_domain_word:
            if words[-1] in cls._DANGLING_FRAGMENT_ENDINGS:
                return False, f"incomplete_fragment_ending_with_{words[-1]}"

        # 4. Check lexical / semantic relevance to the knowledge base
        top_hit = hits[0] if hits else {}
        top_score = float(top_hit.get("score", 0.0)) if top_hit else 0.0
        matched_doc = top_hit.get("matched_text", "") if top_hit else ""
        shared_tokens = cls._shared_content_tokens(user_text, matched_doc, substantive_only=True) if matched_doc else 0

        if has_domain_word:
            return True, "domain_keyword_match"

        if shared_tokens >= 1 and (starts_as_question or top_score >= 0.78):
            return True, f"lexical_overlap_with_kb ({shared_tokens} shared)"

        if starts_as_question and top_score >= 0.88 and match_score >= 0.60:
            return True, f"realistic_question_with_match ({top_score:.2f})"

        # In open brain mode, allow realistic complete questions even outside the domain
        if BRAIN_MODE == "open" and starts_as_question and len(words) >= 3:
            return True, "open_mode_realistic_question"

        return False, f"irrelevant_or_unrealistic (match={match_score:.2f}, e5={top_score:.2f}, shared={shared_tokens})"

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

    def _say(self, segments, spk: str, start_time: float, synthesize: bool, stats: Dict[str, Any],
             cancel_event: Optional[Any] = None, prosody_intent: str = "answer"):
        """Speaks (text, language) parts in order, each with its own voice, from the audio cache when possible."""
        for text, lang in segments:
            if cancel_event and cancel_event.is_set():
                return
            if not text:
                continue
            sentences = (self.chunker.split_text(text) or [text]) if STREAM_CHUNKS else [text]
            for sentence in sentences:
                if cancel_event and cancel_event.is_set():
                    return
                stats["chunks"] += 1
                stats["text"] = (stats["text"] + " " + sentence).strip()
                event = self._speak_chunk(sentence, lang, spk, stats["chunks"], cacheable=True,
                                          synthesize=synthesize, prosody_intent=prosody_intent)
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
    def start_session(self, speaker: Optional[str] = None, synthesize: bool = True, cancel_event: Optional[Any] = None):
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
        self._last_case = None
        self.active_upsell_queue.clear()
        self.awaiting_upsell_confirmation = False

        segments = [(GREETING, GREETING_LANG)]
        call_action = None
        if LANGUAGE_CHOICE:
            segments += LANGUAGE_QUESTION
            self._lang_tries = 1
            call_action = {"action": "await_language", "timeout_sec": LANG_CHOICE_WAIT_SEC}
        stats = self._new_stats()
        yield from self._say(segments, spk, start_time, synthesize, stats, cancel_event=cancel_event,
                             prosody_intent="greeting")
        if cancel_event and cancel_event.is_set():
            return
        print()
        print(f"[Session] New conversation{': waiting for the language choice' if LANGUAGE_CHOICE else ''}")
        print()
        yield self._done(stats, "greeting", call_action, start_time, 0.0, "none", spk)

    def _language_turn(self, user_text: str, stt_lang: Optional[str], spk: str, start_time: float,
                       stt_sec: float, stt_engine: str, synthesize: bool, cancel_event: Optional[Any] = None):
        """The caller's answer to the language question (or silence)."""
        stats = self._new_stats()
        heard = bool(user_text)

        if heard and conversation_end.is_end_request(user_text):
            lang = self._reply_language(user_text, stt_lang)
            self.phase = "talk"
            yield from self._say([(conversation_end.THANKS[lang], lang)], spk, start_time, synthesize, stats,
                                 cancel_event=cancel_event, prosody_intent="goodbye")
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
                     cacheable: bool = False, synthesize: bool = True,
                     prosody_intent: str = "answer") -> Dict[str, Any]:
        """Builds a sentence_chunk event. Cached audio is used when available."""
        clean_text = self.prosody.prepare_text(text) or text
        prosody = self.prosody.resolve(clean_text, lang=lang, intent=prosody_intent)
        event = {
            "type": "sentence_chunk",
            "chunk_index": index,
            "text": text,
            "speaker": speaker,
            "language_code": lang,
            "prosody_profile": prosody.profile,
            "cached": False,
            "audio_bytes": None,
            "audio_filepath": None,
            "sample_rate": None,
            "tts_latency_sec": 0.0,
            "log_line": None,
        }
        if not synthesize:
            return event

        voice_meta = f"{lang}, {speaker}, {prosody.profile}" if self.prosody.enabled else f"{lang}, {speaker}"
        use_cache = cacheable and AUDIO_CACHE_ENABLED
        cached = self.audio_cache.get(clean_text, lang, speaker, prosody=prosody) if use_cache else None
        if cached:
            print()
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({voice_meta}): \"{clean_text}\" -> audio from cache")
            print()
            event.update({"audio_bytes": cached[0], "audio_filepath": cached[1],
                          "sample_rate": VOICE_SAMPLE_RATE, "cached": True, "log_line": line})
            return event

        tts_res = self.voice.speak(
            text=clean_text,
            target_language_code=lang,
            speaker=speaker,
            length_scale=prosody.length_scale,
            noise_scale=prosody.noise_scale,
            noise_w_scale=prosody.noise_w_scale,
            volume=prosody.volume,
        )
        dur = tts_res.get("duration_sec", 0.0)
        lat = tts_res.get("latency_sec", 0.0)
        if not tts_res.get("success"):
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({voice_meta}): TTS failed ({tts_res.get('error')})")
        else:
            line = _pipeline_log("Voice", f"[Step 1: Piper] Chunk {index} ({voice_meta}): \"{clean_text}\" -> {dur:.2f}s audio in {lat:.2f}s")
        audio_bytes = tts_res.get("audio_bytes")
        path = tts_res.get("output_filepath")
        if use_cache and tts_res.get("success") and audio_bytes:
            path = self.audio_cache.put(audio_bytes, clean_text, lang, speaker, prosody=prosody)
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
                      RETRY_MESSAGES, AUTO_FORWARD_MESSAGES, UNKNOWN_KNOWLEDGE_MESSAGES) + ((GOODBYE_MESSAGES,) if HANDOFF_GOODBYE else ()):
            for lang, msg in table.items():
                items += [(chunk, lang) for chunk in self.chunker.split_text(msg) or [msg]]
        # Greeting and language question
        for msg, lang in [(GREETING, GREETING_LANG), LANGUAGE_RETRY_PREFIX] + LANGUAGE_QUESTION:
            if msg:
                items += [(chunk, lang) for chunk in self.chunker.split_text(msg) or [msg]]
        # Conversational LLM wait fillers
        items += [(msg, lang) for lang, msg in LLM_WAIT_FILLERS.items()]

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

    def _history_for_brain(self, lang: Optional[str] = None, question: str = "") -> List[Dict[str, str]]:
        """
        The previous exchange, only for a follow-up question ("ওটার টেকনোলজি কী?"). For a new question the
        brain gets no history: a small model copies the previous answer's wording into the new one.
        """
        if HISTORY_TURNS <= 0 or not brain_prompts.is_follow_up(question, lang or "en-IN"):
            return []
        history = [m for m in self.conversation_history
                   if m.get("content") and (not lang or m.get("lang") == lang)]
        history = history[-2 * HISTORY_TURNS:]
        while history and history[0].get("role") != "user":
            history = history[1:]
        return [{"role": m["role"], "content": m["content"]} for m in history]

    @staticmethod
    def _is_correct_script(text: str, lang: str) -> bool:
        """Generated text uses the script of the reply language (see agent/answer_guard.py)."""
        return is_correct_script(text, lang)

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
    def stream_turn(self, *args, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """
        One turn (see _stream_turn_events). Also remembers the case study the turn talked about, so a
        follow-up ("এর টেকনোলজি বলো", "इसके फ़ायदे", "its benefits") is answered from that case study.
        """
        case_link = None
        for ev in self._stream_turn_events(*args, **kwargs):
            if ev.get("type") == "redirect":
                link = (ev.get("redirect") or "").strip()
                m = re.match(r"^/?casestudy/([^/?#\s]+)", link)
                if m:
                    case_link = m.group(1)
            elif ev.get("type") == "turn_done":
                if case_link:
                    self._last_case = case_link
                elif ev.get("answer_source") in ("brain", "dataset", "brain_fact_fallback"):
                    self._last_case = None        # the talk moved on to something else
            yield ev

    def _stream_turn_events(
        self,
        audio_input: Optional[Union[str, Path, bytes]] = None,
        text_input: Optional[str] = None,
        language_code: Optional[str] = None,
        speaker: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        synthesize: bool = True,
        cancel_event: Optional[Any] = None,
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
        if cancel_event and cancel_event.is_set():
            return
        start_time = time.time()
        spk = speaker or DEFAULT_SPEAKER
        stt_lang = language_code if language_code not in (None, "", "auto", "unknown") else None
        stt_engine = "none (text input)"
        stt_sec = 0.0
        ear_alternatives: Dict[str, Any] = {}   # every transcript the ear made (bn / hi / en)

        # The chosen language, when the caller has chosen one and it is locked
        locked = self.session_lang if (self.session_lang and LANG_LOCK and self.phase == "talk") else None

        # 1. Ear
        if audio_input is not None:
            stt_res = self.ear.listen_and_transcribe(audio_input=audio_input, language_code=locked or stt_lang,
                                                     force_language=locked, cancel_event=cancel_event)
            # print("hskf: ",stt_res)
            if cancel_event and cancel_event.is_set():
                return
            if not stt_res.get("success"):
                yield {"type": "error", "error": stt_res.get("error", "STT Error")}
                return
            user_text = (stt_res.get("transcript") or "").strip()
            if user_text and user_text != SILENCE_TOKEN:
                user_text = clean_asr_aliases(user_text)
            
            stt_lang = stt_res.get("detected_language") or stt_lang
            ear_alternatives = (stt_res.get("details") or {}).get("transcripts") or {}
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
                if cancel_event and cancel_event.is_set():
                    return
                yield {"type": "stt_done", "transcript": user_text, "latency_sec": 0.0}

        if cancel_event and cancel_event.is_set():
            return

        silent = user_text == SILENCE_TOKEN

        # 1a. The caller is answering the language question
        if self.phase == "choose_language":
            if silent:
                yield {"type": "stt_done", "transcript": "", "latency_sec": 0.0, "silence": True}
            yield from self._language_turn("" if silent else user_text, stt_lang, spk, start_time,
                                           stt_sec, stt_engine, synthesize, cancel_event=cancel_event)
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
                if cancel_event and cancel_event.is_set():
                    return
                chunk_idx += 1
                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                if first_audio_sec is None:
                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                yield event
            if cancel_event and cancel_event.is_set():
                return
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

        # Second chance for the ear's language choice: if the chosen transcript matches no stored question
        # but another transcript of the same audio does ("কুমর নাম কী" in Hindi vs "তমার নাম কি" in
        # Bengali), use that one and its language.
        preserved_reply_lang = None
        if ear_alternatives and not locked and not silent:
            vox_table = locals().get("stt_res", {}).get("details", {}).get("voxlingua")
            switched = self._second_chance_transcript(user_text, stt_lang, ear_alternatives, vox_table=vox_table)
            if switched:
                alt_lang, alt_text, line_alt = switched
                yield {"type": "log", "line": line_alt}
                if stt_lang in ("bn-IN", "hi-IN") and alt_lang == stt_lang:
                    preserved_reply_lang = stt_lang
                user_text, stt_lang = alt_text, alt_lang

        lang = locked or preserved_reply_lang or self._reply_language(user_text, stt_lang)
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
            yield from self._say([(LANGUAGE_CHOSEN[switch_to], switch_to)], spk, start_time, synthesize, stats, cancel_event=cancel_event)
            if cancel_event and cancel_event.is_set():
                return
            print(f"[Session] Language switched on request: {previous_lang} -> {switch_to}")
            yield self._done(stats, "language_switched", None, start_time, stt_sec, stt_engine, spk)
            return

        # 1e. Upsell confirmation check (case study / service / industry recommendations)
        if self.awaiting_upsell_confirmation and self.active_upsell_queue:
            conf = self.classify_confirmation(user_text)
            if conf == "yes":
                current_item = self.active_upsell_queue.pop(0)
                current_title = current_item.get("title", "")
                current_link = current_item.get("link", "")

                if current_link:
                    print(f"[Pipeline] [Upsell Redirection]: \"{current_link}\" ({current_title})")
                    yield {"type": "redirect", "redirect": current_link}

                explanation = self._find_case_study_explanation(current_link, lang)
                intro = _format_upsell_phrase(UPSELL_INTRO_BY_KIND, current_item, lang)
                if explanation:
                    intro = f"{intro} {explanation}"

                if self.active_upsell_queue:
                    next_item = self.active_upsell_queue[0]
                    followup = _format_upsell_phrase(UPSELL_FOLLOWUP_BY_KIND, next_item, lang)
                    msg = intro + followup
                    self.awaiting_upsell_confirmation = True
                else:
                    followup = UPSELL_DONE_FOLLOWUP.get(_lang_bucket(lang), UPSELL_DONE_FOLLOWUP["en-IN"])
                    msg = intro + followup
                    self.awaiting_upsell_confirmation = False

                stats = self._new_stats()
                yield from self._say([(msg, lang)], spk, start_time, synthesize, stats, cancel_event=cancel_event)
                yield self._done(stats, "upsell_delivered", None, start_time, stt_sec, stt_engine, spk)
                return

            elif conf == "no":
                self.active_upsell_queue.clear()
                self.awaiting_upsell_confirmation = False
                msg = UPSELL_DECLINE_MSG.get(lang, UPSELL_DECLINE_MSG["en-IN"])
                stats = self._new_stats()
                yield from self._say([(msg, lang)], spk, start_time, synthesize, stats, cancel_event=cancel_event)
                yield self._done(stats, "upsell_declined", None, start_time, stt_sec, stt_engine, spk)
                return

            else:
                # User did not say yes or no. Do NOT clear the upsell queue prematurely!
                # If this turn was misheard or filtered as noise/fragment, we preserve the active
                # upsell offer so the caller can still confirm it on the next turn.
                pass

        # 2. Layer 1: exact match against stored questions
        if cancel_event and cancel_event.is_set():
            return
        lookup_start = time.time()
        match = None
        try:
            match = self.retriever.search(user_text)
        except Exception as e:
            print(f"[Pipeline] Question matcher error: {e}")
        if cancel_event and cancel_event.is_set():
            return
        record = match["record"] if match and match["score"] >= MATCH_THRESHOLD else None
        # Technology / country questions: answer with the case studies that fit, suggest more of them
        topic = None
        case_q = None
        try:
            case_q = self._case_question(user_text, record, lang)
            if case_q:
                # The part of that case study that answers the question (technology, benefits, problem)
                record = case_q["record"]
                match = {"record": record, "score": 1.0, "matched_lang": None,
                         "matched_text": f"[{case_q['reason']}]"}
                topic = {"record": record, "synthetic": False, "suggestions": case_q["suggestions"],
                         "reason": case_q["reason"], "hits": [case_q["slug"]]}
                print(f"[Topic] {case_q['reason']}: answered from that case study | {len(case_q['suggestions'])} suggestion(s)")
            else:
                topic = self._topic_route(user_text, record, lang)
        except Exception as e:
            print(f"[Topic] Router error: {e}")
        if topic and not case_q:
            if topic["record"] is not record:
                record = topic["record"]
                what = (f"{len(topic['hits'])} case studies listed" if topic["synthetic"]
                        else f"case study {(record.get('link') or '').strip()}")
                match = {"record": record, "score": 1.0, "matched_lang": None,
                         "matched_text": f"[{topic['reason']}] {what}"}
                print(f"[Topic] {topic['reason']}: {what} | {len(topic['suggestions'])} suggestion(s)")
            else:
                print(f"[Topic] {topic['reason']}: kept the matched answer | {len(topic['suggestions'])} suggestion(s)")
        stored_answer = MultilingualRetriever.answer_for(record, lang) if record else None
        redirect_url = ((record.get("link") or record.get("link_section")) or "").strip().strip('"').strip("'") if record else ""
        if redirect_url and not redirect_url.startswith(("/", "http://", "https://", "xpath:")):
            redirect_url = ""
        raw_cs = _extract_raw_recommendations(record)
        upsell_pitch = ""
        if stored_answer:
            # Genuine new question matched in dataset: dismiss previous upsell offer
            self.active_upsell_queue.clear()
            self.awaiting_upsell_confirmation = False
            if topic and topic["suggestions"]:
                self.active_upsell_queue = list(topic["suggestions"])
                self.awaiting_upsell_confirmation = True
                pitch = _format_upsell_phrase(UPSELL_PITCH_FIRST_BY_KIND, self.active_upsell_queue[0], lang)
                if ALWAYS_USE_BRAIN:
                    upsell_pitch = pitch
                else:
                    stored_answer = stored_answer.rstrip() + " " + pitch
            elif ALWAYS_USE_BRAIN:
                # The brain gets the clean stored answer; the upsell question is spoken after its answer.
                upsell_pitch = self._queue_recommendations(raw_cs, "", lang).strip()
            else:
                stored_answer = self._queue_recommendations(raw_cs, stored_answer, lang)

        full_response = ""
        chunk_idx = 0
        llm_tokens = 0
        answer_source = "brain"
        first_audio_sec = None
        first_cached = False
        search_sec = brain_first_sec = top_score = 0.0
        no_answer = False      # set when neither the dataset nor the brain can answer
        exact_mode = False     # the brain answers from the stored answer of an exact dataset match
        _is_follow_up = False
        # The question as the brain reads it. When the match is a stored question in the reply language
        # with a high score, its clean wording replaces the mis-heard transcript ("বিিয়াস এের ... কিী").
        brain_question = user_text

        if stored_answer and not ALWAYS_USE_BRAIN:
            if cancel_event and cancel_event.is_set():
                return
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
                "redirect": redirect_url,
            }
            if redirect_url:
                print(f"[Pipeline] [Redirection URL]: \"{redirect_url}\"")
            else:
                print("[Pipeline] [Redirection URL]: None")
            stored_sentences = (self.chunker.split_text(stored_answer) or [stored_answer]) if STREAM_CHUNKS else [stored_answer]
            for sentence in stored_sentences:
                if cancel_event and cancel_event.is_set():
                    return
                chunk_idx += 1
                full_response += (" " if full_response else "") + sentence
                event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                if event.get("log_line"):
                    yield {"type": "log", "line": event["log_line"]}
                if first_audio_sec is None:
                    first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                yield event
            if redirect_url:
                yield {"type": "redirect", "redirect": redirect_url}
        else:
            if stored_answer and ALWAYS_USE_BRAIN:
                if cancel_event and cancel_event.is_set():
                    return
                answer_source = "brain"
                self._misses = 0
                lookup_sec = round(time.time() - lookup_start, 3)
                line_retr = _pipeline_log("Brain", f"[Step 1: Knowledge/Retriever] Query: \"{user_text}\" -> Exact match found: \"{match['matched_text']}\" | Similarity: {match['score']:.2f} (dataset) [{lookup_sec:.3f}s]")
                line_brain = _pipeline_log("Brain", f"[Step 2: Knowledge Grounding] Exact ground-truth fact passed to Gemma brain: \"{stored_answer}\"")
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
                    "direct_answer": False,
                    "facts_given_to_brain": [stored_answer],
                    "redirect": redirect_url,
                }
                if redirect_url:
                    print(f"[Pipeline] [Redirection URL]: \"{redirect_url}\"")
                else:
                    print("[Pipeline] [Redirection URL]: None")
                facts = [stored_answer]
                exact_mode = True
                if match and match["score"] >= 0.85 and match.get("matched_lang") == lang.split("-")[0]:
                    brain_question = match["matched_text"]
                hits = []
                top_fact = stored_answer
                top_score = float(match["score"]) if match else 1.0
                is_semantic_question_match = False
                is_high_conf_passage_match = False
                match_score = float(match["score"]) if match else 1.0
            else:
                if cancel_event and cancel_event.is_set():
                    return
                lookup_sec = round(time.time() - lookup_start, 3)
                best_cand = f"\"{match['matched_text']}\" ({match['score']:.2f})" if match and match.get("matched_text") else "none"
                print("------------------------------------------------------------------------------------------")
                print()
                line_nomatch = _pipeline_log("Brain", f"[Step 1a: Dataset Match] No exact match in Q&A dataset (best: {best_cand} < {MATCH_THRESHOLD}) [{lookup_sec:.3f}s]")
                print()
                yield {
                    "type": "brain_step",
                    "step": "dataset_nomatch",
                    "log_lines": [line_nomatch],
                }
                if cancel_event and cancel_event.is_set():
                    return

                # 3. Layer 2: closest facts from the vector database
                search_start = time.time()
                hits = []
                # A follow-up ("ওটার টেকনোলজি কী?") is searched together with the previous question
                search_text = user_text
                _is_follow_up = brain_prompts.is_follow_up(user_text, lang)
                if _is_follow_up:
                    previous_q = next((m["content"] for m in reversed(self.conversation_history)
                                       if m.get("role") == "user" and m.get("lang") == lang), "")
                    if previous_q:
                        search_text = f"{previous_q} {user_text}"
                search_text = clean_asr_aliases(search_text)
                try:
                    raw_hits = self.knowledge.search(search_text, top_n=max(5, FACTS_PER_QUESTION), lang=lang)
                    hits = self._rerank_vector_hits(search_text, raw_hits, lang, FACTS_PER_QUESTION)
                except Exception as e:
                    print(f"[Pipeline] Vector search error: {e}")
                if cancel_event and cancel_event.is_set():
                    return
                facts = [f for f in (self.knowledge.text_for(h["ref"], lang) for h in hits) if f]
                # If the word matcher found a partial Case Studies hit (e.g. client name matched, score >= 0.48),
                # ensure that client's fact is included first so E5 doesn't drown it out with unrelated projects.
                if (
                    match and match.get("record")
                    and float(match.get("score") or 0.0) >= 0.48
                    and float(match.get("variant_coverage") or 0.0) >= 0.50
                    and (match["record"].get("category") or "").strip().lower() == "case studies"
                ):
                    cs_fact = MultilingualRetriever.answer_for(match["record"], lang)
                    if cs_fact and cs_fact not in facts:
                        facts = [cs_fact] + facts[:max(0, FACTS_PER_QUESTION - 1)]
                        cs_link = ((match["record"].get("link") or match["record"].get("link_section")) or "").strip()
                        if cs_link and not redirect_url:
                            redirect_url = cs_link
                search_sec = round(time.time() - search_start, 3)
                top_fact = facts[0] if facts else ""
                top_score = hits[0]["score"] if hits else 0.0
                match_score = float(match["score"]) if match else 0.0

                # 3.1 Brain query expansion (Option 1): if initial retrieval is weak, ask Gemma for English
                # search keywords/synonyms and re-search before giving up or sending noisy facts.
                shared_first = self._shared_content_tokens(search_text, top_fact, substantive_only=True) if top_fact else 0
                if (
                    QUERY_EXPANSION
                    and len(self._words(user_text)) >= 2
                    and (top_score < GUARD_FALLBACK_MIN_SCORE or shared_first == 0)
                ):
                    expanded_q = self._expand_query_with_brain(user_text, cancel_event=cancel_event)
                    if expanded_q and not (cancel_event and cancel_event.is_set()):
                        try:
                            exp_hits = self.knowledge.search(expanded_q, top_n=max(5, FACTS_PER_QUESTION), lang=lang)
                            merged_by_ref: Dict[str, Dict[str, Any]] = {}
                            for h in (raw_hits if "raw_hits" in locals() else hits) + exp_hits:
                                ref = h.get("ref")
                                if ref not in merged_by_ref or float(h.get("score") or 0.0) > float(merged_by_ref[ref].get("score") or 0.0):
                                    merged_by_ref[ref] = h
                            hits = self._rerank_vector_hits(
                                f"{search_text} {expanded_q}",
                                list(merged_by_ref.values()),
                                lang,
                                FACTS_PER_QUESTION,
                            )
                            facts = [f for f in (self.knowledge.text_for(h["ref"], lang) for h in hits) if f]
                            exp_match = self.retriever.search(expanded_q)
                            if (
                                exp_match and exp_match.get("record")
                                and float(exp_match.get("score") or 0.0) >= 0.85
                                and (exp_match["record"].get("category") or "").strip().lower() == "case studies"
                            ):
                                exp_fact = MultilingualRetriever.answer_for(exp_match["record"], lang)
                                if exp_fact and exp_fact not in facts:
                                    facts = [exp_fact] + facts[:max(0, FACTS_PER_QUESTION - 1)]
                                    exp_link = ((exp_match["record"].get("link") or exp_match["record"].get("link_section")) or "").strip()
                                    if exp_link and not redirect_url:
                                        redirect_url = exp_link
                            top_fact = facts[0] if facts else ""
                            top_score = hits[0]["score"] if hits else 0.0
                            _pipeline_log("Brain", f"[Query Expansion] \"{user_text}\" -> \"{expanded_q}\" (top: {top_score:.2f})")
                        except Exception as e:
                            print(f"[Pipeline] Expanded search error: {e}")

            # 3a. Anti-hallucination gate: if not an exact match and top vector similarity < 0.72,
            # treat question as completely unknown to Beas's knowledge base. Gemma is not called.
            if not stored_answer and (not hits or top_score < KNOWLEDGE_MIN_SIMILARITY):
                # Discard pure background filler/silence
                words = self._words(user_text)
                if not words or (len(words) <= 2 and all(w in self._FILLER_BACKCHANNELS for w in words)):
                    line_clear = _pipeline_log("Filter", f"[Filter] Discarded filler/noise: \"{user_text}\"")
                    yield {"type": "log", "line": line_clear}
                    yield {
                        "type": "turn_done",
                        "full_response": "",
                        "answer_source": "irrelevant_filtered",
                        "redirect": "",
                        "total_latency_sec": round(time.time() - start_time, 3),
                        "chunks_count": 0,
                        "log_line": line_clear,
                    }
                    return

                if cancel_event and cancel_event.is_set():
                    return
                answer_source = "declined"
                message = UNKNOWN_KNOWLEDGE_MESSAGES.get(lang, UNKNOWN_KNOWLEDGE_MESSAGES.get(DEFAULT_LANG, UNKNOWN_KNOWLEDGE_MESSAGES["en-IN"]))
                line_unknown = _pipeline_log(
                    "Brain",
                    f"[Anti-Hallucination Gate] Top vector similarity ({top_score:.2f}) < {KNOWLEDGE_MIN_SIMILARITY} -> Query outside Beas knowledge base. Gemma bypassed."
                )
                yield {"type": "log", "line": line_unknown}
                yield {
                    "type": "brain_step",
                    "step": "anti_hallucination_gate",
                    "log_lines": [line_unknown],
                }

                full_response = ""
                for sentence in self.chunker.split_text(message) or [message]:
                    if cancel_event and cancel_event.is_set():
                        return
                    chunk_idx += 1
                    full_response += (" " if full_response else "") + sentence
                    event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                    if event.get("log_line"):
                        yield {"type": "log", "line": event["log_line"]}
                    if first_audio_sec is None:
                        first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                    yield event

                self._log_missed(user_text, lang, answer_source, full_response.strip(), top_fact)

                full_response = full_response.strip()
                self.conversation_history.append({"role": "user", "content": user_text, "lang": lang})
                self.conversation_history.append({"role": "assistant", "content": full_response, "lang": lang})
                self.conversation_history = self.conversation_history[-6:]

                timing = {
                    "stt_sec": stt_sec,
                    "lookup_sec": lookup_sec,
                    "vector_search_sec": search_sec,
                    "brain_first_sentence_sec": 0.0,
                    "first_audio_ready_sec": first_audio_sec,
                    "first_audio_from_cache": first_cached,
                }
                total_sec = round(time.time() - start_time, 3)
                line_done = _pipeline_log(
                    "Pipeline",
                    f"[Step 4: Turn Done] Total latency: {total_sec:.3f}s | STT: {stt_sec:.3f}s | first audio: {first_audio_sec}s | Source: unknown knowledge (< {KNOWLEDGE_MIN_SIMILARITY})"
                )
                yield {
                    "type": "turn_done",
                    "full_response": full_response,
                    "answer_source": "declined",
                    "redirect": "",
                    "call_action": None,
                    "timing": timing,
                    "total_latency_sec": total_sec,
                    "chunks_count": chunk_idx,
                    "log_line": line_done,
                    "usage": {
                        "tts_characters": len(full_response),
                        "llm_tokens": 0,
                        "stt_engine": stt_engine,
                        "tts_engine": TTS_ENGINE,
                    },
                }
                return

            # 3b. Verify the query is both realistic (not noise/fragment) and relevant before answering
            is_relevant, filter_reason = self.is_relevant_and_realistic_query(
                user_text=user_text,
                lang=lang,
                match_score=match_score,
                hits=hits,
            )
            if not is_relevant:
                if filter_reason.startswith("irrelevant_or_unrealistic"):
                    answer_source = "declined"
                    message = UNKNOWN_KNOWLEDGE_MESSAGES.get(lang, UNKNOWN_KNOWLEDGE_MESSAGES.get(DEFAULT_LANG, UNKNOWN_KNOWLEDGE_MESSAGES["en-IN"]))

                    line_retry = _pipeline_log(
                        "Brain",
                        f"[Relevance Gate] Query outside domain: \"{user_text}\" ({filter_reason}) -> playing {answer_source} message"
                    )
                    yield {"type": "log", "line": line_retry}

                    full_response = ""
                    for sentence in self.chunker.split_text(message) or [message]:
                        if cancel_event and cancel_event.is_set():
                            return
                        chunk_idx += 1
                        full_response += (" " if full_response else "") + sentence
                        event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                        if event.get("log_line"):
                            yield {"type": "log", "line": event["log_line"]}
                        if first_audio_sec is None:
                            first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                        yield event

                    # No hand-off offer here: this message asks "can I help with something else?", so a
                    # "yes" must not forward the call.

                    self._log_missed(user_text, lang, answer_source, full_response.strip(), top_fact)

                    full_response = full_response.strip()
                    self.conversation_history.append({"role": "user", "content": user_text, "lang": lang})
                    self.conversation_history.append({"role": "assistant", "content": full_response, "lang": lang})
                    self.conversation_history = self.conversation_history[-6:]

                    timing = {
                        "stt_sec": stt_sec,
                        "lookup_sec": lookup_sec,
                        "vector_search_sec": search_sec,
                        "brain_first_sentence_sec": 0.0,
                        "first_audio_ready_sec": first_audio_sec,
                        "first_audio_from_cache": first_cached,
                    }
                    total_sec = round(time.time() - start_time, 3)
                    source_desc = {"retry": "not known, asked again", "forward": "forwarding", "declined": "not known"}.get(answer_source, answer_source)
                    line_done = _pipeline_log(
                        "Pipeline",
                        f"[Step 4: Turn Done] Total latency: {total_sec:.3f}s | STT: {stt_sec:.3f}s | first audio: {first_audio_sec}s | Source: {source_desc}{' (cached audio)' if first_cached else ''}"
                    )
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
                        "redirect": "",
                        "call_action": call_action,
                        "timing": timing,
                        "total_latency_sec": total_sec,
                        "chunks_count": chunk_idx,
                        "log_line": line_done,
                        "usage": {
                            "tts_characters": len(full_response),
                            "llm_tokens": 0,
                            "stt_engine": stt_engine,
                            "tts_engine": TTS_ENGINE,
                        },
                    }
                    return

                line_clear = _pipeline_log(
                    "Filter",
                    f"[Relevance Gate] Internally cleared query: \"{user_text}\" ({filter_reason})"
                )
                yield {"type": "log", "line": line_clear}
                yield {
                    "type": "turn_done",
                    "full_response": "",
                    "answer_source": "irrelevant_filtered",
                    "redirect": "",
                    "total_latency_sec": round(time.time() - start_time, 3),
                    "chunks_count": 0,
                    "log_line": line_clear,
                }
                return

            # Query is relevant and verified: dismiss previous pending upsell offer
            # (not for an exact match: its own recommendations were just queued above)
            if not stored_answer:
                self.active_upsell_queue.clear()
                self.awaiting_upsell_confirmation = False

            if hits:
                print("-----------------------------------------------------------------------------------------------------------------")
                print()
                line_search = _pipeline_log("Brain", f"[Step 1b: Vector Search (E5)] Query encoded & ChromaDB queried -> {len(facts)} facts retrieved [{search_sec:.3f}s]")
                print()
                fact_log_lines = [line_search]
                for idx, h in enumerate(hits, 1):
                    f_text = self.knowledge.text_for(h["ref"], lang)
                    print()
                    print("---------------------------------------------------------------------------------------------")
                    fact_log_lines.append(_pipeline_log("Brain", f"[Fact {idx}] (score: {h['score']:.2f}): \"{f_text}\""))
                yield {
                    "type": "brain_step",
                    "step": "retriever",
                    "log_lines": fact_log_lines,
                }
            top_source = hits[0].get("source") if hits else ""
            top_kind = hits[0].get("kind") if hits else ""
            top_matched = hits[0].get("matched_text", "") if hits else ""
            from .retriever import entities_conflict, tokenize
            q_toks = tokenize(user_text)
            c_toks = tokenize(top_matched) if top_matched else []
            has_entity_conflict = entities_conflict(q_toks, c_toks)
            shared_tokens = self._shared_content_tokens(user_text, top_matched, substantive_only=True) if top_matched else 0
            has_semantic_grounding = (
                (shared_tokens >= 1 and top_score >= 0.82)
                or (match_score >= 0.70 and top_score >= 0.84)
                or top_score >= 0.92
            ) and not has_entity_conflict
            is_semantic_question_match = bool(
                hits and top_source == "qa" and top_kind == "question"
                and top_score >= 0.79 and top_fact and has_semantic_grounding
            )
            is_high_conf_passage_match = bool(
                hits and top_source == "qa"
                and top_score >= VECTOR_DIRECT_THRESHOLD and top_fact and has_semantic_grounding
            )

            if (is_semantic_question_match or is_high_conf_passage_match) and not ALWAYS_USE_BRAIN:
                answer_source = "dataset"
                self._misses = 0
                match_desc = f"question semantic match '{hits[0]['matched_text']}'" if is_semantic_question_match else "semantic match from dataset"
                line_brain = _pipeline_log("Brain", f"[Step 2: Gemma Model] Bypassed ({match_desc}, score: {top_score:.2f}): \"{top_fact}\"")
                if hits:
                    v_link = (self.knowledge.link_for(hits[0]["ref"]) or "").strip().strip('"').strip("'")
                    if v_link and not v_link.startswith(("/", "http://", "https://", "xpath:")):
                        v_link = ""
                    if v_link:
                        redirect_url = v_link
                    v_cs = (self.knowledge.case_studies_for(hits[0]["ref"]) or "").strip()
                    top_fact = self._queue_recommendations(v_cs, top_fact, lang)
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
                    "redirect": redirect_url,
                }
                if redirect_url:
                    print(f"[Pipeline] [Redirection URL]: \"{redirect_url}\"")
                else:
                    print("[Pipeline] [Redirection URL]: None")
                stored_sentences = (self.chunker.split_text(top_fact) or [top_fact]) if STREAM_CHUNKS else [top_fact]
                for sentence in stored_sentences:
                    if cancel_event and cancel_event.is_set():
                        return
                    chunk_idx += 1
                    full_response += (" " if full_response else "") + sentence
                    event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                    if event.get("log_line"):
                        yield {"type": "log", "line": event["log_line"]}
                    if first_audio_sec is None:
                        first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                    yield event
                if redirect_url:
                    yield {"type": "redirect", "redirect": redirect_url}
            else:
                if hits:
                    v_link = (self.knowledge.link_for(hits[0]["ref"]) or "").strip().strip('"').strip("'")
                    if v_link and not v_link.startswith(("/", "http://", "https://", "xpath:")):
                        v_link = ""
                    if v_link:
                        redirect_url = v_link
                        
                    yield {
                        "type": "knowledge_retrieved",
                        "matched_question": hits[0]["matched_text"],
                        "ground_truth_fact": top_fact,
                        "similarity_score": hits[0]["score"],
                        "direct_answer": False,
                        "facts_given_to_brain": facts,
                        "redirect": redirect_url,
                    }
                    if redirect_url:
                        print(f"[Pipeline] [Redirection URL]: \"{redirect_url}\"")
                    else:
                        print("[Pipeline] [Redirection URL]: None")

                if not facts and BRAIN_MODE == "facts":
                    # Nothing to answer from.
                    no_answer = True
                else:
                    # 4. The brain writes the reply from the facts. Every sentence is checked against the
                    #    facts before it is spoken (agent/answer_guard.py).
                    facts = [brain_prompts.clip_fact(f) for f in facts[:1 if exact_mode else max(1, FACTS_PER_QUESTION)]]
                    if not redirect_url and hits and hits[0].get("score", 0) >= 0.70:
                        cand_link = (self.knowledge.link_for(hits[0]["ref"]) or "").strip().strip('"').strip("'")
                        if cand_link.startswith(("/", "http://", "https://", "xpath:")):
                            redirect_url = cand_link
                    # Follow-up fallback: if this is a follow-up turn ("এর প্রজেক্ট দেখাও")
                    # and the vector search didn't resolve a redirect, reuse the previous turn's redirect.
                    if not redirect_url and _is_follow_up and self.last_redirect_url:
                        redirect_url = self.last_redirect_url
                        print(f"[Pipeline] [Follow-up Redirect] Reusing previous redirect: \"{redirect_url}\"")
                    # What may be spoken instead of a sentence that fails the check: the stored answer of an
                    # exact match, or a very close vector match. Otherwise a failed check is "no answer".
                    # Vector scores are high even for unrelated text (0.88 for "does Beas sell medicines?" against a
                    # healthcare case study). A vector fact is trusted - as the brain's question wording and as the
                    # fallback - only when the top hit is a stored QUESTION in the reply language with a very high
                    # score that shares a real word with the caller's question.
                    strong_vector_match = bool(
                        not exact_mode and hits and top_kind == "question" and top_score >= GUARD_FALLBACK_MIN_SCORE
                        and shared_tokens >= 1 and not has_entity_conflict
                        and hits[0].get("lang") == lang.split("-")[0])
                    if strong_vector_match:
                        brain_question = top_matched
                    can_vector_fallback = bool(
                        not exact_mode and hits and top_score >= GUARD_FALLBACK_MIN_SCORE
                        and shared_tokens >= 1 and not has_entity_conflict
                        and hits[0].get("lang") == lang.split("-")[0])
                    fallback_fact = facts[0] if facts and (exact_mode or strong_vector_match or can_vector_fallback) else None

                    # Short wait phrase while the brain reads the prompt (from the audio cache: no delay)
                    if ENABLE_LLM_WAIT_FILLER:
                        filler_text = LLM_WAIT_FILLERS.get(_lang_bucket(lang), LLM_WAIT_FILLERS["en-IN"])
                        if filler_text:
                            chunk_idx += 1
                            line_filler = _pipeline_log("Brain", f"[Step 2a: Gemma Filler] Conversational wait phrase: \"{filler_text}\"")
                            yield {"type": "brain_step", "step": "gemma_filler", "log_lines": [line_filler]}
                            filler_event = self._speak_chunk(filler_text, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                            if filler_event.get("log_line"):
                                yield {"type": "log", "line": filler_event["log_line"]}
                            if first_audio_sec is None:
                                first_audio_sec, first_cached = round(time.time() - start_time, 3), filler_event.get("cached", False)
                            yield filler_event
                            if cancel_event and cancel_event.is_set():
                                return

                    brain_question = clean_asr_aliases(brain_question)
                    brain_start = time.time()
                    model_title = getattr(self.brain.brain, "model_id", "Gemma 3 1B")
                    line_gen_start = _pipeline_log("Brain", f"[Step 2b: Model Generation] Sending prompt to {model_title} "
                                                            f"({len(facts)} fact(s), {'exact match' if exact_mode else 'vector search'}, lang={lang})"
                                                            + (f" | question for the brain: \"{brain_question}\"" if brain_question != user_text else "") + " ...")
                    for f_idx, f_val in enumerate(facts, 1):
                        print("---------------------------------------------------------------------------------------------")
                        _pipeline_log("Brain", f"[Gemma Fact {f_idx}]: \"{f_val}\"")
                    if facts:
                        print("---------------------------------------------------------------------------------------------")
                    yield {"type": "brain_step", "step": "gemma_start", "log_lines": [line_gen_start]}

                    sentences = []
                    fell_back = False
                    guard_reason = ""
                    try:
                        history = self._history_for_brain(lang=lang, question=user_text)
                        for item in self.grounded.stream(
                            question=brain_question, facts=facts, lang=lang, history=history,
                            exact=exact_mode, fallback_fact=fallback_fact, open_mode=(BRAIN_MODE == "open"),
                            max_sentences=BRAIN_MAX_SENTENCES, max_tokens=BRAIN_MAX_TOKENS,
                            cancel_event=cancel_event,
                        ):
                            if cancel_event and cancel_event.is_set():
                                return
                            kind = item["type"]
                            if kind == "first_token":
                                line_tok = _pipeline_log("Brain", f"[Step 2c: Gemma First Token] First token received in {item['sec']:.2f}s")
                                yield {"type": "brain_step", "step": "first_token", "log_lines": [line_tok]}
                            elif kind == "guard":
                                guard_reason = item["reason"]
                                line_guard = _pipeline_log("Guard", f"[Step 2c: Answer Check] {item['reason']} -> {item['action']}")
                                yield {"type": "brain_step", "step": "answer_guard", "log_lines": [line_guard]}
                            elif kind == "sentence":
                                sentence = item["text"]
                                if not brain_first_sec:
                                    brain_first_sec = round(time.time() - brain_start, 3)
                                sentences.append(sentence)
                                if STREAM_CHUNKS:
                                    chunk_idx += 1
                                    full_response += (" " if full_response else "") + sentence
                                    origin = "Fact fallback" if item["origin"] == "fact" else "Gemma Output"
                                    line_chunk = _pipeline_log("Brain", f"[Step 2d: {origin} Chunk {chunk_idx}] \"{sentence}\"")
                                    yield {"type": "brain_step", "step": "gemma_chunk", "log_lines": [line_chunk]}
                                    event = self._speak_chunk(sentence, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                                    if first_audio_sec is None:
                                        first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                                    yield event
                            elif kind == "done":
                                no_answer = item["no_answer"]
                                fell_back = item["fell_back"]
                                guard_reason = item["reason"] or guard_reason
                        if cancel_event and cancel_event.is_set():
                            return

                        if not STREAM_CHUNKS and sentences and not no_answer:
                            combined = " ".join(sentences).strip()
                            chunk_idx += 1
                            full_response = combined
                            line_chunk = _pipeline_log("Brain", f"[Step 2d: {'Fact fallback' if fell_back else 'Gemma Output'}] \"{combined}\"")
                            yield {"type": "brain_step", "step": "gemma_chunk", "log_lines": [line_chunk]}
                            event = self._speak_chunk(combined, lang, spk, chunk_idx, cacheable=True, synthesize=synthesize)
                            if first_audio_sec is None:
                                first_audio_sec, first_cached = round(time.time() - start_time, 3), event["cached"]
                            yield event

                        llm_tokens = self.brain.brain.output_tokens()
                        brain_total_sec = round(time.time() - brain_start, 3)
                        stats = getattr(self.brain.brain, "last_stats", {}) or {}
                        line_gen_done = _pipeline_log(
                            "Brain",
                            f"[Step 2e: Gemma Model] {'Fact fallback' if fell_back else 'Generation complete'}: \"{full_response.strip()}\" | "
                            f"Prompt tokens: {stats.get('prompt_tokens', 0)} | Output tokens: {llm_tokens} | "
                            f"First token: {float(stats.get('first_token_sec', 0) or 0):.2f}s | Total: {brain_total_sec:.2f}s "
                            f"({float(stats.get('tokens_per_sec', 0) or 0):.1f} tok/s)" + (f" | check: {guard_reason}" if guard_reason else ""))
                        yield {"type": "brain_step", "step": "gemma_done", "log_lines": [line_gen_done]}
                    except Exception as e:
                        print(f"[Pipeline] Brain error: {e}")
                        yield {"type": "error", "error": f"Brain error: {e}"}
                        return

                    if fell_back:
                        answer_source = "brain_fact_fallback"
                    if not sentences or not full_response.strip():
                        no_answer = True
                    else:
                        if upsell_pitch:
                            chunk_idx += 1
                            full_response = (full_response.strip() + " " + upsell_pitch).strip()
                            event = self._speak_chunk(upsell_pitch, lang, spk, chunk_idx, cacheable=True,
                                                      synthesize=synthesize, prosody_intent="upsell")
                            yield event
                        if not exact_mode and not fell_back and not _is_follow_up and hits and len(facts) > 1 and full_response.strip():
                            overlaps = [
                                (self._shared_content_tokens(full_response, f, substantive_only=True), -i, i)
                                for i, f in enumerate(facts[:len(hits)])
                            ]
                            best_overlap, _, best_idx = max(overlaps)
                            first_overlap = overlaps[0][0]
                            if best_idx > 0 and best_overlap > first_overlap:
                                matched_link = (self.knowledge.link_for(hits[best_idx]["ref"]) or "").strip().strip('"').strip("'")
                                if matched_link.startswith(("/", "http://", "https://", "xpath:")) and hits[best_idx].get("score", 0) >= 0.70:
                                    redirect_url = matched_link
                                else:
                                    redirect_url = ""
                        if redirect_url:
                            yield {"type": "redirect", "redirect": redirect_url}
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
                    if cancel_event and cancel_event.is_set():
                        return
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

        if cancel_event and cancel_event.is_set():
            return

        full_response = full_response.strip()

        # Conversation memory (bounded)
        self.conversation_history.append({"role": "user", "content": user_text, "lang": lang})
        self.conversation_history.append({"role": "assistant", "content": full_response, "lang": lang})
        self.conversation_history = self.conversation_history[-6:]
        # Remember this turn's redirect so follow-up questions can reuse it
        if redirect_url and answer_source not in ("declined", "retry", "forward", "disconnect", "ended"):
            self.last_redirect_url = redirect_url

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
        print()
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
            "redirect": redirect_url if not no_answer else "",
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
