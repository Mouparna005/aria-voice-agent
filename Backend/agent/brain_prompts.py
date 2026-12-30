"""
The brain's prompts: ONE place for the wording the model sees.

Used by BOTH
    agent/realtime_pipeline.py   (live answers)
    generate_training_data.py    (fine-tuning data)
so the fine-tuned model sees exactly the prompt it was trained on. Change the wording here only,
then regenerate the training data and retrain.

Message layout (Gemma 3 chat format, built in agent/brain_gguf.py):
    <start_of_turn>user
    {SYSTEM_PROMPT}

    {previous question, only for follow-up questions}<end_of_turn>
    <start_of_turn>model
    {previous answer}<end_of_turn>
    <start_of_turn>user
    তথ্য:
    1. ...
    2. ...

    প্রশ্ন: ...
    উত্তর:<end_of_turn>
    <start_of_turn>model
"""
import os
import re
import unicodedata
from typing import List, Optional

LANGS = ("bn-IN", "hi-IN", "en-IN")

# Short on purpose: a 1B model follows 3 clear rules better than 10, and every extra token costs time.
SYSTEM_PROMPTS = {
    "bn-IN": (
        "তুমি আরিয়া, বিয়াস কনসালটেন্সির ভয়েস সহকারী। শুধু নিচের তথ্য থেকে প্রশ্নের সরাসরি উত্তর দাও, "
        "শুদ্ধ বাংলায়, ১ বা ২টি ছোট বাক্যে। ব্যক্তি, কোম্পানি, প্রজেক্ট ও প্রযুক্তির নাম এবং সংখ্যা তথ্যে "
        "যেমন লেখা আছে হুবহু সেভাবেই বলো। তথ্যে উত্তর না থাকলে শুধু বলো: "
        "দুঃখিত, এই বিষয়ে আমার কাছে সঠিক তথ্য নেই।"
    ),
    "hi-IN": (
        "आप आरिया हैं, ब्यास कंसल्टेंसी की वॉइस सहायक। केवल नीचे दी गई जानकारी से प्रश्न का सीधा उत्तर दें, "
        "शुद्ध हिंदी में, एक या दो छोटे वाक्यों में। व्यक्ति, कंपनी, प्रोजेक्ट और तकनीक के नाम और संख्याएँ "
        "जानकारी में जैसी लिखी हैं, बिल्कुल वैसी ही बोलें। अगर जानकारी में उत्तर नहीं है, तो केवल कहें: "
        "क्षमा करें, इस विषय पर मेरे पास सही जानकारी नहीं है।"
    ),
    "en-IN": (
        "You are Aria, the voice assistant of Beas Consultancy and Services. Answer the question directly, "
        "using only the facts below, in English, in one or two short sentences. Say the names of people, "
        "companies, projects and technologies, and all numbers, exactly as written in the facts. If the facts "
        "do not contain the answer, say only: Sorry, I do not have accurate information on this topic."
    ),
}

# AGENT_BRAIN_MODE=open: may also answer from its own knowledge (not recommended, can be wrong).
OPEN_SYSTEM_PROMPTS = {
    "bn-IN": (
        "তুমি আরিয়া, বিয়াস কনসালটেন্সির ভয়েস সহকারী। শুদ্ধ বাংলায় ১ বা ২টি ছোট বাক্যে উত্তর দাও। "
        "নিচের তথ্যে উত্তর থাকলে সেটাই হুবহু নাম ও সংখ্যা সহ ব্যবহার করো, না থাকলে নিজের জ্ঞান থেকে বলো। "
        "নিশ্চিত না হলে শুধু বলো: দুঃখিত, এই বিষয়ে আমার কাছে সঠিক তথ্য নেই।"
    ),
    "hi-IN": (
        "आप आरिया हैं, ब्यास कंसल्टेंसी की वॉइस सहायक। शुद्ध हिंदी में एक या दो छोटे वाक्यों में उत्तर दें। "
        "नीचे दी गई जानकारी में उत्तर हो तो नाम और संख्याओं सहित उसी का उपयोग करें, न हो तो अपने ज्ञान से बताएँ। "
        "निश्चित न हों तो केवल कहें: क्षमा करें, इस विषय पर मेरे पास सही जानकारी नहीं है।"
    ),
    "en-IN": (
        "You are Aria, the voice assistant of Beas Consultancy and Services. Answer in English in one or two "
        "short sentences. If the facts below contain the answer, use them with names and numbers exactly as "
        "written; otherwise answer from your own knowledge. If you are not sure, say only: "
        "Sorry, I do not have accurate information on this topic."
    ),
}

# The one refusal sentence per language (training targets use exactly this sentence).
REFUSALS = {
    "bn-IN": "দুঃখিত, এই বিষয়ে আমার কাছে সঠিক তথ্য নেই।",
    "hi-IN": "क्षमा करें, इस विषय पर मेरे पास सही जानकारी नहीं है।",
    "en-IN": "Sorry, I do not have accurate information on this topic.",
}

# Phrases that mean "I don't know" (the refusal above, plus what a model may say instead).
NO_ANSWER_MARKERS = {
    "bn-IN": ["জানি না", "জানা নেই", "বোঝা গেল না", "স্পষ্ট নয়", "পরিষ্কার নয়", "উত্তর নেই", "কাছে নেই",
              "তথ্য নেই", "বলতে পারছি না", "বলতে পারব না"],
    "hi-IN": ["नहीं पता", "पता नहीं", "नहीं जानता", "नहीं जानती", "समझ नहीं", "समझ में नहीं", "स्पष्ट नहीं",
              "जानकारी नहीं", "उत्तर नहीं है", "नहीं बता सकत"],
    "en-IN": ["don't know", "do not know", "don't understand", "do not understand", "didn't understand",
              "not sure what you", "not clear", "unclear", "i don't have", "i do not have",
              "can't answer", "cannot answer", "unable to answer", "no information"],
}

FACTS_HEADER = {"bn-IN": "তথ্য", "hi-IN": "जानकारी", "en-IN": "Facts"}
QUESTION_HEADER = {"bn-IN": "প্রশ্ন", "hi-IN": "प्रश्न", "en-IN": "Question"}
ANSWER_HEADER = {"bn-IN": "উত্তর", "hi-IN": "उत्तर", "en-IN": "Answer"}

# Longest fact text given to the brain (characters). Long case studies are cut at a sentence end.
FACT_MAX_CHARS = int(os.getenv("AGENT_FACT_MAX_CHARS", "600"))

# Website-navigation phrases, not information ("আরও বিস্তারিত জানতে ব্রাউজ করুন।"). Only the PHRASE is
# removed: "browse" alone also appears in real facts ("customers could browse ornaments",
# "cross-browser compatibility"), and one fact has "...Oracle Cloud.Please browse for more details".
_NAV_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"(?:please\s+)?browse\s+(?:for|to\s+know)\s+more(?:\s+details)?\s*[.।]?",
    r"(?:আরও|অধিক)\s+বিস্তারিত\s+জানতে\s+ব্রাউজ\s+করুন\s*[।.]?",
    r"(?:अधिक|ज़्यादा|ज्यादा)\s+जानकारी\s+के\s+लिए\s+ब्राउज़?\s+करें\s*[।.]?",
    r"(?:please\s+)?visit\s+our\s+website[^.।?!]*[.।]?",
    r"click\s+here[^.।?!]*[.।]?",
)]



def norm_lang(lang: Optional[str]) -> str:
    lang = (lang or "").strip()
    if lang in LANGS:
        return lang
    short = lang.split("-")[0].lower()
    return {"bn": "bn-IN", "hi": "hi-IN", "en": "en-IN"}.get(short, "en-IN")


_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "sr", "jr", "no", "vs", "etc", "prof", "pvt", "ltd", "co", "inc", "e.g", "i.e"}


def _is_indic_or_capital(ch: str) -> bool:
    return bool(ch) and (ch.isupper() or "ঀ" <= ch <= "৿" or "ऀ" <= ch <= "ॿ" or ch in "\"'(")


def split_sentences(text: str) -> List[str]:
    """Sentences, split at । ? ! and at a "." that really ends a sentence (not "E.N. 34", "Dr. Roy", "2.5")."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()
    if not text:
        return []
    out, start = [], 0
    for m in re.finditer(r"[।?!]+|\.(?=\s)", text):
        end = m.end()
        if m.group() == ".":
            before = text[start:m.start()].split()
            word = before[-1].lower().strip("\"'(") if before else ""
            nxt = text[end:].lstrip()[:1]
            if (not word or word in _ABBREVIATIONS or ("." in word and len(word) <= 4)
                    or (len(word) == 1 and word.isalpha()) or not _is_indic_or_capital(nxt)):
                continue
        segment = text[start:end].strip()
        if segment:
            out.append(segment)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def strip_quotes(text: str) -> str:
    """
    Removes quotation marks around names ('বিয়াস কনসালটেন্সি অ্যান্ড সার্ভিসেস প্রাইভেট লিমিটেড'-এর):
    they split the name into odd tokens and the model then dropped or changed it.
    An apostrophe INSIDE a word stays ("Beas's", "don't").
    """
    text = re.sub(r'[“”"]', "", text or "")
    text = re.sub(r"(?<!\w)['‘’]|['‘’](?!\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def informative_sentences(text: str) -> List[str]:
    """Sentences of a fact without quotation marks and without website-navigation lines."""
    text = strip_quotes(text)
    for pattern in _NAV_PATTERNS:
        text = pattern.sub(" ", text)
    return [s for s in split_sentences(text) if any(ch.isalnum() for ch in s)]


def clip_fact(text: str, max_chars: int = FACT_MAX_CHARS) -> str:
    """The fact, without navigation lines, cut after the last whole sentence that fits in max_chars."""
    sentences = informative_sentences(text)
    out = ""
    for s in sentences:
        candidate = (out + " " + s).strip()
        if out and len(candidate) > max_chars:
            break
        out = candidate
    return out or (text or "").strip()[:max_chars]


# Longest spoken answer (characters): about 2 short sentences, so the brain finishes in time.
ANSWER_MAX_CHARS = int(os.getenv("AGENT_ANSWER_MAX_CHARS", "240"))


def answer_sentences(text: str, max_sentences: int = 2, max_chars: int = ANSWER_MAX_CHARS) -> List[str]:
    """
    The answer the brain is trained to give and the guard falls back to: the fact's first informative
    sentences, at most max_sentences and max_chars (the first sentence is always kept).
    """
    out: List[str] = []
    for s in informative_sentences(text):
        limit = max_chars
        if len(out) == 1 and len(out[0]) <= 100:
            limit = int(max_chars * 1.5)      # "Yes, Beas has done this." alone says too little: keep the details
        if out and (len(out) >= max_sentences > 0 or len(" ".join(out + [s])) > limit):
            break
        out.append(s)
    return out


def trim_answer(text: str, max_sentences: int = 2, max_chars: int = ANSWER_MAX_CHARS) -> str:
    return " ".join(answer_sentences(text, max_sentences, max_chars)).strip()


def build_user_message(facts: List[str], question: str, lang: str) -> str:
    lang = norm_lang(lang)
    lines = [f"{FACTS_HEADER[lang]}:"]
    for n, fact in enumerate(facts, 1):
        lines.append(f"{n}. {fact.strip()}")
    return "\n".join(lines) + f"\n\n{QUESTION_HEADER[lang]}: {question.strip()}\n{ANSWER_HEADER[lang]}:"


def system_prompt(lang: str, open_mode: bool = False) -> str:
    return (OPEN_SYSTEM_PROMPTS if open_mode else SYSTEM_PROMPTS)[norm_lang(lang)]


def is_refusal(text: str, lang: str) -> bool:
    t = unicodedata.normalize("NFC", text or "").lower().replace("’", "'")
    return any(m in t for m in NO_ANSWER_MARKERS[norm_lang(lang)])


# Words that point back to the previous answer: only then the brain sees the previous exchange.
_FOLLOW_UP_WORDS = {
    "en-IN": {"it", "its", "it's", "that", "those", "these", "they", "them", "their",
              "he", "his", "she", "her", "same", "else", "another"},
    "bn-IN": {"ওটা", "ওটার", "ওটি", "ওটির", "এটা", "এটার", "এটি", "এটির", "সেটা", "সেটার", "সেটি", "সেটির",
              "তাদের", "ওদের", "ওই", "সেই", "তিনি", "তাঁর", "উনি", "ওনার", "আরও", "আরো"},
    "hi-IN": {"वो", "वह", "वे", "उसका", "उसकी", "उसके", "उस", "इसका", "इसकी", "इसके", "उन्होंने",
              "उनका", "उनकी", "उनके", "इसमें", "उसमें", "दूसरा", "दूसरी", "बाकी"},
}


def is_follow_up(question: str, lang: str) -> bool:
    words = [w.strip(".,!?;:\"'()[]-।") for w in unicodedata.normalize("NFC", question or "").lower().split()]
    vocab = {unicodedata.normalize("NFC", w) for w in _FOLLOW_UP_WORDS[norm_lang(lang)]}
    return any(w in vocab for w in words if w)


def build_query_expansion_prompt(question: str) -> str:
    """Builds a compact prompt asking Gemma for 3-6 English search keywords/synonyms."""
    q = (question or "").strip()
    return (
        "Convert this user question into 3 to 6 English search keywords (include synonyms/domain terms).\n"
        f"Question: {q}\n"
        "Keywords:"
    )
