import os
import re
import csv
import math
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Dataset files, tried in this order (first one that exists is used).
DATASET_CANDIDATES = ["agent_dataset_bn.csv", "FAQ & URL.csv"]

# Question columns per language. A cell may hold several phrasings separated by "|".
QUESTION_COLUMNS = {"en": "question", "bn": "question_bn", "hi": "question_hi"}
ANSWER_COLUMNS = {"en": "answer", "bn": "answer_bn", "hi": "answer_hi"}

# A match is accepted only if BOTH hold (weights are word-importance weights):
MIN_QUERY_COVERAGE = float(os.getenv("AGENT_MIN_QUERY_COVERAGE", "0.58"))    # share of the user's words found in the stored question
MIN_VARIANT_COVERAGE = float(os.getenv("AGENT_MIN_VARIANT_COVERAGE", "0.58"))  # share of the stored question's words the user said
ACCEPT_SCORE = 0.80  # accepted matches score 0.80-1.00; rejected ones are capped below this

# Polite lead-ins that carry no meaning for matching.
LEAD_INS = [
    "তুমি কি জানো", "তুমি কী জানো", "আপনি কি জানেন", "আপনি কী জানেন",
    "আমাকে বলো", "আমাকে বলুন", "বলো তো", "বলুন তো", "বলতে পারো", "বলতে পারেন",
    "can you tell me something about", "could you tell me something about",
    "tell me something about", "can you tell me about", "could you tell me about",
    "tell me about", "tell us about", "tell us something about",
    "do you know", "can you tell me", "could you tell me", "please tell me", "tell me",
    "क्या आप जानते हैं", "क्या तुम जानते हो", "मुझे बताओ", "मुझे बताइए",
]

# Different spellings / words that mean the same thing for matching purposes.
WORD_MAP = {
    # Bengali "how many"
    "কটি": "কত", "কটা": "কত", "কয়টি": "কত", "কয়টা": "কত", "কতগুলো": "কত",
    "কতগুলি": "কত", "কতটি": "কত", "কতটা": "কত", "কয়টি": "কত",
    # Bengali "which" / "what"
    "কোনটি": "কোন", "কোনটা": "কোন", "কি": "কী",
    # Common synonyms
    "ক্যাপ্টেন": "অধিনায়ক", "বানিয়েছিলেন": "তৈরি", "বানিয়েছেন": "তৈরি", "বানান": "তৈরি",
    "বানিয়েছে": "তৈরি", "বানিয়েছিল": "তৈরি",
    "बनाया": "किया", "बनाई": "किया", "बनाए": "किया",
    "নির্মাণ": "তৈরি", "টাকা": "মুদ্রা", "টাকার": "মুদ্রা", "ডিজাইন": "নকশা",
    "লিখেছিলেন": "লিখেছেন", "লিখেছে": "লিখেছেন", "লিখেছিল": "লিখেছেন", "রচনা": "লিখেছেন",
    "colors": "colours", "color": "colour", "rupee": "currency", "money": "currency",
    "get": "gain", "got": "gain", "indian": "india", "biggest": "largest", "tallest": "highest", "made": "built",
    # Company name ASR homophones & spelling normalization (Beas is often transcribed as base/bias/bess)
    "base": "beas", "bias": "beas", "bess": "beas", "bees": "beas", "baes": "beas", "beaz": "beas","pest":"beas","BS":"beas",
    "বিয়াস": "বিয়াস", "বিয়াসের": "বিয়াসের", "বিিয়াস": "বিয়াস", "বয়াজ": "বিয়াস", "বয়াজের": "বিয়াসের", "বিয়াজ": "বিয়াস", "বিয়াজের": "বিয়াসের",
    "ब्याज़": "ब्यास",
    # Manufacturing Hindi spelling variations
    "मैनुफैक्चरिंग": "मैन्युफैक्चरिंग", "मैनूफैक्चरिंग": "मैन्युफैक्चरिंग",
    "मैन्युफ़ैक्चरिंग": "मैन्युफैक्चरिंग", "मैनुफ़ैक्चरिंग": "मैन्युफैक्चरिंग",
    "स्ट्रेटी": "स्टडी",
    # Case study & Banking Hindi ASR phonetic mappings
    "स्टोरी": "स्टडी", "रिलटेड": "रिलेटेड", "बैंक": "बैंकिंग",
    # AI acronym variations
    "aiml": "ai", "genai": "ai", "llm": "ai", "llms": "ai", "ml": "ai",
    # C# / C Sharp variations
    "c#": "csharp", "csharp": "csharp", "sarp": "sharp", "सीशार्प": "csharp", "সিশার্প": "csharp",
    "সি সার্ফ": "csharp", "শি শারক": "csharp", "সি শার্ক": "csharp", "সি সার্প": "csharp", "শি শার্প": "csharp",
    # Vision & Mission homophones
    "ভীষণ": "ভিশন", "বিশন": "ভিশন", "ভিসন": "ভিশন",
    # Bengali phonetic loanwords & ASR typo mappings
    "বিিয়াস": "বিয়াস", "বিিয়াসের": "বিয়াসের", "কিী": "কী",
    "ফাইন্যানস": "ফাইন্যান্স", "ইন্স্যোরেন্স": "ইন্স্যুরেন্স", "ইন্সুরেন্স": "ইন্স্যুরেন্স",
    "বনিয়েছে": "তৈরি", "বনিয়েছে": "তৈরি", "প্রোজেক্ট": "প্রজেক্ট", "প্রোজেক্টস": "প্রজেক্ট",
    "থাকবেেশ": "থাকবে", "থাকবেশ": "থাকবে",
    "এন্টারটইেনমেন্ট": "এন্টারটেইনমেন্ট", "এন্টারটেনমেন্ট": "এন্টারটেইনমেন্ট",
    "ইন্টারটেনমেন্ট": "এন্টারটেইনমেন্ট", "ইন্টারটেইনমেন্ট": "এন্টারটেইনমেন্ট",
    "ব্যাংক": "ব্যাংকিং", "ব্যাংকের": "ব্যাংকিং", "রিলেটেড": "সম্পর্কিত",
    "casestudy": "case", "casestudies": "case",
}

# Words that add nothing to the meaning of a question.
FILLER_WORDS = {
    # Bengali
    "নাম", "মোট", "আছে", "হয়", "হল", "হলো", "হয়েছিল", "ছিল", "ছিলেন", "করেছিলেন", "করেছেন",
    "ও", "এবং", "আর", "তো", "একটি", "একটা", "টি", "টা", "দয়া", "করে", "বলো", "বলুন", "আচ্ছা", "এর", "জন্য",
    "থাকবে", "থাকে", "থাকবেন", "নিয়ে", "নিয়ে", "সাথে", "সঙ্গে",
    "তুমি", "তোমার", "তোমাকে", "তোমাদের", "আপনি", "আপনার", "আপনাকে", "আপনাদের", "আমি", "আমাকে", "আমার", "আমরা", "আমাদের",
    # English
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to", "and", "does",
    "do", "did", "it", "its", "there", "have", "has", "name", "please", "total", "for", "as", "by", "me", "i",
    "about", "something", "you", "your", "yours", "yourself", "we", "our", "ours", "us", "they", "them", "their",
    "he", "him", "his", "she", "her", "with",
    # Hindi
    "का", "की", "के", "है", "हैं", "था", "थी", "थे", "में", "और", "नाम", "लिए", "ने", "से", "को", "सा", "सी",
    "तुम्हारे", "तुम्हारा", "तुम्हारी", "आपके", "आपका", "आपकी", "हमारे", "हमारा", "हमारी", "मेरे", "मेरा", "मेरी",
    "पास", "कोई", "किसी", "कुछ", "रिलेटेड", "सम्बंधित", "संबंधित", "जुड़ा", "जुड़े", "जुड़ी", "बारे", "साथ",
    "आप", "तुम", "तुम्हें", "मुझे", "मुझको", "सकती", "सकते", "सकता", "हो", "दिखा", "दिखाओ", "बता", "बताओ", "दीजिए", "दीजिये", "कीजिए", "कीजिये",
}

# Question words count, but less than content words.
QUESTION_WORDS = {
    "কী", "কে", "কাকে", "কার", "কোথায়", "কবে", "কোন", "কত", "কেন", "কীভাবে", "কখন",
    "what", "who", "whom", "whose", "where", "when", "which", "how", "why", "many", "much",
    "क्या", "कौन", "कहाँ", "कब", "कितने", "कितनी", "क्यों", "कैसे",
}
QUESTION_WORD_WEIGHT = 0.25
# Grammatical endings that do not change which word it is.
WORD_ENDINGS = {
    "", "র", "ের", "য়ের", "ে", "তে", "য়", "কে", "টি", "টা", "রা", "দের", "গুলো", "গুলি", "ই", "ও", "তা", "েই", "য়ে",
    "s", "es", "n", "ns",
}
DIGIT_MAP = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")
# Content words never count for less than this share of the top weight, unless they are
# in more than COMMON_WORD_SHARE of all records (e.g. "ভারত", "india").
WEIGHT_FLOOR = 0.6
COMMON_WORD_SHARE = 0.30


def _nfc(value):
    return unicodedata.normalize("NFC", value)


# The same Bengali letter can be typed two ways; store every constant in one form.
LEAD_INS = [_nfc(x) for x in LEAD_INS]
WORD_MAP = {_nfc(k): _nfc(v) for k, v in WORD_MAP.items()}
FILLER_WORDS = {_nfc(x) for x in FILLER_WORDS}
QUESTION_WORDS = {_nfc(x) for x in QUESTION_WORDS}
WORD_ENDINGS = {_nfc(x) for x in WORD_ENDINGS}


def normalize_text(text: str) -> str:
    """Lower-cases, unifies spellings and strips punctuation and polite lead-ins."""
    t = _nfc(text or "").lower().strip().translate(DIGIT_MAP)
    t = t.replace("ভারতবর্ষ", "ভারত")
    t = re.sub(r"[’']s\b", " is", t)  # what's -> what is
    # Normalize spaced acronyms and common ASR speech variants
    t = t.replace("के एम सी", "केएमसी").replace("কে এম সি", "কেএমসি").replace("k m c", "kmc")
    t = t.replace("एन टी पी सी", "एनटीपीसी").replace("एनटी पीसी", "एनटीपीसी")
    t = t.replace("এন টি পি সি", "এনটিপিসি").replace("এনটি পিসি", "এনটিপিসি")
    t = t.replace("n t p c", "ntpc")
    t = re.sub(r"\b(ए\s*आई\s*एम\s*एल|ए\s*एम\s*एल|एआई\s*एमएल|ai\s*ml|aiml)\b", "aiml", t)
    t = re.sub(r"\b(এ\s*আই\s*এম\s*এল|এ\s*এম\s*এল|এআই\s*এমএল)\b", "aiml", t)
    t = re.sub(r"\b(ए\s*आई|এ\s*আই)\b", "ai", t)
    t = re.sub(r"\b(एम\s*एल|এম\s*এল)\b", "ml", t)
    # Normalize C# / C sharp / C sarp
    t = re.sub(r"\b(c\s*sarp|c\s*sharp|csharp|c#|see\s*sharp)\b", "csharp", t)
    t = re.sub(r"\b(सी\s*शार्प|सी\s*सार्प|सीशार्प)\b", "csharp", t)
    t = re.sub(r"\b(সি\s*শার্প|সি\s*সার্প|সিশার্প|সি\s*সার্ফ|শি\s*শারক|শি\s*শার্প|সি\s*শার্ক)\b", "csharp", t)
    t = t.replace("प्यास", "ब्यास").replace("ब्यास में", "ब्यास ने").replace("পিয়সে", "বিয়াসের")
    # Normalize common ASR mishearings of Beas
    t = re.sub(r"\b(বিয়াস|বিিয়াস)\s+এের\b", "বিয়াসের", t)
    t = re.sub(r"\b(ब\s*एस|बी\s*एस|बि\s*एस|बिएस|बीयस|बियस|बियास)\b", "ब्यास", t)
    # "बेस" / "बीस" (how the ear hears "Beas" in Hindi) only as a word of its own: "बेसिक" stays "बेसिक"
    t = re.sub(r"(?<!\S)(बेस|बीस|बेअस)(?!\S)", "ब्यास", t)
    t = re.sub(r"\b(ব\s*এস|বি\s*এস|বি\s*এ\s*এস|বিিয়াস|পয়াস|বিয়স|বেস|বয়াজ|বিয়াজ)\b", "বিয়াস", t)
    t = re.sub(r"(^|\s)বেশ(?=\s+(কি|কী|কোন|কোনও|কাজ|করেছে|করছে|হজ))", r"\1বিয়াস", t)
    t = re.sub(r"(জন্য|কারণে)\s+বেশ\b", r"\1 বিয়াস", t)
    t = re.sub(r"\b(biaz|byas)\b", "beas", t)
    # Normalize Vision homophones in Bengali
    t = re.sub(r"\b(ভীষণ|বিশন|ভিসন)\b", "ভিশন", t)
    # Normalize Hindi/Bengali question pronouns and cross-bleed
    t = re.sub(r"\bকিী\b", "কী", t)
    t = re.sub(r'(^|\s)तुमार($|\s)', r'\1तुम्हारा\2', t)
    t = re.sub(r'(^|\s)তুমার($|\s)', r'\1তোমার\2', t)
    t = re.sub(r'नाम\s+कि($|\s)', r'नाम क्या\1', t)
    t = re.sub(r'নাম\s+কি($|\s)', r'নাম কী\1', t)
    for phrase in LEAD_INS:
        t = t.replace(phrase, " ")
    t = re.sub(r"[?।!,.;:\"'“”‘’()\[\]|\-–—]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


ENTITY_GROUPS = [
    {"kmc", "केएमसी", "কেএমসি"},
    {"ntpc", "एनटीपीसी", "এনটিপিসি"},
    {"bhel", "बीएचईएल", "বিএইচইএল", "ভেইল"},
    {"bhutan", "ভুটান", "भूटान", "rcsc"},
    {"federal", "फ़ेडरल", "ফেডারেল"},
    {"oriental", "ओरिएंटल", "ওরিয়েন্টাল", "oicl"},
    {"aris", "eris", "एरिस", "অ্যারিস"},
    {"hhec", "एचएचईसी", "এইচএইচইসি"},
    {"mjunction", "एमजंक्शन", "এমজাংশন", "এমজংশন"},
    {"cesc", "सीईएससी", "সিইএসসি"},
    {"bidhannagar", "bmc", "विधाननगर", "বিধাননগর"},
    {"malawi", "मलावी", "মালাউই"},
    {"231"},
    {"tata", "टाटा", "টাটা"},
    {"vaiq", "va-iq", "वी ए आई क्यू", "ভিএআইকিউ"},
    # Industry verticals (prevents cross-industry false matches)
    {"banking", "bank", "finance", "financial", "bfsi", "बैंकिंग", "बैंक", "फाइनेंस", "ফাইন্যান্স", "ব্যাংক", "ব্যাংকিং"},
    {"healthcare", "health", "wellness", "hospital", "हेल्थकेयर", "स्वास्थ्य", "वेलनेस", "अस्पताल", "হেলথকেয়ার", "স্বাস্থ্য", "ওয়েলনেস", "হাসপাতাল"},
    {"manufacturing", "production", "factory", "मैन्युफैक्चरिंग", "विनिर्माण", "उत्पादन", "ম্যানুফ্যাকচারিং", "উৎপাদন"},
    {"insurance", "বীমা", "বিমা", "ইন্স্যুরেন্স", "बीमा", "इन्श्योरेंस"},
    {"ecommerce", "ebusiness", "ईबिज़नेस", "ইবিজনেস", "ইকমার্স"},
    {"iot", "আইওটি", "आईओटी", "স্মার্ট যন্ত্র", "smart device", "internet of things"},
    {"media", "entertainment", "মিডিয়া", "এন্টারটেইনমেন্ট", "বিনোদন", "মিডিয়া এন্টারটেইনমেন্ট", "মিডিয়া এন্টারটইেনমেন্ট", "मीडिया", "मनोरंजन", "एंटरटेनमेंट"},
    {"travel", "aviation", "airline", "ভ্রমণ", "বিমান", "ট্রাভেল", "एविएशन", "ट्रैवल"},
    {"hr", "এইচআর", "এইচ আর", "human resource", "recruitment", "एचआर", "एच आर"},
    {"ai", "aiml", "ml", "एआई", "एमएल", "मशीन लर्निंग", "এআই", "মেশিন লার্নিং", "artificial intelligence", "machine learning"},
]


def get_entity_group(tokens: List[str]) -> int:
    s = set(tokens)
    for i, grp in enumerate(ENTITY_GROUPS):
        if any(g in s or any(g in t for t in s) for g in grp):
            return i
    return -1


def entities_conflict(tokens_a: List[str], tokens_b: List[str]) -> bool:
    g_a = get_entity_group(tokens_a)
    g_b = get_entity_group(tokens_b)
    return g_a >= 0 and g_b >= 0 and g_a != g_b


def tokenize(text: str) -> List[str]:
    tokens = []
    for word in normalize_text(text).split():
        word = WORD_MAP.get(word, word)
        if word and word not in FILLER_WORDS:
            tokens.append(word)
    return tokens


def same_word(a: str, b: str) -> bool:
    """True if two words differ only by a grammatical ending (রাজধানী / রাজধানীর, state / states)."""
    if a == b:
        return True
    if a in QUESTION_WORDS or b in QUESTION_WORDS:
        return False
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    if common < 3:
        return False
    return a[common:] in WORD_ENDINGS and b[common:] in WORD_ENDINGS


class MultilingualRetriever:
    """
    Word-based question matcher over the Q&A dataset (no neural model, runs in ~1 ms).

    A stored answer is returned only when the user's question and a stored question
    are about the same thing: nearly every meaningful word the user said must appear
    in the stored question, and the user must have said at least half of the stored
    question's meaningful words. Rare words (ক্রিকেট, রাজধানী) count more than common
    ones (ভারতের). Anything else is rejected, so the agent never speaks an answer to a
    different question.
    """

    def __init__(self, csv_path: Optional[str] = None, model_name: Optional[str] = None):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.csv_path = self._resolve_csv(csv_path)
        self.records: List[Dict[str, str]] = []
        self.variants: List[Dict[str, Any]] = []   # {tokens, text, lang, record}
        self.idf: Dict[str, float] = {}
        self.max_idf = 1.0
        self._weight_cache: Dict[str, float] = {}
        self.is_initialized = False

    # ------------------------------------------------------------------ loading
    def _resolve_csv(self, csv_path: Optional[str]) -> Path:
        if csv_path:
            return Path(csv_path)
        env_path = os.getenv("AGENT_DATASET_PATH")
        if env_path:
            return Path(env_path)
        for name in DATASET_CANDIDATES:
            candidate = self.base_dir / name
            if candidate.exists():
                return candidate
        return self.base_dir / DATASET_CANDIDATES[0]

    def _load_records(self) -> List[Dict[str, str]]:
        records: List[Dict[str, str]] = []
        seen = set()
        with open(self.csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = [h.strip() for h in (reader.fieldnames or [])]
            last_col = fieldnames[-1] if fieldnames else "answer"
            for row in reader:
                # Unquoted commas spill extra cells into the None key: glue them back.
                overflow = row.pop(None, None)
                clean = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k}
                if overflow:
                    clean[last_col] = ", ".join([clean.get(last_col, "")] + [c.strip() for c in overflow])
                if not clean.get("question") or not clean.get("answer"):
                    continue
                key = normalize_text(clean["question"])
                if key in seen:
                    continue  # duplicate row
                seen.add(key)
                records.append(clean)
        return records

    def initialize(self):
        if self.is_initialized:
            return
        if not self.csv_path.exists():
            print(f"[Retriever] Warning: dataset not found at {self.csv_path}")
            return

        self.records = self._load_records()
        self.variants = []
        for idx, rec in enumerate(self.records):
            for lang, column in QUESTION_COLUMNS.items():
                for phrasing in (rec.get(column) or "").split("|"):
                    tokens = tokenize(phrasing)
                    if tokens:
                        # The entity group (KMC, NTPC, banking ...) is worked out once here, not on every
                        # search: that was ~0.4 s of every turn.
                        self.variants.append({"tokens": tokens, "text": phrasing.strip(), "lang": lang, "record": idx,
                                              "group": get_entity_group(tokens)})

        # Word importance: words used by few records matter more.
        word_records: Dict[str, set] = {}
        for v in self.variants:
            for tok in set(v["tokens"]):
                word_records.setdefault(tok, set()).add(v["record"])
        n = max(len(self.records), 1)
        self.max_idf = math.log(1 + n)
        self.idf = {}
        self._weight_cache = {}
        for w, recs in word_records.items():
            weight = math.log(1 + n / len(recs))
            if len(recs) / n <= COMMON_WORD_SHARE:
                weight = max(weight, WEIGHT_FLOOR * self.max_idf)
            self.idf[w] = weight

        langs = sorted({v["lang"] for v in self.variants})
        self.is_initialized = True
        print(f"[Retriever] Ready: {self.csv_path.name} | {len(self.records)} records | "
              f"{len(self.variants)} question phrasings | languages: {langs}")
        if "bn" not in langs:
            print("[Retriever] Warning: no 'question_bn' column found. Bengali questions cannot be matched.")

    # ---------------------------------------------------------------- searching
    def _weight(self, token: str) -> float:
        cached = self._weight_cache.get(token)
        if cached is not None:
            return cached
        w = self.idf.get(token)
        if w is None:
            # Unknown to the dataset: maybe an inflected form of a known word, else a new (important) word.
            known = [self.idf[k] for k in self.idf if same_word(token, k)]
            w = max(known) if known else self.max_idf
        w *= QUESTION_WORD_WEIGHT if token in QUESTION_WORDS else 1.0
        if len(self._weight_cache) < 20000:
            self._weight_cache[token] = w
        return w

    def _coverage(self, tokens: List[str], other: List[str]) -> float:
        total = sum(self._weight(t) for t in tokens)
        if total <= 0:
            return 0.0
        found = sum(self._weight(t) for t in tokens if any(same_word(t, o) for o in other))
        return found / total

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Best match with details, or None if the dataset is unavailable / the query is empty:
        {record, score, accepted, matched_text, matched_lang, runner_up_score,
         query_coverage, variant_coverage}
        score >= 0.80 means accepted.
        """
        if not self.is_initialized:
            self.initialize()
        if not self.is_initialized or not self.variants:
            return None

        q_tokens = tokenize(query)
        if not q_tokens:
            return None

        best_per_record: Dict[int, Dict[str, Any]] = {}
        q_group = get_entity_group(q_tokens)
        for v in self.variants:
            if q_group >= 0 and v["group"] >= 0 and q_group != v["group"]:
                continue                      # same rule as entities_conflict(), precomputed
            q_cov = self._coverage(q_tokens, v["tokens"])
            if q_cov == 0:
                continue
            v_cov = self._coverage(v["tokens"], q_tokens)
            f_score = 2 * q_cov * v_cov / (q_cov + v_cov) if (q_cov + v_cov) else 0.0
            accepted = q_cov >= MIN_QUERY_COVERAGE and v_cov >= MIN_VARIANT_COVERAGE
            score = ACCEPT_SCORE + (1 - ACCEPT_SCORE) * f_score if accepted else min(f_score, 1.0) * (ACCEPT_SCORE - 0.01)
            cand = {"record": v["record"], "score": score, "accepted": accepted, "matched_text": v["text"],
                    "matched_lang": v["lang"], "query_coverage": round(q_cov, 2), "variant_coverage": round(v_cov, 2)}
            prev = best_per_record.get(v["record"])
            if prev is None or cand["score"] > prev["score"]:
                best_per_record[v["record"]] = cand

        if not best_per_record:
            return None
        ranked = sorted(best_per_record.values(), key=lambda c: -c["score"])
        best = dict(ranked[0])
        runner_up = ranked[1]["score"] if len(ranked) > 1 else 0.0

        # Two different records fit equally well: the question is ambiguous, do not guess.
        # A PERFECT match (every word matched both ways) is not ambiguous against a near one: "Tell me about
        # your company" fits its own stored phrasing exactly, and "What is the company name?" only nearly.
        def _perfect(c):
            return c["query_coverage"] >= 0.999 and c["variant_coverage"] >= 0.999
        clear_winner = len(ranked) > 1 and _perfect(ranked[0]) and not _perfect(ranked[1])
        if (best["accepted"] and len(ranked) > 1 and ranked[1]["accepted"] and best["score"] - runner_up < 0.01
                and not clear_winner):
            best["accepted"] = False
            best["score"] = ACCEPT_SCORE - 0.01

        best["record"] = self.records[best["record"]]
        best["score"] = round(float(best["score"]), 3)
        best["runner_up_score"] = round(float(runner_up), 3)
        return best

    def retrieve(self, query: str, top_k: int = 1, min_threshold: float = ACCEPT_SCORE) -> Optional[Tuple[Dict[str, str], float]]:
        """Backward-compatible API: (record, score) if score >= min_threshold, else None."""
        result = self.search(query)
        if result and result["score"] >= min_threshold:
            return result["record"], result["score"]
        return None

    @staticmethod
    def answer_for(record: Dict[str, str], lang_code: str) -> Optional[str]:
        """Stored answer in the requested language ('bn-IN', 'en-IN', 'hi-IN'), or None."""
        column = ANSWER_COLUMNS.get((lang_code or "").split("-")[0].lower())
        return (record.get(column) or None) if column else None