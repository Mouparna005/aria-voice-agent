"""
Synonyms for Aria.

Words for ONE case study go in the "keywords" column of agent_dataset_bn.csv, not here.

TOPICS      used by topic_router.py. The words and the spoken name of an industry. A case study belongs to an
            industry when its keywords column has one of these words ("cases" is used only without that column).
SAME_WORDS  used by answer_guard.py. Words with the same meaning, so the brain may use either one.

After a change, restart ws_server.py. How to write a word, here and in the keywords column:
  - Bengali / Hindi: write the stem; endings match too (গয়না also finds গয়নার).
  - English: write the singular; a plural "s" matches too.
"""
import re
import unicodedata
from typing import Any, Dict, Iterable, List

TOPICS: Dict[str, Dict[str, Any]] = {
    "jewellery": {
        "label": ("jewellery", "গয়না", "ज्वेलरी"),          # English, Bengali, Hindi (spoken)
        "words": ["jewellery", "jewelry", "jeweller", "jeweler", "jewel", "gold", "ornament",
                  "গয়না", "গহনা", "অলংকার", "অলঙ্কার", "সোনা", "স্বর্ণ", "গোল্ড", "জুয়েলার", "জিওয়েলার",
                  "জুয়েলারি", "অর্নামেন্ট",
                  "गहने", "गहना", "गहनों", "आभूषण", "सोना", "सोने", "गोल्ड", "ज्वेलर", "ज्वैलर", "जेवर"],
        "cases": ["senco-gold-appliation", "pc-chandra-jewelers-showrooms"],
    },
    "entertainment": {
        "label": ("media and entertainment", "মিডিয়া ও বিনোদন", "मीडिया और मनोरंजन"),
        "words": ["entertainment", "media", "music", "newspaper", "broadcast",
                  "বিনোদন", "মনোরঞ্জন", "এন্টারটেইনমেন্ট", "এন্টারটেনমেন্ট", "মিডিয়া", "মিউজিক", "সংবাদ",
                  "मनोरंजन", "एंटरटेनमेंट", "मीडिया", "संगीत", "म्यूजिक", "म्यूज़िक", "समाचार"],
        "cases": ["stationdigital-musicvideo-streaming", "development-live-streaming",
                  "abp-ananda-portal", "uttarbanga-sambad"],
    },
    "banking": {
        "label": ("banking and finance", "ব্যাংকিং ও ফিনান্স", "बैंकिंग और फाइनेंस"),
        "words": ["bank", "banking", "finance", "financial", "fintech",
                  "ব্যাংক", "ব্যাঙ্ক", "ফিনান্স", "ফাইন্যান্স", "ফিন্যান্স",
                  "बैंक", "फाइनेंस", "फ़ाइनेंस", "वित्तीय"],
        "cases": ["federal-bank-pwc", "reserve-bank-african-nation", "mobile-money-wallet",
                  "payment-gateway-netherlands", "letter-guarantee-generation",
                  "aris-raftar-loan-management"],
    },
    "insurance": {
        "label": ("insurance", "ইন্স্যুরেন্স", "इंश्योरेंस"),
        "words": ["insurance", "ইন্স্যুরেন্স", "ইনস্যুরেন্স", "ইন্সুরেন্স", "ইনসুরেন্স", "বীমা", "বিমা",
                  "इंश्योरेंस", "बीमा"],
        "cases": ["insurance-company-app"],
    },
    "healthcare": {
        "label": ("healthcare", "স্বাস্থ্যসেবা", "हेल्थकेयर"),
        "words": ["healthcare", "health", "hospital", "medical",
                  "স্বাস্থ্য", "হেলথ", "হাসপাতাল", "মেডিকেল", "চিকিৎসা",
                  "स्वास्थ्य", "हेल्थ", "अस्पताल", "मेडिकल"],
        "cases": ["healthcare-visualization-tool", "portolo-clinical-trial-portal",
                  "luvo-yoga-meditation", "gym-management-system"],
    },
    "aviation": {
        "label": ("airline", "এয়ারলাইন", "एयरलाइन"),
        "words": ["airline", "aviation", "এয়ারলাইন", "বিমান", "এভিয়েশন", "एयरलाइन", "विमान"],
        "cases": ["airline-saas-solution"],
    },
    "alcohol": {
        "label": ("alcohol retail", "অ্যালকোহল", "शराब"),
        # Do not add "beer" / "বিয়ার": the ear often writes "বিয়ার" when the caller says "বিয়াস"
        "words": ["alcohol", "liquor", "wine", "whisky", "whiskey", "fl shop", "f l shop", "off shop",
                  "ওয়াইন", "অ্যালকোহল", "এলকোহল", "লিকার", "মদের", "মদ্য", "হুইস্কি",
                  "এফএল শপ", "এফ এল শপ", "এফএল দোকান",
                  "शराब", "वाइन", "अल्कोहल", "लिकर", "व्हिस्की"],
        "cases": ["alcohol-delivery-pincon-spirit"],
    },
}

# Text that looks like a topic word but is not one (removed before matching).
NOT_TOPICS = ["social media", "সোশ্যাল মিডিয়া", "सोशल मीडिया", "সোনারপুর", "সোনালী", "সোনালি", "बीमार"]

# Same meaning only. Never put company names, people, places or numbers here.
SAME_WORDS: List[List[str]] = [
    ["jewellery", "jewelry", "ornament", "গয়না", "গহনা", "অলংকার", "অলঙ্কার", "জুয়েলারি", "জিওয়েলারি",
     "गहने", "गहना", "गहनों", "आभूषण", "ज्वेलरी", "ज्वैलरी", "जेवर"],
    ["gold", "সোনা", "স্বর্ণ", "গোল্ড", "सोना", "सोने", "गोल्ड"],
    ["entertainment", "বিনোদন", "মনোরঞ্জন", "এন্টারটেইনমেন্ট", "এন্টারটেনমেন্ট", "मनोरंजन", "एंटरटेनमेंट"],
    ["insurance", "ইন্স্যুরেন্স", "ইনস্যুরেন্স", "ইন্সুরেন্স", "ইনসুরেন্স", "বীমা", "বিমা", "इंश्योरेंस", "बीमा"],
    ["airline", "এয়ারলাইন", "एयरलाइन"],
    ["alcohol", "liquor", "অ্যালকোহল", "এলকোহল", "লিকার", "মদের", "মদ্য", "शराब", "अल्कोहल", "लिकर"],
]


def _norm(text: str) -> str:
    """NFC makes the two ways of typing য় / ড় / ज़ identical."""
    t = unicodedata.normalize("NFC", text or "").lower()
    return t.replace("\u200c", "").replace("\u200d", "")


# A short word that also begins a different word: বিমা (insurance) / বিমান (aeroplane)
_NOT_AFTER = {_norm(k): v for k, v in {"বিমা": "ন", "बीमा": "र", "শিক্ষা": "নব"}.items()}


def _pattern(words: Iterable[str]) -> "re.Pattern[str]":
    latin, indic = [], []
    for w in sorted({_norm(w) for w in words}, key=len, reverse=True):
        if re.match(r"[a-z]", w):
            latin.append(re.escape(w))
        else:
            indic.append(re.escape(w) + (f"(?!{_NOT_AFTER[w]})" if w in _NOT_AFTER else ""))
    parts = []
    if latin:
        parts.append(r"(?<![a-z0-9])(?:" + "|".join(latin) + r")s?(?![a-z0-9])")
    if indic:
        parts.append(r"(?<![\u0900-\u09FF])(?:" + "|".join(indic) + r")")
    return re.compile("|".join(parts))


_TOPIC_RE = {name: _pattern(t["words"]) for name, t in TOPICS.items()}
_SAME_RE = [_pattern(g) for g in SAME_WORDS]
_NOT_RE = re.compile("|".join(re.escape(_norm(w)) for w in NOT_TOPICS))


def find_topics(text: str) -> List[str]:
    """Industries named in a text: "বিয়াস কোন সোনার কোম্পানির জন্য কাজ করেছে" -> ["jewellery"]."""
    t = _NOT_RE.sub(" ", _norm(text))
    return [name for name, rx in _TOPIC_RE.items() if rx.search(t)]


def same_meaning(word: str, pool: Iterable[str]) -> bool:
    """True when the pool has a word with the same meaning (গয়না / জুয়েলারি)."""
    w = _norm(word)
    groups = [rx for rx in _SAME_RE if rx.match(w)]
    return any(rx.match(_norm(p)) for p in pool for rx in groups)


def keyword_pattern(keyword: str) -> "re.Pattern[str]":
    """One word of the keywords column, matched the same way as the words above."""
    return _pattern([keyword])


def clean(text: str) -> str:
    return _norm(text)