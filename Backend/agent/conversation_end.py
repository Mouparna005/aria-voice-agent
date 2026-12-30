"""
Recognises when the caller asks to end the conversation ("disconnect", "কল কেটে দাও", "फ़ोन रख दो" ...).
The pipeline then says thank you in the caller's language and disconnects.

Settings (.env):
    AGENT_END_ON_REQUEST=on     off = such requests go to the brain like any other question
"""
import os
import unicodedata

ENABLED = os.getenv("AGENT_END_ON_REQUEST", "on").strip().lower() not in ("off", "0", "false", "no")

THANKS = {
    "bn-IN": "ধন্যবাদ, আপনার দিনটি শুভ হোক!",
    "hi-IN": "धन्यवाद, आपका दिन शुभ हो!",
    "en-IN": "Thank you, have a good day!",
}

# Generic words such as "বন্ধ করো" / "बंद करो" (switch off) or "I want to go" are left out on purpose:
# "লাইট বন্ধ করো" or "I want to go to Delhi" are not requests to end the call.
# Phrases are matched inside the sentence; single words must appear as whole words, because short
# words hide inside longer ones ("বাই" in "বাইরে" = outside, "bye" in "bystander").
PHRASES = [
    # English
    "disconnect", "end the call", "end this call", "end the chat", "end this chat", "end the conversation",
    "end this conversation", "hang up", "cut the call", "close the chat", "close the conversation",
    "stop the call", "stop the chat", "stop the conversation", "that's all", "that is all",
    "talk to you later", "end chat", "close chat", "exit the chat", "exit chat", "leave the chat",
    "quit the chat", "stop chatting", "finish the chat",
    # Bengali
    "কল কেটে", "কলটা কেটে", "কলটি কেটে", "কল কাটো", "কল কাটুন", "ফোন কেটে", "ফোনটা কেটে",
    "ফোন রাখো", "ফোন রাখছি", "ফোন রাখুন", "ফোন রেখে", "লাইন কেটে", "চ্যাট বন্ধ", "চ্যাটটা বন্ধ", "চ্যাট শেষ",
    "চ্যাটটা শেষ", "চ্যাট কেটে", "চ্যাটটা কেটে", "চ্যাট থেকে বের", "কথা বন্ধ",
    "কথা শেষ", "কথোপকথন শেষ", "কথোপকথন বন্ধ",
    "আর কিছু না", "আর কিছু লাগবে না", "আর কোনো প্রশ্ন নেই", "ডিসকানেক্ট", "ডিসকনেক্ট", "ডিসকানেকট",
    # Hindi
    "कॉल काट", "कॉल कट", "कॉल खत्म", "कॉल ख़त्म", "कॉल बंद", "फोन रख", "फ़ोन रख", "फोन काट", "फ़ोन काट",
    "बात खत्म", "बात ख़त्म", "बातचीत खत्म", "बातचीत ख़त्म", "बातचीत बंद", "चैट बंद", "चैट खत्म", "चैट ख़त्म", "चैट काट",
    "चैट से बाहर",
    "बस इतना ही", "और कुछ नहीं", "डिस्कनेक्ट", "डिसकनेक्ट",
]
# Farewell words (single tokens). 'টাটা' is excluded here because Tata is a client company (Tata Steel, Tata Metaliks).
WORDS = {"bye", "goodbye", "good-bye", "byebye", "বাই", "বিদায়", "बाय", "अलविदा", "exit", "quit"}
# Tata as a standalone farewell (when NOT part of Tata Steel / Tata Metaliks / etc.)
TATA_STANDALONE = {"টাটা", "টাটা টাটা", "টাটা বাই", "বাই টাটা", "টাটা বাই বাই", "टाटा", "टाटा टाटा", "टाटा बाय"}

# Interrogatives: a question can never be a request to disconnect
QUESTION_WORDS = {
    # Bengali
    "কী", "কি", "কীভাবে", "কিভাবে", "কেন", "কবে", "কোথায়", "কে", "কার", "কাকে", "কত", "কোন", "কোনটি", "কোনটা",
    # Hindi
    "क्या", "कहाँ", "कैसे", "क्यों", "कब", "कौन", "किसे", "किसका", "कितना", "कितने", "कौनसा", "कौनसी",
    # English
    "what", "where", "how", "why", "when", "who", "whom", "whose", "which",
}

# Requests NOT to end ("don't disconnect", "কল কেটো না", "फोन मत रखो")
NEGATIONS = {"don't", "dont", "not", "never", "না", "নয়", "নয়", "নি", "মত", "मत", "नहीं", "नही", "न"}
# Phrases that contain a negation word but still mean "end"
NEGATION_SAFE = ("আর কিছু না", "আর কিছু লাগবে না", "আর কোনো প্রশ্ন নেই", "और कुछ नहीं")


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().replace("’", "'")
    for ch in ".,!?;:\"()[]।॥":
        text = text.replace(ch, " ")
    return " ".join(text.split())


# Same Unicode form as the transcripts (letters such as য় and ख़ can be written two ways)
PHRASES = [_normalise(p) for p in PHRASES]
WORDS = {_normalise(w) for w in WORDS}
TATA_STANDALONE = {_normalise(w) for w in TATA_STANDALONE}
QUESTION_WORDS = {_normalise(w) for w in QUESTION_WORDS}
NEGATIONS = {_normalise(w) for w in NEGATIONS}
NEGATION_SAFE = tuple(_normalise(p) for p in NEGATION_SAFE)


def is_end_request(text: str) -> bool:
    if not ENABLED or not text:
        return False
    norm = _normalise(text)
    words = norm.split()
    if not words:
        return False
    # If the utterance asks a question, it is never an end request
    if any(w in QUESTION_WORDS for w in words):
        return False
    if any(p in norm for p in NEGATION_SAFE):
        return True
    if norm in TATA_STANDALONE:
        return True
    phrase_hit = any(p in norm for p in PHRASES)
    word_hit = any(w in WORDS for w in words)
    if not (phrase_hit or word_hit):
        return False
    if any(w in NEGATIONS for w in words):
        return False
    return True