"""
Grounded answers: the brain (Gemma) writes every answer, and every sentence is checked against the
facts BEFORE it is spoken.

Checks on each sentence the brain writes:
  1. script      : Bengali answer in Bengali letters, Hindi in Devanagari, English in Latin letters
  2. support     : every number and every specific word in the sentence must come from the facts
                   (or the question). Invented names and garbled names ("বিয়াসিসির") fail.
  3. lead entity : (first sentence only) the answer must contain the subject of the fact, e.g.
                   "সুদীপ্ত সিনহা রায়" for "who founded Beas" - unless the question already names it.
  4. coverage    : (first sentence only) enough of the fact's specific words appear in the answer.
  5. industry    : an industry word ("music", "ব্যাংক") must be in the facts; being in the question is not enough.

Words with the same meaning count as equal (গয়না / জুয়েলারি, see SAME_WORDS in synonyms.py); names and numbers
never do. Phone numbers and PIN codes must have the same digits in the same order. Before the checks, a word the brain dropped while copying a fact is put back from that fact.

If the FIRST sentence fails, the answer is replaced by the fact's own sentences (always correct) -
when a trustworthy fact exists (exact dataset match, or a very close vector match); otherwise the
turn counts as "no answer" (the caller is asked to rephrase). If a LATER sentence fails, the answer
stops there (what was already spoken was checked and is correct).

Settings (.env):
    AGENT_GUARD=on                       off = speak whatever the brain writes (not recommended)
    AGENT_GUARD_MAX_UNSUPPORTED=0        specific words per sentence allowed to be missing from the facts
    AGENT_GUARD_COMMON_ZIPF=4.5          words at least this common (wordfreq) count as ordinary words
    AGENT_GUARD_MIN_COVERAGE=0.35        share of the fact's specific words the first sentence must contain
"""
import os
import re
import difflib
import time
import unicodedata
from typing import Any, Dict, Generator, List, Optional, Set

from . import brain_prompts as bp
from .retriever import normalize_text, same_word, FILLER_WORDS, QUESTION_WORDS
from .synonyms import find_topics, same_meaning

GUARD_ON = os.getenv("AGENT_GUARD", "on").strip().lower() not in ("off", "0", "false", "no")
MAX_UNSUPPORTED = int(os.getenv("AGENT_GUARD_MAX_UNSUPPORTED", "0"))
COMMON_ZIPF = float(os.getenv("AGENT_GUARD_COMMON_ZIPF", "4.5"))
MIN_COVERAGE = float(os.getenv("AGENT_GUARD_MIN_COVERAGE", "0.35"))

try:
    from wordfreq import zipf_frequency as _zipf
except Exception:  # wordfreq missing: treat every word as specific (stricter, still correct)
    def _zipf(word, lang):
        return 0.0

# Grammar words: never treated as facts (they may appear in any answer).
_FUNCTION_WORDS = {
    "bn": """এর এবং ও আর একটি একটা এক এই সেই ওই যে যা যিনি করে করেছে করেছেন করেন করা করতে করছে করবে হয় হয়
          হলো হল হয়েছে হয়েছে আছে আছেন ছিল ছিলেন জন্য সাথে সঙ্গে দিয়ে দিয়ে থেকে তিনি তারা আমরা আমাদের আমি
          আপনি আপনার আপনাদের তুমি তোমার কোন কোনো কী কি না নয় নয় বা অথবা তবে কিন্তু যেমন সহ মধ্যে উপর
          নিয়ে নিয়ে হিসেবে প্রায় অনেক সব সকল বিভিন্ন তৈরি ব্যবহার দেয় দেয় দেওয়া দেওয়া পারে পারেন সালে
          এখানে এতে যেখানে যার তার তাদের এটি এটা সেটি সেটা তাই যাতে যাদের কাজ করে থাকে মতো মত শুধু
          ভাবে ভালো বেশি কম পরে আগে এখন মাধ্যমে দ্বারা অর্থাৎ হলো হ্যাঁ জন্যে প্রতি সম্পূর্ণ মূল""",
    "hi": """का की के है हैं था थी थे में और एक यह वह ये वे जो जिस जिसमें करता करती करते किया कि को से पर
          लिए साथ द्वारा तक भी तो ही नहीं या अथवा लेकिन जैसे सहित बीच ऊपर बारे रूप में हुआ हुई हुए होता
          होती होते रही रहे रहा गया गई गए इस उस इसके उसके इसकी उसकी इसका उसका उन्होंने हम हमारे हमारी
          हमारा आप आपके आपकी आपका कई सभी सब विभिन्न बनाया बनाई बनाए उपयोग इस्तेमाल देता देती देते सकता
          सकती सकते साल वर्ष यहाँ जहाँ जिसके जिनके उनके उनकी उनका अपने अपनी अपना ने हाँ प्रति पूरा पूरी
          काम करती है मुख्य""",
    "en": """the a an of and or in on at to for from with by as is are was were be been being it its this
          that these those which who whom whose what where when how why has have had do does did can could
          will would should may might must also such than then there their they them we our us you your i
          my me he his she her not no yes very more most many much some any all each every both other
          into over under about after before during through between including include includes included
          used uses using use built build builds made make makes provides provide provided offers offer
          based help helps so just only well like""",
}
_FUNCTION_WORDS = {k: {unicodedata.normalize("NFC", w) for w in v.split()} for k, v in _FUNCTION_WORDS.items()}

# Words of the company / assistant name: allowed everywhere, never counted as the fact's key words.
_ALWAYS_ALLOWED = {unicodedata.normalize("NFC", w) for w in """
    বিয়াস বিয়াসের বিয়াসকে আরিয়া কনসালটেন্সি কনসালটেন্সির কনসালটেন্সিকে সার্ভিসেস সার্ভিসেসের অ্যান্ড
    প্রাইভেট লিমিটেড
    ब्यास आरिया कंसल्टेंसी सर्विसेज़ सर्विसेज एंड प्राइवेट लिमिटेड
    beas aria consultancy services private limited
""".split()}

_LATIN = re.compile(r"[a-z]")
_DIGIT = re.compile(r"\d")


def _code(lang: str) -> str:
    return bp.norm_lang(lang).split("-")[0]


def _tokens(text: str) -> List[str]:
    return [t for t in normalize_text(text).split() if t]


def _is_content(tok: str, code: str) -> bool:
    if tok in _FUNCTION_WORDS[code] or tok in FILLER_WORDS or tok in QUESTION_WORDS:
        return False
    if _DIGIT.search(tok):
        return True
    return len(tok) >= 2


def _found(tok: str, pool: List[str]) -> bool:
    """tok appears in pool, allowing grammatical endings (রায় / রায়ের, project / projects)."""
    if _DIGIT.search(tok):
        digits = re.sub(r"\D", "", tok)
        return any(re.sub(r"\D", "", p) == digits for p in pool if _DIGIT.search(p))
    for p in pool:
        if tok == p or same_word(tok, p):
            return True
        n = min(len(tok), len(p))
        common = 0
        for a, b in zip(tok, p):
            if a != b:
                break
            common += 1
        if common >= 4 and common >= n - 2:
            return True
    return False


def _supported(tok: str, pool: List[str]) -> bool:
    """Like _found, and a word with the same meaning counts too (never for numbers)."""
    return _found(tok, pool) or (not _DIGIT.search(tok) and same_meaning(tok, pool))


def _bare(word: str) -> str:
    return unicodedata.normalize("NFC", word).lower().strip(".,;:!?।\"'()[]”’“‘")


def restore_dropped_words(sentence: str, facts: List[str]) -> str:
    """
    When the sentence is nearly a copy of a fact but one or two words are missing in the middle
    ("সরকারি সাথে কাজ করি" for "সরকারি প্রতিষ্ঠানের সাথে কাজ করি"), puts the fact's own words back.
    Skipped list items (they end with a comma) and digits are left alone.
    """
    words = sentence.split()
    if len(words) < 4:
        return sentence
    best, best_ratio, best_fact = None, 0.0, []
    for f in facts:
        f_words = (f or "").split()
        m = difflib.SequenceMatcher(None, [_bare(w) for w in f_words], [_bare(w) for w in words], autojunk=False)
        ratio = sum(b.size for b in m.get_matching_blocks()) / len(words)
        if ratio > best_ratio:
            best, best_ratio, best_fact = m, ratio, f_words
    if best is None or best_ratio < 0.8:
        return sentence
    ops = best.get_opcodes()
    out = list(words)
    for n in range(len(ops) - 2, 0, -1):           # from the end, so earlier positions stay valid
        tag, i1, i2, j1, _ = ops[n]
        before, after = ops[n - 1], ops[n + 1]
        if tag != "delete" or i2 - i1 > 2 or before[0] != "equal" or after[0] != "equal":
            continue
        if before[2] - before[1] < 2:
            continue
        missing = best_fact[i1:i2]
        if any(_DIGIT.search(w) or re.search(r"[,;:.।?!]$", w) for w in missing):
            continue
        if re.search(r"[.।?!]$", words[j1 - 1]):
            continue
        out[j1:j1] = missing
    return " ".join(out)


def _is_common(tok: str, code: str) -> bool:
    if _DIGIT.search(tok):
        return False
    if code != "en" and _LATIN.search(tok):
        return False          # Latin letters inside a Bengali / Hindi answer are never "ordinary"
    return _zipf(tok, code) >= COMMON_ZIPF


_DIGIT_RUN = re.compile(r"\d(?:[\s,()+-]*\d)*")


def _digit_runs(text: str) -> List[str]:
    """"প্লাস ৯ ১, ৩ ৩, ২ ৩ ২ ১" -> ["91332321"]"""
    return ["".join(str(int(d)) for d in _DIGIT.findall(m.group())) for m in _DIGIT_RUN.finditer(text or "")]


def wrong_spoken_numbers(sentence: str, facts: List[str]) -> List[str]:
    """Numbers said digit by digit (phone, PIN code) whose digits are not in the facts in the same order."""
    known = [r for f in facts for r in _digit_runs(f)]
    bad = []
    for m in re.finditer(r"(?<!\d)\d(?:[\s,()+-]+\d(?!\d)){3,}", sentence):
        run = _digit_runs(m.group())[0]
        if not any(run in k for k in known):
            bad.append(run)
    return bad


# ---------------------------------------------------------------------------------- checks
def is_correct_script(text: str, lang: str) -> bool:
    """Generated text uses the script of the reply language (no Bengali/Hindi/English mix-up)."""
    if not text:
        return True
    lang = bp.norm_lang(lang)
    bengali = len(re.findall(r"[\u0980-\u09ff]", text))
    devanagari = len(re.findall(r"[ऀ-ॣ०-ॿ]", text))   # danda । is shared punctuation
    latin_words = len(re.findall(r"[a-zA-Z]{2,}", text))
    if lang == "bn-IN":
        return not (devanagari > 0 or (bengali == 0 and latin_words >= 2) or (latin_words > 4 and bengali < 5))
    if lang == "hi-IN":
        return not (bengali > 0 or (devanagari == 0 and latin_words >= 2) or (latin_words > 4 and devanagari < 5))
    return bengali == 0 and devanagari == 0


def unsupported_words(sentence: str, facts: List[str], question: str, lang: str) -> List[str]:
    """Specific words / numbers of the sentence that are in neither the facts nor the question."""
    code = _code(lang)
    fact_pool = _tokens(" ".join(facts))
    pool = fact_pool + _tokens(question or "")
    bad = []
    for tok in _tokens(sentence):
        if tok in _ALWAYS_ALLOWED or not _is_content(tok, code):
            continue
        if fact_pool and find_topics(tok) and not _supported(tok, fact_pool):
            bad.append(tok)                   # "music" was only in the question, the facts do not say it
            continue
        if _supported(tok, pool):
            continue
        if _is_common(tok, code):
            continue                          # ordinary paraphrase word ("উল্লেখযোগ্য", "important")
        bad.append(tok)
    return bad


def _key_words(fact: str, question: str, lang: str) -> List[str]:
    """The fact's specific words (first sentence) that the question does not already contain."""
    code = _code(lang)
    first = (bp.informative_sentences(fact) or [fact])[0]
    q_pool = _tokens(question or "")
    keys, seen = [], set()
    for tok in _tokens(first):
        if tok in seen or tok in _ALWAYS_ALLOWED or not _is_content(tok, code):
            continue
        seen.add(tok)
        if _found(tok, q_pool):
            continue
        keys.append(tok)
    return keys


def covers_fact(sentence: str, fact: str, question: str, lang: str) -> Dict[str, Any]:
    """Does the (first) answer sentence carry the fact's answer?"""
    code = _code(lang)
    keys = _key_words(fact, question, lang)
    ans = _tokens(sentence)
    if len(keys) < 2:
        return {"ok": True, "coverage": 1.0, "lead_ok": True, "keys": keys}
    lead = keys[:3]
    lead_hits = sum(1 for k in lead if _supported(k, ans))
    specific = [k for k in keys if not _is_common(k, code)] or keys
    hits = sum(1 for k in specific if _supported(k, ans))
    coverage = hits / len(specific)
    lead_ok = lead_hits >= 1
    return {"ok": lead_ok and coverage >= MIN_COVERAGE, "coverage": round(coverage, 2),
            "lead_ok": lead_ok, "keys": keys}


def covers_prefix(text: str, fact: str, question: str, lang: str) -> Dict[str, Any]:
    """
    Coverage for the opening CLAUSE of the first sentence ("Yes, Beas sees digital transformation as
    the foundation of how enterprises evolve,"): it is measured only against the part of the fact's
    first sentence that the clause has reached, so a correct answer is not rejected half-way.
    """
    code = _code(lang)
    first = (bp.informative_sentences(fact) or [fact])[0]
    fact_tokens = _tokens(first)
    ans = _tokens(text)
    # Walk the clause and the fact forward together (a word may repeat later in the fact:
    # "software development company ... offshore development centre"), looking a few words ahead.
    last, pos = -1, 0
    for tok in ans:
        for k in range(pos, min(len(fact_tokens), pos + 8)):
            if _found(tok, [fact_tokens[k]]):
                if _is_content(fact_tokens[k], code):
                    last = k
                pos = k + 1
                break
    if last < 0:
        return {"ok": False, "coverage": 0.0, "lead_ok": False, "keys": _key_words(fact, question, lang)}
    return covers_fact(text, " ".join(fact_tokens[:last + 1]), question, lang)


CLAUSE_MIN_PRECISION = float(os.getenv("AGENT_GUARD_CLAUSE_PRECISION", "0.6"))


def clause_precision(text: str, fact: str, question: str, lang: str) -> Dict[str, Any]:
    """Share of the clause's own specific words that are in the fact's first sentence."""
    code = _code(lang)
    pool = _tokens((bp.informative_sentences(fact) or [fact])[0])
    q_pool = _tokens(question or "")
    words = [t for t in dict.fromkeys(_tokens(text)) if _is_content(t, code) and not _is_common(t, code)
             and t not in _ALWAYS_ALLOWED and not _found(t, q_pool)]
    if not words:
        return {"precision": 0.0, "words": 0}
    return {"precision": sum(1 for t in words if _found(t, pool)) / len(words), "words": len(words)}


def clause_is_safe_to_speak(first_so_far: str, facts: List[str], question: str, lang: str,
                            coverage_facts: Optional[List[str]] = None) -> bool:
    """
    May the opening clause of the first sentence be spoken before the sentence is complete?
    Only with strong evidence that it follows the right fact; otherwise it is held back and the
    complete first sentence is checked first (a short clause carries too few words to judge).
    """
    candidates = coverage_facts if coverage_facts is not None else facts
    for f in candidates:
        if not f:
            continue
        cover = covers_prefix(first_so_far, f, question, lang)
        prec = clause_precision(first_so_far, f, question, lang)
        if cover["ok"] and len(cover["keys"]) >= 2 and prec["words"] >= 2 and prec["precision"] >= CLAUSE_MIN_PRECISION:
            return True
    return False


def _question_topic(sentence: str, facts: List[str], question: str, lang: str) -> List[str]:
    """
    The question's own topic words that a fact's first sentence repeats ("Does Beas work in
    logistics?" -> "logistics"). If no fact answers with them, or the answer has one, this is [];
    otherwise the answer swapped the topic ("...for the insurance sector") and the words are returned.
    """
    code = _code(lang)
    q_words = [t for t in dict.fromkeys(_tokens(question or "")) if _is_content(t, code)
               and not _is_common(t, code) and t not in _ALWAYS_ALLOWED]
    if not q_words:
        return []
    ans = _tokens(sentence)
    missing: List[str] = []
    for f in facts:
        if not f:
            continue
        pool = _tokens((bp.informative_sentences(f) or [f])[0])
        topic = [t for t in q_words if _found(t, pool)]
        if not topic or any(_supported(t, ans) for t in topic):
            return []
        missing = topic
    return missing


def check_sentence(sentence: str, facts: List[str], question: str, lang: str, first: bool,
                   coverage_facts: Optional[List[str]] = None) -> Dict[str, Any]:
    """{'ok': bool, 'reason': str} for one sentence the brain wrote."""
    if not is_correct_script(sentence, lang):
        return {"ok": False, "reason": "wrong script"}
    if re.search(r",\s*,|,\s*[।?!]|,\s*\.(?!\w)", sentence):      # ", .NET" is fine
        return {"ok": False, "reason": "a word was dropped (empty list item ',,')"}
    spoken_numbers = wrong_spoken_numbers(sentence, facts)
    if spoken_numbers:
        return {"ok": False, "reason": f"digits differ from the facts: {spoken_numbers}"}
    bad = unsupported_words(sentence, facts, question, lang)
    numbers = [b for b in bad if _DIGIT.search(b)]
    if numbers:
        return {"ok": False, "reason": f"numbers not in the facts: {numbers}"}
    if len(bad) > MAX_UNSUPPORTED:
        return {"ok": False, "reason": f"words not in the facts: {bad[:6]}"}
    if first:
        candidates = coverage_facts if coverage_facts is not None else facts
        topic = _question_topic(sentence, candidates, question, lang)
        if topic:
            return {"ok": False, "reason": f"question topic missing from the answer: {topic}"}
        results = [covers_fact(sentence, f, question, lang) for f in candidates if f]
        if results and not any(r["ok"] for r in results):
            best = max(results, key=lambda r: r["coverage"])
            missing = "lead entity missing" if not best["lead_ok"] else f"coverage {best['coverage']}"
            return {"ok": False, "reason": f"answer incomplete ({missing}; key words {best['keys'][:6]})"}
    return {"ok": True, "reason": ""}


# --------------------------------------------------------------------------- the generator
class GroundedAnswer:
    """
    Streams a checked answer from the brain.

    stream(...) yields dicts:
        {"type": "first_token", "sec": float}
        {"type": "guard", "reason": str, "action": "fact_fallback" | "stopped" | "no_answer"}
        {"type": "sentence", "text": str, "origin": "brain" | "fact"}
        {"type": "done", "no_answer": bool, "fell_back": bool, "reason": str, "stats": dict}
    """

    def __init__(self, brain, chunker):
        self.brain = brain
        self.chunker = chunker

    def stream(self, question: str, facts: List[str], lang: str, history: Optional[List[Dict[str, str]]] = None,
               exact: bool = False, fallback_fact: Optional[str] = None, open_mode: bool = False,
               max_sentences: int = 2, max_tokens: int = 120, cancel_event=None) -> Generator[Dict[str, Any], None, None]:
        lang = bp.norm_lang(lang)
        facts = [f for f in (facts or []) if f and f.strip()]
        t0 = time.time()
        if not facts and not open_mode:
            yield {"type": "done", "no_answer": True, "fell_back": False, "reason": "no facts", "stats": {}}
            return

        # Exact match: the stored answer is the fact and the fallback, and the coverage reference.
        if exact and facts and not fallback_fact:
            fallback_fact = facts[0]
        coverage_facts = [facts[0]] if exact and facts else facts

        def fallback(reason: str):
            if fallback_fact:
                yield {"type": "guard", "reason": reason, "action": "fact_fallback"}
                for s in bp.answer_sentences(fallback_fact, max(1, max_sentences)):
                    yield {"type": "sentence", "text": s, "origin": "fact"}
                yield {"type": "done", "no_answer": False, "fell_back": True, "reason": reason,
                       "stats": dict(getattr(self.brain, "last_stats", {}) or {}, total_sec=round(time.time() - t0, 3))}
            else:
                yield {"type": "guard", "reason": reason, "action": "no_answer"}
                yield {"type": "done", "no_answer": True, "fell_back": False, "reason": reason,
                       "stats": dict(getattr(self.brain, "last_stats", {}) or {}, total_sec=round(time.time() - t0, 3))}

        user_message = bp.build_user_message(facts, question, lang) if facts else \
            f"{bp.QUESTION_HEADER[lang]}: {question.strip()}\n{bp.ANSWER_HEADER[lang]}:"
        tokens = self.brain.generate_stream(prompt=user_message, chat_history=history or [],
                                            system_prompt=bp.system_prompt(lang, open_mode),
                                            max_new_tokens=max_tokens, cancel_event=cancel_event)

        def timed(gen):
            first = True
            for piece in gen:
                if first:
                    first = False
                    first_token_events.append(round(time.time() - t0, 3))
                yield piece

        first_token_events: List[float] = []
        reported_first = False
        spoken = 0             # chunks spoken (a chunk can be a clause that ends with a comma)
        finished = 0           # complete sentences spoken (end with । . ? !)
        first_text = ""        # the first sentence so far: its coverage is judged when it is complete
        held: List[str] = []   # clauses of the first sentence waiting for that check
        token_gen = timed(tokens)
        for sentence in self.chunker.stream_sentences(token_gen, cancel_event=cancel_event):
            if cancel_event and cancel_event.is_set():
                tokens.close()
                return
            if first_token_events and not reported_first:
                reported_first = True
                yield {"type": "first_token", "sec": first_token_events[0]}
            sentence = sentence.strip()
            if not sentence:
                continue
            if GUARD_ON:
                fixed = restore_dropped_words(sentence, facts)
                if fixed != sentence:
                    print(f'[Guard] Dropped word restored: "{sentence}" -> "{fixed}"')
                    sentence = fixed
            stats = getattr(self.brain, "last_stats", {}) or {}
            truncated = stats.get("finish_reason") == "length" and not re.search(r"[।.?!]['\")”’]*$", sentence)

            if spoken == 0 and bp.is_refusal(sentence, lang):
                tokens.close()
                if exact:
                    yield from fallback("brain refused although the dataset has the answer")
                else:
                    yield {"type": "done", "no_answer": True, "fell_back": False, "reason": "brain: not in facts",
                           "stats": dict(stats, total_sec=round(time.time() - t0, 3))}
                return

            verdict = {"ok": True, "reason": ""}
            hold = False
            if truncated:
                verdict = {"ok": False, "reason": "cut off by the token limit"}
            elif GUARD_ON:
                if finished == 0:
                    # Still inside the first sentence: chunks can be comma clauses.
                    first_text = (first_text + " " + sentence).strip()
                    if re.search(r"[।.?!]['\")”’]*$", sentence):
                        verdict = check_sentence(first_text, facts, question, lang, first=True,
                                                 coverage_facts=coverage_facts)
                    else:
                        verdict = check_sentence(sentence, facts, question, lang, first=False)
                        if verdict["ok"]:
                            hold = bool(held) or not clause_is_safe_to_speak(
                                first_text, facts, question, lang, coverage_facts=coverage_facts)
                else:
                    verdict = check_sentence(sentence, facts, question, lang, first=False)
            if not verdict["ok"]:
                tokens.close()
                if spoken == 0:
                    yield from fallback(verdict["reason"])
                else:
                    yield {"type": "guard", "reason": verdict["reason"], "action": "stopped"}
                    yield {"type": "done", "no_answer": False, "fell_back": False, "reason": verdict["reason"],
                           "stats": dict(getattr(self.brain, "last_stats", {}) or {}, total_sec=round(time.time() - t0, 3))}
                return

            if hold:
                held.append(sentence)
                continue
            for clause in held:        # the first sentence passed: say what was waiting
                spoken += 1
                yield {"type": "sentence", "text": clause, "origin": "brain"}
            held = []
            spoken += 1
            if re.search(r"[।.?!]['\")”’]*$", sentence):
                finished += 1
            yield {"type": "sentence", "text": sentence, "origin": "brain"}
            # Stop after max_sentences COMPLETE sentences (comma clauses do not count), never mid-sentence
            if max_sentences > 0 and (finished >= max_sentences or spoken >= max_sentences * 4):
                tokens.close()
                break

        if cancel_event and cancel_event.is_set():
            return
        if held:
            verdict = check_sentence(first_text, facts, question, lang, first=True, coverage_facts=coverage_facts)
            if verdict["ok"]:
                for clause in held:
                    spoken += 1
                    yield {"type": "sentence", "text": clause, "origin": "brain"}
            elif spoken == 0:
                yield from fallback(verdict["reason"])
                return
        if spoken == 0:
            yield from fallback("brain wrote nothing")
            return
        yield {"type": "done", "no_answer": False, "fell_back": False, "reason": "",
               "stats": dict(getattr(self.brain, "last_stats", {}) or {}, total_sec=round(time.time() - t0, 3))}
