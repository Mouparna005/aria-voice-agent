#!/usr/bin/env python3
"""
Fine-tuning data for the brain (Gemma 3 1B), built so the trained model gives CORRECT, short, grounded
answers in exactly the situation it meets at run time.

    python generate_training_data.py

Reads (project folder):
    agent_dataset_bn.csv     the Q&A dataset (every question phrasing, answers in en / bn / hi)
    knowledge_facts.csv      extra facts (used as the distracting "second fact")
    missed_questions.csv     real transcripts from the ear (optional): mis-heard questions such as
                             "বিিয়াস এের প্রতিষ্ঠাতার নাম কিী" are mapped to their dataset answer
Writes:
    training_data/gemma_grounded_train.jsonl
    training_data/gemma_grounded_val.jsonl
    training_data/gemma_grounded_stats.txt

What the model learns, and why:
  1. The prompt is EXACTLY the live prompt (agent/brain_prompts.py builds both).
  2. Answer = the fact's first 1-2 sentences, with every name and number kept: what the answer check in
     agent/answer_guard.py accepts. The direct answer comes first ("সুদীপ্ত সিনহা রায় ..."), so the
     model learns to start with the entity the caller asked for.
  3. Exact-match situation (1 fact) and vector-search situation (2 facts, one unrelated, any order):
     the model learns to pick the fact that answers the question.
  4. Questions as the ear really writes them: real mis-heard transcripts from missed_questions.csv
     plus typical mis-hearings (বিিয়াস, কিী, "base" for Beas, बेस for ब्यास).
  5. An unrelated previous exchange in the history: the model learns to ignore it (the history made it
     copy the previous answer's wording, e.g. it dropped the founder's name).
  6. Refusals: out-of-domain questions and questions the given facts do not answer -> the ONE refusal
     sentence per language, which the pipeline recognises as "no answer".
"""
import csv
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from agent import brain_prompts as bp                                   # noqa: E402
from agent.retriever import MultilingualRetriever, tokenize, same_word  # noqa: E402

random.seed(42)
csv.field_size_limit(10 ** 9)

DATASET_CSV = BASE_DIR / "agent_dataset_bn.csv"
FACTS_CSV = BASE_DIR / "knowledge_facts.csv"
MISSED_CSV = BASE_DIR / "missed_questions.csv"
OUT_DIR = BASE_DIR / "training_data"

COLUMNS = {  # lang -> (question column, answer column, knowledge_facts column)
    "bn-IN": ("question_bn", "answer_bn", "fact_bn"),
    "hi-IN": ("question_hi", "answer_hi", "fact_hi"),
    "en-IN": ("question", "answer", "fact_en"),
}
MAX_VARIANTS_PER_RECORD = 10      # question phrasings used per record and language
MAX_SENTENCES = 2                 # must match AGENT_BRAIN_MAX_SENTENCES
REFUSAL_SHARE = 0.15              # share of refusal samples in the final data
VAL_SHARE = 0.05

OUT_OF_DOMAIN = {
    "bn-IN": ["আজকের কলকাতার আবহাওয়া কেমন?", "ভারত কি আগামী বিশ্বকাপ ক্রিকেট জিতবে?", "আপনার পছন্দের সিনেমা কোনটি?",
              "পিৎজা অর্ডার করার নিয়ম কী?", "বিয়াস কি ওষুধ বিক্রি করে?", "আপনি কি গান গাইতে পারেন?", "ডলারের আজকের রেট কত?",
              "বিয়াস কি বিমান টিকিট বুকিং পরিষেবা দেয়?", "বিয়াসের শেয়ার বাজারের দাম কত?", "তাজমহল কে তৈরি করেছিলেন?",
              "মঙ্গল গ্রহে নভোচারী কে ছিলেন?", "আমাকে একটা গল্প বলো", "বিয়াসের কর্মীদের বেতন কত?", "বিয়াস কি জমি বিক্রি করে?"],
    "hi-IN": ["आज कोलकाता का मौसम कैसा है?", "अगला क्रिकेट विश्व कप कौन जीतेगा?", "क्या ब्यास दवाइयाँ बनाती है?",
              "क्या आप गाना गा सकती हैं?", "क्या ब्यास फ़्लाइट टिकट बुक करती है?", "आज सोने का भाव क्या है?",
              "ताजमहल किसने बनवाया था?", "आपका जन्मदिन कब है?", "क्या आप मुझे कोई चुटकुला सुना सकती हैं?",
              "ब्यास के कर्मचारियों की सैलरी कितनी है?", "क्या ब्यास ज़मीन बेचती है?", "भारत के प्रधानमंत्री कौन हैं?"],
    "en-IN": ["What is the weather in Kolkata today?", "Who will win the next cricket world cup?", "What is your favorite movie?",
              "How do I order a pizza?", "Does Beas manufacture medicines?", "Can you sing a song for me?",
              "What is the current price of gold?", "Does Beas book flight tickets?", "What is Beas stock price today?",
              "Who built the Taj Mahal?", "When is your birthday?", "Can you tell me a funny joke?",
              "What is the salary of Beas employees?", "Who is the prime minister of India?"],
}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", nfc(text)).strip()


def variants(cell: str) -> List[str]:
    return [clean(q) for q in (cell or "").split("|") if clean(q)]


# ------------------------------------------------------------------------ mis-hearings
_NOISE = {
    "bn-IN": [(nfc("বিয়াস"), [nfc("বিিয়াস"), nfc("বিয়াস"), nfc("বেস")]), (nfc("কী"), [nfc("কিী"), nfc("কি")]),
              (nfc("বিয়াসের"), [nfc("বিিয়াসের"), nfc("বিিয়াস এের")])],
    "hi-IN": [("ब्यास", ["बेस", "बीएस", "ब्याज़"]), ("क्या", ["क्या", "कया"])],
    "en-IN": [("Beas", ["base", "bias", "Biaz", "BS"]), ("beas", ["base", "bias"])],
}


def mishear(question: str, lang: str) -> Optional[str]:
    """The question as the ear might write it, or None if nothing typical applies."""
    out = question
    for word, options in _NOISE[lang]:
        if word in out:
            out = out.replace(word, random.choice(options), 1)
    out = out.rstrip("?।")
    return out if out != question.rstrip("?।") else None


# --------------------------------------------------------------------------- samples
def sample(lang: str, facts: List[str], question: str, answer: str, kind: str,
           history: Optional[List[Dict[str, str]]] = None) -> Dict:
    messages = [{"role": "system", "content": bp.system_prompt(lang)}]
    for m in history or []:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": bp.build_user_message(facts, question, lang)})
    messages.append({"role": "assistant", "content": answer})
    return {"messages": messages, "_lang": lang, "_kind": kind}


def unrelated(question: str, fact: str) -> bool:
    """True if the fact shares (almost) no meaningful word with the question."""
    q, f = tokenize(question), tokenize(fact)
    return sum(1 for t in q if any(same_word(t, x) for x in f)) <= 1


def main():
    for path in (DATASET_CSV, FACTS_CSV):
        if not path.exists():
            sys.exit(f"Missing {path}")

    retriever = MultilingualRetriever(csv_path=str(DATASET_CSV))
    retriever.initialize()
    records = retriever.records               # same rows the live agent uses (incl. rows without id)

    with open(FACTS_CSV, encoding="utf-8-sig", newline="") as f:
        knowledge = [r for r in csv.DictReader(f) if (r.get("id") or "").strip()]

    # Fact pool per language: every stored answer and every knowledge fact (for distractors)
    pool: Dict[str, List[Dict]] = {lang: [] for lang in COLUMNS}
    for i, rec in enumerate(records):
        for lang, (_, a_col, _) in COLUMNS.items():
            if clean(rec.get(a_col)):
                pool[lang].append({"rec": i, "cat": rec.get("category", ""), "text": bp.clip_fact(clean(rec[a_col]))})
    for k in knowledge:
        for lang, (_, _, f_col) in COLUMNS.items():
            if clean(k.get(f_col)):
                pool[lang].append({"rec": None, "cat": k.get("category", ""), "text": bp.clip_fact(clean(k[f_col]))})

    def distractor(lang: str, rec_idx: int, question: str) -> Optional[str]:
        cat = records[rec_idx].get("category", "")
        for _ in range(30):
            cand = random.choice(pool[lang])
            if cand["rec"] != rec_idx and cand["cat"] != cat and unrelated(question, cand["text"]):
                return cand["text"]
        return None

    def history_for(lang: str, rec_idx: int) -> Optional[List[Dict[str, str]]]:
        q_col, a_col, _ = COLUMNS[lang]
        for _ in range(30):
            j = random.randrange(len(records))
            other = records[j]
            if j == rec_idx or other.get("category") == records[rec_idx].get("category"):
                continue
            qs, ans = variants(other.get(q_col)), clean(other.get(a_col))
            if qs and ans:
                return [{"role": "user", "content": random.choice(qs)},
                        {"role": "assistant", "content": bp.trim_answer(ans, MAX_SENTENCES)}]
        return None

    def positives(lang: str, rec_idx: int, question: str, kind: str) -> List[Dict]:
        """One sample in a random situation: exact (1 fact), vector (2 facts), or with unrelated history."""
        _, a_col, _ = COLUMNS[lang]
        answer_text = clean(records[rec_idx].get(a_col))
        fact = bp.clip_fact(answer_text)
        target = bp.trim_answer(answer_text, MAX_SENTENCES)
        if not fact or not target:
            return []
        roll = random.random()
        if roll < 0.40:
            return [sample(lang, [fact], question, target, kind + ":exact")]
        if roll < 0.80:
            other = distractor(lang, rec_idx, question)
            facts = [fact, other] if other else [fact]
            random.shuffle(facts)
            return [sample(lang, facts, question, target, kind + ":two_facts")]
        hist = history_for(lang, rec_idx)
        return [sample(lang, [fact], question, target, kind + ":with_history", history=hist)]

    data: List[Dict] = []

    # 1. Every record, every language, its question phrasings (+ one mis-heard copy)
    for i, rec in enumerate(records):
        for lang, (q_col, a_col, _) in COLUMNS.items():
            if not clean(rec.get(a_col)):
                continue
            qs = variants(rec.get(q_col))
            random.shuffle(qs)
            for q in qs[:MAX_VARIANTS_PER_RECORD]:
                data += positives(lang, i, q, "dataset")
            noisy = next((m for m in (mishear(q, lang) for q in qs) if m), None)
            if noisy:
                data += positives(lang, i, noisy, "misheard")

    # 2. Real transcripts from the ear, mapped to the dataset answer they meant
    real = 0
    if MISSED_CSV.exists():
        seen = set()
        with open(MISSED_CSV, encoding="utf-8-sig", newline="") as f:
            log_rows = list(csv.DictReader(f))
        print(f"Matching {len(log_rows)} logged transcripts to the dataset ...")
        for n, row in enumerate(log_rows, 1):
            if n % 500 == 0:
                print(f"  {n}/{len(log_rows)}")
            q, lang = clean(row.get("question")), bp.norm_lang(row.get("language"))
            if not q or (q, lang) in seen or len(q.split()) < 2:
                continue
            seen.add((q, lang))
            match = retriever.search(q)
            if not match or not match.get("accepted") or match["score"] < 0.95:
                continue
            rec_idx = records.index(match["record"])
            if clean(records[rec_idx].get(COLUMNS[lang][1])):
                data += positives(lang, rec_idx, q, "real_transcript")
                real += 1

    n_positive = len(data)

    # 3. Refusals: out-of-domain questions, and questions the given facts do not answer
    refusals: List[Dict] = []
    for lang in COLUMNS:
        for q in OUT_OF_DOMAIN[lang]:
            for _ in range(3):
                facts = random.sample(pool[lang], 2 if random.random() < 0.5 else 1)
                refusals.append(sample(lang, [f["text"] for f in facts], q, bp.REFUSALS[lang], "refusal:out_of_domain"))
    target_refusals = int(n_positive * REFUSAL_SHARE / (1 - REFUSAL_SHARE))
    tries = 0
    while len(refusals) < target_refusals and tries < target_refusals * 20:
        tries += 1
        lang = random.choice(list(COLUMNS))
        q_col = COLUMNS[lang][0]
        rec_b = random.choice(records)
        qs = variants(rec_b.get(q_col))
        if not qs:
            continue
        q = random.choice(qs)
        facts = [f for f in random.sample(pool[lang], 2) if f["rec"] != records.index(rec_b)
                 and f["cat"] != rec_b.get("category") and unrelated(q, f["text"])]
        if facts:
            refusals.append(sample(lang, [f["text"] for f in facts], q, bp.REFUSALS[lang], "refusal:wrong_facts"))
    data += refusals

    random.shuffle(data)
    n_val = max(50, int(len(data) * VAL_SHARE))
    val, train = data[:n_val], data[n_val:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter((d["_lang"], d["_kind"].split(":")[0]) for d in data)
    situations = Counter(d["_kind"].split(":")[-1] for d in data)
    for name, rows in (("gemma_grounded_train.jsonl", train), ("gemma_grounded_val.jsonl", val)):
        with open(OUT_DIR / name, "w", encoding="utf-8") as f:
            for d in rows:
                f.write(json.dumps({"messages": d["messages"]}, ensure_ascii=False) + "\n")

    lines = [f"records: {len(records)} | knowledge facts: {len(knowledge)} | real transcripts used: {real}",
             f"samples: {len(data)} (train {len(train)}, val {len(val)}) | positive {n_positive} | refusal {len(refusals)}",
             "by language and source:"] + [f"  {l} {k}: {n}" for (l, k), n in sorted(stats.items())] + \
            ["by situation:"] + [f"  {k}: {n}" for k, n in sorted(situations.items())]
    (OUT_DIR / "gemma_grounded_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'gemma_grounded_train.jsonl'} and {OUT_DIR / 'gemma_grounded_val.jsonl'}")


if __name__ == "__main__":
    main()
