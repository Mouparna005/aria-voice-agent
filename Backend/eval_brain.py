#!/usr/bin/env python3
"""
Accuracy and speed test of the brain, through the REAL pipeline (same code path as a call, text in,
no microphone, no speech output).

    python eval_brain.py                         1 question per record per language (~490 questions)
    python eval_brain.py --per-record 2          more phrasings
    python eval_brain.py --langs bn-IN --limit 40
    python eval_brain.py --transcripts 150       also 150 real mis-heard transcripts from missed_questions.csv

For every question it records:
    correct      the spoken answer carries the dataset answer (names, numbers, the asked-for entity)
                 and contains nothing that is not in the facts
    source       brain (Gemma's own words, checked) | brain_fact_fallback (the check replaced Gemma's
                 sentence with the fact) | retry / declined (no answer)
    times        brain first token, first answer sentence, whole turn (search + brain), tokens/s

Out-of-domain questions are also asked: those must NOT be answered.

Writes eval_results/eval_<date>_<time>.csv and prints a summary.
Speech-to-text and Piper time are NOT included: add about 1-1.5 s (ear) + 0.2-0.4 s (first Piper
sentence) for the time the caller waits.
"""
import argparse
import csv
import os
import random
import statistics
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "eval_results"
OUT_DIR.mkdir(exist_ok=True)
# Keep the real missed_questions.csv clean: this test logs to its own file
os.environ.setdefault("AGENT_MISSED_LOG", str(OUT_DIR / "eval_missed_log.csv"))
sys.path.insert(0, str(BASE_DIR))
csv.field_size_limit(10 ** 9)

from agent import brain_prompts as bp                                  # noqa: E402
from agent import answer_guard as guard                                # noqa: E402
from agent.realtime_pipeline import RealtimeVoicePipeline, LLM_WAIT_FILLERS  # noqa: E402

COLUMNS = {"bn-IN": ("question_bn", "answer_bn"), "hi-IN": ("question_hi", "answer_hi"), "en-IN": ("question", "answer")}
OUT_OF_DOMAIN = {
    "bn-IN": ["আজকের আবহাওয়া কেমন?", "তাজমহল কে তৈরি করেছিলেন?", "বিয়াস কি ওষুধ বিক্রি করে?"],
    "hi-IN": ["आज मौसम कैसा है?", "ताजमहल किसने बनवाया था?", "क्या ब्यास दवाइयाँ बेचती है?"],
    "en-IN": ["What is the weather today?", "Who built the Taj Mahal?", "Does Beas sell medicines?"],
}
NO_ANSWER_SOURCES = {"retry", "declined", "forward", "irrelevant_filtered"}


def pct(n, d):
    return f"{100.0 * n / d:5.1f}%" if d else "  n/a"


def p90(values):
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(0.9 * (len(values) - 1))))]


def run_question(base, question, lang):
    session = base.new_session()            # fresh conversation: no history, no pending offers
    fillers = set(LLM_WAIT_FILLERS.values())
    start = time.time()
    first_sentence_sec, done, guard_lines, spoken = None, {}, [], []
    for ev in session.stream_turn(text_input=question, language_code=lang, synthesize=False):
        if ev["type"] == "sentence_chunk" and ev["text"] not in fillers:
            spoken.append(ev["text"])
            if first_sentence_sec is None:
                first_sentence_sec = round(time.time() - start, 3)
        elif ev["type"] == "brain_step" and ev.get("step") == "answer_guard":
            guard_lines += ev.get("log_lines", [])
        elif ev["type"] == "turn_done":
            done = ev
        elif ev["type"] == "error":
            done = {"answer_source": "error", "full_response": ev.get("error", "")}
    stats = dict(getattr(base.brain.brain, "last_stats", {}) or {})
    return {
        "source": done.get("answer_source", ""),
        "answer": (done.get("full_response") or " ".join(spoken)).strip(),
        "turn_sec": round(time.time() - start, 3),
        "first_sentence_sec": first_sentence_sec,
        "first_token_sec": stats.get("first_token_sec"),
        "tokens_per_sec": stats.get("tokens_per_sec"),
        "prompt_tokens": stats.get("prompt_tokens"),
        "cached_prompt_tokens": stats.get("cached_prompt_tokens"),
        "output_tokens": stats.get("output_tokens"),
        "guard": " | ".join(g.split("] ", 2)[-1] for g in guard_lines),
    }


def judge(result, expected, question, lang):
    """Correct = the answer carries the dataset answer and adds nothing that is not in it."""
    if expected is None:                                # out-of-domain: must not be answered
        return result["source"] in NO_ANSWER_SOURCES
    if result["source"] == "language_switched":
        # "Can you speak Hindi?" -> the agent switches to Hindi and says so: a correct reply
        return RealtimeVoicePipeline.parse_language_choice(question) is not None
    if result["source"] in NO_ANSWER_SOURCES or result["source"] == "error" or not result["answer"]:
        return False
    answer = result["answer"]
    for pitch_start in ("Would you like", "আপনি কি", "क्या आप"):   # the upsell question is not part of the answer
        if pitch_start in answer:
            answer = answer.split(pitch_start)[0].strip()
    first = (bp.split_sentences(answer) or [answer])[0]
    covers = guard.covers_fact(first, bp.clip_fact(expected), question, lang)["ok"]
    extra = guard.unsupported_words(answer, [expected], question, lang)
    return covers and not extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-record", type=int, default=1, help="question phrasings per record and language")
    ap.add_argument("--langs", default="bn-IN,hi-IN,en-IN")
    ap.add_argument("--limit", type=int, default=0, help="only the first N records (0 = all)")
    ap.add_argument("--transcripts", type=int, default=0, help="also N real transcripts from missed_questions.csv")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)
    langs = [bp.norm_lang(l) for l in args.langs.split(",") if l.strip()]

    print("Loading the pipeline (search + brain; the ear and voice are not used) ...")
    base = RealtimeVoicePipeline(auto_load_llm=False)
    base.brain.brain.load_model()
    records = base.retriever.records[: args.limit or None]

    cases = []   # (lang, question, expected answer or None, kind)
    for rec in records:
        for lang in langs:
            q_col, a_col = COLUMNS[lang]
            qs = [q.strip() for q in (rec.get(q_col) or "").split("|") if q.strip()]
            if qs and (rec.get(a_col) or "").strip():
                for q in random.sample(qs, min(args.per_record, len(qs))):
                    cases.append((lang, q, rec[a_col], "dataset"))
    if args.transcripts and (BASE_DIR / "missed_questions.csv").exists():
        rows = list(csv.DictReader(open(BASE_DIR / "missed_questions.csv", encoding="utf-8-sig")))
        random.shuffle(rows)
        added = 0
        for row in rows:
            lang, q = bp.norm_lang(row.get("language")), (row.get("question") or "").strip()
            if lang not in langs or len(q.split()) < 2:
                continue
            m = base.retriever.search(q)
            if m and m.get("accepted") and m["score"] >= 0.95 and (m["record"].get(COLUMNS[lang][1]) or "").strip():
                cases.append((lang, q, m["record"][COLUMNS[lang][1]], "transcript"))
                added += 1
                if added >= args.transcripts:
                    break
    for lang in langs:
        cases += [(lang, q, None, "out_of_domain") for q in OUT_OF_DOMAIN[lang]]

    out_path = OUT_DIR / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    fields = ["lang", "kind", "question", "correct", "source", "answer", "expected", "first_token_sec",
              "first_sentence_sec", "turn_sec", "tokens_per_sec", "prompt_tokens", "cached_prompt_tokens", "output_tokens", "guard"]
    results = []
    print(f"Asking {len(cases)} questions ...\n")
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n, (lang, q, expected, kind) in enumerate(cases, 1):
            r = run_question(base, q, lang)
            r.update(lang=lang, kind=kind, question=q, expected=(expected or "")[:300],
                     correct=judge(r, expected, q, lang))
            results.append(r)
            writer.writerow({k: r.get(k) for k in fields})
            mark = "OK " if r["correct"] else "BAD"
            print(f"[{n}/{len(cases)}] {mark} {lang} {r['source']:<20} {r['turn_sec']:5.2f}s | {q[:60]}")

    print("\n" + "=" * 100)
    print(f"{'':10}{'questions':>10}{'correct':>9}{'brain':>9}{'fallback':>10}{'no answer':>11}"
          f"{'1st token':>11}{'1st sent.':>11}{'turn p90':>10}{'tok/s':>8}{'prompt':>8}")
    for lang in langs + ["ALL"]:
        rows = [r for r in results if r["kind"] != "out_of_domain" and (lang == "ALL" or r["lang"] == lang)]
        if not rows:
            continue
        n = len(rows)
        ft = [r["first_token_sec"] for r in rows if r["first_token_sec"]]
        fs = [r["first_sentence_sec"] for r in rows if r["first_sentence_sec"]]
        ts = [r["turn_sec"] for r in rows]
        tps = [r["tokens_per_sec"] for r in rows if r["tokens_per_sec"]]
        pt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
        print(f"{lang:10}{n:>10}{pct(sum(r['correct'] for r in rows), n):>9}"
              f"{pct(sum(r['source'] == 'brain' for r in rows), n):>9}"
              f"{pct(sum(r['source'] == 'brain_fact_fallback' for r in rows), n):>10}"
              f"{pct(sum(r['source'] in NO_ANSWER_SOURCES for r in rows), n):>11}"
              f"{(statistics.mean(ft) if ft else 0):>10.2f}s{(statistics.mean(fs) if fs else 0):>10.2f}s"
              f"{p90(ts):>9.2f}s{(statistics.mean(tps) if tps else 0):>8.1f}{(int(statistics.mean(pt)) if pt else 0):>8}")
    ood = [r for r in results if r["kind"] == "out_of_domain"]
    print(f"\nOut-of-domain questions correctly NOT answered: {sum(r['correct'] for r in ood)}/{len(ood)}")
    wrong = [r for r in results if not r["correct"]]
    if wrong:
        print(f"\nFirst {min(15, len(wrong))} problems (all in {out_path.name}):")
        for r in wrong[:15]:
            print(f"  [{r['lang']}] {r['question'][:70]}\n      -> {r['source']}: {r['answer'][:110]}"
                  + (f"\n      check: {r['guard'][:110]}" if r["guard"] else ""))
    print("\nTargets: correct >= 98%, fallback <= 15%, first answer sentence <= 2.5s, turn p90 <= 4s "
          "(+ ear ~1.2s + Piper ~0.3s = 3-5s for the caller).")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
