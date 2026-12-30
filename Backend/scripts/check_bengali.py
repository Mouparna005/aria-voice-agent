"""
Checks the dataset lookup only (no microphone, no LLM, no Sarvam calls).
Run from D:\\Agent_AI:   python scripts\\check_bengali.py
Each test lists a question and the dataset id that should answer it
(None = not in the dataset, so no stored answer may be spoken).
"""
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.retriever import MultilingualRetriever, ACCEPT_SCORE

TESTS = [("তোমার নাম কি?",51),("ভারতবর্ষের রাজধানীর নাম কি?",1),("তুমি কি জানো ভারতবর্ষের রাজধানীর নাম কি?",1),("তুমি কি কি করতে পারো?",52),
("ভারতের কটি রাজ্য?",4),("ভারতবর্ষে কটি কেন্দ্রশাসিত অঞ্চল?",4),("ভারতবর্ষে মোট কতগুলো কেন্দ্রশাসিত অঞ্চল আছে?",4),("ভারতে কতগুলো রাজ্য আছে?",4),
("ভারতের জাতীয় সংগীত কী?",13),("ভারতের জাতীয় পশু কি?",7),("ভারতের জাতীয় পাখি কি?",8),("ভারতের জাতীয় ফুল কি?",9),("পশ্চিমবঙ্গের রাজধানী কোথায়?",37),("ভারতের রাজধানী কি?",1),
("ভারতের প্রথম প্রধানমন্ত্রী কে?",20),("ভারত কবে স্বাধীন হয়?",17),("তাজমহল কোথায়?",46),("তাজমহল কে বানিয়েছিলেন?",46),("জাতীয় পতাকায় কটা রং আছে?",15),("ভারতের টাকার নাম কি?",2),
("ভারতের জাতীয় সংগীত কে লিখেছেন?",13),("বন্দে মাতরম কে লিখেছেন?",14),("ভারতের প্রথম রাষ্ট্রপতি কে ছিলেন?",21),("ভারতের সবচেয়ে বড় রাজ্য কোনটি?",32),("দুর্গাপূজা",None),
("ভারতের মুদ্রা কি?",2),("জাতির জনক কে?",19),("আধার কার্ড কী?",30),("কলকাতা কোন রাজ্যের রাজধানী?",None),
("আমার নাম মৌপর্ণা, তোমার নাম কি?",None),
("ভারতবর্ষের প্রথম ক্রিকেটের ক্যাপ্টেন কে?",None),("ভারতবর্ষ কি?",None),("গাছের পাতার রং সবুজ কেন?",None),("৩ আর ২ যোগ করলে কত হয়?",None),
("ভারতের প্রথম মহিলা রাষ্ট্রপতি কে?",None),("পশ্চিমবঙ্গের মুখ্যমন্ত্রী কে?",None),("কলকাতার জনসংখ্যা কত?",None),("ভারতের প্রধানমন্ত্রী কে?",None),("ভারতের জাতীয় খেলা কী?",None),
("বাংলাদেশের রাজধানী কী?",None),("ভারতের জনসংখ্যা কত?",None),("তুমি কেমন আছো?",54),
("What is the capital of India?",1),("How many states are there in India?",4),("What is India?",None),("Hello",53),("Who is the prime minister of India?",None),
("who was the first prime minister of india",20),("What's your name?",51),("capital of west bengal",37),("What is the capital of Bangladesh?",None),("national animal of india",7),
("Who wrote the national anthem?",13),("when did india get independence",17),("In India, how many central rule states?",None),("ভারতের রাষ্ট্রপতি কে?",None),("What is the national game of India?",None),("Who was the first woman president of India?",None),("ভারতের সবচেয়ে ছোট রাজ্য কোনটি?",None),("ভারতের জাতীয় পশু",7),("জাতীয় পশু কী?",7),("ভারতের রাজধানী",1),("রাজধানী কী?",None),("পশ্চিমবঙ্গের সবচেয়ে বড় উৎসব কী?",43),("হোলি কী?",None),("who is the first president",21),("How many union territories are in India?",4),("what can you do",52),("who are you",51),("তুমি কে?",51),("Where is the Taj Mahal?",46),("who built the taj mahal",46),("ভারতের স্বাধীনতা দিবস কবে?",17),("প্রজাতন্ত্র দিবস কবে?",18),("ভারতের জাতীয় ফল কী?",10)]


def main():
    r = MultilingualRetriever()
    r.initialize()
    if not r.is_initialized:
        print("Retriever did not start. Check that the dataset CSV is in the project folder.")
        return

    wrong = missed = 0
    start = time.time()
    print("=" * 78)
    for query, expected in TESTS:
        m = r.search(query)
        got = int(m["record"]["id"]) if m and m["score"] >= ACCEPT_SCORE else None
        if got == expected:
            status = "OK   "
        elif got is None:
            status, missed = "MISS ", missed + 1
        else:
            status, wrong = "WRONG", wrong + 1
        lang = "bn-IN" if any("\u0980" <= ch <= "\u09ff" for ch in query) else "en-IN"
        print(f"{status} {query}")
        if got is not None:
            print(f"        id {got} (score {m['score']}) SPEAKS: {r.answer_for(m['record'], lang)}")
        elif m:
            print(f"        no stored answer (closest: \"{m['matched_text']}\", score {m['score']})")
        else:
            print("        no stored answer")
    elapsed_ms = (time.time() - start) * 1000 / len(TESTS)
    print("=" * 78)
    print(f"{len(TESTS)} questions | wrong answers: {wrong} | missed: {missed} | average lookup: {elapsed_ms:.1f} ms")
    print("WRONG = a stored answer to a different question would be spoken (must be 0).")
    print("MISS  = a dataset question was not recognised; add that phrasing to the CSV with ' | '.")


if __name__ == "__main__":
    main()
