"""
End-to-end check of the agent in TEXT mode: question matcher -> vector database -> local brain.
No microphone and no speech; everything runs locally (brain: Gemma 4 E2B on ONNX Runtime).
Run from D:\\Agent_AI:   python scripts\\check_agent.py

Each test lists the question, which layer should answer it, and words a correct reply should contain.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.realtime_pipeline import RealtimeVoicePipeline, BRAIN_MODE

OPEN = BRAIN_MODE == "open"     # open: the brain may also answer from its own knowledge
NO_ANSWER = "no answer"         # any of: retry ("say it in other words"), declined (offer), forward

# (question, expected layer, words a correct reply should contain - any one of them)
TESTS = [
    # Layer 1: exact dataset matches
    ("ভারতের রাজধানী কী?", "dataset", ["নয়াদিল্লি"]),
    ("তুমি কেমন আছো?", "dataset", ["ভালো"]),
    ("भारत का राष्ट्रीय पक्षी क्या है?", "dataset", ["मोर"]),
    ("What is the capital of West Bengal?", "dataset", ["Kolkata"]),
    ("Hello", "dataset", ["Hello"]),
    # Layer 2: cross questions answered by the brain from the question dataset
    ("কলকাতা কোন রাজ্যের রাজধানী?", "brain", ["পশ্চিমবঙ্গ"]),
    ("শাহজাহান কী তৈরি করেছিলেন?", "brain", ["তাজমহল", "লালকেল্লা"]),
    ("कोलकाता किस राज्य की राजधानी है?", "brain", ["पश्चिम बंगाल"]),
    # Layer 2: answered from knowledge_facts.csv
    ("ভারতের সবচেয়ে ছোট রাজ্য কোনটি?", "brain", ["গোয়া"]),
    ("ভারতের প্রথম মহিলা রাষ্ট্রপতি কে ছিলেন?", "brain", ["প্রতিভা"]),
    ("ভারতীয় ক্রিকেট দলের প্রথম অধিনায়ক কে ছিলেন?", "brain", ["নাইডু"]),
    ("ভারতের জাতীয় খেলা কী?", "brain", ["হকি", "নেই"]),
    ("रवींद्रनाथ टैगोर को नोबेल पुरस्कार किस किताब के लिए मिला?", "brain", ["गीतांजलि"]),
    ("भारत का सबसे छोटा राज्य कौन सा है?", "brain", ["गोवा"]),
    ("Who was the first woman President of India?", "brain", ["Pratibha"]),
    ("What is the old name of Mumbai?", "brain", ["Bombay"]),
    ("Which city is called the Silicon Valley of India?", "brain", ["Bengaluru"]),
    # Not in the knowledge: in open mode the brain answers from its own knowledge, in facts mode it may not
    ("ভারতের বর্তমান প্রধানমন্ত্রী কে?", "brain" if OPEN else NO_ANSWER, ["মোদী", "মোদি"]),
    ("আকাশ নীল কেন?", "brain" if OPEN else NO_ANSWER, ["আলো", "বায়ুমণ্ডল"]),
    ("आसमान नीला क्यों है?", "brain" if OPEN else NO_ANSWER, ["प्रकाश", "वायुमंडल"]),
    # Layer 3: the brain does not know -> "say it in other words" (and later the support offer)
    ("What is the population of Kolkata?", NO_ANSWER, []),
]


def main():
    print(f"Starting the agent (brain mode: {BRAIN_MODE}) ...")
    pipeline = RealtimeVoicePipeline(auto_load_llm=True)
    print("=" * 78)

    ok = 0
    times = {"dataset": [], "brain": [], NO_ANSWER: []}
    for question, expected_layer, keywords in TESTS:
        t0 = time.time()
        reply, source, fact = "", "", ""
        for event in pipeline.stream_turn(text_input=question, synthesize=False):
            if event["type"] == "knowledge_retrieved":
                fact = event.get("ground_truth_fact", "")
            elif event["type"] == "turn_done":
                reply, source = event["full_response"], event["answer_source"]
            elif event["type"] == "error":
                reply, source = f"ERROR: {event['error']}", "error"
        elapsed = time.time() - t0
        layer = NO_ANSWER if source in ("retry", "declined", "forward") else source
        times.setdefault(layer, []).append(elapsed)

        layer_ok = layer == expected_layer
        words_ok = not keywords or any(k.lower() in reply.lower() for k in keywords)
        passed = layer_ok and words_ok
        ok += passed
        print(f"{'OK   ' if passed else 'CHECK'} {question}")
        print(f"        reply : {reply}")
        print(f"        layer : {source} (expected {expected_layer}) | {elapsed:.1f}s")
        if not passed and fact:
            print(f"        closest fact: {fact}")

    print("=" * 78)
    print(f"{ok}/{len(TESTS)} as expected")
    for layer in ("dataset", "brain", NO_ANSWER):
        if times.get(layer):
            print(f"  {layer:9}: {len(times[layer])} replies, average {sum(times[layer]) / len(times[layer]):.1f}s (text only, no speech)")
    print("CHECK means either a different layer answered or the expected word is missing: read the reply.")
    print("Every question the dataset did not answer exactly was also logged to missed_questions.csv.")


if __name__ == "__main__":
    main()
