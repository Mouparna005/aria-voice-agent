"""
Builds (or rebuilds) the vector database from the two CSV files:
    agent_dataset_bn.csv   - questions and approved answers
    knowledge_facts.csv    - extra facts, one sentence per row
Run from D:\\Agent_AI:   python scripts\\build_vector_db.py

The agent also rebuilds the database by itself at start-up whenever a CSV has changed,
so this script is for checking the result, or forcing a clean rebuild.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.vector_store import KnowledgeIndex, DB_DIR


def main():
    index = KnowledgeIndex()
    index.initialize(force_rebuild=True)
    if not index.is_initialized:
        print("Nothing was indexed. Check that the CSV files are in the project folder.")
        return
    c = index.counts()
    print("-" * 60)
    print(f"Question-and-answer records : {c['qa_records']}")
    print(f"Extra facts                 : {c['facts']}")
    print(f"Entries in the database     : {c['entries']}  (every phrasing, answer and fact, per language)")
    print(f"Stored in                   : {DB_DIR}")
    print("-" * 60)
    test_queries = [
        "What is Beas Consultancy & Services?",
        "Where is Beas headquartered?",
        "বিয়াস কনসালটেন্সি কবে প্রতিষ্ঠিত হয়?",
        "বিয়াসের মূল মানগুলি কী কী?",
        "ब्यास की स्थापना कब हुई थी?",
        "ब्यास का मुख्यालय कहाँ है?",
    ]
    for query in test_queries:
        print(f"\nTest search: {query}")
        for hit in index.search(query, top_n=2):
            short = index.text_for(hit['ref'], 'en-IN').splitlines()[0]
            print(f"   {hit['score']}  [{hit['ref']}] {short[:75]}...")


if __name__ == "__main__":
    main()
