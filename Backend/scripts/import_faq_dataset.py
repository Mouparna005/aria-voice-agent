"""
Imports FAQ & URL.csv into the agent's knowledge base:
  1. Backs up existing agent_dataset_bn.csv and knowledge_facts.csv
  2. Extracts and standardizes all questions, answers, and facts across EN, BN, HI
  3. Writes agent_dataset_bn.csv (for exact-match retriever)
  4. Writes knowledge_facts.csv (for Gemma brain facts retrieval)
  5. Rebuilds vector_db using multilingual-e5-small on ONNX
  6. Runs verification tests across all 3 languages

Usage:
  python scripts\\import_faq_dataset.py
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import re
import csv
import sys
import shutil
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

FAQ_CSV = BASE_DIR / "FAQ & URL.csv"
QA_DEST = BASE_DIR / "agent_dataset_bn.csv"
FACTS_DEST = BASE_DIR / "knowledge_facts.csv"

QA_BACKUP = BASE_DIR / "agent_dataset_bn_india_backup.csv"
FACTS_BACKUP = BASE_DIR / "knowledge_facts_india_backup.csv"


def clean_question(text: str) -> str:
    """Cleans question text, strips leading numbering/prefixes, splits multiple queries into '|' variants."""
    if not text:
        return ""
    text = text.replace("\r\n", " ").replace("\n", " ")
    # Split on commas that are followed by question tags or numbers
    parts = re.split(r",\s*(?=(?:[Qq]\s*\d+|প্রশ্ন\s*[\d১-৯]+|प्रश्न\s*[\d१-९\d]+|\b(?:what|when|where|who|how|why|is|does|can|কি|কী|কে|কোথায়|কবে|কেন|क्या|कहाँ|कब|कैसे|कौन)\b))", text, flags=re.IGNORECASE)
    cleaned_parts = []
    for p in parts:
        for sp in p.split("|"):
            # Strip prefixes like Q1. or প্রশ্ন ১. or 1.
            c = re.sub(r"^(?:[Qq]\s*\d+|প্রশ্ন\s*[\d১-৯]+|प्रश्न\s*[\d१-९\d]+|\d+)\s*[\.\:\-]*\s*", "", sp.strip(), flags=re.IGNORECASE)
            c = c.strip()
            if c and c not in cleaned_parts:
                cleaned_parts.append(c)
    return " | ".join(cleaned_parts) if cleaned_parts else text.strip()


def clean_text(text: str) -> str:
    if not text:
        return ""
    # Normalize excessive newlines/spaces
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def clean_category(text: str) -> str:
    c = re.sub(r"^\d+\.\s*", "", text.strip()).rstrip(":-").strip()
    return c or "General"


def main():
    if not FAQ_CSV.exists():
        print(f"[ERROR] Source file not found: {FAQ_CSV}")
        return 1

    print("=" * 60)
    print(" 🔄 Importing FAQ & URL.csv into Agent Knowledge Base")
    print("=" * 60)

    # 1. Backups
    if QA_DEST.exists() and not QA_BACKUP.exists():
        shutil.copy2(QA_DEST, QA_BACKUP)
        print(f"📦 Backed up {QA_DEST.name} -> {QA_BACKUP.name}")
    if FACTS_DEST.exists() and not FACTS_BACKUP.exists():
        shutil.copy2(FACTS_DEST, FACTS_BACKUP)
        print(f"📦 Backed up {FACTS_DEST.name} -> {FACTS_BACKUP.name}")

    # 2. Parse FAQ & URL.csv
    qa_records = []
    fact_records = []
    current_category = "General"

    with open(FAQ_CSV, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        row_id = 1
        for row in reader:
            q_en = (row.get("Question") or "").strip()
            a_en = (row.get("Answers") or "").strip()
            q_bn = (row.get("Question (Bengali)") or "").strip()
            a_bn = (row.get("Answers (Bengali)") or "").strip()
            q_hi = (row.get("Question (Hindi)") or "").strip()
            a_hi = (row.get("Answers (Hindi)") or "").strip()

            # Detect category/section rows (where question contains title but answer is empty)
            if q_en and not a_en:
                current_category = clean_category(q_en)
                continue

            # Skip empty rows
            if not q_en and not a_en:
                continue

            cleaned_q_en = clean_question(q_en)
            cleaned_q_bn = clean_question(q_bn) or cleaned_q_en
            cleaned_q_hi = clean_question(q_hi) or cleaned_q_en

            cleaned_a_en = clean_text(a_en)
            cleaned_a_bn = clean_text(a_bn) or cleaned_a_en
            cleaned_a_hi = clean_text(a_hi) or cleaned_a_en

            if not cleaned_a_en:
                continue

            qa_records.append({
                "id": str(row_id),
                "category": current_category,
                "question": cleaned_q_en,
                "answer": cleaned_a_en,
                "question_bn": cleaned_q_bn,
                "answer_bn": cleaned_a_bn,
                "question_hi": cleaned_q_hi,
                "answer_hi": cleaned_a_hi,
            })

            fact_records.append({
                "id": f"K{row_id:03d}",
                "category": current_category,
                "fact_en": cleaned_a_en,
                "fact_bn": cleaned_a_bn,
                "fact_hi": cleaned_a_hi,
            })

            row_id += 1

    print(f"✓ Parsed {len(qa_records)} valid Q&A / Knowledge records across {row_id - 1} entries.")

    # 3. Write agent_dataset_bn.csv
    qa_fields = ["id", "category", "question", "answer", "question_bn", "answer_bn", "question_hi", "answer_hi"]
    with open(QA_DEST, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=qa_fields)
        writer.writeheader()
        writer.writerows(qa_records)
    print(f"✓ Written {QA_DEST.name} ({len(qa_records)} records)")

    # 4. Write knowledge_facts.csv
    facts_fields = ["id", "category", "fact_en", "fact_bn", "fact_hi"]
    with open(FACTS_DEST, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=facts_fields)
        writer.writeheader()
        writer.writerows(fact_records)
    print(f"✓ Written {FACTS_DEST.name} ({len(fact_records)} records)")

    # 5. Rebuild Vector DB
    print("\n⚡ Rebuilding Vector DB (vector_db/) with multilingual-e5-small...")
    from agent.vector_store import KnowledgeIndex, DB_DIR
    index = KnowledgeIndex()
    index.initialize(force_rebuild=True)

    counts = index.counts()
    print("-" * 60)
    print(f"QA records indexed         : {counts.get('qa_records')}")
    print(f"Facts indexed              : {counts.get('facts')}")
    print(f"Total vector embeddings    : {counts.get('entries')}")
    print(f"Stored in folder           : {DB_DIR}")
    print("-" * 60)

    # 6. Verification test queries
    print("\n🧪 Running verification searches on the new Beas knowledge base:")
    test_queries = [
        ("English", "What is Beas Consultancy & Services?"),
        ("English", "Where is Beas headquartered?"),
        ("Bengali", "বিয়াস কনসালটেন্সি কবে প্রতিষ্ঠিত হয়?"),
        ("Bengali", "বিয়াসের সদর দপ্তর কোথায়?"),
        ("Hindi", "ब्यास की स्थापना कब हुई थी?"),
        ("Hindi", "ब्यास का मुख्यालय कहाँ है?"),
    ]

    for lang_name, query in test_queries:
        print(f"\n🔍 [{lang_name}] Query: \"{query}\"")
        hits = index.search(query, top_n=2)
        for i, hit in enumerate(hits, 1):
            short_ans = index.text_for(hit["ref"], "en-IN")
            short_ans_first_line = short_ans.splitlines()[0] if short_ans else ""
            print(f"   Hit {i} (score: {hit['score']:.3f}) [{hit['ref']} - {hit['source']}]: {short_ans_first_line[:80]}...")

    print("\n🎉 Done! New dataset is fully active in vector_db and exact-match retriever.")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
