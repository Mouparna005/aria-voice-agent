import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import csv
import re
import time
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
# The embedder runs on ONNX Runtime from models_cache/multilingual-e5-small-onnx (agent/embed_onnx.py).
# The name is part of the database signature: keep it, or the database is rebuilt once.
EMBEDDER_NAME = os.getenv("AGENT_EMBEDDER", "intfloat/multilingual-e5-small")
DB_DIR = Path(os.getenv("AGENT_VECTOR_DB_DIR", str(BASE_DIR / "vector_db")))
KNOWLEDGE_PATH = Path(os.getenv("AGENT_KNOWLEDGE_PATH", str(BASE_DIR / "knowledge_facts.csv")))
WEBSITE_FACTS_PATH = Path(os.getenv("AGENT_WEBSITE_FACTS_PATH", str(BASE_DIR / "website_facts.csv")))
COLLECTION = "knowledge"
LANGS = ("en", "bn", "hi")
# Part of the signature: raise it when the code below puts different text in the database (one rebuild).
INDEX_VERSION = "keywords-1"


def keyword_lines(rec: Dict[str, str]) -> Dict[str, str]:
    """One search line per language from the "keywords" column: the project's title, then its words."""
    words: Dict[str, List[str]] = {lang: [] for lang in LANGS}
    for w in (rec.get("keywords") or "").split("|"):
        w = w.strip()
        if w:
            lang = "bn" if re.search(r"[\u0980-\u09FF]", w) else ("hi" if re.search(r"[\u0900-\u097F]", w) else "en")
            words[lang].append(w)
    titles = {"en": rec.get("case_title"), "bn": rec.get("case_title_bn"), "hi": rec.get("case_title_hi")}
    return {lang: ((titles[lang] or "").strip() + ": " if (titles[lang] or "").strip() else "") + ", ".join(words[lang])
            for lang in LANGS if words[lang]}


class KnowledgeIndex:
    """
    Vector database (Chroma) over everything the agent knows:
      - the question-and-answer dataset (every question phrasing, every answer and, for a case study,
        one line per language with its title and the words of the "keywords" column)
      - knowledge_facts.csv (one fact per row)
    each in English, Bengali and Hindi.

    The CSV files are the master copy. The database is rebuilt automatically whenever
    either file (or the embedding model) changes, so it is never edited by hand.
    """

    def __init__(self, embedder_name: Optional[str] = None, db_dir: Optional[Path] = None):
        self.embedder_name = embedder_name or EMBEDDER_NAME
        self.db_dir = Path(db_dir or DB_DIR)
        self.is_e5 = "e5" in self.embedder_name.lower()
        self.items: Dict[str, Dict[str, Any]] = {}   # ref -> {source, category, text{lang}, questions{lang}}
        self.source_paths: List[Path] = []
        self.model = None
        self.backend = ""
        self.collection = None
        self.is_initialized = False

    # ------------------------------------------------------------------ sources
    def _load_sources(self):
        from .retriever import MultilingualRetriever
        self.items, self.source_paths = {}, []

        loader = MultilingualRetriever()
        if loader.csv_path.exists():
            self.source_paths.append(loader.csv_path)
            for idx, rec in enumerate(loader._load_records()):
                sec = (rec.get("link") or "").strip()
                lnk = (rec.get("link_section") or "").strip()
                rec_id = (rec.get("id") or "").strip() or f"gen_{idx}"
                raw_cs = "\n".join(
                    val for val in (
                        (rec.get(k) or "").strip()
                        for k in (
                            "recomemded_casestudy",
                            "recomemdated_casestudy",
                            "recommended_casestudy",
                            "recommended_case_studies",
                            "recommended_service",
                            "recommended_services",
                            "recommended_industry",
                            "recommended_industries",
                        )
                    ) if val
                )
                self.items[f"Q{rec_id}"] = {
                    "source": "qa",
                    "category": rec.get("category", ""),
                    "text": {"en": rec.get("answer", ""), "bn": rec.get("answer_bn", ""), "hi": rec.get("answer_hi", "")},
                    "questions": {"en": rec.get("question", ""), "bn": rec.get("question_bn", ""), "hi": rec.get("question_hi", "")},
                    "keywords": keyword_lines(rec),
                    "link": sec or lnk,
                    "url": sec,
                    "link_section": lnk,
                    "recomemded_casestudy": raw_cs,
                }
        else:
            print(f"[Knowledge] Warning: question dataset not found at {loader.csv_path}")

        for fact_path in (KNOWLEDGE_PATH, WEBSITE_FACTS_PATH):
            if fact_path.exists():
                self.source_paths.append(fact_path)
                with open(fact_path, mode="r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        row = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k}
                        ref = row.get("id")
                        if ref and row.get("fact_en"):
                            sec = (row.get("link_section") or "").strip().strip('"').strip("'")
                            lnk = (row.get("link") or "").strip().strip('"').strip("'")
                            self.items[ref] = {
                                "source": "fact",
                                "category": row.get("category", ""),
                                "text": {"en": row.get("fact_en", ""), "bn": row.get("fact_bn", ""), "hi": row.get("fact_hi", "")},
                                "questions": {},
                                "link": sec or lnk,
                                "url": lnk,
                                "link_section": sec,
                            }
            elif fact_path == KNOWLEDGE_PATH:
                print(f"[Knowledge] Note: no extra facts file at {KNOWLEDGE_PATH}")

    def _signature(self) -> str:
        # The 32-bit ONNX model gives the same vectors as the original model, so it keeps the same
        # signature; the 8-bit copy gives slightly different vectors, so it triggers one rebuild.
        name = self.embedder_name + ("+int8" if getattr(self.model, "int8", False) else "")
        h = hashlib.sha1((name + "|" + INDEX_VERSION).encode("utf-8"))
        for path in self.source_paths:
            h.update(path.read_bytes())
        return h.hexdigest()

    # ---------------------------------------------------------------- embedding
    def _embed(self, texts: List[str], kind: str) -> List[List[float]]:
        if self.is_e5:  # e5 models expect these prefixes
            texts = [("query: " if kind == "query" else "passage: ") + t for t in texts]
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        return [[float(x) for x in v] for v in vectors]

    def _load_embedder(self):
        from .embed_onnx import OnnxEmbedder, ONNX_DIR
        if not OnnxEmbedder.available():
            raise FileNotFoundError(f"The search embedder is missing: {ONNX_DIR}")
        model = OnnxEmbedder()
        self.backend = "ONNX" + (" 8-bit" if model.int8 else "")
        return model

    # ----------------------------------------------------------------- building
    def initialize(self, force_rebuild: bool = False):
        if self.is_initialized and not force_rebuild:
            return
        import chromadb

        self._load_sources()
        if not self.items:
            print("[Knowledge] No knowledge to index.")
            return

        t0 = time.time()
        self.model = self._load_embedder()
        self.db_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.db_dir))
        signature_file = self.db_dir / "signature.txt"
        signature = self._signature()
        stored = signature_file.read_text(encoding="utf-8").strip() if signature_file.exists() else ""

        collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        if force_rebuild or stored != signature or collection.count() == 0:
            client.delete_collection(COLLECTION)
            collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
            ids, docs, metas = [], [], []
            for ref, item in self.items.items():
                for lang in LANGS:
                    for n, phrasing in enumerate((item["questions"].get(lang) or "").split("|")):
                        if phrasing.strip():
                            ids.append(f"{ref}-q-{lang}-{n}")
                            docs.append(phrasing.strip())
                            metas.append({"ref": ref, "lang": lang, "kind": "question"})
                    if item.get("keywords", {}).get(lang):
                        ids.append(f"{ref}-k-{lang}")
                        docs.append(item["keywords"][lang])
                        metas.append({"ref": ref, "lang": lang, "kind": "question"})
                    if (item["text"].get(lang) or "").strip():
                        ids.append(f"{ref}-t-{lang}")
                        docs.append(item["text"][lang].strip())
                        metas.append({"ref": ref, "lang": lang, "kind": item["source"]})
            for start in range(0, len(ids), 256):
                chunk = slice(start, start + 256)
                collection.add(ids=ids[chunk], embeddings=self._embed(docs[chunk], "passage"),
                               documents=docs[chunk], metadatas=metas[chunk])
            signature_file.write_text(signature, encoding="utf-8")
            print(f"[Knowledge] Vector database rebuilt: {len(ids)} entries from "
                  f"{', '.join(p.name for p in self.source_paths)} in {time.time() - t0:.1f}s | embedder: {self.backend}")
        else:
            print(f"[Knowledge] Vector database up to date: {collection.count()} entries "
                  f"(loaded in {time.time() - t0:.1f}s) | embedder: {self.backend}")

        self.collection = collection
        self.is_initialized = True

    # ---------------------------------------------------------------- searching
    def counts(self) -> Dict[str, int]:
        qa = sum(1 for i in self.items.values() if i["source"] == "qa")
        return {"qa_records": qa, "facts": len(self.items) - qa,
                "entries": self.collection.count() if self.collection is not None else 0}

    def search(self, query: str, top_n: int = 4, lang: Optional[str] = None) -> List[Dict[str, Any]]:
        """Closest knowledge items, best first, one row per item: {ref, source, score, matched_text}."""
        if not self.is_initialized:
            self.initialize()
        if not self.is_initialized or not (query or "").strip():
            return []
        from .retriever import normalize_text, tokenize, entities_conflict
        clean_query = normalize_text(query)
        vector = self._embed([clean_query or query.strip()], "query")[0]
        short_lang = (lang or "").split("-")[0].lower()
        where_filter = {"lang": short_lang} if short_lang in LANGS else None
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": min(30, self.collection.count()),
        }
        if where_filter:
            query_kwargs["where"] = where_filter
        res = self.collection.query(**query_kwargs)
        q_tokens = tokenize(query)
        best: Dict[str, Any] = {}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            score = 1.0 - float(dist)
            ref = meta["ref"]
            if entities_conflict(q_tokens, tokenize(doc)):
                continue
            if ref not in best or score > best[ref]["score"]:
                best[ref] = {"ref": ref, "source": self.items.get(ref, {}).get("source", ""),
                             "kind": meta.get("kind", ""),
                             "lang": meta.get("lang", ""),
                             "score": round(score, 3), "matched_text": doc}
        return sorted(best.values(), key=lambda h: -h["score"])[:top_n]

    def text_for(self, ref: str, lang_code: str) -> str:
        """The item's sentence in the requested language ('bn-IN', 'hi-IN', 'en-IN'), English as fallback."""
        text = self.items.get(ref, {}).get("text", {})
        short = (lang_code or "en").split("-")[0].lower()
        return text.get(short) or text.get("en") or ""

    def upsert_facts(self, rows: List[Dict[str, str]], remove_refs: Optional[List[str]] = None) -> int:
        """Incrementally upsert changed/new fact rows into ChromaDB and refresh the stored signature."""
        if not self.is_initialized:
            self.initialize()
        if not self.is_initialized or self.collection is None:
            return 0
        for ref in (remove_refs or []):
            for lang in LANGS:
                try:
                    self.collection.delete(ids=[f"{ref}-t-{lang}"])
                except Exception:
                    pass
            self.items.pop(ref, None)

        ids, docs, metas = [], [], []
        for row in rows:
            ref = (row.get("id") or "").strip()
            if not ref or not (row.get("fact_en") or "").strip():
                continue
            sec = (row.get("link_section") or "").strip().strip('"').strip("'")
            lnk = (row.get("link") or "").strip().strip('"').strip("'")
            self.items[ref] = {
                "source": "fact",
                "category": (row.get("category") or "").strip(),
                "text": {
                    "en": (row.get("fact_en") or "").strip(),
                    "bn": (row.get("fact_bn") or "").strip(),
                    "hi": (row.get("fact_hi") or "").strip(),
                },
                "questions": {},
                "link": sec or lnk,
                "url": lnk,
                "link_section": sec,
            }
            for lang in LANGS:
                txt = self.items[ref]["text"].get(lang, "")
                if txt:
                    ids.append(f"{ref}-t-{lang}")
                    docs.append(txt)
                    metas.append({"ref": ref, "lang": lang, "kind": "fact"})

        for start in range(0, len(ids), 256):
            chunk = slice(start, start + 256)
            self.collection.upsert(
                ids=ids[chunk],
                embeddings=self._embed(docs[chunk], "passage"),
                documents=docs[chunk],
                metadatas=metas[chunk],
            )
        self._load_sources()
        signature_file = self.db_dir / ".signature"
        signature_file.write_text(self._signature(), encoding="utf-8")
        return len(ids)

    def link_for(self, ref: str) -> str:
        """The item's redirect/reference link, if one was set in the dataset."""
        lnk = (self.items.get(ref, {}).get("link", "") or "").strip().strip('"').strip("'")
        return lnk if lnk.startswith(("/", "http://", "https://", "xpath:")) else ""

    def case_studies_for(self, ref: str) -> str:
        """The item's raw recommended case studies string, if present."""
        return self.items.get(ref, {}).get("recomemded_casestudy", "")