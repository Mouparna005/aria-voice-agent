"""
Incremental Website Sync + IndicTrans2 Translator -> ChromaDB (vector_db).

Fetches updated pages from the Beas website (or CMS API when reachable), extracts
clean 1-3 sentence facts, translates new/changed English facts to Bengali and Hindi
using IndicTrans2, saves them to Backend/website_facts.csv, and incrementally
upserts them into ChromaDB without retraining Gemma or rebuilding the full DB.

Usage:
    python sync_website.py --limit 5 --no-translate --dry-run   # quick scrape test
    python sync_website.py --source auto                        # full sync + IndicTrans2
    python sync_website.py --url http://localhost:3000          # test against local Next.js
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_WEB_URL = "https://www.beasconsultancy.com"
DEFAULT_API_URL = "http://api.beasconsultancy.com/"
WEBSITE_FACTS_PATH = BASE_DIR / "website_facts.csv"
SYNC_STATE_PATH = BASE_DIR / "website_sync_state.json"
DEFAULT_TRANSLATOR_MODEL = "facebook/nllb-200-distilled-600M"

SEED_PATHS = (
    "/",
    "/about",
    "/services",
    "/industries",
    "/skills",
    "/casestudy",
    "/career",
    "/contact",
    "/blogs",
)
ALLOWED_PREFIXES = (
    "/about",
    "/services",
    "/industries",
    "/skills",
    "/casestudy",
    "/career",
    "/contact",
    "/blogs",
)
MAX_FACT_CHARS = 580
MIN_FACT_CHARS = 45
USER_AGENT = "BeasAriaSync/1.0 (+https://www.beasconsultancy.com)"


def _http_get(url: str, timeout: float = 8.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


def _api_reachable(api_url: str, timeout: float = 3.0) -> bool:
    try:
        _http_get(api_url, timeout=timeout)
        return True
    except Exception:
        return False


def _strip_html_fallback(raw_html: str) -> Tuple[str, str]:
    """Extract (title, clean_text) without BeautifulSoup if bs4 is missing."""
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.I | re.S)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1)).strip()) if title_m else ""
    cleaned = re.sub(
        r"<(script|style|noscript|nav|header|footer|aside|form|svg)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.I | re.S,
    )
    cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
    cleaned = html.unescape(cleaned)
    return title, cleaned


def _extract_page_text(raw_html: str) -> Tuple[str, str, List[str]]:
    """Return (title, clean_text, internal_links) from HTML."""
    links = re.findall(r'href=["\']([^"\']+)["\']', raw_html, flags=re.I)
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(raw_html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"]):
            tag.decompose()
        main = soup.find("main") or soup.body or soup
        text = main.get_text("\n", strip=True)
        return title, text, links
    except ImportError:
        title, text = _strip_html_fallback(raw_html)
        return title, text, links


def _discover_urls(base_url: str, limit: int = 80) -> List[str]:
    """Discover pages via sitemap.xml and crawl seed + internal links."""
    base = base_url.rstrip("/")
    parsed_base = urllib.parse.urlparse(base)
    urls: List[str] = []
    seen = set()
    queue: List[str] = []

    # 1. Seed queue from sitemap.xml (still crawl them so child links like /career/* and /blogs/* are found)
    try:
        xml_text = _http_get(f"{base}/sitemap.xml", timeout=6.0)
        root = ET.fromstring(xml_text)
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text:
                u = loc.text.strip().rstrip("/") or base
                p = urllib.parse.urlparse(u)
                if p.netloc == parsed_base.netloc and u not in queue:
                    queue.append(u)
    except Exception:
        pass

    # 2. Add explicit seed paths & crawl internal links
    for path in SEED_PATHS:
        u = f"{base}{path}".rstrip("/") or base
        if u not in queue:
            queue.append(u)
    while queue and len(urls) < limit:
        u = queue.pop(0)
        if u in seen:
            continue
        seen.add(u)
        urls.append(u)
        try:
            raw = _http_get(u, timeout=8.0)
            _, _, found_links = _extract_page_text(raw)
            for href in found_links:
                full = urllib.parse.urljoin(base + "/", href.split("#")[0])
                p = urllib.parse.urlparse(full)
                if p.netloc == parsed_base.netloc and any(p.path.startswith(pref) for pref in ALLOWED_PREFIXES):
                    clean_u = f"{p.scheme}://{p.netloc}{p.path}".rstrip("/") or base
                    if clean_u not in seen and clean_u not in queue:
                        queue.append(clean_u)
        except Exception:
            continue
    return urls[:limit]


def _chunk_facts(title: str, text: str, max_chars: int = MAX_FACT_CHARS) -> List[str]:
    """Split page text into clean 1-3 sentence facts within max_chars."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 25 and not re.match(r"^(home|about|services|contact|copyright|©)\b", ln, re.I)]
    joined = " ".join(lines)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if len(s.strip()) >= MIN_FACT_CHARS]
    if not sentences:
        return []

    facts: List[str] = []
    prefix = f"{title.split('|')[0].strip()}: " if title else ""
    buf = prefix
    for sent in sentences:
        if len(buf) + len(sent) + 1 <= max_chars:
            buf = f"{buf} {sent}".strip()
        else:
            if len(buf) >= MIN_FACT_CHARS:
                facts.append(buf)
            buf = f"{prefix}{sent}" if len(prefix) + len(sent) <= max_chars else sent[:max_chars]
    if len(buf) >= MIN_FACT_CHARS:
        facts.append(buf)
    return facts


def _normalize_brand(text: str, lang: str) -> str:
    """Keep brand terms consistent with answer_guard.py."""
    if lang == "bn":
        text = re.sub(r"বিয়াস|বেয়াস|বিয়াস্|বিইএএস|বিএএস", "বিয়াস", text)
    elif lang == "hi":
        text = re.sub(r"बियास|बीयस|बीएएस", "ब्यास", text)
    return text.strip()


class OfflineTranslator:
    """Ungated, offline-capable translator (facebook/nllb-200-distilled-600M) for EN -> BN / HI."""

    def __init__(self, model_name: str = DEFAULT_TRANSLATOR_MODEL):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cpu"

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Translator] Loading {self.model_name} on {self.device} ...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, src_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print(f"[Translator] Ready in {time.time() - t0:.1f}s")

    def translate_batch(self, sentences: List[str], tgt_lang: str, batch_size: int = 8) -> List[str]:
        """Translate English sentences to tgt_lang ('ben_Beng' or 'hin_Deva')."""
        if not sentences:
            return []
        self.load()
        import torch

        results: List[str] = []
        short = "bn" if tgt_lang.startswith("ben") else "hi"
        bos_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i : i + batch_size]
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=bos_id,
                    max_new_tokens=256,
                    num_beams=2,
                )
            decoded = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
            results.extend(_normalize_brand(t, short) for t in decoded)
        return results


def _load_existing_csv(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with open(path, mode="r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = (row.get("id") or "").strip()
            if rid:
                rows[rid] = row
    return rows


def _save_csv(path: Path, rows: List[Dict[str, str]]):
    fields = ["id", "category", "fact_en", "fact_bn", "fact_hi", "link"]
    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})


def run_sync(args: argparse.Namespace) -> int:
    source_mode = args.source
    if source_mode == "auto":
        if _api_reachable(DEFAULT_API_URL, timeout=3.0):
            print(f"[Sync] CMS API reachable at {DEFAULT_API_URL}, using web crawl + API metadata.")
        else:
            print(f"[Sync] CMS API unreachable from this machine; using public site {args.url}")

    urls = _discover_urls(args.url, limit=args.limit)
    print(f"[Sync] Discovered {len(urls)} page(s) from {args.url}")

    prev_state: Dict[str, Dict[str, Any]] = {}
    if SYNC_STATE_PATH.exists() and not args.force:
        prev_state = json.loads(SYNC_STATE_PATH.read_text(encoding="utf-8"))

    existing_rows = _load_existing_csv(WEBSITE_FACTS_PATH)
    translator = None if args.no_translate else OfflineTranslator(args.model)

    all_rows: Dict[str, Dict[str, str]] = dict(existing_rows)
    changed_rows: List[Dict[str, str]] = []
    removed_refs: List[str] = []
    new_state: Dict[str, Dict[str, Any]] = dict(prev_state)

    for url in urls:
        try:
            raw = _http_get(url, timeout=8.0)
        except Exception as exc:
            print(f"[Sync] Skip {url}: {exc}")
            continue
        title, text, _ = _extract_page_text(raw)
        facts = _chunk_facts(title, text)
        if not facts:
            continue
        digest = hashlib.sha256("\n".join(facts).encode("utf-8")).hexdigest()[:16]
        if not args.force and prev_state.get(url, {}).get("hash") == digest:
            continue

        rel_path = urllib.parse.urlparse(url).path or "/"
        url_tag = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:8]
        old_ids = prev_state.get(url, {}).get("ids", [])
        for oid in old_ids:
            all_rows.pop(oid, None)
            removed_refs.append(oid)

        if translator is not None:
            bn_list = translator.translate_batch(facts, "ben_Beng")
            hi_list = translator.translate_batch(facts, "hin_Deva")
        else:
            bn_list = [""] * len(facts)
            hi_list = [""] * len(facts)

        page_ids: List[str] = []
        for idx, (en, bn, hi) in enumerate(zip(facts, bn_list, hi_list), start=1):
            rid = f"WEB_{url_tag}_{idx}"
            row = {
                "id": rid,
                "category": "Website Sync",
                "fact_en": en,
                "fact_bn": bn,
                "fact_hi": hi,
                "link": rel_path,
            }
            all_rows[rid] = row
            changed_rows.append(row)
            page_ids.append(rid)

        new_state[url] = {"hash": digest, "ids": page_ids, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"[Sync] {rel_path}: {len(facts)} fact(s) prepared")

    print(f"[Sync] Summary: {len(changed_rows)} new/updated fact(s), {len(removed_refs)} replaced.")
    if args.dry_run:
        for sample in changed_rows[:5]:
            print("  ->", sample["id"], sample["link"], "| EN:", sample["fact_en"][:110])
        return 0

    if changed_rows or removed_refs:
        _save_csv(WEBSITE_FACTS_PATH, list(all_rows.values()))
        SYNC_STATE_PATH.write_text(json.dumps(new_state, indent=2, ensure_ascii=False), encoding="utf-8")
        from agent.vector_store import KnowledgeIndex

        kb = KnowledgeIndex()
        kb.initialize()
        upserted = kb.upsert_facts(changed_rows, remove_refs=removed_refs)
        print(f"[Sync] Saved {WEBSITE_FACTS_PATH.name} and upserted {upserted} vector entries into ChromaDB.")
    else:
        print("[Sync] Website is already up to date.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Incremental Beas website sync + IndicTrans2 -> ChromaDB")
    parser.add_argument("--source", choices=("auto", "web", "api"), default="auto")
    parser.add_argument("--url", default=DEFAULT_WEB_URL, help="Website base URL (e.g. https://www.beasconsultancy.com or http://localhost:3000)")
    parser.add_argument("--limit", type=int, default=250, help="Max pages to scan")
    parser.add_argument("--model", default=DEFAULT_TRANSLATOR_MODEL, help="HuggingFace NLLB-200 model ID")
    parser.add_argument("--no-translate", action="store_true", help="Skip IndicTrans2 translation (English only)")
    parser.add_argument("--dry-run", action="store_true", help="Scrape/translate without writing CSV or ChromaDB")
    parser.add_argument("--force", action="store_true", help="Re-process pages even if content hash is unchanged")
    args = parser.parse_args()
    raise SystemExit(run_sync(args))


if __name__ == "__main__":
    main()

