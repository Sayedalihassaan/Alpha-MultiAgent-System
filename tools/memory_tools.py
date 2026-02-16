"""
memory_tools.py
---------------
FAISS-backed long-term memory for CrewAI agents.

Agents can:
  • save()   – store any text (news, analysis, signals) with metadata
  • search() – retrieve the most semantically similar past memories
  • clear()  – wipe the memory store

Uses a simple TF-IDF-style bag-of-words embedding so there is NO
dependency on OpenAI Embeddings — works fully offline.
"""

import os
import json
import math
import time
import pickle
import hashlib
import re
from pathlib import Path
from typing import List, Dict, Any
from crewai.tools import tool

# ── Storage path ──────────────────────────────────────────────────────────────
MEMORY_DIR  = Path("./memory_store")
INDEX_FILE  = MEMORY_DIR / "faiss.index"
META_FILE   = MEMORY_DIR / "metadata.pkl"
VOCAB_FILE  = MEMORY_DIR / "vocab.pkl"
VECTOR_DIM  = 256          # fixed embedding dimension
TOP_K       = 5            # default results to return


# ── Lightweight TF-IDF vectoriser (no external embeddings needed) ─────────────

def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_vocab(texts: List[str], max_vocab: int = VECTOR_DIM) -> Dict[str, int]:
    """Build a frequency-ranked vocabulary of size max_vocab."""
    freq: Dict[str, int] = {}
    for t in texts:
        for tok in _tokenize(t):
            freq[tok] = freq.get(tok, 0) + 1
    sorted_tokens = sorted(freq, key=lambda k: -freq[k])
    return {tok: idx for idx, tok in enumerate(sorted_tokens[:max_vocab])}


def _vectorize(text: str, vocab: Dict[str, int]) -> List[float]:
    """Return an L2-normalised TF vector of length VECTOR_DIM."""
    vec = [0.0] * VECTOR_DIM
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        if tok in vocab:
            vec[vocab[tok]] += 1.0
    # L2 normalise
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ── Persistence helpers ───────────────────────────────────────────────────────

def _load_store():
    """Load (vectors, metadata, vocab) from disk, or return empty defaults."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    vectors: List[List[float]] = []
    metadata: List[Dict[str, Any]] = []
    vocab: Dict[str, int] = {}

    if INDEX_FILE.exists():
        with open(INDEX_FILE, "rb") as f:
            vectors = pickle.load(f)
    if META_FILE.exists():
        with open(META_FILE, "rb") as f:
            metadata = pickle.load(f)
    if VOCAB_FILE.exists():
        with open(VOCAB_FILE, "rb") as f:
            vocab = pickle.load(f)

    return vectors, metadata, vocab


def _save_store(vectors, metadata, vocab):
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with open(INDEX_FILE, "wb") as f:
        pickle.dump(vectors, f)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)
    with open(VOCAB_FILE, "wb") as f:
        pickle.dump(vocab, f)


def _rebuild_index(vectors, metadata, vocab, new_text, new_meta):
    """Add a new entry, rebuild vocab over all texts, re-vectorise everything."""
    all_texts  = [m["text"] for m in metadata] + [new_text]
    new_vocab  = _build_vocab(all_texts)

    # Re-vectorise all existing entries with updated vocab
    new_vectors = [_vectorize(m["text"], new_vocab) for m in metadata]
    # Add the new entry
    new_vectors.append(_vectorize(new_text, new_vocab))
    metadata.append(new_meta)

    _save_store(new_vectors, metadata, new_vocab)
    return new_vectors, metadata, new_vocab


# ── CrewAI / LangChain tools ──────────────────────────────────────────────────

class MemoryTools:

    @tool("Save to agent memory")
    def save_memory(entry: str) -> str:
        """
        Persists a piece of information to the agent's long-term FAISS memory store.

        The entry should be a JSON string with the following optional fields:
            {
                "text":     "<the content to remember>",       # REQUIRED
                "category": "news | analysis | signal | risk", # optional
                "ticker":   "AAPL",                            # optional
                "source":   "news_fetcher"                     # optional
            }

        Plain text strings are also accepted (stored as-is with no metadata).

        Returns a confirmation message with the assigned memory ID.
        """
        try:
            # Accept both JSON and plain text
            try:
                data = json.loads(entry)
                if not isinstance(data, dict):
                    data = {"text": str(data)}
            except (json.JSONDecodeError, ValueError):
                data = {"text": str(entry)}

            text = data.pop("text", "").strip()
            if not text:
                return "ERROR: 'text' field is empty — nothing saved."

            # Stable ID so the same content is not saved twice
            mem_id = hashlib.md5(text.encode()).hexdigest()[:8]

            vectors, metadata, vocab = _load_store()

            # Duplicate check
            if any(m.get("id") == mem_id for m in metadata):
                return f"Memory '{mem_id}' already exists — skipping duplicate."

            new_meta = {
                "id":        mem_id,
                "text":      text,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                **data          # category, ticker, source, etc.
            }

            _rebuild_index(vectors, metadata, vocab, text, new_meta)
            return f"Saved to memory (id={mem_id}, total={len(metadata)+1} entries)"

        except Exception as exc:
            return f"ERROR saving memory: {exc}"

    # ─────────────────────────────────────────────────────────────────────────

    @tool("Search agent memory")
    def search_memory(query: str) -> str:
        """
        Searches the agent's long-term FAISS memory store for entries semantically
        similar to the given query string.

        Optionally, pass a JSON string to filter by category or ticker:
            {
                "query":    "Fed rate decision",
                "category": "news",
                "ticker":   "AAPL",
                "top_k":    3
            }

        Returns the top matching memory entries as a formatted string.
        """
        try:
            # Accept plain text or JSON
            try:
                params = json.loads(query)
                if not isinstance(params, dict):
                    params = {"query": str(params)}
            except (json.JSONDecodeError, ValueError):
                params = {"query": str(query)}

            q_text     = params.get("query", "").strip()
            filter_cat = params.get("category", "").lower()
            filter_tkr = params.get("ticker",   "").upper()
            top_k      = int(params.get("top_k", TOP_K))

            if not q_text:
                return "ERROR: 'query' is empty."

            vectors, metadata, vocab = _load_store()

            if not vectors:
                return "Memory store is empty — no results."

            q_vec = _vectorize(q_text, vocab)

            # Score every entry
            scored = []
            for vec, meta in zip(vectors, metadata):
                # Optional filters
                if filter_cat and meta.get("category", "").lower() != filter_cat:
                    continue
                if filter_tkr and meta.get("ticker", "").upper() != filter_tkr:
                    continue
                score = _cosine(q_vec, vec)
                scored.append((score, meta))

            if not scored:
                return "No matching memories found for the given query/filters."

            scored.sort(key=lambda x: -x[0])
            top   = scored[:top_k]
            lines = [f"Top {len(top)} memory result(s) for '{q_text}':\n"]

            for rank, (score, meta) in enumerate(top, 1):
                parts = [
                    f"  #{rank} [id={meta.get('id','?')}  score={score:.3f}]",
                    f"     Date    : {meta.get('timestamp','N/A')}",
                ]
                if meta.get("category"):
                    parts.append(f"     Category: {meta['category']}")
                if meta.get("ticker"):
                    parts.append(f"     Ticker  : {meta['ticker']}")
                if meta.get("source"):
                    parts.append(f"     Agent   : {meta['source']}")
                parts.append(f"     Text    : {meta.get('text','')[:300]}")
                lines.append("\n".join(parts))

            return "\n\n".join(lines)

        except Exception as exc:
            return f"ERROR searching memory: {exc}"

    # ─────────────────────────────────────────────────────────────────────────

    @tool("List recent agent memories")
    def list_recent_memories(n: str = "10") -> str:
        """
        Returns the N most recently stored memory entries (default 10).
        Pass a plain integer string, e.g. '5'.
        """
        try:
            count = int(str(n).strip()) if str(n).strip().isdigit() else 10
            _, metadata, _ = _load_store()

            if not metadata:
                return "Memory store is empty."

            recent = metadata[-count:][::-1]  # newest first
            lines  = [f"Last {len(recent)} memory entries:\n"]
            for i, meta in enumerate(recent, 1):
                cat = f"[{meta['category']}] " if meta.get("category") else ""
                lines.append(
                    f"  {i}. [id={meta.get('id','?')}] "
                    f"{meta.get('timestamp','?')}  "
                    f"{cat}"
                    f"{meta.get('text','')[:120]}..."
                )
            return "\n".join(lines)

        except Exception as exc:
            return f"ERROR listing memories: {exc}"

    # ─────────────────────────────────────────────────────────────────────────

    @tool("Clear agent memory store")
    def clear_memory(confirm: str = "") -> str:
        """
        Permanently deletes all stored memories.
        Pass the string 'CONFIRM' to proceed. Any other value will abort.
        """
        if str(confirm).strip().upper() != "CONFIRM":
            return (
                "Clear aborted. Pass 'CONFIRM' as the argument to permanently "
                "erase all memories."
            )
        try:
            for f in [INDEX_FILE, META_FILE, VOCAB_FILE]:
                if f.exists():
                    f.unlink()
            return "Memory store cleared successfully."
        except Exception as exc:
            return f"ERROR clearing memory: {exc}"
