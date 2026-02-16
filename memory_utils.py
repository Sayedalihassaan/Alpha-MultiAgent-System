"""
memory_utils.py
───────────────
Standalone memory helpers used by app.py at render time.

IMPORTANT: This file must NEVER import crewai, agents, tasks, or crew.
           Streamlit imports it on every page render — if crewai is imported
           here, its telemetry immediately tries to register SIGTERM/SIGINT
           signal handlers, which Python forbids outside the main thread,
           crashing with:
               ValueError: signal only works in main thread of the main interpreter

Only stdlib + pickle + pathlib are used here.
"""

import pickle
from pathlib import Path

MEMORY_DIR = Path("./memory_store")
META_FILE  = MEMORY_DIR / "metadata.pkl"


def memory_stats() -> dict:
    """
    Returns a summary of the current memory store state.
    Safe to call from any thread. Never raises — returns empty dict on error.
    """
    if not META_FILE.exists():
        return {"total": 0, "by_category": {}, "by_ticker": {}, "entries": []}

    try:
        with open(META_FILE, "rb") as f:
            metadata = pickle.load(f)
    except Exception:
        return {"total": 0, "by_category": {}, "by_ticker": {}, "entries": []}

    by_category: dict = {}
    by_ticker:   dict = {}

    for m in metadata:
        cat = m.get("category", "uncategorised")
        tkr = m.get("ticker", "")
        by_category[cat] = by_category.get(cat, 0) + 1
        if tkr:
            by_ticker[tkr] = by_ticker.get(tkr, 0) + 1

    return {
        "total":       len(metadata),
        "by_category": by_category,
        "by_ticker":   by_ticker,
        "entries":     list(reversed(metadata)),  # newest first
    }
