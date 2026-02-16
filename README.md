# ⚡ Alpha MultiAgent System

An AI-powered stock trading intelligence platform built with **CrewAI**, **FAISS memory**, and **Streamlit**.  
Four specialized agents collaborate in sequence — and every agent reads from and writes to a **shared persistent memory store**, so each run learns from all previous runs.

---

## 🗂️ Project Structure

```
alpha_mas/
├── app.py                  ← Streamlit GUI  (run this)
├── crew.py                 ← Crew orchestration + memory_stats()
├── agents.py               ← Agent definitions  (all wired to memory)
├── tasks.py                ← Task definitions   (3-step memory protocol)
├── utils.py                ← NYSE market-hours helper
├── requirements.txt
├── .env.example
│
├── tools/
│   ├── __init__.py
│   ├── finance_tools.py    ← Yahoo Finance + Finnhub tools
│   ├── search_tools.py     ← Serper.dev Google News search
│   └── memory_tools.py     ← FAISS-backed persistent memory (4 tools)
│
├── output/                 ← Auto-created; JSON results per run
│   ├── news.json
│   ├── news_stocks_analysis.json
│   ├── signals.json
│   └── risk_assessment.json
│
└── memory_store/           ← Auto-created; persists across ALL runs
    ├── faiss.index         ← Float vectors (pickle)
    ├── metadata.pkl        ← Entry text + metadata
    └── vocab.pkl           ← TF-IDF vocabulary
```

---

## 🤖 Agents & Memory Integration

| Agent | Role | Domain Tools | Memory |
|-------|------|-------------|--------|
| **Financial News Radar** | Fetches breaking news | `search_internet` | search → save (`category: news`) |
| **Quantitative Impact Analyst** | Sentiment + technical scores | `search_internet`, `fetch_historical_prices`, `analyze_technical`, `fetch_predictions` | search → save (`category: analysis`) |
| **Algorithmic Trading Strategist** | Entry/exit signals | `fetch_historical_prices`, `fetch_realtime_quote`, `analyze_technical`, `fetch_predictions` | search → save (`category: signal`) |
| **Risk Management Specialist** | Risk scores + hedging | `fetch_historical_prices`, `analyze_technical`, `fetch_predictions` | search → save (`category: risk`) |

---

## 🧠 Memory Architecture

```
memory_store/
  ├── vocab.pkl        TF-IDF vocabulary built incrementally over all stored text
  ├── faiss.index      L2-normalised float vectors (one per entry)
  └── metadata.pkl     [{id, text, timestamp, category, ticker, source}, ...]
```

### Memory tools (available to all agents)

| Tool | Description |
|------|-------------|
| `save_memory(entry)` | Stores text + metadata. Deduplicates by MD5. |
| `search_memory(query)` | Cosine-similarity search. Supports `category` + `ticker` filters. |
| `list_recent_memories(n)` | Returns N most recent entries. |
| `clear_memory("CONFIRM")` | Permanently wipes the store. |

### 3-Step memory protocol (every task)
1. **RECALL** — `search_memory` for prior context before doing any external work  
2. **WORK** — carry out core analysis / fetch / predict  
3. **PERSIST** — `save_memory` with `{text, category, ticker, source}`

---

## 🖥️ Streamlit GUI Tabs

| Tab | Contents |
|-----|----------|
| 🎯 Trading Signals | Buy/Sell badges, entry price, target, stop-loss, confidence, rationale |
| 📰 News Feed | Headlines, affected tickers, source, timestamp |
| 📊 Market Analysis | Sentiment score, technical urgency bar, expected move % |
| 🛡️ Risk Assessment | Risk score bar (1-5), trend indicator, hedging recommendation |
| 🧠 Memory Store | Stats, live search, recent entries, ticker breakdown, clear memory |
| 🖥️ Agent Logs | Full CrewAI stdout + download button |

---

## 🚀 Quick Start

```bash
# 1 — Install
pip install -r requirements.txt

# 2 — Configure
cp .env.example .env
# Edit .env — fill in 3 keys (see below)

# 3 — Launch GUI
streamlit run app.py

# OR run from CLI
python crew.py
```

### Required API keys

| Key | Where to get it |
|-----|-----------------|
| `OPENAI_API_KEY` | [openrouter.ai](https://openrouter.ai) (or OpenAI directly) |
| `SERPER_API_KEY` | [serper.dev](https://serper.dev) |
| `FINNHUB_API_KEY` | [finnhub.io](https://finnhub.io) |

---

## 🐛 Bugs Fixed (from original source)

| File | Bug | Fix |
|------|-----|-----|
| `crew.py` | Missing comma before `process=Process.sequential` (SyntaxError) | Added comma |
| `utils.py` | `is_market_open(self)` — spurious `self` on a module-level function | Removed `self` |
| `finance_tools.py` | `.astype('int64') // 10**9` returned a pandas Index, not a list | Added `.tolist()` |
| `requirements.txt` | `faiss` is not a valid pip package | Changed to `faiss-cpu` |
| `requirements.txt` | Missing `streamlit`, `pytz` | Added |
| `tools/` | No `__init__.py` — relative imports failed | Created |
| `memory_tools.py` | File was completely empty | Fully implemented |

---

## ⚠️ Disclaimer

For **educational and research purposes only**. Not financial advice.
