"""
crew.py
───────
Orchestrates the Alpha MAS four-agent sequential pipeline using a local
Ollama LLM (no OpenAI / API key required).

Architecture
────────────
  news_fetcher  →  news_stocks_analyzer  →  stock_predictor  →  risk_manager
       ↕                   ↕                       ↕                  ↕
                     memory_store/   (FAISS — shared across ALL agents)
"""

import os
from pathlib import Path

from crewai     import Crew, Process, LLM
from dotenv     import load_dotenv

from agents      import StocksAgents
from tasks       import StocksTasks
from memory_utils import memory_stats   # zero crewai deps — safe for app.py

load_dotenv()

# ── Directory bootstrap ───────────────────────────────────────────────────────
Path("./output").mkdir(exist_ok=True)
Path("./memory_store").mkdir(exist_ok=True)

__all__ = ["build_crew", "memory_stats"]


# ── Crew factory ──────────────────────────────────────────────────────────────
def build_crew(
    timeframe:   str = "2 hours",
    ollama_model: str = "ollama/llama3.2:3b",
    ollama_url:   str = "http://localhost:11434",
) -> Crew:
    """
    Builds and returns a fully configured Crew backed by a local Ollama model.
    Called only from run_crew.py (subprocess) — never from app.py directly.

    Parameters
    ──────────
    timeframe    : Signal window passed to the stock_predictor task.
    ollama_model : Ollama model string, e.g. 'ollama/llama3.2:3b'
    ollama_url   : Ollama server base URL, default 'http://localhost:11434'
    """
    llm = LLM(
        model=ollama_model,
        base_url=ollama_url,
        temperature=0,
    )

    agents = StocksAgents()
    tasks  = StocksTasks()

    news_fetcher = agents.news_fetcher(llm)
    analyzer     = agents.news_stocks_analyzer(llm)
    predictor    = agents.stock_predictor(llm)
    risk_manager = agents.Risk_Manager(llm)

    fetch_task      = tasks.news_fetcher_task(news_fetcher)
    analysis_task   = tasks.news_stocks_analyzer_task(analyzer,  [fetch_task])
    prediction_task = tasks.stock_predictor_task(predictor,       [analysis_task],
                                                  timeframe=timeframe)
    risk_task       = tasks.risk_manager_task(risk_manager,       [prediction_task])

    return Crew(
        agents=[news_fetcher, analyzer, predictor, risk_manager],
        tasks=[fetch_task, analysis_task, prediction_task, risk_task],
        verbose=True,
        llm=llm,
        process=Process.sequential,
    )


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    crew    = build_crew()
    results = crew.kickoff()

    print("\n" + "═" * 60)
    print("  Real-Time Market Predictions")
    print("═" * 60)
    print(results)

    stats = memory_stats()
    print(f"\n  Memory : {stats['total']} entries | {stats['by_category']}")
