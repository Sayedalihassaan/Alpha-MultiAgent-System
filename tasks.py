"""
tasks.py
────────
Task definitions for the Alpha MAS pipeline.

Memory contract (followed by every task)
─────────────────────────────────────────
STEP 1 — RECALL:   call search_memory with a relevant query before doing any
                   external work. This avoids redundant API calls and gives
                   historical context to the agent.

STEP 2 — WORK:     carry out the core analysis / fetching / prediction.

STEP 3 — PERSIST:  call save_memory with the key findings so that the next
                   task (and future runs) can benefit from this knowledge.
                   Always include the fields:
                     text, category, ticker (if applicable), source
"""

from crewai import Task
from datetime import datetime
from utils import is_market_open


class StocksTasks():

    # ── 1. News Fetcher Task ──────────────────────────────────────────────────
    def news_fetcher_task(self, agent):
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return Task(
            description=(
                f"Current time: {current_time}\n\n"

                "STEP 1 — RECALL\n"
                "Call search_memory with query 'recent market news' to check what headlines "
                "have already been recorded. Note any tickers that have been seen in the last "
                "4 hours to avoid re-fetching the same events.\n\n"

                "STEP 2 — FETCH\n"
                "Search the internet for market-moving news from the past 4 hours. "
                "Filter for events affecting publicly traded companies. "
                "Prioritise by source credibility and ticker mention frequency. "
                "Skip any headlines already present in memory.\n\n"

                "STEP 3 — PERSIST\n"
                "For each NEW news item found, call save_memory with a JSON payload:\n"
                "  {\n"
                "    \"text\":     \"<headline + one-line summary>\",\n"
                "    \"category\": \"news\",\n"
                "    \"ticker\":   \"<primary ticker>\",\n"
                "    \"source\":   \"news_fetcher\"\n"
                "  }"
            ),
            agent=agent,
            expected_output=(
                "List[Dict]: Minimum 3 news items — each with fields: "
                "timestamp, source, headline, affected_tickers, summary"
            ),
            output_file='./output/news.json'
        )

    # ── 2. News / Stocks Analyzer Task ───────────────────────────────────────
    def news_stocks_analyzer_task(self, agent, context):
        return Task(
            description=(
                "STEP 1 — RECALL\n"
                "For each ticker identified in the news task, call search_memory with a "
                "JSON query such as:\n"
                "  {\"query\": \"<ticker> sentiment analysis\", \"category\": \"analysis\"}\n"
                "Review prior sentiment scores and urgency ratings to understand the "
                "trend direction before computing new values.\n\n"

                "STEP 2 — ANALYSE\n"
                "For each affected ticker, compute:\n"
                "  1. Sentiment polarity  (-1.0 to +1.0 scale)\n"
                "  2. Historical volatility  (20-day)\n"
                "  3. Current RSI / MACD positioning\n"
                "  4. Volume spike detection\n"
                "Compare current readings to recalled memory values and note any "
                "significant divergences.\n\n"

                "STEP 3 — PERSIST\n"
                "For each ticker, call save_memory:\n"
                "  {\n"
                "    \"text\":     \"<ticker>: sentiment=<val>, urgency=<val>, "
                "expected_move=<val>%, confidence=<val>\",\n"
                "    \"category\": \"analysis\",\n"
                "    \"ticker\":   \"<ticker>\",\n"
                "    \"source\":   \"news_stocks_analyzer\"\n"
                "  }"
            ),
            agent=agent,
            context=context,
            expected_output=(
                "List[Dict]: Analysis for each ticker — "
                "ticker, sentiment_score, technical_urgency (1-5), "
                "expected_move (%), confidence (0-1)"
            ),
            output_file='./output/news_stocks_analysis.json'
        )

    # ── 3. Stock Predictor Task ───────────────────────────────────────────────
    def stock_predictor_task(self, agent, context, timeframe="2 hours"):
        label = f"{timeframe}" if is_market_open() else "Next trading session"
        return Task(
            description=(
                f"Signal timeframe: {label}\n\n"

                "STEP 1 — RECALL\n"
                "For each ticker from the analysis task, call search_memory:\n"
                "  {\"query\": \"<ticker> trading signal\", \"category\": \"signal\"}\n"
                "Check whether an active Buy or Sell signal already exists. "
                "If an identical direction signal was generated recently, note it and "
                "only update if conditions have materially changed.\n\n"

                "STEP 2 — GENERATE SIGNALS\n"
                f"Generate {label} trading signals including:\n"
                "  - Entry / exit price ranges\n"
                "  - Stop-loss levels\n"
                "  - Risk / reward ratios\n"
                "Prioritise setups where RSI < 30 or > 70 AND MACD has crossed.\n\n"

                "STEP 3 — PERSIST\n"
                "For each signal, call save_memory:\n"
                "  {\n"
                "    \"text\":     \"<ticker>: direction=<Buy/Sell>, entry=<price>, "
                "target=<price>, stop=<price>, confidence=<val>\",\n"
                "    \"category\": \"signal\",\n"
                "    \"ticker\":   \"<ticker>\",\n"
                "    \"source\":   \"stock_predictor\"\n"
                "  }"
            ),
            agent=agent,
            context=context,
            expected_output=(
                "List[Dict]: Executable signals — "
                "ticker, company_name, direction (Buy/Sell), confidence (0-1), "
                "timeframe, current_price, price_target, max_risk, rationale"
            ),
            output_file='./output/signals.json'
        )

    # ── 4. Risk Manager Task ──────────────────────────────────────────────────
    def risk_manager_task(self, agent, context):
        return Task(
            description=(
                "STEP 1 — RECALL\n"
                "For each ticker from the signals task, call search_memory:\n"
                "  {\"query\": \"<ticker> risk score\", \"category\": \"risk\"}\n"
                "Retrieve the last 3 risk scores for each ticker to detect whether "
                "risk is escalating (trending up), stable, or de-escalating.\n\n"

                "STEP 2 — ASSESS RISK\n"
                "For each ticker, assign a risk score (1 = Very Low → 5 = Very High) "
                "based on:\n"
                "  - News sentiment severity\n"
                "  - Technical indicator extremes (RSI, MACD)\n"
                "  - Recent price volatility\n"
                "  - Memory trend (escalating vs. de-escalating)\n"
                "Provide concrete hedging recommendations (e.g., protective puts, "
                "position size reduction, sector rotation).\n\n"

                "STEP 3 — PERSIST\n"
                "For each ticker, call save_memory:\n"
                "  {\n"
                "    \"text\":     \"<ticker>: risk_score=<1-5>, trend=<up/stable/down>, "
                "hedge=<recommendation>\",\n"
                "    \"category\": \"risk\",\n"
                "    \"ticker\":   \"<ticker>\",\n"
                "    \"source\":   \"risk_manager\"\n"
                "  }"
            ),
            agent=agent,
            context=context,
            expected_output=(
                "List[Dict]: Risk assessment — "
                "ticker, company_name, risk_score (1-5), "
                "risk_trend (escalating/stable/de-escalating), hedging_recommendation"
            ),
            output_file='./output/risk_assessment.json'
        )
