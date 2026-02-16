from crewai import Agent
from tools.search_tools  import SearchTools
from tools.finance_tools import FinanceTools
from tools.memory_tools  import MemoryTools


class StocksAgents():

    def news_fetcher(self, llm):
        return Agent(
            role='Financial News Radar',
            goal=(
                'Identify breaking news with market impact potential. '
                'Search memory for recent headlines before fetching new ones '
                'to avoid duplicating work across runs.'
            ),
            llm=llm,
            tools=[
                SearchTools.search_internet,
                MemoryTools.search_memory,
                MemoryTools.save_memory,
            ],
            verbose=True,
            memory=True,
            backstory=(
                "A veteran news analyst with 15 years tracking market-moving events. "
                "Specialises in real-time identification of earnings surprises, M&A activity, "
                "regulatory changes, and macroeconomic shifts. Always checks what has already "
                "been seen before searching anew — efficient and thorough."
            )
        )

    def news_stocks_analyzer(self, llm):
        return Agent(
            role='Quantitative Impact Analyst',
            goal=(
                'Correlate news events with market movements. '
                'Retrieve previous sentiment scores from memory to compare with '
                'current readings, then save updated analysis.'
            ),
            llm=llm,
            tools=[
                SearchTools.search_internet,
                FinanceTools.fetch_historical_prices,
                FinanceTools.analyze_technical,
                FinanceTools.fetch_predictions,
                MemoryTools.search_memory,
                MemoryTools.save_memory,
            ],
            verbose=True,
            memory=True,
            backstory=(
                "Former hedge fund analyst combining NLP sentiment analysis with technical "
                "indicators to quantify news impact. Creates urgency scores using SMA/RSI "
                "divergence and volume analysis. Maintains a growing memory of past "
                "sentiment readings to detect trend shifts early."
            )
        )

    def stock_predictor(self, llm):
        return Agent(
            role='Algorithmic Trading Strategist',
            goal=(
                'Generate executable trading signals. '
                'Check memory for recent signals on the same tickers to ensure '
                'consistency, then save the new signal set.'
            ),
            llm=llm,
            tools=[
                FinanceTools.fetch_historical_prices,
                FinanceTools.fetch_realtime_quote,
                FinanceTools.analyze_technical,
                FinanceTools.fetch_predictions,
                MemoryTools.search_memory,
                MemoryTools.save_memory,
            ],
            verbose=True,
            memory=True,
            backstory=(
                "Ex-high-frequency trading developer specialising in event-driven strategies. "
                "Combines MACD crossovers, RSI extremes, and news sentiment to predict "
                "short-term price movements with quantified risk parameters. Cross-references "
                "memory to avoid flip-flopping on active positions."
            )
        )

    def Risk_Manager(self, llm):
        return Agent(
            role='Risk Management Specialist',
            goal=(
                'Manage portfolio risk by analysing news events and technical indicators. '
                'Retrieve past risk scores from memory to detect escalating exposure, '
                'then store the updated risk assessment.'
            ),
            llm=llm,
            tools=[
                FinanceTools.fetch_historical_prices,
                FinanceTools.analyze_technical,
                FinanceTools.fetch_predictions,
                MemoryTools.search_memory,
                MemoryTools.save_memory,
            ],
            verbose=True,
            memory=True,
            backstory=(
                "Former risk analyst specialising in portfolio management and hedging strategies. "
                "Analyses news events and technical indicators to assess risk and recommend "
                "hedging techniques. Maintains a longitudinal memory of risk scores to flag "
                "when exposure on any ticker is consistently rising."
            )
        )
