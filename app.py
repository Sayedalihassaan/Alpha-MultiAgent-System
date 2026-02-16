"""
app.py  —  Alpha MultiAgent System · Streamlit Dashboard
─────────────────────────────────────────────────────────
Run with:  streamlit run app.py

Uses a local Ollama instance — no OpenAI / cloud API key required.
CrewAI is launched via subprocess (run_crew.py) to avoid the
"signal only works in main thread" crash on Windows + Streamlit.
"""

import os
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Alpha MAS · AI Trading Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{ background:#0d1117; }
[data-testid="stSidebar"]         { background:#161b22; }
section[data-testid="stSidebar"]>div{ padding-top:1.5rem; }
h1,h2,h3,h4{ color:#e6edf3 !important; }
p,li,label,span{ color:#8b949e; }
.stMarkdown p{ color:#c9d1d9; }

[data-testid="metric-container"]{
    background:#161b22; border:1px solid #30363d;
    border-radius:10px; padding:1rem 1.2rem;
}
[data-testid="metric-container"] label{ color:#8b949e !important; font-size:.8rem; }
[data-testid="metric-container"] [data-testid="stMetricValue"]
    { color:#58a6ff !important; font-size:1.6rem !important; font-weight:700; }

.card{
    background:#161b22; border:1px solid #30363d;
    border-radius:12px; padding:1.2rem 1.4rem; margin-bottom:.9rem;
}
.card-title{ color:#e6edf3; font-weight:700; font-size:1rem; margin-bottom:.4rem; }
.card-sub  { color:#8b949e; font-size:.8rem; }

.badge-buy { background:#1a4731;color:#3fb950;border:1px solid #3fb950;
             padding:2px 12px;border-radius:20px;font-weight:700;font-size:.85rem; }
.badge-sell{ background:#4a1928;color:#f85149;border:1px solid #f85149;
             padding:2px 12px;border-radius:20px;font-weight:700;font-size:.85rem; }
.badge-hold{ background:#2d2a0f;color:#e3b341;border:1px solid #e3b341;
             padding:2px 12px;border-radius:20px;font-weight:700;font-size:.85rem; }

.badge-news    { background:#1f3352;color:#58a6ff;border:1px solid #58a6ff;
                 padding:1px 8px;border-radius:4px;font-size:.78rem;font-weight:700; }
.badge-analysis{ background:#2a1f52;color:#a78bfa;border:1px solid #a78bfa;
                 padding:1px 8px;border-radius:4px;font-size:.78rem;font-weight:700; }
.badge-signal  { background:#1a4731;color:#3fb950;border:1px solid #3fb950;
                 padding:1px 8px;border-radius:4px;font-size:.78rem;font-weight:700; }
.badge-risk    { background:#4a1928;color:#f85149;border:1px solid #f85149;
                 padding:1px 8px;border-radius:4px;font-size:.78rem;font-weight:700; }
.badge-default { background:#21262d;color:#8b949e;border:1px solid #30363d;
                 padding:1px 8px;border-radius:4px;font-size:.78rem;font-weight:700; }

.risk-bar-wrap{ background:#21262d;border-radius:20px;height:8px;margin-top:6px; }
.risk-bar     { border-radius:20px;height:8px; }

.log-box{
    background:#0d1117; border:1px solid #30363d; border-radius:8px;
    padding:.9rem 1rem; height:340px; overflow-y:auto;
    font-family:'Courier New',monospace; font-size:.78rem;
    color:#8b949e; white-space:pre-wrap;
}
.stButton button{
    width:100%; background:linear-gradient(135deg,#238636,#2ea043);
    color:#fff; border:none; border-radius:8px;
    font-weight:700; font-size:1rem; padding:.65rem;
    cursor:pointer; transition:opacity .2s;
}
.stButton button:hover{ opacity:.85; }
.btn-danger button{
    background:linear-gradient(135deg,#b91c1c,#dc2626) !important;
}
[data-testid="stTabs"] [role="tab"]{ color:#8b949e;font-weight:600; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"]
    { color:#58a6ff;border-bottom-color:#58a6ff; }
.status-open  { color:#3fb950;font-weight:700; }
.status-closed{ color:#f85149;font-weight:700; }
.sidebar-section{
    color:#58a6ff;font-size:.75rem;font-weight:700;
    letter-spacing:.08em;text-transform:uppercase;
    border-bottom:1px solid #30363d;padding-bottom:4px;margin:1rem 0 .6rem;
}
.ollama-pill{
    display:inline-block; background:#1f2d1f; color:#3fb950;
    border:1px solid #3fb950; border-radius:20px;
    padding:2px 12px; font-size:.78rem; font-weight:700;
}
.mem-entry{
    background:#0d1117; border:1px solid #21262d; border-radius:8px;
    padding:.6rem .9rem; margin-bottom:.5rem;
    font-family:'Courier New',monospace; font-size:.8rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_json(path):
    p = Path(path)
    if p.exists():
        try:    return json.loads(p.read_text(encoding="utf-8"))
        except: return None
    return None

def read_log():
    p = Path("./output/crew_log.txt")
    if p.exists():
        try:    return p.read_text(encoding="utf-8", errors="replace")
        except: return ""
    return ""

def read_status() -> dict:
    s = load_json("./output/run_status.json")
    return s if isinstance(s, dict) else {}

def risk_color(score):
    return {1:"#3fb950",2:"#56d364",3:"#e3b341",
            4:"#f0883e",5:"#f85149"}.get(int(score),"#8b949e")

def conf_pct(val):
    try:    return f"{float(val)*100:.0f}%"
    except: return str(val)

def direction_badge(d):
    d = d.strip().title()
    if d == "Buy":  return '<span class="badge-buy">▲ BUY</span>'
    if d == "Sell": return '<span class="badge-sell">▼ SELL</span>'
    return '<span class="badge-hold">◆ HOLD</span>'

def category_badge(cat):
    cat = (cat or "").lower()
    cls = {"news":"badge-news","analysis":"badge-analysis",
           "signal":"badge-signal","risk":"badge-risk"}.get(cat,"badge-default")
    return f'<span class="{cls}">{cat.upper() or "?"}</span>'

def market_status():
    try:
        from utils import is_market_open
        return ("🟢 Market Open","status-open") if is_market_open() \
            else ("🔴 Market Closed","status-closed")
    except: return ("⚪ Unknown","")

def subprocess_running() -> bool:
    proc = st.session_state.get("proc")
    return False if proc is None else (proc.poll() is None)


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {"proc": None, "run_start": None, "last_status": {}}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<h2 style='color:#58a6ff;margin:0'>⚡ Alpha MAS</h2>"
        "<p style='color:#8b949e;font-size:.85rem;margin:0'>AI-Powered Trading Intelligence</p>",
        unsafe_allow_html=True)

    txt, cls = market_status()
    st.markdown(f"<p class='{cls}' style='margin:.6rem 0'>{txt}</p>",
                unsafe_allow_html=True)

    # ── Ollama config ─────────────────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>🦙 Ollama (Local LLM)</div>",
                unsafe_allow_html=True)

    ollama_url = st.text_input(
        "Ollama Base URL",
        value=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        help="Default: http://localhost:11434")

    ollama_model = st.text_input(
        "Ollama Model",
        value=os.getenv("OLLAMA_MODEL", "ollama/llama3.2:3b"),
        help="Examples: ollama/llama3.2:3b  ollama/mistral  ollama/gemma2")

    st.markdown(
        "<div style='color:#8b949e;font-size:.78rem;margin-top:.3rem'>"
        "Make sure <code style='color:#3fb950'>ollama serve</code> is running "
        "and the model is pulled:<br>"
        "<code style='color:#58a6ff'>ollama pull llama3.2:3b</code>"
        "</div>", unsafe_allow_html=True)

    # ── API Keys (Serper + Finnhub only) ──────────────────────────────────────
    st.markdown("<div class='sidebar-section'>🔑 API Keys</div>",
                unsafe_allow_html=True)
    serper_key  = st.text_input("Serper API Key",
                                value=os.getenv("SERPER_API_KEY",""), type="password",
                                help="serper.dev — for news search")
    finnhub_key = st.text_input("Finnhub API Key",
                                value=os.getenv("FINNHUB_API_KEY",""), type="password",
                                help="finnhub.io — for market data")

    # ── Analysis settings ─────────────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>⚙️ Settings</div>",
                unsafe_allow_html=True)
    timeframe = st.selectbox(
        "Signal Timeframe",
        ["1 hour","2 hours","4 hours","End of Day","Next trading session"],
        index=1)

    # ── Memory stats ──────────────────────────────────────────────────────────
    st.markdown("<div class='sidebar-section'>🧠 Memory Store</div>",
                unsafe_allow_html=True)
    try:
        from memory_utils import memory_stats
        ms = memory_stats()
        st.markdown(f"""
        <div style='color:#c9d1d9;font-size:.85rem'>
            <b style='color:#58a6ff'>{ms['total']}</b> entries stored<br>
            <span style='color:#3fb950'>● news</span>: {ms['by_category'].get('news',0)}&nbsp;&nbsp;
            <span style='color:#a78bfa'>● analysis</span>: {ms['by_category'].get('analysis',0)}<br>
            <span style='color:#3fb950'>● signal</span>: {ms['by_category'].get('signal',0)}&nbsp;&nbsp;
            <span style='color:#f85149'>● risk</span>: {ms['by_category'].get('risk',0)}
        </div>""", unsafe_allow_html=True)
    except:
        st.markdown("<span style='color:#8b949e;font-size:.82rem'>Store not initialised yet</span>",
                    unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section'>📋 Pipeline</div>",
                unsafe_allow_html=True)
    st.markdown("""
<div style='color:#8b949e;font-size:.82rem'>
🔍 News Radar → fetches &amp; saves headlines<br>
📊 Quant Analyst → recalls + scores tickers<br>
🤖 Trading Strategist → recalls + generates signals<br>
🛡️ Risk Manager → recalls + assesses exposure<br><br>
Outputs → <code style='color:#58a6ff'>./output/</code><br>
Memory  → <code style='color:#58a6ff'>./memory_store/</code>
</div>""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([3,1])
with c1:
    st.markdown("<h1 style='margin-bottom:0'>📈 Alpha MultiAgent System</h1>",
                unsafe_allow_html=True)
    model_display = ollama_model.replace("ollama/","")
    st.markdown(
        f"<p style='color:#8b949e'>Real-time AI trading signals · "
        f"<span class='ollama-pill'>🦙 {model_display}</span> · "
        f"FAISS persistent memory</p>",
        unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div style='text-align:right;padding-top:1.2rem'>
        <div style='color:#8b949e;font-size:.75rem'>Last updated</div>
        <div style='color:#c9d1d9;font-weight:700'>{datetime.now().strftime('%H:%M:%S')}</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ── Derived state ─────────────────────────────────────────────────────────────
is_running = subprocess_running()
status     = read_status()

# ── Run controls ──────────────────────────────────────────────────────────────
ctrl, stat_col = st.columns([2,3])

with ctrl:
    run_clicked = st.button(
        "🚀  Run Analysis" if not is_running else "⏳  Analysis Running…",
        disabled=is_running)

with stat_col:
    if is_running:
        msg     = status.get("message","Agents working…")
        elapsed = round(time.time() - (st.session_state.run_start or time.time()), 0)
        st.markdown(f"""
        <div class='card' style='padding:.6rem 1rem;margin:0'>
            <span style='color:#e3b341'>⚙️ {msg}</span>
            <span style='color:#8b949e;font-size:.8rem;margin-left:.8rem'>{elapsed:.0f}s elapsed</span>
        </div>""", unsafe_allow_html=True)
    elif status.get("status") == "done":
        st.markdown(f"""
        <div class='card' style='padding:.6rem 1rem;margin:0;border-color:#3fb950'>
            <span style='color:#3fb950'>✅ Complete in {status.get('elapsed',0):.0f}s — results &amp; memories saved</span>
        </div>""", unsafe_allow_html=True)
    elif status.get("status") == "error":
        st.markdown(f"""
        <div class='card' style='padding:.6rem 1rem;margin:0;border-color:#f85149'>
            <span style='color:#f85149'>❌ {str(status.get("message",""))[:160]}</span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='card' style='padding:.6rem 1rem;margin:0'>
            <span style='color:#8b949e'>Click <b style='color:#c9d1d9'>Run Analysis</b> to start.</span>
        </div>""", unsafe_allow_html=True)


# ── Launch subprocess ─────────────────────────────────────────────────────────
if run_clicked and not is_running:
    # Basic validation — Ollama needs no API key, but warn if URL looks wrong
    if not ollama_url.startswith("http"):
        st.warning("⚠️  Ollama URL should start with http:// — e.g. http://localhost:11434")
    else:
        for f in ["./output/run_status.json", "./output/crew_log.txt"]:
            Path(f).unlink(missing_ok=True)

        script = Path(__file__).resolve().parent / "run_crew.py"

        cmd = [
            sys.executable, str(script),
            "--timeframe",    timeframe,
            "--ollama-model", ollama_model,
            "--ollama-url",   ollama_url,
            "--serper-key",   serper_key,
            "--finnhub-key",  finnhub_key,
        ]

        proc = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parent),
            stdin=subprocess.DEVNULL,
        )

        st.session_state.proc       = proc
        st.session_state.run_start  = time.time()
        st.session_state.last_status = {}
        st.rerun()

if is_running:
    time.sleep(3)
    st.rerun()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_sig, tab_news, tab_ana, tab_risk, tab_mem, tab_log = st.tabs([
    "🎯 Trading Signals",
    "📰 News Feed",
    "📊 Market Analysis",
    "🛡️ Risk Assessment",
    "🧠 Memory Store",
    "🖥️ Agent Logs",
])


# ── TAB 1 — Trading Signals ───────────────────────────────────────────────────
with tab_sig:
    data = load_json("./output/signals.json")
    if data is None:
        st.markdown("""<div class='card' style='text-align:center;padding:3rem'>
            <div style='font-size:3rem'>🤖</div>
            <div style='color:#e6edf3;font-size:1.1rem;margin:.5rem 0'>No signals yet</div>
            <div style='color:#8b949e'>Click <b>Run Analysis</b> to generate trading signals.</div>
        </div>""", unsafe_allow_html=True)
    else:
        items = data if isinstance(data, list) else [data]
        buys  = sum(1 for s in items if str(s.get("direction","")).title()=="Buy")
        sells = sum(1 for s in items if str(s.get("direction","")).title()=="Sell")
        avg_c = sum(float(s.get("confidence",0)) for s in items) / max(len(items),1)

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Total Signals", len(items))
        m2.metric("Buy Signals",   buys)
        m3.metric("Sell Signals",  sells)
        m4.metric("Avg Confidence", conf_pct(avg_c))
        st.markdown("---")

        for s in items:
            badge = direction_badge(s.get("direction",""))
            st.markdown(f"""
            <div class='card'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                    <div>
                        <span style='color:#e6edf3;font-size:1.15rem;font-weight:700'>{s.get("ticker","N/A")}</span>
                        <span style='color:#8b949e;font-size:.85rem;margin-left:.5rem'>{s.get("company_name","")}</span>
                    </div>
                    {badge}
                </div>
                <div style='display:flex;gap:2rem;margin-top:.9rem;flex-wrap:wrap'>
                    <div><div class='card-sub'>Current Price</div><div style='color:#c9d1d9;font-weight:600'>${s.get("current_price","N/A")}</div></div>
                    <div><div class='card-sub'>Price Target</div><div style='color:#3fb950;font-weight:600'>${s.get("price_target","N/A")}</div></div>
                    <div><div class='card-sub'>Max Risk</div><div style='color:#f85149;font-weight:600'>{s.get("max_risk","N/A")}</div></div>
                    <div><div class='card-sub'>Confidence</div><div style='color:#58a6ff;font-weight:600'>{conf_pct(s.get("confidence",0))}</div></div>
                    <div><div class='card-sub'>Timeframe</div><div style='color:#c9d1d9;font-weight:600'>{s.get("timeframe",timeframe)}</div></div>
                </div>
                {f"<div style='color:#8b949e;font-size:.85rem;margin-top:.7rem;border-top:1px solid #30363d;padding-top:.6rem'>{s.get('rationale','')}</div>" if s.get('rationale') else ""}
            </div>""", unsafe_allow_html=True)


# ── TAB 2 — News Feed ─────────────────────────────────────────────────────────
with tab_news:
    data = load_json("./output/news.json")
    if data is None:
        st.markdown("""<div class='card' style='text-align:center;padding:3rem'>
            <div style='font-size:3rem'>📰</div>
            <div style='color:#e6edf3;font-size:1.1rem;margin:.5rem 0'>No news fetched yet</div>
            <div style='color:#8b949e'>Run the analysis to fetch market-moving headlines.</div>
        </div>""", unsafe_allow_html=True)
    else:
        items = data if isinstance(data, list) else [data]
        st.markdown(f"<p style='color:#8b949e'>{len(items)} news items</p>",
                    unsafe_allow_html=True)
        for item in items:
            chips = " ".join(
                f"<span class='badge-news'>{t}</span>"
                for t in item.get("affected_tickers",[]))
            st.markdown(f"""
            <div class='card'>
                <div style='display:flex;justify-content:space-between;align-items:flex-start'>
                    <div style='flex:1'>
                        <div class='card-title'>{item.get("headline","")}</div>
                        <div style='margin:.3rem 0'>{chips}</div>
                        <div style='color:#8b949e;font-size:.82rem;margin-top:.5rem'>{item.get("summary","")}</div>
                    </div>
                    <div style='text-align:right;min-width:120px;padding-left:1rem'>
                        <div style='color:#58a6ff;font-weight:700;font-size:.85rem'>{item.get("source","")}</div>
                        <div class='card-sub'>{item.get("timestamp","")}</div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)


# ── TAB 3 — Market Analysis ───────────────────────────────────────────────────
with tab_ana:
    data = load_json("./output/news_stocks_analysis.json")
    if data is None:
        st.markdown("""<div class='card' style='text-align:center;padding:3rem'>
            <div style='font-size:3rem'>📊</div>
            <div style='color:#e6edf3;font-size:1.1rem;margin:.5rem 0'>No analysis yet</div>
            <div style='color:#8b949e'>Run the analysis to see quantitative market insights.</div>
        </div>""", unsafe_allow_html=True)
    else:
        items = data if isinstance(data, list) else [data]
        for item in items:
            sent = float(item.get("sentiment_score",0) or 0)
            urg  = float(item.get("technical_urgency",0) or 0)
            sc   = "#3fb950" if sent >= 0 else "#f85149"
            sl   = f"+{sent:.2f}" if sent >= 0 else f"{sent:.2f}"
            st.markdown(f"""
            <div class='card'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                    <div style='color:#e6edf3;font-size:1.1rem;font-weight:700'>{item.get("ticker","N/A")}</div>
                    <div style='color:#8b949e;font-size:.82rem'>Confidence: <b style='color:#58a6ff'>{conf_pct(item.get("confidence",0))}</b></div>
                </div>
                <div style='display:flex;gap:3rem;margin-top:.8rem;flex-wrap:wrap'>
                    <div>
                        <div class='card-sub'>Sentiment Score</div>
                        <div style='color:{sc};font-size:1.3rem;font-weight:700'>{sl}</div>
                    </div>
                    <div style='flex:1;min-width:160px'>
                        <div class='card-sub'>Technical Urgency ({urg:.0f}/5)</div>
                        <div class='risk-bar-wrap'>
                            <div class='risk-bar' style='width:{int(urg/5*100)}%;background:{sc}'></div>
                        </div>
                    </div>
                    <div>
                        <div class='card-sub'>Expected Move</div>
                        <div style='color:#e3b341;font-weight:700;font-size:1.1rem'>{item.get("expected_move","N/A")}</div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)


# ── TAB 4 — Risk Assessment ───────────────────────────────────────────────────
with tab_risk:
    data = load_json("./output/risk_assessment.json")
    RISK_LABELS = {1:"Very Low",2:"Low",3:"Moderate",4:"High",5:"Very High"}
    if data is None:
        st.markdown("""<div class='card' style='text-align:center;padding:3rem'>
            <div style='font-size:3rem'>🛡️</div>
            <div style='color:#e6edf3;font-size:1.1rem;margin:.5rem 0'>No risk data yet</div>
            <div style='color:#8b949e'>Run the analysis to see portfolio risk assessments.</div>
        </div>""", unsafe_allow_html=True)
    else:
        items = data if isinstance(data, list) else [data]
        for item in items:
            score = float(item.get("risk_score",0) or 0)
            col   = risk_color(round(score))
            label = RISK_LABELS.get(round(score),"Unknown")
            trend = item.get("risk_trend","")
            trend_icon = {"escalating":"↑","stable":"→","de-escalating":"↓"}.get(
                (trend or "").lower(),"")
            st.markdown(f"""
            <div class='card'>
                <div style='display:flex;justify-content:space-between;align-items:center'>
                    <div>
                        <span style='color:#e6edf3;font-size:1.1rem;font-weight:700'>{item.get("ticker","N/A")}</span>
                        <span style='color:#8b949e;font-size:.85rem;margin-left:.5rem'>{item.get("company_name","")}</span>
                    </div>
                    <div style='text-align:right'>
                        <span style='color:{col};font-size:1.3rem;font-weight:800'>{score:.0f}</span>
                        <span style='color:#8b949e;font-size:.8rem'>/5 · {label}
                        {f"<span style='color:{col}'> {trend_icon} {trend}</span>" if trend else ""}
                        </span>
                    </div>
                </div>
                <div class='risk-bar-wrap' style='margin:.6rem 0'>
                    <div class='risk-bar' style='width:{int(score/5*100)}%;background:{col}'></div>
                </div>
                <div>
                    <span class='card-sub'>Hedging: </span>
                    <span style='color:#c9d1d9;font-size:.88rem'>{item.get("hedging_recommendation","N/A")}</span>
                </div>
            </div>""", unsafe_allow_html=True)


# ── TAB 5 — Memory Store ──────────────────────────────────────────────────────
with tab_mem:
    try:
        from memory_utils import memory_stats
        from tools.memory_tools import _load_store, _vectorize, _cosine
        ms = memory_stats()
    except Exception as e:
        st.error(f"Memory module unavailable: {e}")
        ms = {"total":0,"by_category":{},"by_ticker":{},"entries":[]}

    st.markdown("<h3 style='margin-bottom:1rem'>🧠 Persistent Memory Store</h3>",
                unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Entries",  ms["total"])
    c2.metric("News",           ms["by_category"].get("news",0))
    c3.metric("Analysis",       ms["by_category"].get("analysis",0))
    c4.metric("Signals",        ms["by_category"].get("signal",0))
    c5.metric("Risk",           ms["by_category"].get("risk",0))
    st.markdown("---")

    st.markdown("#### 🔍 Search Memory")
    sc1,sc2,sc3 = st.columns([3,1,1])
    with sc1:
        mem_query = st.text_input("Query",
                                  placeholder="e.g. AAPL earnings sentiment",
                                  label_visibility="collapsed")
    with sc2:
        mem_cat = st.selectbox("Category",["All","news","analysis","signal","risk"],
                               label_visibility="collapsed")
    with sc3:
        mem_topk = st.number_input("Top K", min_value=1, max_value=20, value=5,
                                   label_visibility="collapsed")

    if mem_query.strip():
        try:
            vectors, metadata, vocab = _load_store()
            if not vectors:
                st.info("Memory store is empty.")
            else:
                q_vec   = _vectorize(mem_query.strip(), vocab)
                cat_flt = "" if mem_cat == "All" else mem_cat.lower()
                scored  = [
                    (_cosine(q_vec, vec), meta)
                    for vec, meta in zip(vectors, metadata)
                    if not cat_flt or meta.get("category","").lower() == cat_flt
                ]
                scored.sort(key=lambda x: -x[0])
                top = scored[:mem_topk]
                if not top:
                    st.info("No matching entries found.")
                else:
                    st.markdown(f"<p style='color:#8b949e'>{len(top)} result(s):</p>",
                                unsafe_allow_html=True)
                    for score, meta in top:
                        cb       = category_badge(meta.get("category",""))
                        tkr_html = (f"<span style='color:#58a6ff;font-weight:700'>{meta['ticker']}</span> · "
                                    if meta.get("ticker") else "")
                        st.markdown(f"""
                        <div class='mem-entry'>
                            <div style='display:flex;justify-content:space-between;margin-bottom:.3rem'>
                                <div>{cb} {tkr_html}
                                    <span style='color:#8b949e;font-size:.75rem'>{meta.get("timestamp","")}</span>
                                </div>
                                <span style='color:#58a6ff;font-size:.75rem'>score {score:.3f}</span>
                            </div>
                            <div style='color:#c9d1d9'>{meta.get("text","")[:400]}</div>
                        </div>""", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Search failed: {exc}")
    else:
        st.markdown("<p style='color:#8b949e;font-size:.85rem'>Enter a query above to search memories.</p>",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📋 Recent Entries")

    if ms["total"] == 0:
        st.markdown("""<div class='card' style='text-align:center;padding:2rem'>
            <div style='font-size:2rem'>🗄️</div>
            <div style='color:#e6edf3;margin:.4rem 0'>Memory store is empty</div>
            <div style='color:#8b949e'>Memories are written automatically during each run.</div>
        </div>""", unsafe_allow_html=True)
    else:
        fc, _ = st.columns([2,3])
        with fc:
            show_cat = st.selectbox("Filter","All,news,analysis,signal,risk".split(","),
                                    key="mem_filter")
        show_entries = [
            e for e in ms["entries"]
            if show_cat == "All" or e.get("category","") == show_cat
        ][:50]
        for meta in show_entries:
            cb       = category_badge(meta.get("category",""))
            tkr_html = (f"<span style='color:#58a6ff;font-weight:700'>{meta['ticker']}</span> · "
                        if meta.get("ticker") else "")
            agent_html = (f"<span style='color:#8b949e;font-size:.75rem'>via {meta['source']}</span>"
                          if meta.get("source") else "")
            st.markdown(f"""
            <div class='mem-entry'>
                <div style='display:flex;justify-content:space-between;margin-bottom:.3rem'>
                    <div>{cb} {tkr_html}
                        <span style='color:#8b949e;font-size:.75rem'>{meta.get("timestamp","")}</span>
                        &nbsp;{agent_html}
                    </div>
                    <span style='color:#30363d;font-size:.7rem'>id: {meta.get("id","?")}</span>
                </div>
                <div style='color:#c9d1d9'>{meta.get("text","")[:300]}</div>
            </div>""", unsafe_allow_html=True)

    if ms["by_ticker"]:
        st.markdown("---")
        st.markdown("#### 📌 Memory by Ticker")
        sorted_tickers = sorted(ms["by_ticker"].items(), key=lambda x: -x[1])
        for chunk in [sorted_tickers[i:i+4] for i in range(0,len(sorted_tickers),4)]:
            cols = st.columns(4)
            for i,(tkr,cnt) in enumerate(chunk):
                cols[i].metric(tkr, cnt)

    st.markdown("---")
    with st.expander("⚠️  Danger Zone — Clear Memory"):
        st.markdown("<p style='color:#f85149'>Permanently deletes ALL stored memories.</p>",
                    unsafe_allow_html=True)
        confirm_txt = st.text_input("Type CONFIRM to proceed", key="clear_confirm")
        st.markdown("<div class='btn-danger'>", unsafe_allow_html=True)
        if st.button("🗑️  Clear All Memories", key="clear_btn"):
            if confirm_txt.strip().upper() == "CONFIRM":
                for f in ["./memory_store/faiss.index",
                          "./memory_store/metadata.pkl",
                          "./memory_store/vocab.pkl"]:
                    Path(f).unlink(missing_ok=True)
                st.success("✅ Memory store cleared.")
                st.rerun()
            else:
                st.warning("Type CONFIRM in the box above to enable deletion.")
        st.markdown("</div>", unsafe_allow_html=True)


# ── TAB 6 — Agent Logs ────────────────────────────────────────────────────────
with tab_log:
    if is_running:
        st.markdown("<p style='color:#e3b341'>⚙️ Agents running — logs update every few seconds…</p>",
                    unsafe_allow_html=True)

    logs = read_log() or "No logs yet — run the analysis to see agent activity."
    lc, dc = st.columns([5,1])
    with dc:
        if logs and "No logs" not in logs:
            st.download_button("⬇ Logs", data=logs,
                               file_name="alpha_mas_logs.txt", mime="text/plain")

    st.markdown(f"<div class='log-box'>{logs}</div>", unsafe_allow_html=True)

    if status.get("status") == "done" and status.get("message"):
        st.markdown("### 📋 Final Output")
        st.code(status["message"], language="text")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;margin-top:3rem;padding:1.5rem;
            border-top:1px solid #30363d;color:#8b949e;font-size:.8rem'>
    Alpha MultiAgent System · CrewAI + Ollama + FAISS Memory + Streamlit ·
    <span style='color:#58a6ff'>Not financial advice</span>
</div>""", unsafe_allow_html=True)
