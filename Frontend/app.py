"""Strategy Lab: type a trading idea, get a full plain-English report.

Run:   python -m streamlit run app.py
Needs: pip install streamlit pandas numpy altair groq backtrader     and   set GROQ_API_KEY=your-key
Uses:  CL_daily.csv (from prepare_data.py) and, from the Backend folder, run_backtest.py, generate_strategy.py,
       validate_strategy.py, market_data.py (live prices and news)
"""
import html
import os
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Backend"))  # so this works however the app is started

import generate_strategy as gen
import market_data as md
import validate_strategy as val
from run_backtest import CASH, COMMISSION, CONTRACT_SIZE, MARGIN

DATA_DIR = ROOT / ("Data" if (ROOT / "Data").exists() else "data") / "clean"
DATA = DATA_DIR / "CL_daily.csv"            # fixed 2021-2025 file
LIVE_DATA = DATA_DIR / "CL_daily_live.csv"  # 2021 up to the last finished day
JUDGE_MODEL = "openai/gpt-oss-120b"
GREEN, RED, AMBER, TEAL, GREY = "#22c55e", "#ef4444", "#f59e0b", "#14b8a6", "#9ca3af"

EXAMPLES = {
    "Moving-average crossover": "Buy when the 20-day moving average crosses above the 50-day moving average, "
                                "and close the position when it crosses below.",
    "RSI bounce": "Buy when RSI(14) drops below 30, and close the position when RSI(14) rises above 70.",
    "MACD crossover": "Buy when the MACD line (12, 26, 9) crosses above its signal line, "
                      "and close the position when it crosses below.",
    "Crossover with stop-loss": "Buy when the 20-day SMA crosses above the 50-day SMA. Close the position when it "
                                "crosses below, or when the price falls 5% below the entry price, whichever happens first.",
}

CHECKS = [
    ("compilation", "The code is valid and safe",
     "We check that the AI wrote real Python, uses only approved tools, and has the structure our testing engine needs."),
    ("backtest", "It survives a replay of past oil prices",
     "A backtest replays history day by day, as if you had traded these rules back then. We check it runs without crashing."),
    ("trade", "It actually trades",
     "A strategy whose rules never trigger is useless, so we check that it placed at least one trade."),
    ("judge", "It does what you asked",
     "A second AI reviewer reads your words and the code and checks that the rules really match."),
]

st.set_page_config(page_title="Strategy Lab", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1080px; padding-top: 3.4rem; padding-bottom: 4rem;}
footer {visibility: hidden;}
[data-testid="stAppDeployButton"], .stDeployButton {display: none;}
[data-testid="stBaseButton-primary"] {background: #0f766e; border: none; color: #fff; font-weight: 700;
                                      font-size: 1.05rem; padding: .6rem 2.2rem;}
[data-testid="stBaseButton-primary"]:hover {background: #0d9488; color: #fff;}
.hero {padding: 30px 34px; border-radius: 20px; margin-bottom: 22px; color: #fff;
       background: linear-gradient(135deg, #0f766e 0%, #1d4ed8 100%);}
.hero h1 {margin: 0 0 6px 0; font-size: 2.2rem; color: #fff; padding: 0;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .93;}
.hero .tag {margin-top: 12px; font-size: .85rem; opacity: .8;}
.card {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 14px 16px 12px 16px;
       background: rgba(128,128,128,.07); height: 100%; border-left: 5px solid rgba(128,128,128,.45);}
.card .lab {font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
.card .val {font-size: 1.65rem; font-weight: 700; line-height: 1.3;}
.card .sub {font-size: .82rem; opacity: .78; margin-top: 2px;}
.card.good {border-left-color: #22c55e;} .card.good .val {color: #22c55e;}
.card.bad {border-left-color: #ef4444;} .card.bad .val {color: #ef4444;}
.card.warn {border-left-color: #f59e0b;} .card.warn .val {color: #f59e0b;}
.step {display: flex; gap: 14px; align-items: center; margin: 38px 0 10px 0;}
.step .num {min-width: 38px; height: 38px; border-radius: 50%; background: #14b8a6; color: #fff;
            display: flex; align-items: center; justify-content: center; font-weight: 700;}
.step .stitle {font-size: 1.45rem; font-weight: 700; line-height: 1.2;}
.step .ssub {font-size: .95rem; opacity: .72;}
.verdict {padding: 16px 20px; border-radius: 14px; font-size: 1.12rem; font-weight: 600; margin: 8px 0 4px 0;}
.verdict.good {background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.5);}
.verdict.bad {background: rgba(239,68,68,.12); border: 1px solid rgba(239,68,68,.5);}
.verdict.warn {background: rgba(245,158,11,.13); border: 1px solid rgba(245,158,11,.5);}
.quote {border-left: 4px solid #14b8a6; padding: 6px 16px; margin: 6px 0 4px 0; font-style: italic; opacity: .92;}
.checks {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 6px 18px;
         background: rgba(128,128,128,.05);}
.check {display: flex; gap: 14px; padding: 14px 0; border-bottom: 1px solid rgba(128,128,128,.2);}
.check:last-child {border-bottom: none;}
.badge {min-width: 30px; height: 30px; border-radius: 50%; color: #fff; display: flex;
        align-items: center; justify-content: center; font-weight: 700; margin-top: 2px;}
.badge.pass {background: #22c55e;} .badge.fail {background: #ef4444;} .badge.skip {background: #9ca3af;}
.ctitle {font-weight: 700; font-size: 1.05rem;}
.cexp {font-size: .9rem; opacity: .72; margin: 1px 0 4px 0;}
.cout {font-size: .95rem;} .cout.pass {color: #22c55e;} .cout.fail {color: #ef4444;} .cout.skip {opacity: .7;}
.note {font-size: .9rem; opacity: .75; margin: 6px 0 0 0;}
.caveats li {margin-bottom: 7px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- small helpers
def money(x, signed=False):
    sign = "-" if x < 0 else ("+" if signed else "")
    return f"{sign}${abs(x):,.0f}"


def pct(x, signed=False, digits=1):
    sign = "-" if x < 0 else ("+" if signed else "")
    return f"{sign}{abs(x) * 100:.{digits}f}%"


def card(label, value, sub="", tone=""):
    return (f'<div class="card {tone}"><div class="lab">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def card_row(cards):
    for col, c in zip(st.columns(len(cards)), cards):
        col.markdown(card(*c), unsafe_allow_html=True)
    st.write("")


def step(number, title, subtitle=""):
    st.markdown(f'<div class="step"><div class="num">{number}</div><div><div class="stitle">{title}</div>'
                f'<div class="ssub">{subtitle}</div></div></div>', unsafe_allow_html=True)


@st.cache_data
def load_prices(path, modified_time):
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    return df["close"]


# ----------------------------------------------------------------------------- statistics
def compute_stats(series, close):
    eq = pd.Series({pd.Timestamp(d): v for d, v in series["equity"]}).sort_index()
    eq.index.name = "date"
    s = {"eq": eq, "start_date": eq.index[0], "end_date": eq.index[-1], "days": len(eq)}

    s["final"] = float(eq.iloc[-1])
    s["profit"] = s["final"] - CASH
    s["ret"] = s["final"] / CASH - 1
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    s["years"] = years
    s["cagr"] = (s["final"] / CASH) ** (1 / years) - 1 if s["final"] > 0 else -1.0

    peak = eq.cummax()
    s["dd"] = eq / peak - 1
    s["max_dd"] = float(s["dd"].min())
    s["max_dd_usd"] = float((eq - peak).min())
    longest, last_peak, running = 0, eq.index[0], eq.iloc[0]
    for day, value in eq.items():
        if value >= running:
            running, last_peak = value, day
        else:
            longest = max(longest, (day - last_peak).days)
    s["underwater_days"] = longest
    ongoing = (eq.index[-1] - last_peak).days if eq.iloc[-1] < running else 0
    s["still_in_hole"] = ongoing > 0 and ongoing >= longest  # the longest hole is the one we are still in

    daily = eq.pct_change().dropna()
    vol = daily.std()
    s["vol"] = float(vol * np.sqrt(252)) if vol > 0 else None
    s["sharpe"] = float(daily.mean() / vol * np.sqrt(252)) if vol > 0 else None

    prices = close.reindex(eq.index).ffill().bfill()
    s["hold"] = CASH + (prices - prices.iloc[0]) * CONTRACT_SIZE
    s["hold_final"] = float(s["hold"].iloc[-1])
    s["hold_ret"] = s["hold_final"] / CASH - 1
    s["hold_dd"] = float((s["hold"] / s["hold"].cummax() - 1).min())

    tr = pd.DataFrame(series["trades"])
    s["tr"] = tr
    s["n"] = len(tr)
    if len(tr):
        wins, losses = tr[tr["net_pnl"] > 0], tr[tr["net_pnl"] <= 0]
        s["win_rate"] = len(wins) / len(tr)
        s["avg_win"] = float(wins["net_pnl"].mean()) if len(wins) else 0.0
        s["avg_loss"] = float(losses["net_pnl"].mean()) if len(losses) else 0.0
        s["pf"] = float(wins["net_pnl"].sum() / abs(losses["net_pnl"].sum())) if losses["net_pnl"].sum() < 0 else None
        s["best"], s["worst"] = float(tr["net_pnl"].max()), float(tr["net_pnl"].min())
        s["avg_days"] = float(tr["days"].mean())
        s["exposure"] = min(float(tr["days"].sum()) / len(eq), 1.0)
        streak = longest_streak = 0
        for value in tr["net_pnl"]:
            streak = streak + 1 if value <= 0 else 0
            longest_streak = max(longest_streak, streak)
        s["loss_streak"] = longest_streak
    return s


def sharpe_label(x):
    if x is None:
        return "n/a", "", "Too little activity to measure"
    if x < 0:
        return f"{x:.2f}", "bad", "Poor: lost money for the risk taken"
    if x < 0.5:
        return f"{x:.2f}", "warn", "Weak: small reward for the risk"
    if x < 1:
        return f"{x:.2f}", "warn", "Fair"
    if x < 2:
        return f"{x:.2f}", "good", "Good"
    return f"{x:.2f}", "good", "Excellent"


def risk_level(max_dd):
    d = abs(max_dd)
    if d < 0.10:
        return "Low", "good"
    if d < 0.25:
        return "Moderate", "warn"
    if d < 0.40:
        return "High", "bad"
    return "Very high", "bad"


# ----------------------------------------------------------------------------- charts
def equity_chart(s):
    df = pd.concat([s["eq"].rename("Your strategy"), s["hold"].rename("Just holding 1 contract")], axis=1)
    df = df.reset_index().melt("date", var_name="series", value_name="value")
    return alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("value:Q", title="Account value ($)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Your strategy", "Just holding 1 contract"], range=[TEAL, GREY])),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("series:N", title=""),
                 alt.Tooltip("value:Q", title="Account ($)", format=",.0f")],
    ).properties(height=320, width="container")


def drawdown_chart(s):
    df = (s["dd"] * 100).rename("drawdown").reset_index()
    return alt.Chart(df).mark_area(color=RED, opacity=0.35, line={"color": RED}).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("drawdown:Q", title="Below previous peak (%)"),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("drawdown:Q", title="Below peak (%)", format=".1f")],
    ).properties(height=220, width="container")


def trades_chart(s, close):
    prices = close.reindex(s["eq"].index).ffill().rename("price").reset_index()
    line = alt.Chart(prices).mark_line(color=GREY, strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("price:Q", title="Crude oil price ($ per barrel)", scale=alt.Scale(zero=False)))
    tr = s["tr"]
    marks = pd.concat([
        pd.DataFrame({"date": pd.to_datetime(tr["open"]), "kind": "Entry"}),
        pd.DataFrame({"date": pd.to_datetime(tr["close"]), "kind": "Exit"}),
    ])
    marks["price"] = close.reindex(marks["date"]).ffill().values
    points = alt.Chart(marks).mark_point(filled=True, size=85, opacity=0.9).encode(
        x="date:T", y="price:Q",
        shape=alt.Shape("kind:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Entry", "Exit"], range=["triangle-up", "triangle-down"])),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Entry", "Exit"], range=[GREEN, RED])),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("kind:N", title=""),
                 alt.Tooltip("price:Q", title="Price ($)", format=".2f")])
    return (line + points).properties(height=320, width="container")


# ----------------------------------------------------------------------------- live markets and news
@st.cache_data(ttl=300, show_spinner=False)
def live_quotes():
    quotes = md.get_quotes()
    if not quotes:
        raise ValueError("no quotes")  # raising means a failure is not cached
    return quotes


@st.cache_data(ttl=900, show_spinner=False)
def live_news():
    return md.get_news()


def market_panel():
    with st.expander("🌍 Markets and oil news right now", expanded=True):
        if st.button("Refresh"):
            live_quotes.clear()
            live_news.clear()
            st.session_state.pop("news_summary", None)

        try:
            quotes = live_quotes()
        except Exception:
            quotes = []
            st.info("Live prices are not available right now.")
        for start in range(0, len(quotes), 3):
            for col, q in zip(st.columns(3), quotes[start:start + 3]):
                col.metric(q["name"], f"{q['price']:,.2f}", f"{q['change']:+.2%}")
        if quotes:
            st.caption(f"Yahoo Finance, may be delayed. Latest bar: {max(q['date'] for q in quotes):%d %b %Y}.")

        try:
            news = live_news()
        except Exception:
            news = []
        if not news:
            st.info("News is not available right now.")
            return
        st.markdown("**Latest headlines**")
        rows = ""
        for n in news:
            when = f" · {n['time']:%d %b}" if n["time"] else ""
            rows += (f'<li><a href="{html.escape(n["link"])}" target="_blank">{html.escape(n["title"])}</a> '
                     f'<span style="opacity:.65">({html.escape(n["source"])}{when})</span></li>')
        st.markdown(f'<ul class="caveats">{rows}</ul>', unsafe_allow_html=True)

        if os.environ.get("GROQ_API_KEY") and st.button("Summarise the news with AI"):
            try:
                from groq import Groq

                with st.spinner("Reading the headlines..."):
                    st.session_state["news_summary"] = md.summarise_news(Groq(), news, JUDGE_MODEL)
            except Exception as e:
                st.warning(f"Could not summarise the news ({type(e).__name__}).")
        if st.session_state.get("news_summary"):
            st.markdown(st.session_state["news_summary"].replace("$", "\\$"))
            st.caption("AI summary of headlines only. It can be wrong, is not used in the backtest, "
                       "and is not advice.")


# ----------------------------------------------------------------------------- the report
def check_texts(stage, status, message, result, n_days):
    metrics = result["metrics"] or {}
    if stage == "compilation":
        return "Passed. The code is valid and uses only approved tools." if status == "pass" else f"Failed. {message}"
    if stage == "backtest":
        if status == "pass":
            return f"Passed. It ran through all {n_days:,} trading days without errors." if n_days else "Passed."
        return f"Failed. It crashed during the replay: {message}" if status == "fail" else "Not reached."
    if stage == "trade":
        if status == "pass":
            still_open = metrics.get("trades_open", 0)
            extra = f" ({still_open} still open at the end)" if still_open else ""
            return f"Passed. It placed {metrics.get('trades_placed', 0)} trades{extra}."
        return "Failed. Its rules never triggered on these prices." if status == "fail" else "Not reached."
    if status == "pass":
        return f"Passed. AI reviewer: “{message}”"
    if status == "fail":
        return f"Failed. AI reviewer: “{message}”"
    if status == "error":
        return f"The reviewer could not give a verdict ({message})."
    return "Not reached."


def help_for_failure(stage, message):
    if stage == "compilation":
        return ("The AI's code did not pass our safety and structure check. Try again (answers vary between attempts) "
                "or describe the idea a little more simply.")
    if stage == "backtest":
        return ("The code crashed while replaying prices. This usually means the AI used a feature of the testing "
                "library that does not exist. Try again, or name the indicators and settings explicitly.")
    if stage == "trade":
        return ("The rules never triggered on these oil prices. Often the conditions are too strict or can never be "
                "true together. Try loosening a threshold or removing one condition.")
    return "The code runs, but it does not seem to do what you described. Read the reviewer's comment above and rephrase."


def render_report(report):
    result, code, idea = report["result"], report["code"], report["idea"]
    stages = result["stages"]
    series = result["series"]
    # performance of code that does not match the user's idea would be misleading, so it is not shown
    has_performance = bool(series) and stages["trade"]["status"] == "pass" and stages["judge"]["status"] != "fail"
    stats = compute_stats(series, load_prices(report['data'], Path(report['data']).stat().st_mtime)) if has_performance else None
    n_days = len(series["equity"]) if series else 0
    passed = sum(stages[name]["status"] == "pass" for name, _, _ in CHECKS)
    failed_stage = result["first_failure"]
    judge_error = stages["judge"]["status"] == "error"

    st.markdown("---")
    st.markdown("#### Your strategy")
    st.markdown(f'<div class="quote">{html.escape(idea)}</div>', unsafe_allow_html=True)

    if failed_stage:
        st.markdown(f'<div class="verdict bad">We found a problem, so this strategy did not pass. '
                    f'It stopped at: {dict((n, t) for n, t, _ in CHECKS)[failed_stage].lower()}.</div>',
                    unsafe_allow_html=True)
    elif judge_error:
        st.markdown('<div class="verdict warn">The code works, but the AI reviewer was unavailable, '
                    'so we could not confirm it matches your idea. Read the code at the bottom.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict good">Built correctly. The code does what you asked. '
                    'Next: how would it have performed?</div>', unsafe_allow_html=True)

    # step 1: what we did
    step(1, "What we did", "Four checks, in order. A strategy has to pass each one to reach the next.")
    rows = ""
    for name, title, explain in CHECKS:
        status = stages[name]["status"]
        icon = {"pass": "✓", "fail": "✗"}.get(status, "–")
        css = {"pass": "pass", "fail": "fail"}.get(status, "skip")
        outcome = html.escape(check_texts(name, status, stages[name].get("message", ""), result, n_days))
        rows += (f'<div class="check"><div class="badge {css}">{icon}</div><div><div class="ctitle">{title}</div>'
                 f'<div class="cexp">{explain}</div><div class="cout {css}">{outcome}</div></div></div>')
    st.markdown(f'<div class="checks">{rows}</div>', unsafe_allow_html=True)

    # step 2: score
    step(2, "Your build score", "Does the code really do what you asked? This says nothing about profit.")
    tone = "good" if passed == 4 else ("warn" if passed >= 3 else "bad")
    c1, c2 = st.columns([1, 2])
    c1.markdown(card("Checks passed", f"{passed} / 4", "Code is valid · runs · trades · matches your idea", tone),
                unsafe_allow_html=True)
    c2.markdown("A strategy can be built perfectly and still lose money, or be built wrongly and look profitable by "
                "accident. That is why we score the **build** here and show the **performance** separately below.")

    if not has_performance:
        step(3, "What went wrong", "")
        if failed_stage:
            st.info(help_for_failure(failed_stage, stages[failed_stage].get("message", "")))
        show_code(code, 4)
        return

    s = stats
    s_ret_tone = "good" if s["profit"] > 0 else "bad"

    # step 3: earnings
    step(3, "What could you have earned?",
         f"A replay of {s['start_date']:%b %Y} to {s['end_date']:%b %Y}, starting with {money(CASH)} and trading 1 oil contract.")
    outcome_word = "grown" if s["profit"] >= 0 else "shrunk"
    better = "ahead of" if s["ret"] > s["hold_ret"] else "behind"
    st.markdown(f"Your {money(CASH)} would have **{outcome_word} to {money(s['final'])}**. "
                f"Simply buying and holding one contract would have ended at {money(s['hold_final'])}, "
                f"so the strategy finished **{better}** holding.")
    card_row([
        ("Ended with", money(s["final"]), f"Started with {money(CASH)}", s_ret_tone),
        ("Profit / loss", money(s["profit"], True), f"{pct(s['ret'], True)} over {s['years']:.1f} years", s_ret_tone),
        ("Average per year", pct(s["cagr"], True), "Compounded annual return", s_ret_tone),
        ("Holding instead", pct(s["hold_ret"], True), f"{money(s['hold_final'] - CASH, True)} for the same period",
         "good" if s["hold_ret"] > 0 else "bad"),
    ])
    st.altair_chart(equity_chart(s))
    st.caption("Account value over time, after trading costs. The grey line shows what simply holding one contract would have done.")

    # step 4: risk
    level, level_tone = risk_level(s["max_dd"])
    sharpe_value, sharpe_tone, sharpe_text = sharpe_label(s["sharpe"])
    step(4, "How risky was it?", "The ride matters as much as the destination. Could you have stomached this?")
    st.markdown(f"At its worst, your account was **{pct(abs(s['max_dd']))} below its previous high** "
                f"({money(s['max_dd_usd'])}). Holding oil instead had a worst drop of {pct(abs(s['hold_dd']))}.")
    card_row([
        ("Risk level", level, f"Based on the worst drop ({pct(abs(s['max_dd']))})", level_tone),
        ("Worst drop (max drawdown)", pct(s["max_dd"]), f"{money(s['max_dd_usd'])} from the peak", level_tone),
        ("Longest time in a hole", f"{s['underwater_days']:,} days",
         "Not back to a new high by the end of the test" if s["still_in_hole"] else "Before the account got back to a new high",
         "bad" if s["underwater_days"] > 365 else "warn" if s["underwater_days"] > 180 else "good"),
        ("Return for risk (Sharpe)", sharpe_value, sharpe_text, sharpe_tone),
    ])
    st.altair_chart(drawdown_chart(s))
    st.caption("How far the account sat below its highest value so far. Deeper and longer red areas mean more pain.")
    if s["vol"] is not None:
        st.markdown(f'<div class="note">Typical ups and downs of the account: about {pct(s["vol"])} per year (volatility).</div>',
                    unsafe_allow_html=True)

    # step 5: trades
    step(5, "The trades", "What the strategy actually did.")
    if s["n"] == 0:
        st.info("No trade was completed. One position was still open on the last day.")
    else:
        pf_text = "n/a (no losing trades)" if s["pf"] is None else f"{s['pf']:.2f}"
        pf_tone = "good" if s["pf"] is None or s["pf"] >= 1.5 else "warn" if s["pf"] >= 1 else "bad"
        card_row([
            ("Trades", f"{s['n']}", f"About {s['n'] / s['years']:.1f} per year"),
            ("Win rate", pct(s["win_rate"], digits=0), "Share of trades that made money",
             "good" if s["win_rate"] >= 0.5 else "warn"),
            ("Profit factor", pf_text, "Money won ÷ money lost (above 1 is profitable)", pf_tone),
            ("In the market", pct(s["exposure"], digits=0), f"Average trade lasts {s['avg_days']:.0f} days"),
        ])
        card_row([
            ("Average winner", money(s["avg_win"], True), "Typical profit when right", "good"),
            ("Average loser", money(s["avg_loss"], True), "Typical loss when wrong", "bad"),
            ("Best / worst trade", f"{money(s['best'], True)}", f"Worst: {money(s['worst'], True)}"),
            ("Longest losing streak", f"{s['loss_streak']} trades", "In a row", "warn" if s["loss_streak"] >= 5 else ""),
        ])
        st.altair_chart(trades_chart(s, load_prices(report['data'], Path(report['data']).stat().st_mtime)))
        st.caption("Green ▲ marks where a trade was entered, red ▼ where it was closed.")
        open_now = (result["metrics"] or {}).get("trades_open", 0)
        if open_now:
            st.markdown('<div class="note">One more position was still open on the last day. It is included in the '
                        'account value above but not in these trade statistics.</div>', unsafe_allow_html=True)
        with st.expander("See every trade"):
            table = s["tr"].rename(columns={"open": "Opened", "close": "Closed", "direction": "Direction",
                                            "entry_price": "Entry price ($)", "days": "Days held"})
            table["Profit / loss"] = s["tr"]["net_pnl"].map(lambda v: money(v, True))
            st.dataframe(table.drop(columns="net_pnl"), hide_index=True)

    # step 6: caveats
    step(6, "Read this before trusting the numbers", "A replay of the past is not a promise about the future.")
    points = [
        "**Past results do not predict the future.** Markets change; a rule that worked before can stop working.",
        f"**Simple trading assumptions:** 1 contract (1,000 barrels), {money(CASH)} starting money, about ${COMMISSION:.2f} fee per "
        f"contract per trade and ${MARGIN:,} margin. These are placeholders, not a broker's real terms. "
        "Slippage (getting a slightly worse price) is not included.",
        "**Oil data is a stitched series.** Futures contracts expire, so the price history joins one contract to the "
        "next. The joins can create jumps that did not really earn or lose money, so treat results as approximate.",
        f"**One market, about {s['years']:.0f} years.** That is a small test. Do not assume it would work on gold, rates or other periods.",
        "**The AI reviewer can make mistakes.** Check the code in the last section yourself.",
    ]
    if s["n"] and s["n"] < 30:
        points.insert(1, f"**Only {s['n']} trades.** That is too few to be confident that the results are skill, not luck.")
    st.markdown("\n".join(f"- {p}" for p in points))
    show_code(code, 7)


def show_code(code, number):
    step(number, "Your Python code", "Generated by the AI, ready to run in Backtrader.")
    st.code(code, language="python")
    st.download_button("Download strategy.py", code, file_name="strategy.py", mime="text/x-python")
    st.caption("Strategy Lab is a student research prototype. It is not investment advice.")


# ----------------------------------------------------------------------------- page
st.markdown(
    '<div class="hero"><h1>📈 Strategy Lab</h1>'
    "<p>Describe a trading idea in plain English. We build it, test it on years of crude oil prices, "
    "and show you what you could have earned, and what you could have lost.</p>"
    '<div class="tag">WTI crude oil futures · daily prices · from January 2021 · live markets and news</div></div>',
    unsafe_allow_html=True)

market_panel()

if "idea" not in st.session_state:
    st.session_state["idea"] = ""


def use_example(text):
    st.session_state["idea"] = text


st.markdown("**Your trading idea**")
st.text_area("Your trading idea", key="idea", height=110, label_visibility="collapsed",
             placeholder="Example: Buy when the 20-day moving average crosses above the 50-day moving average, "
                         "and sell when it crosses below.")
st.caption("Or try an example:")
for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(label, on_click=use_example, args=(text,), width="stretch")

period = st.radio("Test on", ["2021 to 2025 (fixed)", "2021 to today (latest prices)"], horizontal=True,
                  help="The fixed period gives repeatable results. The latest option downloads new prices first.")

if st.button("Evaluate strategy", type="primary"):
    use_live = period.startswith("2021 to today")
    idea = st.session_state["idea"].strip()
    if len(idea) < 15:
        st.warning("Please describe your strategy in a sentence or two.")
    elif not os.environ.get("GROQ_API_KEY"):
        st.error("The AI key is missing. Set GROQ_API_KEY in the same window you start this app from.")
    elif not use_live and not DATA.exists():
        st.error(f"Price data not found ({DATA}). Run prepare_data.py first.")
    else:
        try:
            from groq import Groq

            with st.status("Evaluating your strategy. This takes about 30 seconds.", expanded=True) as status:
                data_path = DATA
                if use_live:
                    st.write("📡 Downloading the latest oil prices...")
                    try:
                        md.update_prices(LIVE_DATA)
                        data_path = LIVE_DATA
                    except Exception as e:
                        fallback = LIVE_DATA if LIVE_DATA.exists() else DATA
                        if not fallback.exists():
                            raise
                        data_path = fallback
                        st.warning(f"Could not download new prices ({type(e).__name__}). Using saved data instead.")
                st.write("✍️ The AI is writing your strategy code...")
                answer = gen.generate(Groq(), idea, gen.DEFAULT_MODEL)
                code = gen.extract_code(answer)
                Path("generated").mkdir(exist_ok=True)
                path = Path("generated") / f"live_{datetime.now():%Y%m%d_%H%M%S}.py"
                path.write_text(code, encoding="utf-8")
                st.write("🔍 Checking the code, then replaying past oil prices...")
                result = val.validate(path, str(data_path), idea, True, JUDGE_MODEL)
                status.update(label="Done. Your report is below.", state="complete", expanded=False)
            st.session_state["report"] = {"idea": idea, "code": code, "result": result, "data": str(data_path)}
        except SystemExit:
            st.session_state.pop("report", None)
            st.error("The AI gave no usable answer. Please try again.")
        except Exception as e:  # network problems, rate limits, wrong model name...
            st.session_state.pop("report", None)
            if type(e).__name__ == "RateLimitError":
                st.error("The AI service is busy right now. Wait a minute and try again.")
            else:
                st.error(f"Something went wrong: {type(e).__name__}: {str(e)[:250]}")

if st.session_state.get("report"):
    render_report(st.session_state["report"])
