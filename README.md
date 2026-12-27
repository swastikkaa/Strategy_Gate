# Can an LLM turn a trading idea into code that really does what you asked?

An end-to-end prototype that takes a **plain-English trading strategy**, asks an LLM to write **Backtrader** code for it, and then **checks the result in four stages** instead of only asking "does the code run?". It then shows a trader-friendly report with the build score, return, risk, trades and the generated Python code.

Built by third-year B.Tech students at Thapar Institute of Engineering and Technology as part of a Finance + Technology elective in collaboration with FuturesFirst.
Team: 
Team:
- Swastika Singh ([@github-id](https://github.com/swastikkaa))
- Bhuvik Garg ([@github-id](https://github.com/bhuvikgarg))
- Mridul Gupta([@github-id](https://github.com/guptad233))
- Bhavyam Misra([@github-id](https://github.com/bhavyammisra))

> **Research question:** How reliably can large language models translate natural-language trading instructions into executable strategies that correctly implement the intended financial logic?

This is a student research prototype. It is **not investment advice**.

<!-- Add 2 or 3 screenshots of the app here, e.g. ![Report](docs/report.png) -->

---

## Contents
1. [How it works](#how-it-works)
2. [Results of our experiment](#results-of-our-experiment)
3. [Quick start](#quick-start)
4. [Project structure](#project-structure)
5. [Data](#data)
6. [Trading assumptions](#trading-assumptions)
7. [Limitations](#limitations)
8. [Relation to the paper](#relation-to-the-paper)
9. [Troubleshooting](#troubleshooting)

---

## How it works

```mermaid
flowchart LR
    A["Plain-English<br/>trading idea"] --> B["LLM writes<br/>Backtrader code"]
    B --> C{"1. Compilation<br/>valid and safe?"}
    C -- pass --> D{"2. Backtest<br/>runs on 5 years?"}
    D -- pass --> E{"3. Trade<br/>places a trade?"}
    E -- pass --> F{"4. Judge<br/>matches the idea?"}
    F -- pass --> G["Report: build score,<br/>return, risk, trades, code"]
    C -- fail --> X["Failure report<br/>with reason"]
    D -- fail --> X
    E -- fail --> X
    F -- fail --> X
```

A strategy must pass each stage to reach the next, so the first failure tells you exactly where and why it went wrong.

| Stage | Question | Fails when |
|---|---|---|
| 1. Compilation | Is it valid, safe Python with the right structure? | Syntax error; an import other than `backtrader` or `math`; use of `open`, `exec`, `eval` and similar; no class named `Strategy` that inherits `bt.Strategy` and has `next()` |
| 2. Backtest | Does it run over all the historical data? | Any crash, or it runs longer than 60 seconds |
| 3. Trade | Does it place at least one trade? | The rules never trigger on this data |
| 4. Judge | Does the code implement what the user described? | A second LLM reads the description and the code and says no |

**Code correctness and financial performance are kept separate.** Return, drawdown, Sharpe ratio, win rate and profit factor are reported for information. They never decide whether a strategy passes.

### The app (Strategy Lab)
A single page: type an idea, click **Evaluate strategy**, and read the report from top to bottom:
1. what we checked, in plain words
2. the build score (checks passed out of 4)
3. what you could have earned, compared with simply holding oil
4. how risky it was (worst drop, time in a loss, Sharpe ratio)
5. the trades (win rate, profit factor, an entry/exit chart, every trade in a table)
6. caveats to read before trusting the numbers
7. the generated Python code, with a download button

---

## Results of our experiment

We ran **16 crude oil strategy descriptions** (6 easy, 6 medium, 4 hard; see `tasks.json`) through three models on Groq, **one attempt per task** (no retries, no feedback), temperature 0.2. Run on 24 December 2026.

| Model | Compilation | Backtest | Trade | Judge (all 4 stages) |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 16/16 | 14/16 | 12/16 | **12/16 (75%)** |
| `openai/gpt-oss-20b` | 16/16 | 11/16 | 8/16 | **8/16 (50%)** |
| `qwen/qwen3.8-27b` | 16/16 | 11/16 | 8/16 | **8/16 (50%)** |

Each stage counts the tasks that passed it and every earlier stage.

Overall pass rate by difficulty:

| Model | Easy | Medium | Hard |
|---|---|---|---|
| `openai/gpt-oss-120b` | 100% | 83% | 25% |
| `openai/gpt-oss-20b` | 83% | 33% | 25% |
| `qwen/qwen3.8-27b` | 83% | 33% | 25% |

### What we found
- **Writing valid Python is not the problem.** All three models passed compilation on every task. The losses come later.
- **12 backtest failures were all wrong Backtrader names or arguments** (9 `AttributeError`, 3 `TypeError`), for example `.up`/`.dn` instead of `.top`/`.bot` on Bollinger Bands, `period_k` instead of `period` for Stochastic, `bt.indicators.Stdev` (which does not exist). None was a logic mistake.
- **8 strategies never traded.** In the cases we inspected, the cause was conditions that can never be true: `Highest(high, 20)` includes today's bar, so "close above the highest high" never happens (use `[-1]` for previous days), and `ROC` returns a fraction (-0.05), not a percent (-5). One task (RSI below 30 while above the 200-day average) may simply be too rare in this data.
- **The same four tasks failed for all models** (T07, T14, T15, T16), and the 20b and Qwen models failed exactly the same eight. Part of what we measure is the tasks and Backtrader quirks, not only model ability.
- **The judge rejected nothing in the batch.** All 28 strategies that reached stage 4 passed it. In a manual test, where we paired working SMA code with an RSI description, it correctly rejected the mismatch. See [Limitations](#limitations).

**How to read these numbers:** 16 tasks is small (one task is about 6 percentage points), the three models share most failures, and the generator and the judge are the same model family. Treat the model ranking as suggestive, not proven. Do not compare these percentages with the paper's; the tasks, prompt, data and models differ.

All raw outputs are in `runs/`: the generated code for every model and task, `results.csv` (one row per run) and `summary.csv`.

---

## Quick start

Python 3.10 or newer. Tested on Windows with Python 3.13.

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

**1. Get an API key** (free) from https://console.groq.com/keys and set it. On Windows:
```
setx GROQ_API_KEY "your-key-here"
```
Close the window and open a new one. (`set GROQ_API_KEY=...` works too, but only for that one window.) On macOS/Linux: `export GROQ_API_KEY=your-key-here`.
**Never commit your key.**

**2. Download and clean the price data**
```
python prepare_data.py
```

**3. Sanity check: run a hand-written strategy** (no LLM involved)
```
python run_backtest.py
```
It should print about 1,251 rows and 13 trades for the 20/50 moving average crossover.

**4. Launch the app**
```
python -m streamlit run app.py
```

### Live markets and news
The app also shows current prices (oil, gas, gold, dollar index, S&P 500) and the latest oil headlines, with an
optional AI summary. No new API key is needed: prices come from Yahoo Finance and headlines from Google News RSS.
Choose **2021 to today** to backtest on the latest prices; they are saved in `CL_daily_live.csv`, so the fixed
file used for the experiment does not change. News is for information only and is not part of the backtest.
Test the data sources alone with `python Backend/market_data.py`.

### Other commands
```bash
# Generate a strategy from a sentence (saved in generated/)
python generate_strategy.py "Buy when RSI(14) drops below 30 and sell when it rises above 70."
python generate_strategy.py --list-models        # see which models your key can use

# Run the four stages on one generated file
python validate_strategy.py generated/strategy_XXXX.py
python validate_strategy.py generated/strategy_XXXX.py --no-judge

# Reproduce the experiment (16 tasks x 3 models; safe to stop and restart)
python batch_run.py
python batch_run.py --models openai/gpt-oss-120b --limit 3     # quick trial
python batch_run.py --summary-only                              # just print the tables
```
Model answers vary slightly between runs, so a rerun will not match our table exactly.

---

## Project structure

```
prepare_data.py       download and clean daily crude oil prices (yfinance)
run_backtest.py       hand-written 20/50 crossover; also holds the shared trading assumptions
generate_strategy.py  plain English -> Backtrader code (Groq API, prompt with Backtrader rules)
validate_strategy.py  the four stages, run in a separate process with a time limit
batch_run.py          many tasks x many models -> runs/results.csv and runs/summary.csv
tasks.json            the 16 task descriptions with difficulty levels
market_data.py        live prices, oil news and latest price history
app.py                Strategy Lab, the Streamlit report
runs/                 saved experiment outputs (code per model and task, results, summary)
data/                 created by prepare_data.py (not committed)
generated/            strategies created in the app or by generate_strategy.py (not committed)
```

---

## Data

- **Instrument:** WTI crude oil futures, Yahoo Finance symbol `CL=F`, via the `yfinance` library.
- **Frequency and range:** daily OHLCV (open, high, low, close, volume), 4 January 2021 to 31 December 2025. We start in 2021 to avoid the negative oil price of April 2020.
- **Cleaning:** removes duplicate dates, missing values, zero or negative prices, rows where high/low are inconsistent with open/close, and zero-volume days. In our download, 1,257 rows came in and 6 zero-volume days were removed, leaving **1,251**. Six daily moves above 8% were kept and flagged, because oil can genuinely move that much.
- **Not committed:** the price files are not in this repository, because Yahoo Finance data is for personal and research use. Run `prepare_data.py` to download it. Yahoo may revise history slightly, so numbers can differ a little from ours.

**Futures caveat.** A futures contract expires. `CL=F` joins one month's contract to the next, and at each join the price can jump even though nobody made or lost that money. This can create false signals and wrong profits. We did not handle rollover; treat backtest returns as approximate. Contract-by-contract data with proper roll handling is the obvious next step.

---

## Trading assumptions

Defined at the top of `run_backtest.py` and used everywhere. These are **placeholders, not a broker's real terms.**

| Setting | Value |
|---|---|
| Starting cash | $100,000 |
| Position size | 1 contract = 1,000 barrels |
| Margin | $7,000 per contract |
| Commission | $2.50 per contract per side |
| Execution | At the next day's open (no look-ahead) |
| Slippage | Not modelled |

---

## Limitations

- **Small benchmark:** 16 tasks, one instrument, about five years of daily data, one prompt, one attempt per task.
- **The judge is an LLM and can be wrong.** In the batch, `gpt-oss-120b` judged its own output and the output of the other models, and it rejected nothing. We have only one manual example showing it can reject a mismatch, so its true catch rate is unmeasured.
- **Our prompt contains Backtrader hints** (for example, use `[0]` and `CrossOver`). That raises pass rates compared with a bare prompt, and our prompt is our own design.
- **Reasoning models can run out of tokens**, and a truncated answer shows up as a compilation failure.
- **The safety check is not a real sandbox.** It combines an AST check (allowed imports, banned names) with a separate process and a time limit. It stops obvious problems but is not security-grade.
- **Rollover is not handled** (see Data), and fees and margin are placeholders.
- **Profit numbers are not evidence of skill.** For example, one RSI strategy showed +66% with a 100% win rate, but on only 5 trades.

### Ideas for next steps
1. Measure the judge: pair working code with wrong descriptions on purpose and report how often it rejects them.
2. Add a Backtrader API cheat sheet to the prompt and compare against the current prompt.
3. Use contract-by-contract futures data with proper rollover.
4. Add more instruments (Brent, natural gas, gold, Treasury futures) and more tasks.
5. Allow repair attempts (feed the error back to the model) and compare with single attempts.

---

## Relation to the paper

This project follows the **evaluation idea** of *QuantCode-Bench* ([arXiv:2604.15151](https://arxiv.org/abs/2604.15151), [code](https://github.com/LimexAILab/QuantCode-Bench)): generate Backtrader strategies from text and score them in stages, namely compilation, backtest, trade placement and an LLM judge.

| | QuantCode-Bench | This project |
|---|---|---|
| Benchmark | 400 tasks | 16 tasks written by us |
| Markets | Many instruments and timeframes | One: WTI crude oil, daily |
| Prompt, judge, models | The paper's own setup | Our own prompt and judge; Groq-hosted models |
| Extra | | Trader-style report (return, risk, trades) and a web app |

We did not reproduce the paper's results, and our numbers are not comparable with them. The architecture of [QuantDinger](https://github.com/OpenByteInc/QuantDinger) was a reference for how a trading platform is organised; no code from it is used here.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "API key missing" after a restart | `set` only lasts for one window. Use `setx` and open a new window (see Quick start). |
| `model_not_found` / `does not exist` | Groq retires models. Run `python generate_strategy.py --list-models` and use a name from the list with `--model`, or set `GROQ_MODEL`. |
| "No data received" from `prepare_data.py` | Check your internet, then `pip install -U yfinance`. |
| Streamlit complains about unknown arguments | `pip install -U streamlit` |
| "API busy" messages during `batch_run.py` | Groq's free tier has rate limits. The script waits and retries by itself; leave it running. |
