"""Run the 4 QuantCode-Bench stages on one generated strategy.

Stages (a strategy must pass each one to reach the next):
  1. Compilation : is it valid Python?  (plus structure and safety checks)
  2. Backtest    : does it run on the data without crashing?
  3. Trade       : does it place at least one trade?
  4. Judge       : does an LLM agree the code matches the description?

Run:
    python validate_strategy.py generated/strategy_20261223_235835.py
    python validate_strategy.py generated/strategy_X.py --no-judge       (skip stage 4)
    python validate_strategy.py generated/strategy_X.py --judge-model openai/gpt-oss-20b
Needs for stage 4:  pip install groq   and   set GROQ_API_KEY=...
"""
import argparse
import ast
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

DEFAULT_CSV = "data/clean/CL_daily.csv"
TIMEOUT_SECONDS = 60
ALLOWED_IMPORTS = {"backtrader", "math"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input",
                   "globals", "locals", "getattr", "setattr", "delattr", "breakpoint"}
STAGES = ["compilation", "backtest", "trade", "judge"]


# ---------------------------------------------------------------- stage 1
def check_compilation(code):
    """Returns (passed, message)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError on line {e.lineno}: {e.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"Not allowed: import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return False, f"Not allowed: from {node.module} import ..."
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"Not allowed: use of '{node.id}'"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"Not allowed: attribute '{node.attr}'"

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if "Strategy" not in classes:
        return False, "No class named 'Strategy' found"
    cls = classes["Strategy"]
    bases = [ast.unparse(b) for b in cls.bases]
    if "bt.Strategy" not in bases and "backtrader.Strategy" not in bases:
        return False, f"Class 'Strategy' must inherit from bt.Strategy (found: {bases})"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "next" for n in cls.body):
        return False, "Class 'Strategy' has no next() method"
    return True, "valid Python, allowed imports only, bt.Strategy with next()"


# ---------------------------------------------------------------- stages 2 and 3
def child_backtest(strategy_path, csv_path):
    """Runs INSIDE a separate process. Prints one JSON line with the result."""
    out = {"ok": False}
    try:
        import backtrader as bt
        import pandas as pd
        from run_backtest import CASH, COMMISSION, CONTRACT_SIZE, MARGIN

        source = Path(strategy_path).read_text(encoding="utf-8")
        namespace = {}
        exec(compile(source, strategy_path, "exec"), namespace)

        df = pd.read_csv(csv_path, index_col="datetime", parse_dates=True)
        cerebro = bt.Cerebro()
        cerebro.adddata(bt.feeds.PandasData(dataname=df))
        cerebro.addstrategy(namespace["Strategy"])
        cerebro.broker.setcash(CASH)
        cerebro.broker.setcommission(commission=COMMISSION, margin=MARGIN, mult=CONTRACT_SIZE)
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days,
                            annualize=True, riskfreerate=0.0)

        class Recorder(bt.Analyzer):
            """Writes down the account value every day and every closed trade (for the dashboard)."""

            def start(self):
                self.equity, self.trades = [], []

            def next(self):
                day = bt.num2date(self.strategy.datas[0].datetime[0]).strftime("%Y-%m-%d")
                self.equity.append((day, round(self.strategy.broker.getvalue(), 2)))

            def notify_trade(self, trade):
                if trade.isclosed:
                    self.trades.append({
                        "open": bt.num2date(trade.dtopen).strftime("%Y-%m-%d"),
                        "close": bt.num2date(trade.dtclose).strftime("%Y-%m-%d"),
                        "direction": "Long" if trade.long else "Short",
                        "entry_price": round(trade.price, 2),
                        "net_pnl": round(trade.pnlcomm, 2),
                        "days": int(trade.barlen),
                    })

            def get_analysis(self):
                return {"equity": self.equity, "trades": self.trades}

        cerebro.addanalyzer(Recorder, _name="rec")

        result = cerebro.run()[0]
        t = result.analyzers.trades.get_analysis()
        placed = t.total.total if "total" in t and "total" in t.total else 0
        closed = t.total.closed if placed and "closed" in t.total else 0
        wins = t.won.total if closed and "won" in t else 0
        gross_won = t.won.pnl.total if closed and "won" in t else 0.0
        gross_lost = abs(t.lost.pnl.total) if closed and "lost" in t else 0.0
        final = cerebro.broker.getvalue()

        rec = result.analyzers.rec.get_analysis()
        out.update(
            ok=True,
            equity=rec["equity"],
            trade_log=rec["trades"],
            trades_open=int(t.total.open) if "total" in t and "open" in t.total else 0,
            trades_placed=int(placed),
            trades_closed=int(closed),
            win_rate_pct=round(100 * wins / closed, 1) if closed else None,
            profit_factor=round(gross_won / gross_lost, 2) if gross_lost else None,
            final_value=round(final, 2),
            total_return_pct=round((final / CASH - 1) * 100, 2),
            max_drawdown_pct=round(result.analyzers.dd.get_analysis().max.drawdown, 2),
            sharpe=result.analyzers.sharpe.get_analysis().get("sharperatio"),
        )
    except BaseException as e:  # we want every kind of failure reported, not a crash
        last_lines = traceback.format_exc().strip().splitlines()[-4:]
        out.update(ok=False, error_type=type(e).__name__, error=str(e)[:300],
                   traceback=" | ".join(last_lines))
    print("RESULT_JSON:" + json.dumps(out, default=str))


def run_backtest_safely(strategy_path, csv_path):
    """Run the generated code in a separate process with a time limit."""
    try:
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", __file__, "--child", strategy_path, csv_path],
            capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_type": "Timeout",
                "error": f"ran longer than {TIMEOUT_SECONDS}s (infinite loop?)"}
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    return {"ok": False, "error_type": "ProcessCrash", "error": (proc.stderr or proc.stdout)[-300:]}


# ---------------------------------------------------------------- stage 4
JUDGE_PROMPT = """You are a strict reviewer of trading-strategy code.
You get a strategy DESCRIPTION written by a user and the Backtrader CODE that an AI produced.
Decide whether the code implements the described strategy. Check three things:
1. Do the indicators in the code match those in the description (or an equivalent)?
2. Is the key entry and exit logic of the description implemented?
3. Is it a relevant implementation of THIS task, not a generic template for another strategy?
Ignore profitability and code style. Missing details the description never asked for are fine.
Answer with ONLY a JSON object: {"pass": true or false, "reason": "one or two sentences"}"""


def parse_judge_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return bool(data["pass"]), str(data.get("reason", ""))
    except (ValueError, KeyError):
        return None


def run_judge(description, code, model):
    import os

    from groq import Groq

    if not os.environ.get("GROQ_API_KEY"):
        return None, "No GROQ_API_KEY set (use --no-judge to skip this stage)"
    response = Groq().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": JUDGE_PROMPT},
                  {"role": "user", "content": f"DESCRIPTION:\n{description}\n\nCODE:\n{code}"}],
        temperature=0,
        max_completion_tokens=4000,
    )
    parsed = parse_judge_answer(response.choices[0].message.content)
    if parsed is None:
        return None, "Judge answer could not be read"
    return parsed


# ---------------------------------------------------------------- main
def validate(strategy_path, csv_path, description, use_judge, judge_model):
    code = Path(strategy_path).read_text(encoding="utf-8")
    result = {"file": str(strategy_path), "description": description,
              "stages": {s: {"status": "skipped"} for s in STAGES}, "metrics": None, "series": None,
              "first_failure": None}

    def fail(stage, message):
        result["stages"][stage] = {"status": "fail", "message": message}
        result["first_failure"] = stage
        return result

    ok, msg = check_compilation(code)
    if not ok:
        return fail("compilation", msg)
    result["stages"]["compilation"] = {"status": "pass", "message": msg}

    bt_result = run_backtest_safely(str(strategy_path), csv_path)
    if not bt_result["ok"]:
        return fail("backtest", f"{bt_result['error_type']}: {bt_result['error']}")
    result["stages"]["backtest"] = {"status": "pass", "message": "ran on all data without errors"}
    result["metrics"] = {k: v for k, v in bt_result.items() if k not in ("ok", "equity", "trade_log")}
    result["series"] = {"equity": bt_result["equity"], "trades": bt_result["trade_log"]}

    if bt_result["trades_placed"] < 1:
        return fail("trade", "the strategy never placed a trade on this data")
    result["stages"]["trade"] = {"status": "pass", "message": f"{bt_result['trades_placed']} trades placed"}

    if not use_judge:
        result["stages"]["judge"] = {"status": "skipped", "message": "--no-judge"}
        return result
    if not description:
        result["stages"]["judge"] = {"status": "skipped", "message": "no description (.json file not found)"}
        return result
    verdict, reason = run_judge(description, code, judge_model)
    if verdict is None:
        result["stages"]["judge"] = {"status": "error", "message": reason}
    elif verdict:
        result["stages"]["judge"] = {"status": "pass", "message": reason}
    else:
        return fail("judge", reason)
    return result


def print_report(result):
    print(f"\nFile: {result['file']}")
    print(f"Description: {result['description']}\n")
    for stage in STAGES:
        s = result["stages"][stage]
        print(f"  {stage:<12} {s['status'].upper():<8} {s.get('message', '')}")
    if result["metrics"]:
        print("\nBacktest numbers (these are NOT part of pass/fail):")
        for k, v in result["metrics"].items():
            print(f"  {k}: {v}")
    statuses = [result["stages"][s]["status"] for s in STAGES]
    if result["first_failure"]:
        overall = f"FAILED at stage: {result['first_failure']}"
    elif all(s == "pass" for s in statuses):
        overall = "PASS (all 4 stages)"
    else:
        overall = "passed the stages that ran, but the judge did not give a verdict (skipped or error)"
    print("\nOVERALL:", overall)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child_backtest(sys.argv[2], sys.argv[3])

    parser = argparse.ArgumentParser()
    parser.add_argument("strategy", help="path to generated strategy .py file")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b")
    args = parser.parse_args()

    path = Path(args.strategy)
    meta = path.with_suffix(".json")
    description = json.loads(meta.read_text(encoding="utf-8"))["description"] if meta.exists() else None

    result = validate(path, args.csv, description, not args.no_judge, args.judge_model)
    print_report(result)
    out_path = path.with_name(path.stem + "_result.json")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
