"""Run one hand-written strategy on the cleaned crude oil data.

Purpose: prove that data + Backtrader work BEFORE any LLM is involved.
Run:  python run_backtest.py
      python run_backtest.py data/clean/CL_daily.csv     (other file)
"""
import sys

import backtrader as bt
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/clean/CL_daily.csv"

# Placeholder trading assumptions (write these in your documentation)
CASH = 100_000       # starting money
CONTRACT_SIZE = 1000  # one WTI crude futures contract = 1000 barrels
MARGIN = 7_000       # money blocked per contract (rough figure, check with FuturesFirst)
COMMISSION = 2.5     # fee per contract per side (rough figure)


class SmaCrossover(bt.Strategy):
    """Buy when the 20-day average crosses above the 50-day average.
    Sell (close the position) when it crosses below."""

    params = dict(fast=20, slow=50)

    def __init__(self):
        sma_fast = bt.indicators.SMA(self.data.close, period=self.p.fast)
        sma_slow = bt.indicators.SMA(self.data.close, period=self.p.slow)
        # +1 on the day fast crosses above slow, -1 when it crosses below
        self.cross = bt.indicators.CrossOver(sma_fast, sma_slow)

    def next(self):
        if not self.position and self.cross[0] > 0:
            self.buy(size=1)
        elif self.position and self.cross[0] < 0:
            self.close()


def main():
    df = pd.read_csv(CSV, index_col="datetime", parse_dates=True)
    data = bt.feeds.PandasData(dataname=df)  # columns: open high low close volume

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(SmaCrossover)

    cerebro.broker.setcash(CASH)
    # futures-style costs: fixed fee per contract, margin, and a 1000x multiplier
    cerebro.broker.setcommission(commission=COMMISSION, margin=MARGIN, mult=CONTRACT_SIZE)

    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")

    result = cerebro.run()[0]
    trades = result.analyzers.trades.get_analysis()
    dd = result.analyzers.dd.get_analysis()

    total = trades.total.closed if "total" in trades and "closed" in trades.total else 0
    won = trades.won.total if total and "won" in trades else 0
    final = cerebro.broker.getvalue()

    print(f"data rows:        {len(df)}  ({df.index.min().date()} to {df.index.max().date()})")
    print(f"start value:      {CASH:,.0f}")
    print(f"final value:      {final:,.0f}")
    print(f"total return:     {(final / CASH - 1) * 100:.2f}%")
    print(f"closed trades:    {total}")
    print(f"winning trades:   {won}")
    print(f"max drawdown:     {dd.max.drawdown:.2f}%")


if __name__ == "__main__":
    main()
