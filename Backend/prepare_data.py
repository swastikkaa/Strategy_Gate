"""Download and clean daily WTI crude oil futures data (CL=F).

Setup:  pip install yfinance pandas
Run:    python prepare_data.py
"""
from pathlib import Path

import pandas as pd

SYMBOL = "CL=F"
START = "2021-01-01"   # starts after the negative-price event of April 2020
END = "2026-01-01"     # end date is not included; fixed so results repeat
PRICES = ["open", "high", "low", "close"]


def download():
    import yfinance as yf

    df = yf.Ticker(SYMBOL).history(start=START, end=END, interval="1d", auto_adjust=False)
    if df.empty:
        raise SystemExit("No data received. Check internet, or run: pip install -U yfinance")
    return df


def clean(raw):
    """Return (clean table, report of what was found)."""
    df = raw.copy()
    df.columns = [c.lower() for c in df.columns]
    df = df[PRICES + ["volume"]]

    # keep only the date, without time zone
    index = pd.to_datetime(df.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    df.index = index.normalize()
    df.index.name = "datetime"
    df = df.sort_index()

    report = {"rows downloaded": len(df)}

    def drop(bad, reason):
        nonlocal df
        report[reason] = int(bad.sum())
        df = df[~bad]

    drop(df.index.duplicated(keep="last"), "removed: duplicate date")
    drop(df[PRICES + ["volume"]].isna().any(axis=1), "removed: missing value")
    drop((df[PRICES] <= 0).any(axis=1), "removed: price zero or negative")
    drop((df["high"] < df[PRICES].max(axis=1)) | (df["low"] > df[PRICES].min(axis=1)),
         "removed: high/low not consistent")
    drop(df["volume"] <= 0, "removed: no trading volume")

    report["rows kept"] = len(df)
    # large moves are real market events or contract changes: report, do not delete
    report["kept but check: daily move above 8%"] = int((df["close"].pct_change().abs() > 0.08).sum())
    return df, report


def main():
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/clean").mkdir(parents=True, exist_ok=True)

    raw = download()
    raw.to_csv("data/raw/CL_daily_raw.csv")

    df, report = clean(raw)
    df.to_csv("data/clean/CL_daily.csv")

    for name, value in report.items():
        print(f"{name}: {value}")
    print("date range:", df.index.min().date(), "to", df.index.max().date())


if __name__ == "__main__":
    main()
