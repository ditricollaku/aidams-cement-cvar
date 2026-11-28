"""
Add non-controlling (minority) interests to data/raw/financials_cache.csv WITHOUT refreshing
any other market data, so the main results stay on the same snapshot.

Run once from the repo root (needs internet):
    pixi run python scripts/fetch_minority_interest.py

Adds `minority_interest_usd_m` (latest annual balance sheet, converted with the cached
fx_fin_to_usd rate). The pipeline then reports an extra robustness row,
"EV incl. non-controlling interests", in Table 9.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as cfg  # noqa: E402

ROW_NAMES = ["Minority Interest", "Minority Interests", "Non Controlling Interests"]


def latest_minority_interest(ticker: str) -> float:
    bs = yf.Ticker(ticker).balance_sheet
    if bs is None or bs.empty:
        return np.nan
    for name in ROW_NAMES:
        if name in bs.index:
            vals = bs.loc[name].dropna()
            if not vals.empty:
                return float(vals.iloc[0])  # most recent fiscal year first
    return np.nan


def main() -> None:
    fin = pd.read_csv(cfg.FINANCIALS_CACHE_FILE)
    values = []
    for _, row in fin.iterrows():
        mi = latest_minority_interest(row["ticker"])
        mi_usd_m = mi * row["fx_fin_to_usd"] / 1e6 if pd.notna(mi) else np.nan
        print(f"{row['company']:22s} {row['ticker']:15s} minority interest (USD m): {mi_usd_m:,.0f}")
        values.append(mi_usd_m)
        time.sleep(0.35)
    fin["minority_interest_usd_m"] = values
    fin.to_csv(cfg.FINANCIALS_CACHE_FILE, index=False)
    print(f"\nSaved to {cfg.FINANCIALS_CACHE_FILE}. Check the numbers against annual reports before committing.")


if __name__ == "__main__":
    main()
