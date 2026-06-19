"""
data_loader.py
--------------
Pobieranie i wstępne przetwarzanie danych giełdowych z Yahoo Finance.
Oblicza logarytmiczne stopy zwrotu, które są podstawą całej dalszej analizy.

DLACZEGO LOGARYTMICZNE STOPY ZWROTU?
- Log-returns są addytywne w czasie: r_total = r1 + r2 + ... + rn
- Mają lepsze własności statystyczne (bliżej normalności niż zwykłe stopy)
- Zapewniają symetrię: zysk +100% vs strata -50% mają tę samą wartość bezwzględną
- Formuła: r_t = ln(P_t / P_{t-1})
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os

TICKERS = {
    "AAPL":  "Apple Inc.",
    "HAL":   "Halliburton Co.",
    "GS":    "Goldman Sachs Group Inc."
}

START = "2000-01-01"
END   = "2026-01-01"


def download_data(tickers=TICKERS, start=START, end=END, cache_dir="data"):
    """
    Pobiera dane z yfinance, zapisuje do CSV (cache), oblicza log-returns.

    Returns
    -------
    prices : pd.DataFrame   – ceny zamknięcia (Adj Close)
    log_ret : pd.DataFrame  – logarytmiczne stopy zwrotu
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "prices_raw.csv")

    if os.path.exists(cache_path):
        print(f"[cache] Wczytuję dane z {cache_path}")
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        print("[yfinance] Pobieram dane…")
        raw = yf.download(
            list(tickers.keys()),
            start=start,
            end=end,
            auto_adjust=True,   # koryguje o dywidendy i splity
            progress=False
        )
        prices = raw["Close"][list(tickers.keys())]
        prices.to_csv(cache_path)
        print(f"[cache] Zapisano do {cache_path}")

    prices = prices.dropna(how="all")

    # Logarytmiczne stopy zwrotu: ln(P_t / P_{t-1})
    log_ret = np.log(prices / prices.shift(1)).dropna()

    print(f"\n✓ Dane: {prices.shape[0]} sesji | {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"✓ Log-returns: {log_ret.shape}")
    return prices, log_ret


def basic_stats(log_ret: pd.DataFrame) -> pd.DataFrame:
    """
    Podstawowe statystyki opisowe stóp zwrotu.
    Kurtoza > 3 (excess kurtosis > 0) świadczy o 'grubych ogonach' –
    ekstremalnych zdarzeniach częstszych niż w rozkładzie normalnym.
    """
    stats = pd.DataFrame({
        "Średnia roczna":   log_ret.mean() * 252,
        "Vol roczna":       log_ret.std() * np.sqrt(252),
        "Sharpe (approx)": (log_ret.mean() * 252) / (log_ret.std() * np.sqrt(252)),
        "Skośność":         log_ret.skew(),
        "Kurtoza (excess)": log_ret.kurt(),   # excess kurtosis (normal=0)
        "Min dzienny":      log_ret.min(),
        "Max dzienny":      log_ret.max(),
    })
    return stats.round(4)


if __name__ == "__main__":
    prices, log_ret = download_data()
    print("\n=== Statystyki opisowe ===")
    print(basic_stats(log_ret).T)
