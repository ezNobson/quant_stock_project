"""
backtesting.py
--------------
Backtesting strategii inwestycyjnych i stress testing portfela.

CO TO JEST BACKTESTING?
========================
Backtesting = symulacja strategii inwestycyjnej na danych historycznych,
jakbyśmy cofnęli czas i handlowali wtedy, gdy już znamy dane.

KLUCZOWE ZASADY UCZCIWEGO BACKTESTINGU:
  1. Walk-Forward: model trenujemy na danych do czasu T,
     testujemy na danych T+1..T+n (nigdy nie „zaglądamy w przyszłość")
  2. Koszty transakcji: nikt nie handluje za darmo – spread, prowizja
  3. Brak look-ahead bias: żadna informacja z przyszłości nie trafia do sygnału

STRATEGIE W TYM SKRYPCIE:
  • Buy & Hold           – kupujemy i trzymamy (benchmark)
  • Mean Reversion (RSI) – kupuj, gdy RSI < 30 (wyprzedany); sprzedaj gdy RSI > 70
  • Moving Average Cross – kupuj gdy MA(20) > MA(50), sprzedaj gdy odwrotnie

METRYKI OCENY STRATEGII:
  • Total Return       – całkowity zwrot
  • CAGR              – Compound Annual Growth Rate
  • Sharpe Ratio      – zwrot / ryzyko (wyższy = lepszy, >1 dobry)
  • Max Drawdown      – największy spadek od szczytu (miara ryzyka)
  • Calmar Ratio      – CAGR / |Max Drawdown|
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


# ─── Wskaźniki techniczne ────────────────────────────────────────────────────

def compute_rsi(prices: pd.Series, window=14) -> pd.Series:
    """
    Relative Strength Index – mierzy „siłę" trendu (0–100).
    RSI < 30 → rynek wyprzedany (potencjalny sygnał kupna)
    RSI > 70 → rynek wykupiony (potencjalny sygnał sprzedaży)
    """
    delta = prices.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs  = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """
    Drawdown = bieżący spadek od historycznego szczytu krzywej kapitału.
    Wzór: DD_t = (Equity_t - max(Equity_0..t)) / max(Equity_0..t)
    """
    rolling_max = equity_curve.cummax()
    drawdown    = (equity_curve - rolling_max) / rolling_max
    return drawdown


# ─── Metryki wydajności ──────────────────────────────────────────────────────

def performance_metrics(equity_curve: pd.Series, rf_annual=0.03) -> dict:
    """
    Oblicza standardowe metryki oceny strategii.

    Parameters
    ----------
    equity_curve : pd.Series  – wartość portfela w czasie (np. zaczyna od 1.0)
    rf_annual    : float      – roczna stopa wolna od ryzyka (do Sharpe'a)
    """
    log_ret   = np.log(equity_curve / equity_curve.shift(1)).dropna()
    n_days    = len(log_ret)
    n_years   = n_days / 252

    total_ret = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1
    cagr      = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1

    rf_daily  = rf_annual / 252
    excess    = log_ret - rf_daily
    sharpe    = excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0

    dd        = compute_drawdown(equity_curve)
    max_dd    = dd.min()
    calmar    = cagr / abs(max_dd) if max_dd != 0 else np.inf

    vol_annual = log_ret.std() * np.sqrt(252)

    return {
        "Total Return":   round(total_ret * 100, 2),
        "CAGR (%)":       round(cagr * 100, 2),
        "Vol roczna (%)": round(vol_annual * 100, 2),
        "Sharpe Ratio":   round(sharpe, 3),
        "Max Drawdown (%)": round(max_dd * 100, 2),
        "Calmar Ratio":   round(calmar, 3),
        "N dni":          n_days,
    }


# ─── Strategie inwestycyjne ──────────────────────────────────────────────────

def strategy_buy_hold(prices: pd.Series) -> pd.Series:
    """Benchmark: kupujemy pierwszego dnia i trzymamy do końca."""
    equity = prices / prices.iloc[0]
    return equity


def strategy_rsi(prices: pd.Series, rsi_low=30, rsi_high=70,
                 transaction_cost=0.001) -> pd.Series:
    """
    Mean-reversion na bazie RSI.
    Pozycja = 1 (long) gdy RSI < rsi_low, 0 (brak pozycji) gdy RSI > rsi_high.
    transaction_cost = 0.1% per transakcja (obustronnie).
    """
    rsi      = compute_rsi(prices)
    position = pd.Series(0.0, index=prices.index)

    in_position = False
    for i in range(1, len(prices)):
        if not in_position and rsi.iloc[i] < rsi_low:
            in_position = True
        elif in_position and rsi.iloc[i] > rsi_high:
            in_position = False
        position.iloc[i] = 1.0 if in_position else 0.0

    # Obliczamy zwroty portfela (z kosztami przy zmianie pozycji)
    log_ret     = np.log(prices / prices.shift(1)).fillna(0)
    pos_change  = position.diff().abs().fillna(0)
    cost        = pos_change * transaction_cost

    port_log_ret = position.shift(1).fillna(0) * log_ret - cost
    equity       = np.exp(port_log_ret.cumsum())
    equity.iloc[0] = 1.0
    return equity


def strategy_ma_cross(prices: pd.Series, fast=20, slow=50,
                      transaction_cost=0.001) -> pd.Series:
    """
    Moving Average Crossover.
    Kupuj gdy krótka MA (fast) przekroczy długą MA (slow) od dołu → trend wzrostowy.
    Sprzedaj gdy fast spadnie poniżej slow → trend spadkowy.
    """
    ma_fast  = prices.rolling(fast).mean()
    ma_slow  = prices.rolling(slow).mean()
    position = (ma_fast > ma_slow).astype(float).shift(1).fillna(0)

    log_ret    = np.log(prices / prices.shift(1)).fillna(0)
    pos_change = position.diff().abs().fillna(0)
    cost       = pos_change * transaction_cost

    port_log_ret = position * log_ret - cost
    equity       = np.exp(port_log_ret.cumsum())
    equity.iloc[0] = 1.0
    return equity


def strategy_garch_vol_filter(prices: pd.Series, garch_result,
                              vol_threshold: float = 0.25,
                              transaction_cost: float = 0.001) -> pd.Series:
    """
    GARCH Volatility Filter Strategy
    ─────────────────────────────────
    Idea: nie handluj gdy rynek jest zbyt burzliwy.

    Sygnał z GARCH:
      • Jeśli warunkowa vol roczna < vol_threshold → pozycja LONG (jesteśmy w rynku)
      • Jeśli warunkowa vol roczna >= vol_threshold → wychodzimy z rynku (cash)

    Intuicja: GARCH mówi nam "dziś jest niebezpiecznie" zanim cena spadnie.
    Wysoka vol = duże ryzyko = lepiej stać z boku.

    vol_threshold=0.25 → wychodzimy gdy prognozowana vol roczna > 25%
    """
    # Warunkowa vol dzienna z GARCH → roczna (w ułamku, nie %)
    cond_vol_annual = garch_result.conditional_volatility / 100 * np.sqrt(252)
    cond_vol_annual = cond_vol_annual.reindex(prices.index).ffill()

    # Sygnał: 1 = long, 0 = cash
    signal = (cond_vol_annual < vol_threshold).astype(float)
    position = signal.shift(1).fillna(0)  # shift(1): nie znamy vol dzisiaj do jutra

    log_ret = np.log(prices / prices.shift(1)).fillna(0)
    pos_change = position.diff().abs().fillna(0)
    cost = pos_change * transaction_cost

    port_ret = position * log_ret - cost
    equity = np.exp(port_ret.cumsum())
    equity.iloc[0] = 1.0
    return equity




# ─── Walk-Forward Backtesting ────────────────────────────────────────────────

def walk_forward_backtest(prices: pd.Series, train_size=0.6,
                          strategy_fn=strategy_ma_cross) -> dict:
    """
    Walk-Forward Backtest:
      1. Podziel dane: train (60%) + test (40%)
      2. Strategię 'trenujemy'/kalibrujemy na train
      3. Oceniamy na test (dane, których strategia 'nie widziała')

    Dlaczego to ważne? In-sample wyniki ZAWSZE są lepsze od out-of-sample.
    Prawdziwy test strategii to tylko dane spoza okresu trenowania.
    """
    split     = int(len(prices) * train_size)
    train_px  = prices.iloc[:split]
    test_px   = prices.iloc[split:]

    eq_train = strategy_fn(train_px)
    eq_test  = strategy_fn(test_px)

    bh_train = strategy_buy_hold(train_px)
    bh_test  = strategy_buy_hold(test_px)

    return {
        "train": {
            "strategy": performance_metrics(eq_train),
            "buy_hold": performance_metrics(bh_train),
            "equity":   eq_train,
        },
        "test": {
            "strategy": performance_metrics(eq_test),
            "buy_hold": performance_metrics(bh_test),
            "equity":   eq_test,
        },
        "split_date": prices.index[split],
    }


# ─── Expanding Window Backtesting ────────────────────────────────────────────

def expanding_window_backtest(prices: pd.Series,
                              strategy_fns: dict,
                              min_train_years: int = 3,
                              test_window_years: int = 2) -> pd.DataFrame:
    """
    Expanding Window Walk-Forward Backtest
    ───────────────────────────────────────
    Zamiast jednego splitu 60/40 robimy WIELE okien:

      Split 1: ███████░░░░░░░░░░░░░  train 2001-2004 | test 2004-2006
      Split 2: ██████████░░░░░░░░░░  train 2001-2006 | test 2006-2008
      Split 3: ███████████████░░░░░  train 2001-2008 | test 2008-2010
      ...
      Split N: █████████████████████  train rośnie   | test przesuwa się

    DLACZEGO TO LEPSZE niż jeden split?
      • Jeden split może trafić na szczęśliwy/nieszczęśliwy okres testowy
      • Expanding window daje ROZKŁAD wyników – widzimy stabilność strategii
      • Bardziej miarodajne Sharpe, CAGR, Drawdown

    Returns DataFrame z metrykami dla każdego okna i strategii.
    """
    dt_index = prices.index
    start = dt_index[0]
    end = dt_index[-1]

    # Generujemy daty podziałów
    split_dates = []
    current = start + pd.DateOffset(years=min_train_years)
    while current + pd.DateOffset(years=test_window_years) <= end:
        split_dates.append(current)
        current += pd.DateOffset(years=test_window_years)

    rows = []
    for split_date in split_dates:
        test_end = split_date + pd.DateOffset(years=test_window_years)
        test_end = min(test_end, end)

        train_prices = prices[prices.index < split_date]
        test_prices = prices[(prices.index >= split_date) & (prices.index < test_end)]

        if len(test_prices) < 60:
            continue

        for strat_name, strat_fn in strategy_fns.items():
            try:
                eq_test = strat_fn(test_prices)
                eq_bh = strategy_buy_hold(test_prices)
                m = performance_metrics(eq_test)
                m_bh = performance_metrics(eq_bh)

                rows.append({
                    "Strategia": strat_name,
                    "Train start": start.strftime("%Y-%m"),
                    "Train end": split_date.strftime("%Y-%m"),
                    "Test start": split_date.strftime("%Y-%m"),
                    "Test end": test_end.strftime("%Y-%m"),
                    "CAGR (%)": m["CAGR (%)"],
                    "Sharpe": m["Sharpe Ratio"],
                    "Max DD (%)": m["Max Drawdown (%)"],
                    "Vol (%)": m["Vol roczna (%)"],
                    "BH CAGR (%)": m_bh["CAGR (%)"],
                    "BH Sharpe": m_bh["Sharpe Ratio"],
                    "Alpha": round(m["CAGR (%)"] - m_bh["CAGR (%)"], 2),
                })
            except Exception as e:
                pass

    return pd.DataFrame(rows)


# ─── Stress Testing ──────────────────────────────────────────────────────────

STRESS_PERIODS = {
    "Dot-com crash (2000-2002)":  ("2000-03-01", "2002-10-01"),
    "Kryzys finansowy (2008-2009)": ("2008-01-01", "2009-03-31"),
    "Flash Crash (2010-05)":       ("2010-05-01", "2010-06-30"),
    "COVID crash (2020-02/03)":    ("2020-02-01", "2020-04-30"),
    "Bear market 2022":            ("2022-01-01", "2022-10-31"),
}


def stress_test(prices: pd.Series, strategy_fn=strategy_buy_hold) -> pd.DataFrame:
    """
    Stress testing = ocena zachowania strategii w ekstremalnych warunkach.

    Dla każdego historycznego kryzysu obliczamy:
      – Max Drawdown (jak głęboko spadła wartość portfela)
      – Total Return (ile zarobiliśmy/straciliśmy w tym okresie)

    To pozwala odpowiedzieć: 'Czy ta strategia przeżyje następny kryzys?'
    """
    results = []
    for period_name, (start, end) in STRESS_PERIODS.items():
        mask   = (prices.index >= start) & (prices.index <= end)
        sub_px = prices[mask]
        if len(sub_px) < 10:
            continue
        equity  = strategy_fn(sub_px)
        metrics = performance_metrics(equity)
        results.append({
            "Okres":                period_name,
            "Total Return (%)":    metrics["Total Return"],
            "Max Drawdown (%)":    metrics["Max Drawdown (%)"],
            "Sharpe":              metrics["Sharpe Ratio"],
            "N dni":               metrics["N dni"],
        })
    return pd.DataFrame(results)


def historical_var(log_returns: pd.Series, confidence=0.95) -> float:
    """
    Historyczny Value at Risk (VaR) – ile maksymalnie możemy stracić
    w ciągu 1 dnia z prawdopodobieństwem `confidence`.

    Np. VaR(95%) = -2.5% oznacza: w 95% dni straty nie przekroczą 2.5%.
    W pozostałych 5% (tzw. 'ogon rozkładu') strata może być większa.
    """
    return float(np.percentile(log_returns.dropna(), (1 - confidence) * 100))


def expected_shortfall(log_returns: pd.Series, confidence=0.95) -> float:
    """
    Expected Shortfall (ES / CVaR) – średnia strata w najgorszych (1-confidence)%
    przypadkach. Lepiej niż VaR opisuje ryzyko 'ogona'.
    """
    var = historical_var(log_returns, confidence)
    tail = log_returns[log_returns <= var]
    return float(tail.mean()) if len(tail) > 0 else var





if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import download_data
    prices, log_ret = download_data()

    ticker = "AAPL"
    print(f"\n=== Walk-Forward Backtest – {ticker} (MA Cross) ===")
    wf = walk_forward_backtest(prices[ticker], strategy_fn=strategy_ma_cross)
    print(f"\nTrain ({wf['split_date'].date()} split):")
    print(f"  Strategia: {wf['train']['strategy']}")
    print(f"  Buy&Hold:  {wf['train']['buy_hold']}")
    print(f"\nTest (out-of-sample):")
    print(f"  Strategia: {wf['test']['strategy']}")
    print(f"  Buy&Hold:  {wf['test']['buy_hold']}")

    print(f"\n=== Stress Testing – {ticker} ===")
    stress = stress_test(prices[ticker])
    print(stress.to_string(index=False))

    var95  = historical_var(log_ret[ticker])
    es95   = expected_shortfall(log_ret[ticker])
    print(f"\nVaR(95%,1d) = {var95*100:.2f}%   ES(95%,1d) = {es95*100:.2f}%")
