"""
garch_models.py
---------------
Modelowanie zmienności (volatility) przy użyciu rodziny modeli GARCH.

TEORIA – DLACZEGO GARCH A NIE ZWYKŁE ODCHYLENIE STANDARDOWE?
============================================================
Na rynkach finansowych obserwujemy „skupianie zmienności" (volatility clustering):
okresy spokoju przeplatają się z burzliwymi. Zwykłe std ignoruje tę dynamikę.

GARCH(p,q) – Generalized AutoRegressive Conditional Heteroskedasticity:
  σ²_t = ω + Σ αᵢ·ε²_{t-i} + Σ βⱼ·σ²_{t-j}
         ↑       ↑ ARCH część      ↑ GARCH część
    stała   wpływ przeszłych       pamięć
            szoków (ε² = reszt²)   wariancji

Modele w tym skrypcie:
  • GARCH(1,1)   – klasyczny, najczęściej używany
  • EGARCH(1,1)  – asymetryczny: złe wiadomości ≠ dobre (efekt dźwigni)
  • GJR-GARCH    – inny sposób modelowania asymetrii (Glosten-Jagannathan-Runkle)
"""

import numpy as np
import pandas as pd
from arch import arch_model
import warnings
warnings.filterwarnings("ignore")


def fit_garch(returns_series: pd.Series, model_type="GARCH", p=1, q=1, dist="normal"):
    """
    Dopasowuje model GARCH do szeregu stóp zwrotu.

    Parameters
    ----------
    returns_series : pd.Series  – log-returns (np. w %)
    model_type     : str        – 'GARCH', 'EGARCH', 'GJR-GARCH'
    dist           : str        – rozkład reszt: 'normal', 't' (grube ogony!), 'skewt'

    Returns
    -------
    result : arch ModelResult
    """
    # arch_model oczekuje zwrotów przeskalowanych (w %)
    ret_pct = returns_series * 100

    if model_type == "EGARCH":
        am = arch_model(ret_pct, vol="EGARCH", p=p, q=q, dist=dist)
    elif model_type == "GJR-GARCH":
        am = arch_model(ret_pct, vol="GARCH", p=p, o=1, q=q, dist=dist)
    else:
        am = arch_model(ret_pct, vol="GARCH", p=p, q=q, dist=dist)

    result = am.fit(disp="off", show_warning=False)
    return result


def compare_models(returns_series: pd.Series, ticker: str) -> pd.DataFrame:
    """
    Porównuje kilka wariantów GARCH według kryterium informacyjnego AIC/BIC.
    Niższe AIC/BIC → lepszy model (kompromis dopasowanie vs złożoność).
    """
    configs = [
        ("GARCH(1,1) Normal",  "GARCH",     1, 1, "normal"),
        ("GARCH(1,1) t-dist",  "GARCH",     1, 1, "t"),
        ("GARCH(2,1) Normal",  "GARCH",     2, 1, "normal"),
        ("EGARCH(1,1) t",      "EGARCH",    1, 1, "t"),
        ("GJR-GARCH(1,1) t",   "GJR-GARCH", 1, 1, "t"),
    ]

    rows = []
    for name, mtype, p, q, dist in configs:
        try:
            res = fit_garch(returns_series, model_type=mtype, p=p, q=q, dist=dist)
            rows.append({
                "Model":          name,
                "AIC":            round(res.aic, 2),
                "BIC":            round(res.bic, 2),
                "Log-likelihood": round(res.loglikelihood, 2),
            })
        except Exception as e:
            rows.append({"Model": name, "AIC": np.nan, "BIC": np.nan, "Log-likelihood": np.nan})

    df = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    print(f"\n=== Porównanie modeli GARCH – {ticker} ===")
    print(df.to_string(index=False))
    return df


def forecast_volatility(result, horizon=22):
    """
    Prognoza zmienności na `horizon` dni do przodu.
    22 dni ≈ 1 miesiąc handlowy.

    Zwraca annualizowane odchylenie standardowe (volatility).
    """
    fc = result.forecast(horizon=horizon, reindex=False)
    # variance → std → annualizacja → z % na ułamek
    vol_daily = np.sqrt(fc.variance.values[-1]) / 100
    vol_annual = vol_daily * np.sqrt(252)
    return vol_daily, vol_annual


if __name__ == "__main__":
    from data_loader import download_data
    _, log_ret = download_data()

    for ticker in log_ret.columns:
        compare_models(log_ret[ticker], ticker)
        best = fit_garch(log_ret[ticker], model_type="GARCH", dist="t")
        vd, va = forecast_volatility(best)
        print(f"\n{ticker} – prognoza vol (22 dni): dzienna={vd[-1]:.4f}, roczna={va[-1]:.4f}")
