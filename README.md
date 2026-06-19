# 📈 Quantitative Finance Project: Stock Market Data Analysis
## Data Science, Year 3 | AAPL · HAL · GS | 2001–2026

---

## 🗂️ Project Structure

```
ADP/
│
├── stock_market_analysis.ipynb      ← MAIN NOTEBOOK (Start here!)
│
├── scripts/
│   ├── data_loader.py          ← Data fetching, log-returns, descriptive statistics
│   ├── garch_models.py         ← GARCH / EGARCH / GJR-GARCH implementation
│   ├── backtesting.py          ← Trading strategies, walk-forward, VaR/ES, stress testing
│   └── neural_models.py        ← LSTM, MLP, sequence preparation
│
├── data/                       ← Local data cache (auto-generated)
├── plots/                      ← Generated visualizations (auto-generated)
├── models/                     ← Saved model weights (optional)
│
└── README.md                   ← This file
```

---

## 🚀 Getting Started

### 1. Install Dependencies
Make sure you have all the required libraries installed, including tools for vectorized backtesting and portfolio analytics:
```bash
pip install yfinance arch scikit-learn torch statsmodels matplotlib seaborn plotly nbformat jupyter vectorbt quantstats
```

### 2. Run the Notebook
```bash
cd ADP
jupyter notebook analiza_gieldowa.ipynb
```

(Alternatively, open stock_market_analysis.ipynb directly in VS Code).

### 3. Run Scripts Individually (Optional)
```bash
python scripts/data_loader.py
python scripts/garch_models.py
python scripts/backtesting.py
python scripts/neural_models.py
```

---

## 📚 Inside the Notebook

| Section | Content | Kluczowe Key Concepts |
|--------|-----------|-----------------|
| **0** | Setup & Imports | Environment configuration |
| **1** | Data Fetching & EDA | yfinance, price action, auto-adjustments |
| **2** | Log-Returns Analysis | Stationarity, fat tails, kurtosis, correlation |
| **3** | Volatility Modeling | GARCH(1,1), EGARCH, GJR, AIC/BIC, conditional volatility |
| **4** | Deep Learning (LSTM) | Time-series sequencing, early stopping, directional accuracy |
| **5** | Strategy Backtesting | Walk-forward optimization, Buy&Hold, RSI, MA Cross, GARCH Vol Filter |
| **6** | Stress Testing & Risk | VaR 95/99%, Expected Shortfall, historical crash analysis |

---

## 🧠 Key Quantitative Finance Concepts

### Why Log-Returns?
Instead of simple percentage changes, we use logarithmic returns:
```
r_t = ln(P_t / P_{t-1})
```
- **Additivity**: Time-aggregation is simple addition (r_total = r_1 + r_2 + ... + r_n)
- **Stationarity**: Eliminates the exponential trend found in price series.
- **Symmetry**: A +100% gain and a -50% loss are perfectly symmetric in log scale.

### GARCH(1,1) Volatility Model

Used to forecast variance and manage tail-risk by identifying volatility clustering:
```
σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
       ↑     ↑ market     ↑ memory of pasy 
    constant   yesterday    volatility
               shock
```
α + β < 1 → the volatility is mean-reverting

### 🛡️ Custom Strategy: GARCH Volatility Filter
Unlike standard static signals (like RSI or MA Cross), 
this project implements **a custom, dynamic risk-management strategy** based on the GARCH model's conditional volatility forecasting.

- The Logic: If the forecasted volatility ($\sigma_t$) is below 25%, the strategy stays LONG. 
If volatility spikes and hits the 25% threshold, the strategy automatically liquidates positions and moves to CASH.
- The Result: Acting as a financial insurance policy, this filter successfully avoids the deepest drawdowns during major market crashes 
(like the 2008 GFC and the 2020 COVID crash) by leveraging the concept of volatility clustering.

### Walk-Forward Backtest
```
│←── TRAIN (60%) ──→│←── TEST (40%) ──→│
   Calibration          Out-of-Sample (OOS)
```
To avoid data leakage and overfitting, strategies are strictly evaluated on unseen, Out-of-Sample (OOS) data.

### Risk Metrics: VaR vs Expected Shortfall (ES)
- **VaR(95%)**: The threshold loss that will not be exceeded with a given confidence level (e.g., 95%)
- **ES(95%)**: The average expected loss given that the VaR threshold has been breached. It provides a much clearer picture of tail risk

---

## 📊 Tech Stack & Libraries

| Library              | Application                                                              |
|----------------------|--------------------------------------------------------------------------|
| `yfinance`           | Fetching historical market data from Yahoo Finance                       |
| `arch`               | Advanced GARCH volatility modeling                                       |
| `vectorbt`           | Blazing fast, vectorized portfolio backtesting                           |
| `PyTorch`            | Building and training Neural Networks (LSTM, MLP)                        |
| `scikit-learn`       | Data preprocessing, scaling, and evaluation metrics                      |
| `statsmodels`        | Statistical hypothesis testing (ADF for stationarity, Engle's ARCH test) |
| `quantstats`         | Comprehensive portfolio performance and risk metrics (Tear Sheets)       |
| `matplotlib/seaborn` | Data visualization and heatmaps                                          |
| `pandas/numpy`       | Data Manipualtion                                                        |

---

## ⚠️Disclaimer

> **Past performance is strictly not indicative of future results.**  
> The backtesting results, algorithms, and models presented in this repository DO NOT guarantee future trading profits.  
> This project is for educational and academic purposes only and does not constitute financial advice.
