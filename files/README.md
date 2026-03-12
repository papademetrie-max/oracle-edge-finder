# 🔮 Oracle Edge Finder

[![CI](https://github.com/your-username/oracle-edge-finder/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/oracle-edge-finder/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-ff4b4b?logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> AI-powered prediction market scanner.  
> Finds mispriced contracts by comparing market-implied probabilities against ensemble model predictions.

---

## What it does

```
Contract:  "Will BTC hit $80k by year-end?"
  Market price:  $0.39  →  Market Prob = 39%
  Oracle model:  lognormal(σ=74%, T=0.74yr)  →  Model Prob = 27.7%

  Edge = 27.7% − 39% = −11.3%  →  STRONG: BUY NO
  Kelly size = 3.2% of bankroll
```

Every 10 minutes the system:
1. Fetches live BTC prices and OHLCV history
2. Pulls 7-day weather forecasts for 6 cities
3. Loads active contracts from Polymarket and Kalshi
4. Runs XGBoost + Monte Carlo + Bayesian models
5. Flags contracts where `|Model Prob − Market Prob| > 3%`

---

## Quickstart

```bash
git clone https://github.com/your-username/oracle-edge-finder.git
cd oracle-edge-finder
pip install -r requirements.txt
python start_oracle.py
```

Dashboard opens at **http://localhost:8501**

No API keys required — all data sources are free and public.  
If a source is unreachable, realistic synthetic data is used automatically.

---

## Options

```bash
python start_oracle.py --min-edge 5.0      # Only show edges > 5%
python start_oracle.py --mc-paths 10000    # More MC paths (slower, more accurate)
python start_oracle.py --port 8888         # Custom port
python start_oracle.py --no-browser        # Don't auto-open browser
python start_oracle.py --skip-preflight    # Skip initial pipeline, go straight to dashboard
```

---

## Project structure

```
oracle-edge-finder/
├── start_oracle.py        # One-command launcher
├── dashboard.py           # Streamlit UI (5 panels)
├── prediction_engine.py   # Orchestration + caching + scheduler
├── btc_model.py           # XGBoost + Monte Carlo + volatility
├── weather_model.py       # Bayesian temp + calibrated rain/storm
├── market_scanner.py      # Edge detection + Kelly + EV
├── data_fetcher.py        # All API calls + synthetic fallbacks
└── requirements.txt
```

---

## Data sources

| Source | Data | Auth |
|---|---|---|
| [CoinGecko](https://www.coingecko.com/en/api) | BTC spot price | None (free) |
| [Binance](https://binance-docs.github.io/apidocs/) | OHLCV history | None (free) |
| [Open-Meteo](https://open-meteo.com/) | 7-day weather | None (free) |
| [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/) | Fear & Greed | None (free) |
| [Polymarket](https://docs.polymarket.com/) | Active markets | None (Gamma API) |
| [Kalshi](https://trading-api.kalshi.com/trade-api/v2) | Event contracts | None (public) |

---

## Models

### Bitcoin
- **XGBoost regression** on 40+ technical features → 7-day return forecast
- **EWMA volatility** (λ=0.94, RiskMetrics) → vol regime classification
- **Monte Carlo GBM** (5,000 paths, 60-day horizon) → price distribution
- **Lognormal probability** → P(price above/below target levels)

### Weather
- **Bayesian temperature** — climatological prior updated with forecast likelihood
- **Beta-calibrated rain** — shrinks toward historical city base rate
- **WMO storm signals** — weather code + wind speed composite

### Edge detection
```
Edge     = Model Probability − Market Probability
Direction: Edge > 0 → BUY YES  |  Edge < 0 → BUY NO
Kelly    = (p×b − q) / b × 0.25   (fractional, capped at 15%)
EV       = p × $1 − cost
```

---

## Dashboard panels

| Tab | Content |
|---|---|
| ₿ Bitcoin | Monte Carlo fan chart, target probabilities, vol history, Fear & Greed gauge |
| 🌤 Weather | Per-city forecast cards, 7-day temp + rain chart |
| 📊 Edge Finder | Filterable contract table, market vs model scatter plot |
| ⚡ Top Opportunities | Detailed cards for top 3 contracts with Kelly sizing |
| 🧠 How It Works | Inline model documentation |

---

## Auto-refresh schedule

| Cache | TTL |
|---|---|
| BTC price | 5 min |
| OHLCV history | 60 min |
| Weather | 30 min |
| Contracts | 10 min |
| Full pipeline | 10 min (background thread) |

---

## Requirements

- Python 3.10+
- No API keys needed
- Internet connection (falls back to synthetic data offline)

---

## License

MIT — see [LICENSE](LICENSE)

---

> **Disclaimer:** For research and educational purposes only. Not financial advice.
