"""
data_fetcher.py — Oracle Edge Finder
======================================
Live data ingestion layer.
Sources: Binance, CoinGecko, Open-Meteo, Polymarket, Kalshi
All endpoints fall back to realistic synthetic data on failure
so the dashboard always runs, even without API keys.
"""

import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.stats import norm
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("data_fetcher")

# ──────────────────────────────────────────────
# CITY COORDINATES (for weather)
# ──────────────────────────────────────────────
CITIES = {
    "New York":    {"lat": 40.7128, "lon": -74.0060, "tz": "America/New_York"},
    "Los Angeles": {"lat": 34.0522, "lon": -118.2437, "tz": "America/Los_Angeles"},
    "London":      {"lat": 51.5074, "lon": -0.1278,   "tz": "Europe/London"},
    "Tokyo":       {"lat": 35.6762, "lon": 139.6503,  "tz": "Asia/Tokyo"},
    "Miami":       {"lat": 25.7617, "lon": -80.1918,  "tz": "America/New_York"},
    "Chicago":     {"lat": 41.8781, "lon": -87.6298,  "tz": "America/Chicago"},
}

# ──────────────────────────────────────────────
# BITCOIN / CRYPTO
# ──────────────────────────────────────────────

def fetch_btc_price() -> dict:
    """Current BTC spot price from CoinGecko (free, no key)."""
    try:
        url = "https://api.coingecko.com/api/v3/simple/price"
        params = {
            "ids": "bitcoin",
            "vs_currencies": "usd",
            "include_24hr_change": "true",
            "include_24hr_vol": "true",
            "include_market_cap": "true",
        }
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        d = r.json()["bitcoin"]
        result = {
            "price": float(d["usd"]),
            "change_24h_pct": float(d.get("usd_24h_change", 0)),
            "volume_24h": float(d.get("usd_24h_vol", 0)),
            "market_cap": float(d.get("usd_market_cap", 0)),
            "source": "coingecko",
            "timestamp": datetime.utcnow().isoformat(),
        }
        log.info(f"BTC price fetched: ${result['price']:,.0f}")
        return result
    except Exception as e:
        log.warning(f"CoinGecko failed ({e}) — using synthetic BTC price")
        return _synthetic_btc_price()


def fetch_btc_ohlcv(days: int = 120) -> pd.DataFrame:
    """Daily BTC/USDT OHLCV from Binance REST API."""
    try:
        url = "https://api.binance.com/api/v3/klines"
        r = requests.get(url, params={"symbol": "BTCUSDT", "interval": "1d", "limit": days}, timeout=10)
        r.raise_for_status()
        cols = ["open_time","open","high","low","close","volume",
                "close_time","quote_vol","trades","tb_base","tb_quote","ignore"]
        df = pd.DataFrame(r.json(), columns=cols)
        df["date"] = pd.to_datetime(df["open_time"], unit="ms")
        for c in ["open","high","low","close","volume"]:
            df[c] = df[c].astype(float)
        log.info(f"Binance OHLCV fetched: {len(df)} candles")
        return df[["date","open","high","low","close","volume"]].set_index("date")
    except Exception as e:
        log.warning(f"Binance OHLCV failed ({e}) — using synthetic")
        return _synthetic_ohlcv(days)


def fetch_fear_greed() -> dict:
    """Crypto Fear & Greed Index from alternative.me."""
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=30", timeout=8)
        r.raise_for_status()
        data = r.json()["data"]
        latest = data[0]
        history = [{"date": d["timestamp"], "value": int(d["value"])} for d in data]
        return {
            "value": int(latest["value"]),
            "label": latest["value_classification"],
            "history": history,
            "source": "alternative.me",
        }
    except Exception as e:
        log.warning(f"Fear/Greed failed ({e}) — synthetic")
        v = int(np.random.uniform(30, 70))
        labels = [(25,"Extreme Fear"),(45,"Fear"),(55,"Neutral"),(75,"Greed"),(101,"Extreme Greed")]
        label = next(l for thresh, l in labels if v < thresh)
        return {"value": v, "label": label, "history": [], "source": "synthetic"}


# ──────────────────────────────────────────────
# WEATHER
# ──────────────────────────────────────────────

def fetch_weather(city: str) -> dict:
    """7-day forecast from Open-Meteo (free, no API key required)."""
    coords = CITIES.get(city, CITIES["New York"])
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "daily": ",".join([
                "temperature_2m_max","temperature_2m_min",
                "precipitation_sum","precipitation_probability_max",
                "windspeed_10m_max","weathercode"
            ]),
            "current_weather": "true",
            "timezone": coords["tz"],
            "forecast_days": 7,
        }
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        daily = data.get("daily", {})
        current = data.get("current_weather", {})

        forecast = []
        dates = daily.get("time", [])
        for i in range(len(dates)):
            wcode = daily.get("weathercode", [0]*7)
            code = wcode[i] if i < len(wcode) else 0
            rain_p = float(daily.get("precipitation_probability_max", [0]*7)[i] or 0)
            storm_p = min(100.0, rain_p * 0.35 + (25 if code >= 95 else 0))
            forecast.append({
                "date":          dates[i],
                "temp_max":      float(daily.get("temperature_2m_max", [20]*7)[i] or 20),
                "temp_min":      float(daily.get("temperature_2m_min", [10]*7)[i] or 10),
                "precip_mm":     float(daily.get("precipitation_sum", [0]*7)[i] or 0),
                "rain_prob":     round(rain_p, 1),
                "wind_kmh":      float(daily.get("windspeed_10m_max", [15]*7)[i] or 15),
                "storm_prob":    round(storm_p, 1),
                "weather_code":  code,
            })
        log.info(f"Weather fetched for {city}")
        return {
            "city": city,
            "current_temp": float(current.get("temperature", forecast[0]["temp_max"])),
            "current_wind": float(current.get("windspeed", 10)),
            "forecast": forecast,
            "source": "open-meteo",
            "timestamp": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        log.warning(f"Open-Meteo failed for {city} ({e}) — synthetic")
        return _synthetic_weather(city)


def fetch_all_weather() -> dict:
    """Fetch weather for all configured cities."""
    results = {}
    for city in CITIES:
        results[city] = fetch_weather(city)
        time.sleep(0.25)
    return results


# ──────────────────────────────────────────────
# PREDICTION MARKETS
# ──────────────────────────────────────────────

def fetch_polymarket_markets() -> list[dict]:
    """
    Fetch active Polymarket markets via the public Gamma API.
    Returns crypto-tagged markets sorted by 24h volume.
    """
    try:
        url = "https://gamma-api.polymarket.com/markets"
        params = {
            "active": "true",
            "closed": "false",
            "limit": 100,
            "order": "volume24hr",
            "ascending": "false",
        }
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        markets = r.json()

        results = []
        for m in markets:
            tokens = m.get("tokens", [])
            if not tokens:
                continue
            yes_price = float(tokens[0].get("price", 0.5))
            question = m.get("question", "")
            # Filter for crypto + weather relevant markets
            keywords = ["bitcoin","btc","eth","crypto","price","weather","rain","temp","storm"]
            if not any(k in question.lower() for k in keywords):
                continue
            results.append({
                "id":          m.get("id",""),
                "question":    question,
                "market_prob": round(yes_price * 100, 2),
                "volume_24h":  float(m.get("volume24hr", 0)),
                "liquidity":   float(m.get("liquidity", 0)),
                "end_date":    m.get("endDate",""),
                "source":      "Polymarket",
                "category":    _categorize(question),
            })
        log.info(f"Polymarket: {len(results)} relevant markets fetched")
        return results
    except Exception as e:
        log.warning(f"Polymarket failed ({e}) — using synthetic")
        return _synthetic_markets("Polymarket")


def fetch_kalshi_markets() -> list[dict]:
    """
    Fetch Kalshi event contracts via their public trade API.
    No authentication required for public market data.
    """
    try:
        url = "https://trading-api.kalshi.com/trade-api/v2/markets"
        params = {"limit": 100, "status": "open"}
        headers = {"Accept": "application/json"}
        r = requests.get(url, params=params, headers=headers, timeout=15)
        r.raise_for_status()
        markets = r.json().get("markets", [])

        results = []
        for m in markets:
            yes_ask = float(m.get("yes_ask", 50)) / 100
            title = m.get("title", "")
            keywords = ["bitcoin","btc","crypto","rain","temp","storm","price","weather"]
            if not any(k in title.lower() for k in keywords):
                continue
            results.append({
                "id":          m.get("ticker",""),
                "question":    title,
                "market_prob": round(yes_ask * 100, 2),
                "volume_24h":  float(m.get("volume_24h", 0)),
                "liquidity":   float(m.get("open_interest", 0)),
                "end_date":    m.get("close_time",""),
                "source":      "Kalshi",
                "category":    _categorize(title),
            })
        log.info(f"Kalshi: {len(results)} relevant markets fetched")
        return results
    except Exception as e:
        log.warning(f"Kalshi failed ({e}) — using synthetic")
        return _synthetic_markets("Kalshi")


def fetch_all_markets() -> list[dict]:
    """Merge Polymarket + Kalshi contracts into one list."""
    poly = fetch_polymarket_markets()
    kalshi = fetch_kalshi_markets()
    all_markets = poly + kalshi
    log.info(f"Total contracts loaded: {len(all_markets)}")
    return all_markets


def _categorize(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["btc","bitcoin","eth","crypto","coin"]):
        return "crypto"
    elif any(w in q for w in ["rain","storm","temp","weather","hurricane","snow"]):
        return "weather"
    else:
        return "other"


# ──────────────────────────────────────────────
# SYNTHETIC FALLBACKS
# ──────────────────────────────────────────────

def _synthetic_btc_price() -> dict:
    rng = np.random.default_rng(int(datetime.utcnow().strftime("%Y%m%d%H")))
    base = 68_500 + rng.normal(0, 1_200)
    return {
        "price": round(float(base), 2),
        "change_24h_pct": round(float(rng.normal(0, 2.5)), 2),
        "volume_24h": round(float(rng.uniform(18e9, 38e9)), 0),
        "market_cap": round(float(base * 19_700_000), 0),
        "source": "synthetic",
        "timestamp": datetime.utcnow().isoformat(),
    }


def _synthetic_ohlcv(periods: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    # Use DAILY parameters: annual_vol=72%, so daily_vol = 72%/sqrt(252)
    annual_vol = 0.72
    annual_drift = 0.08        # 8% annual drift
    sigma_daily = annual_vol / np.sqrt(252)   # ~4.5% per day
    mu_daily    = annual_drift / 252          # ~0.03% per day
    price = 68_500.0
    closes = [price]
    for _ in range(periods - 1):
        ret = np.exp((mu_daily - 0.5*sigma_daily**2) + sigma_daily*rng.standard_normal())
        price = max(price * ret, 10_000)
        closes.append(price)
    closes = np.array(closes)
    noise = rng.uniform(0.005, 0.025, periods)
    dates = pd.date_range(end=datetime.utcnow(), periods=periods, freq="D")
    df = pd.DataFrame({
        "open":   closes * (1 + rng.normal(0, 0.005, periods)),
        "high":   closes * (1 + noise),
        "low":    closes * (1 - noise),
        "close":  closes,
        "volume": rng.uniform(12_000, 35_000, periods),
    }, index=dates)
    return df


def _synthetic_weather(city: str) -> dict:
    bases = {
        "New York": (5,22), "Los Angeles": (15,28), "London": (8,18),
        "Tokyo": (10,25),   "Miami": (24,32),       "Chicago": (2,20),
    }
    lo, hi = bases.get(city, (10, 25))
    rng = np.random.default_rng(hash(city + datetime.utcnow().strftime("%Y%m%d")) % 2**32)
    forecast = []
    for i in range(7):
        rain_p = float(np.clip(rng.normal(30, 18), 0, 100))
        storm_p = float(np.clip(rng.normal(10, 8), 0, 100))
        forecast.append({
            "date":       (datetime.utcnow() + timedelta(days=i)).strftime("%Y-%m-%d"),
            "temp_max":   round(float(hi + rng.normal(0, 3)), 1),
            "temp_min":   round(float(lo + rng.normal(0, 2)), 1),
            "precip_mm":  round(float(np.clip(rng.exponential(3), 0, 50)), 1),
            "rain_prob":  round(rain_p, 1),
            "wind_kmh":   round(float(abs(rng.normal(20, 9))), 1),
            "storm_prob": round(storm_p, 1),
            "weather_code": int(rng.choice([0,1,2,3,61,95], p=[0.3,0.2,0.2,0.1,0.1,0.1])),
        })
    return {
        "city": city,
        "current_temp": round(float((lo + hi)/2 + rng.normal(0,2)), 1),
        "current_wind": round(float(abs(rng.normal(18, 8))), 1),
        "forecast": forecast,
        "source": "synthetic",
        "timestamp": datetime.utcnow().isoformat(),
    }


def _synthetic_markets(source: str) -> list[dict]:
    """
    Generate plausible BTC milestone + weather contracts
    whose probabilities are derived from real statistical priors.
    """
    current = 68_500.0
    annual_vol = 0.72
    t = 0.75  # ~9 months to year end
    contracts = []

    # BTC price targets
    btc_targets = [
        (55_000, "Will BTC fall below $55k before year-end?", "crypto", True),
        (60_000, "Will BTC be below $60k at year-end?",       "crypto", True),
        (70_000, "Will BTC close above $70k in 2025?",        "crypto", False),
        (75_000, "Will BTC reach $75k before year-end?",      "crypto", False),
        (80_000, "Will BTC hit $80k in 2025?",                "crypto", False),
        (90_000, "Will BTC reach $90k this year?",            "crypto", False),
        (100_000,"Will BTC hit $100k in 2025?",               "crypto", False),
    ]
    for target, question, cat, is_below in btc_targets:
        lnS = np.log(current / target)
        d2 = (lnS + (0 - 0.5*annual_vol**2)*t) / (annual_vol*np.sqrt(t))
        prob = float(norm.cdf(d2) if is_below else norm.sf(d2))
        prob = round(np.clip(prob * 100, 2, 98), 1)
        # Synthetic market price has slight mispricing ±3–12%
        mkt_error = float(np.random.uniform(-0.10, 0.10))
        mkt_prob = round(np.clip(prob + mkt_error * 100, 2, 98), 1)
        contracts.append({
            "id":          f"{source.lower()}_{target}",
            "question":    question,
            "market_prob": mkt_prob,
            "volume_24h":  round(float(np.random.uniform(50_000, 2_000_000)), 0),
            "liquidity":   round(float(np.random.uniform(10_000, 500_000)), 0),
            "end_date":    f"{datetime.utcnow().year}-12-31",
            "source":      source,
            "category":    cat,
            "_true_prob":  prob,  # stored for synthetic edge calculation
        })

    # Weather contracts
    wx_contracts = [
        ("Will NYC see above-average rain in Q3?",    "weather", 55),
        ("Will Miami record a hurricane this season?", "weather", 38),
        ("Will London have a heatwave in August?",    "weather", 22),
        ("Will Chicago hit -20°C this winter?",       "weather", 15),
        ("Will LA have zero rain in July?",            "weather", 72),
    ]
    for question, cat, true_p in wx_contracts:
        mkt_p = round(np.clip(true_p + np.random.uniform(-8, 8), 2, 98), 1)
        contracts.append({
            "id":          f"{source.lower()}_{abs(hash(question)) % 100000}",
            "question":    question,
            "market_prob": mkt_p,
            "volume_24h":  round(float(np.random.uniform(5_000, 200_000)), 0),
            "liquidity":   round(float(np.random.uniform(2_000, 80_000)), 0),
            "end_date":    f"{datetime.utcnow().year}-12-31",
            "source":      source,
            "category":    cat,
            "_true_prob":  true_p,
        })

    return contracts
