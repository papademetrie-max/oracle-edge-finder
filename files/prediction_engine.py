"""
prediction_engine.py — Oracle Edge Finder
==========================================
Central orchestration layer.

Responsibilities:
  • Coordinate data fetching → model execution → edge detection
  • Cache results with TTL (avoids hammering APIs)
  • Expose a single `run_full_pipeline()` call for the dashboard
  • Track prediction history for accuracy scoring
"""

import os
import json
import time
import logging
import threading
import numpy as np
from datetime import datetime, timedelta
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from data_fetcher import (
    fetch_btc_price, fetch_btc_ohlcv, fetch_fear_greed,
    fetch_all_weather, fetch_all_markets
)
from btc_model    import build_btc_forecast, BTCForecast
from weather_model import build_all_city_forecasts, CityForecast
from market_scanner import scan_for_edges, EdgeOpportunity, opportunities_to_df

log = logging.getLogger("prediction_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────
# CACHE HELPERS
# ─────────────────────────────────────────────────

class _Cache:
    """Simple in-memory + disk cache with TTL."""
    def __init__(self):
        self._store: dict = {}
        self._lock = threading.Lock()

    def get(self, key: str, ttl_seconds: int = 600):
        with self._lock:
            entry = self._store.get(key)
            if entry and (time.time() - entry["ts"]) < ttl_seconds:
                return entry["data"]
        return None

    def set(self, key: str, data):
        with self._lock:
            self._store[key] = {"data": data, "ts": time.time()}
        # Also persist to disk
        try:
            with open(CACHE_DIR / f"{key}.json", "w") as f:
                json.dump({"data": _serialise(data), "ts": time.time()}, f, default=str)
        except Exception:
            pass

    def load_disk(self, key: str, ttl_seconds: int = 3600):
        """Load from disk cache if in-memory is empty."""
        path = CACHE_DIR / f"{key}.json"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                entry = json.load(f)
            if (time.time() - entry["ts"]) < ttl_seconds:
                return entry["data"]
        except Exception:
            pass
        return None


def _serialise(obj):
    """Make objects JSON-safe."""
    if hasattr(obj, "__dataclass_fields__"):
        d = asdict(obj)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialise(i) for i in obj]
    return obj


_cache = _Cache()


# ─────────────────────────────────────────────────
# PIPELINE RESULT
# ─────────────────────────────────────────────────

class PipelineResult:
    def __init__(self):
        self.btc_price:         dict               = {}
        self.btc_forecast:      Optional[BTCForecast]    = None
        self.fear_greed:        dict               = {}
        self.weather_raw:       dict               = {}
        self.city_forecasts:    dict               = {}
        self.contracts:         list               = []
        self.opportunities:     list               = []
        self.opps_df           = None
        self.run_time:          str                = datetime.utcnow().isoformat()
        self.data_freshness:    dict               = {}
        self.errors:            list               = []

    def summary(self) -> dict:
        return {
            "run_time":        self.run_time,
            "btc_price":       self.btc_price.get("price"),
            "n_contracts":     len(self.contracts),
            "n_opportunities": len(self.opportunities),
            "top_edge":        self.opportunities[0].edge if self.opportunities else None,
            "vol_regime":      self.btc_forecast.vol_regime if self.btc_forecast else "Unknown",
            "cities":          list(self.city_forecasts.keys()),
        }


# ─────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────

def run_full_pipeline(
    force_refresh: bool = False,
    min_edge_pct:  float = 3.0,
    mc_paths:      int   = 5_000,   # reduced for speed; use 10_000 in production
) -> PipelineResult:
    """
    Master orchestration function.

    Steps:
      1. Fetch BTC price + OHLCV
      2. Fetch Fear & Greed
      3. Fetch weather for all cities
      4. Fetch prediction market contracts
      5. Build BTC forecast (XGBoost + Monte Carlo)
      6. Build city forecasts (Bayesian + gradient boost)
      7. Scan for edges
      8. Return PipelineResult
    """
    result = PipelineResult()
    t0 = time.time()

    log.info("═" * 60)
    log.info("ORACLE EDGE FINDER — Pipeline Starting")
    log.info("═" * 60)

    # ── Step 1: BTC price
    log.info("Step 1/7: Fetching BTC price …")
    cached = _cache.get("btc_price", ttl_seconds=300) if not force_refresh else None
    if cached:
        result.btc_price = cached
        result.data_freshness["btc_price"] = "cached"
    else:
        result.btc_price = fetch_btc_price()
        _cache.set("btc_price", result.btc_price)
        result.data_freshness["btc_price"] = "live"

    current_price = result.btc_price.get("price", 68_500)
    log.info(f"  BTC: ${current_price:,.0f}  ({result.btc_price.get('source')})")

    # ── Step 2: OHLCV
    log.info("Step 2/7: Fetching BTC OHLCV (120 days) …")
    cached_ohlcv = _cache.get("btc_ohlcv", ttl_seconds=3600) if not force_refresh else None
    if cached_ohlcv is not None:
        import pandas as pd
        ohlcv = pd.DataFrame(cached_ohlcv)
        ohlcv.index = pd.to_datetime(ohlcv.index)
        result.data_freshness["btc_ohlcv"] = "cached"
    else:
        ohlcv = fetch_btc_ohlcv(days=120)
        _cache.set("btc_ohlcv", ohlcv.to_dict())
        result.data_freshness["btc_ohlcv"] = "live"
    log.info(f"  OHLCV rows: {len(ohlcv)}")

    # ── Step 3: Fear & Greed
    log.info("Step 3/7: Fetching Fear & Greed Index …")
    cached_fg = _cache.get("fear_greed", ttl_seconds=3600) if not force_refresh else None
    if cached_fg:
        result.fear_greed = cached_fg
    else:
        result.fear_greed = fetch_fear_greed()
        _cache.set("fear_greed", result.fear_greed)
    log.info(f"  F&G: {result.fear_greed.get('value')} ({result.fear_greed.get('label')})")

    # ── Step 4: Weather
    log.info("Step 4/7: Fetching weather forecasts …")
    cached_wx = _cache.get("weather", ttl_seconds=1800) if not force_refresh else None
    if cached_wx:
        result.weather_raw = cached_wx
        result.data_freshness["weather"] = "cached"
    else:
        result.weather_raw = fetch_all_weather()
        _cache.set("weather", result.weather_raw)
        result.data_freshness["weather"] = "live"
    log.info(f"  Weather cities: {list(result.weather_raw.keys())}")

    # ── Step 5: Prediction markets
    log.info("Step 5/7: Fetching prediction market contracts …")
    cached_mkt = _cache.get("contracts", ttl_seconds=600) if not force_refresh else None
    if cached_mkt:
        result.contracts = cached_mkt
        result.data_freshness["contracts"] = "cached"
    else:
        result.contracts = fetch_all_markets()
        _cache.set("contracts", result.contracts)
        result.data_freshness["contracts"] = "live"
    log.info(f"  Contracts loaded: {len(result.contracts)}")

    # ── Step 6: BTC Forecast
    log.info("Step 6/7: Running BTC forecast model …")
    try:
        result.btc_forecast = build_btc_forecast(
            ohlcv=ohlcv,
            current_price=current_price,
            fear_greed=result.fear_greed,
            mc_paths=mc_paths,
        )
        log.info(f"  BTC forecast: 30d median=${result.btc_forecast.forecast_30d:,.0f}, "
                 f"vol={result.btc_forecast.vol_annual:.1%}, "
                 f"regime={result.btc_forecast.vol_regime}, "
                 f"model={result.btc_forecast.model_used}")
    except Exception as e:
        log.error(f"  BTC model failed: {e}")
        result.errors.append(f"BTC model: {e}")

    # ── Step 6b: City forecasts
    log.info("Step 6b/7: Building city weather forecasts …")
    try:
        result.city_forecasts = build_all_city_forecasts(result.weather_raw)
        log.info(f"  City forecasts built: {list(result.city_forecasts.keys())}")
    except Exception as e:
        log.error(f"  Weather model failed: {e}")
        result.errors.append(f"Weather model: {e}")

    # ── Step 7: Edge detection
    log.info("Step 7/7: Scanning for market edges …")
    try:
        result.opportunities = scan_for_edges(
            contracts=result.contracts,
            btc_forecast=result.btc_forecast,
            city_forecasts=result.city_forecasts,
            current_btc_price=current_price,
            min_edge_pct=min_edge_pct,
        )
        result.opps_df = opportunities_to_df(result.opportunities)
        log.info(f"  Opportunities found: {len(result.opportunities)}")
        if result.opportunities:
            top = result.opportunities[0]
            log.info(f"  Top edge: '{top.question[:50]}' "
                     f"mkt={top.market_prob}% model={top.model_prob}% edge={top.edge:+.1f}%")
    except Exception as e:
        log.error(f"  Edge scan failed: {e}")
        result.errors.append(f"Edge scan: {e}")

    elapsed = time.time() - t0
    result.run_time = datetime.utcnow().isoformat()
    log.info(f"Pipeline complete in {elapsed:.1f}s — {len(result.opportunities)} edges found")
    log.info("═" * 60)

    return result


# ─────────────────────────────────────────────────
# BACKGROUND SCHEDULER
# ─────────────────────────────────────────────────

class PipelineScheduler:
    """
    Runs the pipeline on a background thread every `interval_seconds`.
    The dashboard reads from `self.latest_result` without blocking.
    """
    def __init__(self, interval_seconds: int = 600):
        self.interval      = interval_seconds
        self.latest_result: Optional[PipelineResult] = None
        self._thread        = None
        self._stop_event    = threading.Event()
        self._run_count     = 0

    def start(self, run_immediately: bool = True):
        if run_immediately:
            log.info("Running initial pipeline pass …")
            self.latest_result = run_full_pipeline()

        self._thread = threading.Thread(target=self._loop, daemon=True, name="OraclePipeline")
        self._thread.start()
        log.info(f"Scheduler started — updating every {self.interval}s")

    def _loop(self):
        while not self._stop_event.is_set():
            self._stop_event.wait(self.interval)
            if not self._stop_event.is_set():
                log.info(f"Scheduled refresh #{self._run_count+1} …")
                try:
                    self.latest_result = run_full_pipeline()
                    self._run_count += 1
                except Exception as e:
                    log.error(f"Scheduled pipeline error: {e}")

    def stop(self):
        self._stop_event.set()

    @property
    def last_update(self) -> str:
        if self.latest_result:
            return self.latest_result.run_time
        return "Never"

    @property
    def seconds_until_next(self) -> int:
        # Approximate
        return max(0, self.interval - 30)
