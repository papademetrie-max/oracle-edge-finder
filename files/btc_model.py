"""
btc_model.py — Oracle Edge Finder
====================================
Bitcoin probability forecasting engine.

Models:
  1. XGBoost regression on technical features → point forecast + uncertainty
  2. Historical Volatility + GARCH-style estimation → vol regime
  3. Monte Carlo GBM (10,000 paths) → full price distribution
  4. Lognormal analytical probability → fast target-level estimates

Output: BTCForecast dataclass with per-level probabilities, price ranges,
        confidence score, and simulation paths for charts.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    _XGB = True
except ImportError:
    _XGB = False

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    _SKL = True
except ImportError:
    _SKL = False

from scipy.stats import norm


# ─────────────────────────────────────────────────
# OUTPUT DATACLASS
# ─────────────────────────────────────────────────

@dataclass
class BTCForecast:
    current_price:      float
    forecast_7d:        float        # median 7-day
    forecast_30d:       float        # median 30-day
    price_low_95:       float        # 95% CI lower
    price_high_95:      float        # 95% CI upper
    price_low_68:       float        # 68% CI lower
    price_high_68:      float        # 68% CI upper
    vol_annual:         float        # annualised realised vol
    vol_regime:         str          # "Low" | "Medium" | "High" | "Extreme"
    fear_greed:         int          = 50
    fear_greed_label:   str          = "Neutral"
    confidence:         float        = 0.0   # 0-100
    target_probs:       dict         = field(default_factory=dict)
    # {"above_60k": 0.88, "above_70k": 0.51, ...}
    mc_paths:           np.ndarray   = field(default_factory=lambda: np.array([]))
    # shape (n_paths, horizon)
    mc_percentiles:     dict         = field(default_factory=dict)
    # {5: [...], 25: [...], 50: [...], 75: [...], 95: [...]}
    model_used:         str          = "xgboost"
    timestamp:          str          = field(default_factory=lambda: datetime.utcnow().isoformat())


# ─────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────

def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a rich set of technical features from OHLCV data.
    Returns DataFrame with features + target column.
    """
    f = pd.DataFrame(index=df.index)

    # Log returns
    f["log_ret_1"]  = np.log(df["close"] / df["close"].shift(1))
    f["log_ret_3"]  = np.log(df["close"] / df["close"].shift(3))
    f["log_ret_7"]  = np.log(df["close"] / df["close"].shift(7))
    f["log_ret_14"] = np.log(df["close"] / df["close"].shift(14))
    f["log_ret_30"] = np.log(df["close"] / df["close"].shift(30))

    # Rolling volatility (annualised)
    for w in [7, 14, 30, 60]:
        f[f"vol_{w}d"] = f["log_ret_1"].rolling(w).std() * np.sqrt(365)

    # Price vs moving averages
    for w in [7, 14, 21, 50, 100, 200]:
        sma = df["close"].rolling(w).mean()
        f[f"sma_ratio_{w}"] = df["close"] / sma - 1

    # EMA ratios
    for span in [9, 26, 50]:
        ema = df["close"].ewm(span=span).mean()
        f[f"ema_ratio_{span}"] = df["close"] / ema - 1

    # MACD
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    f["macd"] = (ema12 - ema26) / df["close"]

    # RSI (14-period)
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    f["rsi_14"] = 100 - 100 / (1 + rs)
    f["rsi_14"] = f["rsi_14"].fillna(50) / 100

    # Bollinger Band position
    sma20  = df["close"].rolling(20).mean()
    std20  = df["close"].rolling(20).std()
    f["bb_position"] = (df["close"] - sma20) / (2 * std20 + 1e-9)

    # Volume-related
    if "volume" in df.columns:
        f["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
        f["vol_ratio"] = f["vol_ratio"].fillna(1.0)

    # Momentum oscillator
    f["mom_10"] = df["close"] / df["close"].shift(10) - 1
    f["mom_20"] = df["close"] / df["close"].shift(20) - 1

    # High/Low range
    if "high" in df.columns and "low" in df.columns:
        f["hl_range"] = (df["high"] - df["low"]) / df["close"]

    # Day-of-week (numeric)
    f["day_of_week"] = df.index.dayofweek / 6.0
    f["month"]       = df.index.month / 12.0

    # Target: 7-day forward log return
    f["target"] = np.log(df["close"].shift(-7) / df["close"])

    return f.dropna()


# ─────────────────────────────────────────────────
# VOLATILITY ESTIMATION
# ─────────────────────────────────────────────────

def estimate_volatility(df: pd.DataFrame) -> dict:
    """
    Estimate realised and conditional volatility.
    Uses EWMA (like RiskMetrics) for conditional variance.
    """
    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()

    vol_7d  = float(log_ret.rolling(7).std().iloc[-1]  * np.sqrt(365))
    vol_30d = float(log_ret.rolling(30).std().iloc[-1] * np.sqrt(365))
    vol_90d = float(log_ret.rolling(90).std().iloc[-1] * np.sqrt(365))

    # EWMA conditional variance (lambda=0.94)
    lam = 0.94
    ewma_var = float(log_ret.ewm(alpha=1-lam).var().iloc[-1] * 365)
    vol_ewma = float(np.sqrt(max(ewma_var, 0)))

    # Regime classification
    if vol_30d < 0.40:
        regime = "Low"
    elif vol_30d < 0.65:
        regime = "Medium"
    elif vol_30d < 0.90:
        regime = "High"
    else:
        regime = "Extreme"

    return {
        "vol_7d":   vol_7d,
        "vol_30d":  vol_30d,
        "vol_90d":  vol_90d,
        "vol_ewma": vol_ewma,
        "regime":   regime,
        "forecast": vol_ewma if vol_ewma > 0 else vol_30d,
    }


# ─────────────────────────────────────────────────
# XGBOOST / SKLEARN RETURN FORECASTER
# ─────────────────────────────────────────────────

def _train_xgb(features: pd.DataFrame):
    """Train XGBoost on full history, return model + scaler."""
    feat_cols = [c for c in features.columns if c != "target"]
    X = features[feat_cols].values
    y = features["target"].values

    scaler = None
    if _SKL:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    if _XGB:
        model = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, verbosity=0,
        )
    elif _SKL:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42,
        )
    else:
        return None, None, feat_cols

    model.fit(X, y)
    return model, scaler, feat_cols


def _predict_return(model, scaler, feat_cols, features: pd.DataFrame) -> float:
    """Predict 7-day log return for the latest available row."""
    if model is None:
        return 0.0
    last = features[feat_cols].iloc[[-1]].values
    if scaler is not None:
        last = scaler.transform(last)
    return float(model.predict(last)[0])


# ─────────────────────────────────────────────────
# MONTE CARLO SIMULATION
# ─────────────────────────────────────────────────

def run_monte_carlo(
    current_price: float,
    mu_daily: float,
    sigma_daily: float,
    horizon_days: int = 60,
    n_paths: int = 10_000,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Geometric Brownian Motion simulation.

    Returns:
        paths      : np.ndarray shape (n_paths, horizon_days+1)
        percentiles: dict with keys 5,10,25,50,75,90,95 → 1D arrays
    """
    rng = np.random.default_rng(seed)
    dt = 1.0

    # GBM: S(t+1) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    log_drift  = (mu_daily - 0.5 * sigma_daily**2) * dt
    log_vol    = sigma_daily * np.sqrt(dt)

    shocks = rng.standard_normal((n_paths, horizon_days))
    log_returns = log_drift + log_vol * shocks          # (n_paths, horizon_days)
    cum_log_ret = np.cumsum(log_returns, axis=1)         # cumulative
    log_start   = np.log(current_price)

    paths = np.exp(log_start + np.hstack([
        np.zeros((n_paths, 1)),   # t=0: current price
        cum_log_ret
    ]))  # shape (n_paths, horizon_days+1)

    percentiles = {}
    for p in [5, 10, 25, 50, 75, 90, 95]:
        percentiles[p] = np.percentile(paths, p, axis=0)

    return paths, percentiles


# ─────────────────────────────────────────────────
# PROBABILITY ESTIMATION FOR TARGETS
# ─────────────────────────────────────────────────

def prob_above_target(
    current: float,
    target: float,
    mu_annual: float,
    sigma_annual: float,
    t_years: float = 0.25,
) -> float:
    """
    Lognormal (Black-Scholes-style) probability that price ≥ target in t years.
    P(S_T ≥ K) = N(d2) where d2 = [ln(S/K) + (mu - 0.5σ²)T] / (σ√T)
    """
    if sigma_annual <= 0 or t_years <= 0:
        return 0.5
    d2 = (np.log(current / target) + (mu_annual - 0.5*sigma_annual**2)*t_years) / \
         (sigma_annual * np.sqrt(t_years))
    return float(np.clip(norm.cdf(d2), 0.01, 0.99))


def prob_below_target(current, target, mu_annual, sigma_annual, t_years=0.25) -> float:
    return 1.0 - prob_above_target(current, target, mu_annual, sigma_annual, t_years)


# ─────────────────────────────────────────────────
# MAIN FORECAST FUNCTION
# ─────────────────────────────────────────────────

def build_btc_forecast(
    ohlcv: pd.DataFrame,
    current_price: float,
    fear_greed: dict | None = None,
    mc_paths: int = 10_000,
) -> BTCForecast:
    """
    Full pipeline: features → XGBoost → vol → Monte Carlo → probabilities.
    Returns a BTCForecast with everything the dashboard needs.
    """
    fg = fear_greed or {"value": 50, "label": "Neutral"}

    # ── 1. Volatility
    vol_info = estimate_volatility(ohlcv)
    sigma_annual = vol_info["forecast"]
    sigma_daily  = sigma_annual / np.sqrt(365)

    # ── 2. XGBoost drift estimate
    features = _build_features(ohlcv)
    ml_return = 0.0
    model_name = "lognormal_baseline"
    if len(features) >= 30:
        try:
            model, scaler, feat_cols = _train_xgb(features)
            if model is not None:
                ml_return = _predict_return(model, scaler, feat_cols, features)
                model_name = "xgboost" if _XGB else "gradient_boost"
        except Exception as e:
            pass

    # Convert 7-day log return to daily mu
    mu_daily   = ml_return / 7.0
    mu_annual  = mu_daily * 365

    # Clip extreme drift predictions
    mu_annual = float(np.clip(mu_annual, -1.5, 2.0))
    mu_daily  = mu_annual / 365

    # ── 3. Monte Carlo
    paths, pcts = run_monte_carlo(
        current_price=current_price,
        mu_daily=mu_daily,
        sigma_daily=sigma_daily,
        horizon_days=60,
        n_paths=mc_paths,
    )

    # ── 4. Price confidence intervals
    terminal = paths[:, -1]   # 60-day terminal prices
    terminal_7  = paths[:, 7]
    terminal_30 = paths[:, 30]

    # ── 5. Target probabilities (use lognormal for each horizon)
    targets_below = {55_000, 60_000}
    targets_above = {65_000, 70_000, 75_000, 80_000, 90_000, 100_000}
    t_remaining = 0.75   # ~9 months to year-end

    target_probs = {}
    for level in sorted(targets_below | targets_above):
        label = f"above_{level//1000}k" if level in targets_above else f"below_{level//1000}k"
        if level in targets_above:
            p = prob_above_target(current_price, level, mu_annual, sigma_annual, t_remaining)
        else:
            p = prob_below_target(current_price, level, mu_annual, sigma_annual, t_remaining)
        target_probs[label] = round(p * 100, 1)

    # ── 6. Confidence score
    # Based on: data length, vol regime, model type
    data_bonus   = min(30, len(ohlcv) / 4)
    vol_penalty  = {"Low": 0, "Medium": -5, "High": -10, "Extreme": -20}[vol_info["regime"]]
    model_bonus  = 20 if model_name == "xgboost" else 10
    fg_bonus     = abs(fg["value"] - 50) * 0.2   # strong sentiment adds info
    confidence   = float(np.clip(50 + data_bonus + vol_penalty + model_bonus + fg_bonus, 30, 92))

    return BTCForecast(
        current_price=current_price,
        forecast_7d=float(np.median(terminal_7)),
        forecast_30d=float(np.median(terminal_30)),
        price_low_95=float(np.percentile(terminal, 2.5)),
        price_high_95=float(np.percentile(terminal, 97.5)),
        price_low_68=float(np.percentile(terminal, 16)),
        price_high_68=float(np.percentile(terminal, 84)),
        vol_annual=round(sigma_annual, 4),
        vol_regime=vol_info["regime"],
        fear_greed=fg["value"],
        fear_greed_label=fg["label"],
        confidence=round(confidence, 1),
        target_probs=target_probs,
        mc_paths=paths[:500, :],       # store 500 paths for plotting (memory)
        mc_percentiles=pcts,
        model_used=model_name,
    )
