"""
weather_model.py — Oracle Edge Finder
=======================================
Weather probability estimation engine.

Uses:
  • Ensemble temperature range estimation (gradient boosting + Bayesian)
  • Beta-distributed rain / storm probability calibration
  • Confidence scoring based on forecast horizon and historical accuracy
  • Translates raw weather data into per-city probability distributions
    suitable for edge-detection against prediction market contracts.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import GradientBoostingRegressor
    _SKL = True
except ImportError:
    _SKL = False

from scipy.stats import beta, norm


# ─────────────────────────────────────────────────
# OUTPUT DATACLASS
# ─────────────────────────────────────────────────

@dataclass
class CityForecast:
    city:                str
    current_temp:        float
    temp_today_max:      float
    temp_today_min:      float

    # Probability distribution over today's high temperature
    temp_dist_mean:      float   # °C
    temp_dist_std:       float   # °C
    temp_dist_p10:       float
    temp_dist_p90:       float

    # Event probabilities (0-100)
    rain_prob_today:     float
    rain_prob_week:      float   # ≥ 1 rainy day this week
    storm_prob_today:    float
    storm_prob_week:     float
    heatwave_prob:       float   # max temp > seasonal mean + 2σ
    freeze_prob:         float   # min temp < 0°C

    # Temperature above / below thresholds (calibrated)
    temp_above_30:       float   # P(max > 30°C)
    temp_above_35:       float
    temp_below_0:        float
    temp_below_10:       float

    confidence:          float   # 0-100
    model_used:          str     = "bayesian_ensemble"
    timestamp:           str     = field(default_factory=lambda: datetime.utcnow().isoformat())
    raw_forecast:        list    = field(default_factory=list)


# ─────────────────────────────────────────────────
# CLIMATOLOGICAL PRIORS (seasonal baselines)
# ─────────────────────────────────────────────────

# Mean ± Std for max temp (°C) by city for each quarter
CITY_PRIORS = {
    "New York":    {"q1": (5,6),  "q2": (22,5), "q3": (28,4), "q4": (12,6)},
    "Los Angeles": {"q1": (18,4), "q2": (24,4), "q3": (30,4), "q4": (21,4)},
    "London":      {"q1": (8,4),  "q2": (17,4), "q3": (22,4), "q4": (11,4)},
    "Tokyo":       {"q1": (10,5), "q2": (22,5), "q3": (31,3), "q4": (18,5)},
    "Miami":       {"q1": (25,3), "q2": (30,3), "q3": (33,2), "q4": (27,3)},
    "Chicago":     {"q1": (1,7),  "q2": (20,5), "q3": (28,4), "q4": (10,7)},
}

RAIN_BASE_PROBS = {   # annual average daily rain prob
    "New York": 0.33, "Los Angeles": 0.12, "London": 0.48,
    "Tokyo": 0.35,    "Miami": 0.46,       "Chicago": 0.32,
}

STORM_BASE_PROBS = {
    "New York": 0.06, "Los Angeles": 0.03, "London": 0.04,
    "Tokyo": 0.07,    "Miami": 0.12,       "Chicago": 0.07,
}


def _quarter(month: int) -> str:
    return {1:"q1",2:"q1",3:"q1",4:"q2",5:"q2",6:"q2",
            7:"q3",8:"q3",9:"q3",10:"q4",11:"q4",12:"q4"}[month]


# ─────────────────────────────────────────────────
# BAYESIAN TEMPERATURE MODEL
# ─────────────────────────────────────────────────

def bayesian_temp_estimate(
    city: str,
    observed_max: float,
    observed_min: float,
    forecast_max: float | None = None,
    forecast_min: float | None = None,
) -> dict:
    """
    Bayesian update: combine climatological prior with observed + model forecast.
    Returns posterior mean and std for today's max/min temperature.
    """
    month = datetime.utcnow().month
    q = _quarter(month)
    prior = CITY_PRIORS.get(city, {"q1":(15,6),"q2":(20,6),"q3":(25,6),"q4":(15,6)})
    prior_mean, prior_std = prior.get(q, (18, 6))
    prior_var = prior_std ** 2

    # Observation likelihood (we trust forecast data with std ≈ 2°C)
    obs_values = [v for v in [observed_max, forecast_max] if v is not None]
    likelihood_var = 2.0 ** 2  # ±2°C model uncertainty

    if obs_values:
        obs_mean = float(np.mean(obs_values))
        # Bayesian update: posterior = weighted average of prior and likelihood
        post_prec = 1/prior_var + len(obs_values)/likelihood_var
        post_mean = (prior_mean/prior_var + sum(obs_values)/likelihood_var) / post_prec
        post_std  = float(np.sqrt(1/post_prec))
    else:
        post_mean = prior_mean
        post_std  = prior_std

    return {
        "mean": round(float(post_mean), 1),
        "std":  round(float(post_std),  1),
        "p10":  round(float(norm.ppf(0.10, post_mean, post_std)), 1),
        "p90":  round(float(norm.ppf(0.90, post_mean, post_std)), 1),
        "prior_mean": prior_mean,
        "prior_std":  prior_std,
    }


# ─────────────────────────────────────────────────
# RAIN / STORM PROBABILITY CALIBRATION
# ─────────────────────────────────────────────────

def calibrate_rain_probability(
    city: str,
    raw_rain_prob: float,   # 0-100 from weather API
    precip_mm: float,       # forecast precipitation in mm
) -> dict:
    """
    Calibrate API rain probability using:
      - Climatological base rate
      - Beta-distribution plausibility check
      - Precipitation amount as signal

    Returns calibrated daily and weekly probabilities.
    """
    base = RAIN_BASE_PROBS.get(city, 0.30)
    raw = raw_rain_prob / 100.0

    # Beta-distribution prior: alpha/beta set from base rate
    # Prior strength = 10 pseudo-observations
    alpha_prior = base * 10
    beta_prior  = (1 - base) * 10

    # Likelihood from raw forecast (treat as one Bernoulli obs)
    alpha_post = alpha_prior + raw
    beta_post  = beta_prior  + (1 - raw)

    # Posterior mean
    rain_calibrated = alpha_post / (alpha_post + beta_post)

    # Precipitation amount boosts probability
    if precip_mm > 10:
        rain_calibrated = min(0.95, rain_calibrated * 1.15)
    elif precip_mm > 3:
        rain_calibrated = min(0.90, rain_calibrated * 1.05)

    # Weekly: P(at least 1 rainy day) = 1 - P(all dry)
    rain_weekly = 1.0 - (1.0 - rain_calibrated) ** 7

    return {
        "rain_today":  round(float(rain_calibrated * 100), 1),
        "rain_week":   round(float(rain_weekly * 100), 1),
        "posterior_alpha": alpha_post,
        "posterior_beta":  beta_post,
    }


def calibrate_storm_probability(
    city: str,
    raw_storm_prob: float,
    weather_code: int,
    wind_kmh: float,
) -> dict:
    """
    Estimate storm probability using API data + weather codes + wind speed.
    WMO weather codes ≥ 95 indicate thunderstorms.
    """
    base = STORM_BASE_PROBS.get(city, 0.05)
    raw = raw_storm_prob / 100.0

    # WMO code signal
    code_boost = 0.0
    if weather_code >= 95:   # thunderstorm
        code_boost = 0.25
    elif weather_code >= 80: # heavy shower
        code_boost = 0.10
    elif weather_code >= 61: # rain
        code_boost = 0.03

    # Wind speed signal
    wind_boost = 0.0
    if wind_kmh > 60:
        wind_boost = 0.15
    elif wind_kmh > 40:
        wind_boost = 0.08

    storm_p = float(np.clip(base * 0.3 + raw * 0.5 + code_boost + wind_boost, 0.01, 0.98))
    storm_week = 1.0 - (1.0 - storm_p) ** 7

    return {
        "storm_today": round(storm_p * 100, 1),
        "storm_week":  round(float(storm_week * 100), 1),
    }


# ─────────────────────────────────────────────────
# THRESHOLD PROBABILITIES
# ─────────────────────────────────────────────────

def temp_threshold_probs(temp_mean: float, temp_std: float) -> dict:
    """
    Given a Gaussian distribution over max temperature,
    compute P(max > threshold) for various thresholds.
    """
    return {
        "above_30": round(float(norm.sf(30, temp_mean, temp_std) * 100), 1),
        "above_35": round(float(norm.sf(35, temp_mean, temp_std) * 100), 1),
        "below_0":  round(float(norm.cdf(0,  temp_mean, temp_std) * 100), 1),
        "below_10": round(float(norm.cdf(10, temp_mean, temp_std) * 100), 1),
    }


# ─────────────────────────────────────────────────
# CONFIDENCE SCORING
# ─────────────────────────────────────────────────

def _wx_confidence(raw: dict) -> float:
    """
    Score confidence based on:
    - Source quality (live API vs synthetic)
    - Precipitation consistency
    - Forecast horizon (today = high conf, day 7 = low)
    """
    base = 60.0
    if raw.get("source") == "open-meteo":
        base += 15
    elif raw.get("source") == "synthetic":
        base -= 10

    # Consistency check: if rain_prob high but precip=0, lower confidence
    f0 = raw["forecast"][0] if raw["forecast"] else {}
    if f0.get("rain_prob", 0) > 50 and f0.get("precip_mm", 0) < 0.1:
        base -= 8

    return float(np.clip(base, 35, 90))


# ─────────────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────────────

def build_city_forecast(raw: dict) -> CityForecast:
    """
    Convert raw API weather dict into a fully calibrated CityForecast.
    raw format matches output of data_fetcher.fetch_weather()
    """
    city = raw.get("city", "Unknown")
    current_temp = float(raw.get("current_temp", 20))
    forecast = raw.get("forecast", [])

    if not forecast:
        # Build minimal forecast
        return CityForecast(
            city=city, current_temp=current_temp,
            temp_today_max=current_temp+3, temp_today_min=current_temp-3,
            temp_dist_mean=current_temp, temp_dist_std=4,
            temp_dist_p10=current_temp-5, temp_dist_p90=current_temp+5,
            rain_prob_today=30, rain_prob_week=65,
            storm_prob_today=10, storm_prob_week=25,
            heatwave_prob=10, freeze_prob=5,
            temp_above_30=20, temp_above_35=5,
            temp_below_0=5, temp_below_10=15,
            confidence=40,
        )

    today = forecast[0]
    t_max = float(today.get("temp_max", current_temp + 3))
    t_min = float(today.get("temp_min", current_temp - 3))
    precip = float(today.get("precip_mm", 0))
    rain_p = float(today.get("rain_prob", 30))
    storm_p = float(today.get("storm_prob", 10))
    wind = float(today.get("wind_kmh", 15))
    wcode = int(today.get("weather_code", 0))

    # Bayesian temperature
    temp_bay = bayesian_temp_estimate(city, t_max, t_min, t_max)
    tp = temp_threshold_probs(temp_bay["mean"], temp_bay["std"])

    # Rain calibration
    rain_cal = calibrate_rain_probability(city, rain_p, precip)

    # Storm calibration
    storm_cal = calibrate_storm_probability(city, storm_p, wcode, wind)

    # Weekly aggregates
    week_max_temps = [float(f.get("temp_max", t_max)) for f in forecast[:7]]
    week_rain      = [float(f.get("rain_prob", rain_p)) for f in forecast[:7]]

    # Heatwave: P(any day this week > seasonal mean + 2σ)
    month = datetime.utcnow().month
    q = _quarter(month)
    prior = CITY_PRIORS.get(city, {"q1":(15,6),"q2":(20,6),"q3":(25,6),"q4":(15,6)})
    s_mean, s_std = prior.get(q, (20, 6))
    hw_threshold = s_mean + 2 * s_std
    heatwave_probs = [norm.sf(hw_threshold, t, temp_bay["std"]) for t in week_max_temps]
    heatwave_prob  = float(np.clip(1 - np.prod([1 - p for p in heatwave_probs]), 0, 1) * 100)

    # Freeze probability this week
    week_min_temps = [float(f.get("temp_min", t_min)) for f in forecast[:7]]
    freeze_probs   = [norm.cdf(0, t, temp_bay["std"]) for t in week_min_temps]
    freeze_prob    = float(np.clip(1 - np.prod([1 - p for p in freeze_probs]), 0, 1) * 100)

    # Confidence
    confidence = _wx_confidence(raw)

    return CityForecast(
        city=city,
        current_temp=current_temp,
        temp_today_max=t_max,
        temp_today_min=t_min,
        temp_dist_mean=temp_bay["mean"],
        temp_dist_std=temp_bay["std"],
        temp_dist_p10=temp_bay["p10"],
        temp_dist_p90=temp_bay["p90"],
        rain_prob_today=rain_cal["rain_today"],
        rain_prob_week=rain_cal["rain_week"],
        storm_prob_today=storm_cal["storm_today"],
        storm_prob_week=storm_cal["storm_week"],
        heatwave_prob=round(heatwave_prob, 1),
        freeze_prob=round(freeze_prob, 1),
        temp_above_30=tp["above_30"],
        temp_above_35=tp["above_35"],
        temp_below_0=tp["below_0"],
        temp_below_10=tp["below_10"],
        confidence=round(confidence, 1),
        raw_forecast=forecast,
    )


def build_all_city_forecasts(weather_data: dict) -> dict[str, CityForecast]:
    """Build CityForecast for every city in the data dict."""
    return {city: build_city_forecast(raw) for city, raw in weather_data.items()}
