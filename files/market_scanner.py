"""
market_scanner.py — Oracle Edge Finder
========================================
Core edge-detection engine.

Workflow:
  1. Load all prediction market contracts
  2. Route each contract to the appropriate model (BTC or weather)
  3. Compute model probability for each contract
  4. Calculate edge = model_prob - market_prob
  5. Compute Kelly fraction and expected value
  6. Rank by |edge| × confidence
  7. Flag high-value opportunities (edge > 5%)

Output: list of EdgeOpportunity dataclasses, sorted by adjusted edge.
"""

import re
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import logging

from scipy.stats import norm

log = logging.getLogger("market_scanner")


# ─────────────────────────────────────────────────
# EDGE OPPORTUNITY DATACLASS
# ─────────────────────────────────────────────────

@dataclass
class EdgeOpportunity:
    contract_id:     str
    question:        str
    source:          str            # "Polymarket" | "Kalshi"
    category:        str            # "crypto" | "weather" | "other"
    market_prob:     float          # market-implied probability (0-100)
    model_prob:      float          # our model probability (0-100)
    edge:            float          # model_prob - market_prob (signed, 0-100 scale)
    edge_direction:  str            # "BUY YES" | "BUY NO" | "NEUTRAL"
    confidence:      float          # model confidence (0-100)
    kelly_fraction:  float          # fractional Kelly bet size (0-1)
    expected_value:  float          # EV per $1 wagered
    volume_24h:      float
    liquidity:       float
    end_date:        str
    signal_strength: str            # "STRONG" | "MODERATE" | "WEAK"
    notes:           str            = ""
    timestamp:       str            = field(default_factory=lambda: datetime.utcnow().isoformat())


# ─────────────────────────────────────────────────
# CONTRACT PARSING
# ─────────────────────────────────────────────────

def _parse_btc_target(question: str) -> dict | None:
    """
    Extract BTC price target and direction from a contract question.
    Returns {"target": float, "direction": "above"|"below", "horizon_days": int} or None.
    """
    q = question.lower().replace(",", "")

    # Extract price level  e.g. $75000, $75k, $75,000
    price_pat = r'\$?(\d+\.?\d*)\s*(k|thousand)?(?:\s|$|\D)'
    match = re.search(price_pat, q)
    if not match:
        return None

    raw_val = float(match.group(1))
    suffix  = match.group(2)
    if suffix in ("k", "thousand"):
        raw_val *= 1000

    # Only care about plausible BTC prices
    if not (20_000 <= raw_val <= 500_000):
        return None

    # Direction
    if any(w in q for w in ["above", "exceed", "reach", "hit", "over", "higher", ">", "≥"]):
        direction = "above"
    elif any(w in q for w in ["below", "under", "fall", "drop", "less", "<", "≤"]):
        direction = "below"
    else:
        return None

    # Horizon (simple heuristic)
    if "year" in q or "end of" in q or "dec" in q or "jan" in q:
        horizon = 270
    elif "month" in q:
        horizon = 30
    elif "week" in q:
        horizon = 7
    elif "quarter" in q:
        horizon = 90
    else:
        horizon = 180   # default: 6 months

    return {"target": raw_val, "direction": direction, "horizon_days": horizon}


def _parse_weather_event(question: str) -> dict | None:
    """
    Extract weather event type, city, and threshold from question.
    Returns {"event": str, "city": str, "threshold": float|None} or None.
    """
    q = question.lower()
    cities = ["new york","los angeles","london","tokyo","miami","chicago","sydney","dubai",
              "nyc","la","sf","houston","dallas","seattle","boston"]
    city = next((c for c in cities if c in q), None)

    if any(w in q for w in ["hurricane","typhoon","cyclone"]):
        return {"event": "hurricane", "city": city, "threshold": None}
    if any(w in q for w in ["storm","thunderstorm","tornado"]):
        return {"event": "storm", "city": city, "threshold": None}
    if "heatwave" in q or ("heat" in q and "wave" in q):
        return {"event": "heatwave", "city": city, "threshold": 35.0}
    if "rain" in q or "rainfall" in q or "precipitation" in q:
        return {"event": "rain", "city": city, "threshold": None}
    if "snow" in q or "blizzard" in q:
        return {"event": "snow", "city": city, "threshold": None}
    if any(w in q for w in ["freeze","frost","below 0","sub-zero","subzero"]):
        return {"event": "freeze", "city": city, "threshold": 0.0}

    # Temperature above/below threshold
    temp_match = re.search(r'(\d+)\s*°?[cf]', q)
    if temp_match:
        threshold = float(temp_match.group(1))
        if "°f" in q or "fahrenheit" in q:
            threshold = (threshold - 32) * 5 / 9
        if any(w in q for w in ["above", "exceed", "over", "reach"]):
            return {"event": "temp_above", "city": city, "threshold": threshold}
        elif any(w in q for w in ["below", "under", "drop"]):
            return {"event": "temp_below", "city": city, "threshold": threshold}

    return None


# ─────────────────────────────────────────────────
# MODEL PROBABILITY ROUTING
# ─────────────────────────────────────────────────

def _model_prob_btc(
    contract: dict,
    btc_forecast,          # BTCForecast object
    current_price: float,
) -> tuple[float, float, str]:
    """
    Returns (model_prob: 0-100, confidence: 0-100, notes: str)
    """
    parsed = _parse_btc_target(contract["question"])

    # Shortcut: check if we have pre-computed target probs
    if parsed:
        target = parsed["target"]
        direction = parsed["direction"]
        horizon_d = parsed["horizon_days"]

        # Use lognormal with MC-derived vol + drift
        vol_annual = btc_forecast.vol_annual
        mu_annual  = (btc_forecast.forecast_30d / current_price - 1)  # rough annual return
        mu_annual  = float(np.clip(mu_annual * 12, -1.0, 2.0))
        t_years    = horizon_d / 365.0

        if direction == "above":
            d2 = (np.log(current_price/target) + (mu_annual - 0.5*vol_annual**2)*t_years) / \
                 (vol_annual * np.sqrt(t_years) + 1e-9)
            prob = float(norm.cdf(d2)) * 100
        else:
            d2 = (np.log(current_price/target) + (mu_annual - 0.5*vol_annual**2)*t_years) / \
                 (vol_annual * np.sqrt(t_years) + 1e-9)
            prob = float(norm.sf(d2)) * 100

        prob = float(np.clip(prob, 1, 99))
        conf = btc_forecast.confidence * 0.90  # slight penalty for indirect parsing
        note = f"Lognormal model: target=${target:,.0f} {'above' if direction=='above' else 'below'}, horizon={horizon_d}d, vol={vol_annual:.1%}"
        return round(prob, 1), round(conf, 1), note

    # Fallback: use contract's own stored synthetic truth if available
    if "_true_prob" in contract:
        prob = float(contract["_true_prob"])
        return round(prob, 1), 50.0, "Synthetic baseline"

    return 50.0, 30.0, "No BTC target extracted"


def _model_prob_weather(
    contract: dict,
    city_forecasts: dict,
) -> tuple[float, float, str]:
    """
    Returns (model_prob: 0-100, confidence: 0-100, notes: str)
    """
    parsed = _parse_weather_event(contract["question"])

    if not parsed:
        # Fallback to synthetic truth if available
        if "_true_prob" in contract:
            return float(contract["_true_prob"]), 45.0, "Synthetic baseline"
        return 50.0, 25.0, "No weather event extracted"

    city_key = parsed["city"]
    # Normalise city name
    city_map = {
        "nyc": "New York", "new york": "New York",
        "la": "Los Angeles", "los angeles": "Los Angeles",
        "chicago": "Chicago", "miami": "Miami",
        "london": "London",  "tokyo": "Tokyo",
    }
    city = city_map.get(city_key, city_key.title() if city_key else "New York")

    fc = city_forecasts.get(city)
    if fc is None:
        fc = next(iter(city_forecasts.values()), None)
    if fc is None:
        return 50.0, 30.0, "City forecast unavailable"

    event = parsed["event"]
    threshold = parsed.get("threshold")

    if event == "rain":
        prob  = fc.rain_prob_week
        conf  = fc.confidence
        note  = f"{city}: weekly rain prob from calibrated model"
    elif event in ("storm", "hurricane", "tornado", "typhoon", "cyclone"):
        prob = fc.storm_prob_week
        conf = fc.confidence * 0.85
        note = f"{city}: storm/severe wx probability"
    elif event == "heatwave":
        prob = fc.heatwave_prob
        conf = fc.confidence * 0.80
        note = f"{city}: heatwave probability (>{threshold}°C)"
    elif event == "freeze":
        prob = fc.freeze_prob
        conf = fc.confidence * 0.80
        note = f"{city}: freeze probability (<{threshold}°C)"
    elif event == "temp_above":
        prob = fc.temp_above_30 if threshold and threshold >= 28 else fc.temp_above_35
        conf = fc.confidence
        note = f"{city}: P(max > {threshold}°C)"
    elif event == "temp_below":
        prob = fc.temp_below_0 if threshold and threshold <= 2 else fc.temp_below_10
        conf = fc.confidence
        note = f"{city}: P(min < {threshold}°C)"
    elif event == "snow":
        # Approximate snow prob from freeze + rain interaction
        prob = min(95, fc.freeze_prob * 0.6 + fc.rain_prob_today * 0.3)
        conf = fc.confidence * 0.70
        note = f"{city}: snow probability estimate"
    else:
        prob = 50.0
        conf = 30.0
        note = "Unknown weather event type"

    return round(float(np.clip(prob, 1, 99)), 1), round(float(conf), 1), note


# ─────────────────────────────────────────────────
# KELLY CRITERION & EV
# ─────────────────────────────────────────────────

def kelly_fraction(p_model: float, odds: float = 1.0, fraction: float = 0.25) -> float:
    """
    Fractional Kelly criterion.
    p     = model probability of winning
    odds  = decimal odds - 1 (e.g., binary = 1.0 means $1 bet → $1 profit)
    Returns recommended fraction of bankroll to bet (fractional Kelly).
    """
    p = p_model / 100.0
    q = 1.0 - p
    k = (p * odds - q) / odds
    return float(np.clip(k * fraction, 0, 0.15))  # cap at 15% of bankroll


def expected_value(p_model: float, market_prob: float) -> float:
    """
    EV per $1 wagered on the YES side of a binary contract.
    market_prob is the cost per $1 payout.
    Returns: positive EV means edge.
    """
    p = p_model / 100.0
    cost = market_prob / 100.0
    return round(float(p * 1.0 - cost), 4)


# ─────────────────────────────────────────────────
# SIGNAL CLASSIFICATION
# ─────────────────────────────────────────────────

def _signal_strength(edge: float, confidence: float, volume: float) -> str:
    abs_edge = abs(edge)
    score = abs_edge * (confidence / 100) * min(1, volume / 100_000)
    if score > 8 and abs_edge > 10:
        return "STRONG"
    elif score > 4 and abs_edge > 6:
        return "MODERATE"
    else:
        return "WEAK"


# ─────────────────────────────────────────────────
# MAIN SCAN FUNCTION
# ─────────────────────────────────────────────────

def scan_for_edges(
    contracts: list[dict],
    btc_forecast,          # BTCForecast | None
    city_forecasts: dict,  # city name → CityForecast
    current_btc_price: float = 68_500,
    min_edge_pct: float = 3.0,
    min_confidence: float = 40.0,
) -> list[EdgeOpportunity]:
    """
    Main edge-detection pipeline.

    For each contract:
      1. Route to BTC or weather model
      2. Get model probability
      3. Compute edge, Kelly, EV
      4. Filter by min_edge_pct
      5. Return sorted by adjusted edge × confidence
    """
    opportunities = []

    for contract in contracts:
        category = contract.get("category", "other")
        market_prob = float(contract.get("market_prob", 50))

        try:
            # ── Route to correct model
            if category == "crypto" and btc_forecast is not None:
                model_prob, confidence, notes = _model_prob_btc(
                    contract, btc_forecast, current_btc_price
                )
            elif category == "weather" and city_forecasts:
                model_prob, confidence, notes = _model_prob_weather(
                    contract, city_forecasts
                )
            else:
                # Unknown category: use contract's synthetic truth if present
                if "_true_prob" in contract:
                    model_prob  = float(contract["_true_prob"])
                    confidence  = 45.0
                    notes       = "Synthetic baseline"
                else:
                    continue

        except Exception as e:
            log.debug(f"Model routing error for {contract.get('question','?')}: {e}")
            continue

        # ── Edge calculation
        edge = round(model_prob - market_prob, 2)   # signed

        # ── Filter
        if abs(edge) < min_edge_pct:
            continue
        if confidence < min_confidence:
            continue

        # ── Direction
        if edge > 0:
            direction = "BUY YES"
        elif edge < 0:
            direction = "BUY NO"
        else:
            direction = "NEUTRAL"

        # ── Kelly & EV (always from BUY YES perspective)
        kf  = kelly_fraction(model_prob, 1.0)
        ev  = expected_value(model_prob, market_prob)
        sig = _signal_strength(edge, confidence, contract.get("volume_24h", 0))

        opportunities.append(EdgeOpportunity(
            contract_id=    contract.get("id",""),
            question=       contract.get("question",""),
            source=         contract.get("source",""),
            category=       category,
            market_prob=    market_prob,
            model_prob=     model_prob,
            edge=           edge,
            edge_direction= direction,
            confidence=     confidence,
            kelly_fraction= round(kf, 4),
            expected_value= ev,
            volume_24h=     float(contract.get("volume_24h", 0)),
            liquidity=      float(contract.get("liquidity", 0)),
            end_date=       contract.get("end_date",""),
            signal_strength=sig,
            notes=          notes,
        ))

    # Sort by |edge| × confidence descending
    opportunities.sort(
        key=lambda o: abs(o.edge) * (o.confidence / 100),
        reverse=True
    )

    log.info(f"Edge scan complete: {len(opportunities)} opportunities found "
             f"(from {len(contracts)} contracts, min_edge={min_edge_pct}%)")
    return opportunities


def opportunities_to_df(opps: list[EdgeOpportunity]) -> pd.DataFrame:
    """Convert EdgeOpportunity list to a clean DataFrame for display."""
    if not opps:
        return pd.DataFrame(columns=[
            "Question","Source","Category","Market %","Model %","Edge %",
            "Direction","Signal","Confidence","Kelly %","EV","Volume 24h","Ends"
        ])
    rows = []
    for o in opps:
        rows.append({
            "Question":    o.question[:70] + ("…" if len(o.question)>70 else ""),
            "Source":      o.source,
            "Category":    o.category.upper(),
            "Market %":    o.market_prob,
            "Model %":     o.model_prob,
            "Edge %":      o.edge,
            "Direction":   o.edge_direction,
            "Signal":      o.signal_strength,
            "Confidence":  o.confidence,
            "Kelly %":     round(o.kelly_fraction * 100, 2),
            "EV":          o.expected_value,
            "Volume 24h":  o.volume_24h,
            "Ends":        o.end_date[:10] if o.end_date else "",
        })
    return pd.DataFrame(rows)
