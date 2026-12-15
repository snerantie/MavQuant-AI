import pandas as pd
import numpy as np


def evaluate_bearish_strategy(
    data: pd.DataFrame,
    asset_type: str = "stock"
) -> dict:

    if data.empty or len(data) < 200:

        return {
            "signal": "INSUFFICIENT_DATA"
        }

    latest = data.iloc[-1]

    required = [
        "close",
        "ema_20",
        "ema_50",
        "rsi",
        "atr_pct",
        "relative_volume",
        "vwap",
        "momentum_5"
    ]

    if any(
        col not in data.columns
        for col in required
    ):

        return {
            "signal": "INSUFFICIENT_DATA"
        }

    if not np.isfinite(
        latest[required].astype(float)
    ).all():

        return {
            "signal": "INSUFFICIENT_DATA"
        }

    score = 0

    # Price below short-term trend
    if latest["close"] < latest["ema_20"]:
        score += 15

    # Bearish moving average structure
    if latest["ema_20"] < latest["ema_50"]:
        score += 20

    # Volume confirmation
    if latest["relative_volume"] >= 1.5:
        score += 25

    elif latest["relative_volume"] >= 1.2:
        score += 15

    # Bearish momentum without extreme overselling
    if 30 <= latest["rsi"] <= 50:
        score += 15

    # Negative price momentum
    if latest["momentum_5"] < 0:
        score += 10

    # Volatility assessment
    atr_limit = (
        7 if asset_type == "crypto" else 4
    )

    if 0 < latest["atr_pct"] <= atr_limit:
        score += 15

    daily_regime = latest.get(
        "daily_regime", "UNKNOWN"
    )

    hourly_regime = latest.get(
        "market_regime", "UNKNOWN"
    )

    volatility = latest.get(
        "volatility_regime", "UNKNOWN"
    )

    alignment = latest.get(
        "trend_alignment", "NOT_ALIGNED"
    )

    below_vwap = bool(
        latest["close"] < latest["vwap"]
    )

    signal = "HOLD"
    reason = "ENTRY_CONDITIONS_NOT_MET"

    if "UNKNOWN" in [
        daily_regime,
        hourly_regime,
        volatility
    ]:

        reason = "INSUFFICIENT_REGIME_DATA"

    elif alignment != "BEARISH_ALIGNED":

        reason = "BEARISH_TREND_NOT_ALIGNED"

    elif volatility == "HIGH":

        reason = "HIGH_VOLATILITY"

    elif latest["rsi"] < 30:

        reason = "OVERSOLD_CONDITIONS"

    elif (
        score >= 75
        and below_vwap
        and latest["ema_20"] < latest["ema_50"]
    ):

        signal = "SHORT_CANDIDATE"
        reason = "ALL_CONDITIONS_MET"

    return {
        "strategy": "bearish",
        "signal": signal,
        "score": score,
        "close": round(float(latest["close"]), 4),
        "rsi": round(float(latest["rsi"]), 2),
        "atr_pct": round(float(latest["atr_pct"]), 2),
        "relative_volume": round(
            float(latest["relative_volume"]), 2
        ),
        "momentum_5": round(
            float(latest["momentum_5"]), 2
        ),
        "below_vwap": below_vwap,
        "daily_regime": daily_regime,
        "hourly_regime": hourly_regime,
        "volatility_regime": volatility,
        "trend_alignment": alignment,
        "reason": reason
    }