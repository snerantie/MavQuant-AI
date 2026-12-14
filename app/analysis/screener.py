import pandas as pd


def score_asset(
    data: pd.DataFrame,
    asset_type: str = "stock"
) -> dict:

    if data.empty or len(data) < 55:
        return {"signal": "INSUFFICIENT_DATA"}

    latest = data.iloc[-1]

    required = [
        "close", "ema_20", "ema_50", "rsi",
        "atr_pct", "relative_volume",
        "vwap", "momentum_5"
    ]

    if any(pd.isna(latest[col]) for col in required):
        return {"signal": "INSUFFICIENT_DATA"}

    score = 0

    # 1. Trend: 35 points
    if latest["close"] > latest["ema_20"]:
        score += 15

    if latest["ema_20"] > latest["ema_50"]:
        score += 20

    # 2. Relative volume: 25 points
    if latest["relative_volume"] >= 1.5:
        score += 25
    elif latest["relative_volume"] >= 1.2:
        score += 15

    # 3. Momentum: 25 points
    if 50 <= latest["rsi"] <= 70:
        score += 15

    if latest["momentum_5"] > 0:
        score += 10

    # 4. Volatility: 15 points
    max_atr = 7.0 if asset_type == "crypto" else 4.0

    if 0 < latest["atr_pct"] <= max_atr:
        score += 15

    price_above_vwap = latest["close"] > latest["vwap"]

    trend_confirmed = latest["ema_20"] > latest["ema_50"]

    if score >= 75 and price_above_vwap and trend_confirmed:
        signal = "BUY_CANDIDATE"
    else:
        signal = "HOLD"

    return {
        "signal": signal,
        "score": score,
        "close": round(float(latest["close"]), 4),
        "rsi": round(float(latest["rsi"]), 2),
        "ema_20": round(float(latest["ema_20"]), 4),
        "ema_50": round(float(latest["ema_50"]), 4),
        "atr_pct": round(float(latest["atr_pct"]), 2),
        "relative_volume": round(float(latest["relative_volume"]), 2),
        "momentum_5": round(float(latest["momentum_5"]), 2),
        "above_vwap": bool(price_above_vwap)
    }