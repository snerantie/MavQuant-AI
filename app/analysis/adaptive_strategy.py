import pandas as pd

from app.analysis.screener import score_asset


def evaluate_adaptive_strategy(
    data: pd.DataFrame,
    asset_type: str = "stock"
) -> dict:

    result = score_asset(data, asset_type)

    if result.get("signal") == "INSUFFICIENT_DATA":
        return result

    latest = data.iloc[-1]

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

    result["original_signal"] = result["signal"]
    result["daily_regime"] = daily_regime
    result["hourly_regime"] = hourly_regime
    result["volatility_regime"] = volatility
    result["trend_alignment"] = alignment

    # 1. Block entries with insufficient information
    if "UNKNOWN" in [
        daily_regime, hourly_regime, volatility
    ]:

        result["signal"] = "HOLD"
        result["reason"] = "INSUFFICIENT_REGIME_DATA"

    # 2. Block bearish daily conditions
    elif daily_regime == "BEARISH":

        result["signal"] = "HOLD"
        result["reason"] = "BEARISH_DAILY_TREND"

    # 3. Require bullish trend alignment
    elif alignment != "BULLISH_ALIGNED":

        result["signal"] = "HOLD"
        result["reason"] = "TREND_NOT_ALIGNED"

    # 4. Avoid unusually volatile conditions
    elif volatility == "HIGH":

        result["signal"] = "HOLD"
        result["reason"] = "HIGH_VOLATILITY"

    # 5. Confirm technical entry conditions
    elif result["original_signal"] != "BUY_CANDIDATE":

        result["signal"] = "HOLD"
        result["reason"] = "ENTRY_CONDITIONS_NOT_MET"

    # 6. All experimental conditions satisfied
    else:

        result["signal"] = "BUY_CANDIDATE"
        result["reason"] = "ALL_CONDITIONS_MET"

    return result