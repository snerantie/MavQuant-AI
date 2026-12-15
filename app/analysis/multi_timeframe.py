import pandas as pd
import numpy as np

from app.analysis.indicators import calculate_indicators
from app.analysis.market_regime import detect_market_regime


def analyse_multi_timeframe(
    hourly_data: pd.DataFrame,
    daily_data: pd.DataFrame
) -> pd.DataFrame:

    if hourly_data.empty or daily_data.empty:
        return pd.DataFrame()

    if len(daily_data) < 200:
        return pd.DataFrame()

    hourly = calculate_indicators(hourly_data)
    hourly = detect_market_regime(hourly)

    daily = daily_data.copy().sort_index()

    # Daily trend indicators
    daily["daily_ema_50"] = daily["close"].ewm(
        span=50,
        adjust=False,
        min_periods=50
    ).mean()

    daily["daily_ema_200"] = daily["close"].ewm(
        span=200,
        adjust=False,
        min_periods=200
    ).mean()

    daily["daily_trend_strength"] = (
        (
            daily["daily_ema_50"] -
            daily["daily_ema_200"]
        ) / daily["daily_ema_200"]
    ) * 100

    bullish = (
        (daily["close"] > daily["daily_ema_50"]) &
        (daily["daily_ema_50"] > daily["daily_ema_200"])
    )

    bearish = (
        (daily["close"] < daily["daily_ema_50"]) &
        (daily["daily_ema_50"] < daily["daily_ema_200"])
    )

    daily["daily_regime"] = np.select(
        [bullish, bearish],
        ["BULLISH", "BEARISH"],
        default="SIDEWAYS"
    )

    daily.loc[
        daily["daily_ema_200"].isna(),
        "daily_regime"
    ] = "UNKNOWN"

    columns = [
        "daily_ema_50",
        "daily_ema_200",
        "daily_trend_strength",
        "daily_regime"
    ]

    daily_features = daily[columns].copy()

    # Conservative availability assumption:
    # daily information becomes usable 24 hours
    # after its recorded candle timestamp.
    daily_features.index = (
        daily_features.index +
        pd.Timedelta(days=1)
    )

    # Align daily information with hourly candles
    aligned_daily = daily_features.reindex(
        hourly.index,
        method="ffill"
    )

    hourly = hourly.join(aligned_daily)

    hourly["daily_regime"] = (
        hourly["daily_regime"].fillna("UNKNOWN")
    )

    hourly["trend_alignment"] = np.select(
        [
            (hourly["daily_regime"] == "BULLISH") &
            (hourly["market_regime"] == "BULLISH"),

            (hourly["daily_regime"] == "BEARISH") &
            (hourly["market_regime"] == "BEARISH")
        ],
        [
            "BULLISH_ALIGNED",
            "BEARISH_ALIGNED"
        ],
        default="NOT_ALIGNED"
    )

    return hourly