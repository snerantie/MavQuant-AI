import pandas as pd
import numpy as np


def detect_market_regime(data: pd.DataFrame) -> pd.DataFrame:

    df = data.copy()

    # Long-term and short-term trends
    df["regime_ema_50"] = df["close"].ewm(
        span=50, adjust=False, min_periods=50
    ).mean()

    df["regime_ema_200"] = df["close"].ewm(
        span=200, adjust=False, min_periods=200
    ).mean()

    # Trend strength
    df["trend_strength"] = (
        (
            df["regime_ema_50"] -
            df["regime_ema_200"]
        ) / df["regime_ema_200"]
    ) * 100

    # Historical volatility
    df["returns"] = df["close"].pct_change()

    df["volatility_20"] = (
        df["returns"].rolling(20).std() * 100
    )

    # Dynamic volatility threshold
    df["volatility_baseline"] = (
        df["volatility_20"]
        .shift(1)
        .rolling(100)
        .median()
    )

    # Market conditions
    bullish = (
        (df["close"] > df["regime_ema_50"]) &
        (df["trend_strength"] > 0.5)
    )

    bearish = (
        (df["close"] < df["regime_ema_50"]) &
        (df["trend_strength"] < -0.5)
    )

    high_volatility = (
        df["volatility_20"] >
        df["volatility_baseline"] * 1.5
    )

    df["market_regime"] = np.select(
        [bullish, bearish],
        ["BULLISH", "BEARISH"],
        default="SIDEWAYS"
    )

    df["volatility_regime"] = np.where(
        high_volatility,
        "HIGH",
        "NORMAL"
    )

    # Prevent classification without enough data
    insufficient = (
        df["regime_ema_200"].isna() |
        df["volatility_baseline"].isna()
    )

    df.loc[
        insufficient, "market_regime"
    ] = "UNKNOWN"

    df.loc[
        insufficient, "volatility_regime"
    ] = "UNKNOWN"

    return df