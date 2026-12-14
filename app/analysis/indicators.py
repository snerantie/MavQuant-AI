import pandas as pd
import numpy as np


def calculate_indicators(data: pd.DataFrame) -> pd.DataFrame:

    if data.empty:
        return data.copy()

    df = data.copy()

    # 1. Exponential Moving Averages
    df["ema_20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["ema_50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    # 2. Relative Strength Index (RSI)
    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["rsi"] = 100 - (100 / (1 + rs))

    df.loc[
        avg_loss.eq(0) & avg_gain.gt(0), "rsi"
    ] = 100

    # 3. Average True Range (ATR)
    previous_close = df["close"].shift(1)

    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = true_range.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    df["atr_pct"] = (
        df["atr"] / df["close"]
    ) * 100

    # 4. Relative Volume
    average_volume = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["relative_volume"] = (
        df["volume"] / average_volume.replace(0, np.nan)
    )

    # 5. Session VWAP
    typical_price = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    dates = df.index.date

    cumulative_price_volume = (
        typical_price * df["volume"]
    ).groupby(dates).cumsum()

    cumulative_volume = (
        df["volume"]
    ).groupby(dates).cumsum()

    df["vwap"] = (
        cumulative_price_volume /
        cumulative_volume.replace(0, np.nan)
    )

    # 6. Five-period momentum
    df["momentum_5"] = (
        df["close"].pct_change(5) * 100
    )

    return df