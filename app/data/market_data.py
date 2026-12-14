import yfinance as yf
import pandas as pd


def fetch_market_data(
    ticker: str,
    period: str = "60d",
    interval: str = "1h"
) -> pd.DataFrame:

    try:
        asset = yf.Ticker(ticker)

        data = asset.history(
            period=period,
            interval=interval,
            auto_adjust=True,
            actions=False
        )

        if data.empty:
            print(f"[WARNING] No data returned for {ticker}")
            return pd.DataFrame()

        data.columns = data.columns.str.lower()

        required = [
            "open", "high", "low", "close", "volume"
        ]

        if not all(col in data.columns for col in required):
            return pd.DataFrame()

        data = data[required].copy()
        data = data.dropna()
        data = data.sort_index()

        # Remove duplicate timestamps
        data = data[~data.index.duplicated(keep="last")]

        # Standardise timestamps
        data.index = pd.to_datetime(data.index, utc=True)

        # Remove invalid market data
        data = data[
            (data["open"] > 0) &
            (data["high"] > 0) &
            (data["low"] > 0) &
            (data["close"] > 0) &
            (data["volume"] >= 0) &
            (data["high"] >= data["low"]) &
            (data["high"] >= data["open"]) &
            (data["high"] >= data["close"]) &
            (data["low"] <= data["open"]) &
            (data["low"] <= data["close"])
        ]

        # Exclude potentially unfinished hourly candles
        if interval in ["1h", "60m"]:

            now = pd.Timestamp.now(tz="UTC")

            candle_end = (
                data.index + pd.Timedelta(hours=1)
            )

            data = data[candle_end <= now]

        if len(data) < 55:
            print(f"[WARNING] Insufficient data for {ticker}")
            return pd.DataFrame()

        return data

    except Exception as error:
        print(f"[ERROR] {ticker}: {error}")
        return pd.DataFrame()