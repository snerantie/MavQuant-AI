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

        data = data.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume"
        })

        required = ["open", "high", "low", "close", "volume"]

        if not all(col in data.columns for col in required):
            print(f"[WARNING] Missing columns for {ticker}")
            return pd.DataFrame()

        data = data[required].copy()
        data = data.dropna()

        data = data[
            (data["close"] > 0) &
            (data["volume"] >= 0)
        ]

        if len(data) < 55:
            print(f"[WARNING] Insufficient history for {ticker}")
            return pd.DataFrame()

        return data

    except Exception as error:
        print(f"[ERROR] {ticker}: {error}")
        return pd.DataFrame()