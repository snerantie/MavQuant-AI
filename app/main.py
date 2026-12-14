import os
import time
import pandas as pd

from datetime import datetime, timezone

from app.data.market_data import fetch_market_data
from app.analysis.indicators import calculate_indicators
from app.analysis.screener import score_asset


# =====================================
# MAVQUANT AI CONFIGURATION
# =====================================

INITIAL_CAPITAL_ZAR = 10000

TRADING_MODE = "PAPER"

EXECUTION_ENABLED = False

TIMEFRAME = "1h"

WATCHLIST = {
    "stocks": [
        "NVDA",
        "AVGO",
        "PLTR",
        "MSFT",
        "AMD",
        "AMZN",
        "GOOGL"
    ],

    "etfs": [
        "SPY",
        "QQQ",
        "SMH"
    ],

    "crypto": [
        "BTC-USD",
        "ETH-USD",
        "SOL-USD",
        "XRP-USD"
    ]
}


def run_market_scan():

    print("\n" + "=" * 55)
    print("             MAVQUANT AI v0.1")
    print("=" * 55)

    print(f"Mode: {TRADING_MODE}")
    print(f"Capital: R{INITIAL_CAPITAL_ZAR:,.2f}")
    print(f"Execution enabled: {EXECUTION_ENABLED}")
    print(f"Scan time: {datetime.now(timezone.utc)}")

    results = []

    for category, tickers in WATCHLIST.items():

        asset_type = (
            "crypto" if category == "crypto" else "stock"
        )

        print(f"\nScanning {category.upper()}...")

        for ticker in tickers:

            print(f"Analysing {ticker}...")

            raw_data = fetch_market_data(
                ticker=ticker,
                period="60d",
                interval=TIMEFRAME
            )

            if raw_data.empty:
                continue

            analysed_data = calculate_indicators(raw_data)

            result = score_asset(
                analysed_data,
                asset_type=asset_type
            )

            if result.get("signal") == "INSUFFICIENT_DATA":
                continue

            result["ticker"] = ticker
            result["category"] = category

            results.append(result)

            print(
                f"{ticker}: {result['signal']} | "
                f"Score: {result['score']}/100"
            )

            time.sleep(0.5)

    if not results:
        print("\nNo valid market signals found.")
        return

    report = pd.DataFrame(results)

    report = report.sort_values(
        by="score",
        ascending=False
    )

    os.makedirs("reports", exist_ok=True)

    filename = (
        "reports/market_scan_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + ".csv"
    )

    report.to_csv(filename, index=False)

    print("\n" + "=" * 55)
    print("             SCAN RESULTS")
    print("=" * 55)

    columns = [
        "ticker",
        "category",
        "signal",
        "score",
        "close",
        "rsi",
        "relative_volume"
    ]

    print(report[columns].to_string(index=False))

    candidates = report[
        report["signal"] == "BUY_CANDIDATE"
    ]

    print(f"\nBuy candidates: {len(candidates)}")
    print(f"Report saved: {filename}")

    print("\nScan completed. No trades executed.")


if __name__ == "__main__":
    run_market_scan()