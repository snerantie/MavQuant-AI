import os
import pandas as pd

from datetime import datetime, timezone

from app.data.market_data import fetch_market_data
from app.backtesting.engine import BacktestEngine
from app.backtesting.metrics import calculate_metrics
from app.main import WATCHLIST


INITIAL_CAPITAL_ZAR = 10000
RISK_PER_TRADE = 0.01
MAX_ALLOCATION = 0.20

PERIOD = "60d"
INTERVAL = "1h"


def convert_to_zar(data, fx_data):

    df = data.copy()

    # Use the previous completed FX candle
    # to avoid using future exchange rates.
    fx_rates = fx_data["close"].copy()

    fx_rates.index = (
        fx_rates.index + pd.Timedelta(hours=1)
    )

    rates = fx_rates.reindex(
        df.index,
        method="ffill"
    )

    for column in ["open", "high", "low", "close"]:
        df[column] = df[column] * rates

    return df.dropna()


def run_backtests():

    print("\n" + "=" * 65)
    print("          MAVQUANT AI v0.2 - BACKTESTING")
    print("=" * 65)

    print(f"Virtual capital: R{INITIAL_CAPITAL_ZAR:,.2f}")
    print(f"Historical period: {PERIOD}")
    print(f"Timeframe: {INTERVAL}")
    print("Mode: PAPER RESEARCH ONLY")

    print("\nLoading USD/ZAR exchange rates...")

    fx_data = fetch_market_data(
        ticker="ZAR=X",
        period=PERIOD,
        interval=INTERVAL
    )

    if fx_data.empty:
        print("Unable to retrieve exchange rates.")
        return

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    output_folder = f"reports/backtest_{timestamp}"

    os.makedirs(output_folder, exist_ok=True)

    summary = []

    for category, tickers in WATCHLIST.items():

        asset_type = (
            "crypto" if category == "crypto"
            else "stock"
        )

        trading_days = (
            365 if category == "crypto"
            else 252
        )

        print(f"\nTesting {category.upper()}...")

        for ticker in tickers:

            print(f"\nBacktesting {ticker}...")

            try:

                data = fetch_market_data(
                    ticker=ticker,
                    period=PERIOD,
                    interval=INTERVAL
                )

                if data.empty:
                    continue

                data = convert_to_zar(data, fx_data)

                if len(data) < 56:
                    print("Insufficient historical data.")
                    continue

                engine = BacktestEngine(
                    initial_capital=INITIAL_CAPITAL_ZAR,
                    risk_per_trade=RISK_PER_TRADE,
                    max_allocation=MAX_ALLOCATION
                )

                results = engine.run(
                    data=data,
                    asset_type=asset_type
                )

                metrics = calculate_metrics(
                    results,
                    trading_days=trading_days
                )

                metrics["ticker"] = ticker
                metrics["category"] = category

                summary.append(metrics)

                results["trades"].to_csv(
                    f"{output_folder}/{ticker}_trades.csv",
                    index=False
                )

                results["equity_curve"].to_csv(
                    f"{output_folder}/{ticker}_equity.csv",
                    index=False
                )

                print(
                    f"Final capital: "
                    f"R{metrics['final_capital']:,.2f}"
                )

                print(
                    f"Return: "
                    f"{metrics['total_return_pct']}%"
                )

                print(
                    f"Trades: "
                    f"{metrics['total_trades']}"
                )

                print(
                    f"Win rate: "
                    f"{metrics['win_rate_pct']}%"
                )

                print(
                    f"Maximum drawdown: "
                    f"{metrics['max_drawdown_pct']}%"
                )

            except Exception as error:

                print(f"[ERROR] {ticker}: {error}")

    if not summary:
        print("\nNo backtesting results available.")
        return

    report = pd.DataFrame(summary)

    report = report.sort_values(
        by="total_return_pct",
        ascending=False
    )

    report.to_csv(
        f"{output_folder}/summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("              BACKTESTING RESULTS")
    print("=" * 65)

    columns = [
        "ticker",
        "final_capital",
        "total_return_pct",
        "total_trades",
        "win_rate_pct",
        "max_drawdown_pct",
        "sharpe_ratio"
    ]

    print(report[columns].to_string(index=False))

    print(f"\nReports saved to: {output_folder}")

    print("\nBacktesting completed.")
    print("No real trades executed.")


if __name__ == "__main__":
    run_backtests()