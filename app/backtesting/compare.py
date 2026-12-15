import os
import pandas as pd

from datetime import datetime, timezone

from app.data.market_data import fetch_market_data
from app.backtesting.engine import BacktestEngine
from app.backtesting.metrics import calculate_metrics
from app.analysis.multi_timeframe import analyse_multi_timeframe
from app.main import WATCHLIST


INITIAL_CAPITAL = 10000
RISK_PER_TRADE = 0.01
MAX_ALLOCATION = 0.20

FEE_RATE = 0.001
SLIPPAGE = 0.0005

STRATEGIES = ["original", "adaptive", "bearish"]

PERIOD = "60d"
INTERVAL = "1h"


def calculate_benchmark(
    data,
    fx_data,
    evaluation_start,
    allocation=1.0
):

    rates = fx_data["close"].copy().sort_index()

    rates.index = (
        rates.index + pd.Timedelta(hours=1)
    )

    df = data.copy()

    df["fx_rate"] = rates.reindex(
        df.index,
        method="ffill"
    )

    df = df.dropna(subset=["fx_rate"])

    df = df.loc[df.index >= evaluation_start]

    if df.empty:
        raise ValueError("No benchmark data")

    entry_price = (
        df.iloc[0]["open"] *
        df.iloc[0]["fx_rate"] *
        (1 + SLIPPAGE)
    )

    exit_price = (
        df.iloc[-1]["close"] *
        df.iloc[-1]["fx_rate"] *
        (1 - SLIPPAGE)
    )

    invested_capital = INITIAL_CAPITAL * allocation

    remaining_cash = (
        INITIAL_CAPITAL - invested_capital
    )

    quantity = invested_capital / (
        entry_price * (1 + FEE_RATE)
    )

    proceeds = (
        quantity * exit_price * (1 - FEE_RATE)
    )

    final_capital = remaining_cash + proceeds

    return round(
        (final_capital / INITIAL_CAPITAL - 1) * 100,
        2
    )


def run_comparison():

    print("\n" + "=" * 70)
    print("     MAVQUANT AI v0.4 - MULTI-STRATEGY COMPARISON")
    print("=" * 70)

    print(f"Initial capital: R{INITIAL_CAPITAL:,.2f}")
    print(f"Historical period: {PERIOD}")
    print(f"Maximum allocation: {MAX_ALLOCATION:.0%}")
    print("Mode: PAPER RESEARCH ONLY")

    fx_data = fetch_market_data(
        "ZAR=X", PERIOD, INTERVAL
    )

    if fx_data.empty:
        print("Exchange rate data unavailable.")
        return

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    folder = f"reports/comparison_V04_{timestamp}"

    os.makedirs(folder, exist_ok=True)

    summary = []

    for category, tickers in WATCHLIST.items():

        asset_type = (
            "crypto" if category == "crypto" else "stock"
        )

        trading_days = (
            365 if category == "crypto" else 252
        )

        for ticker in tickers:

            print(f"\nAnalysing {ticker}...")

            try:

                hourly = fetch_market_data(
                    ticker, PERIOD, INTERVAL
                )

                daily = fetch_market_data(
                    ticker, "2y", "1d"
                )

                if hourly.empty or daily.empty:
                    print("Insufficient historical data.")
                    continue

                features = analyse_multi_timeframe(
                    hourly, daily
                )

                if features.empty:
                    print("Feature calculation failed.")
                    continue

                # Identify completed observations
                # with sufficient regime information.

                valid = features[
                    (features["daily_regime"] != "UNKNOWN") &
                    (features["market_regime"] != "UNKNOWN") &
                    (features["volatility_regime"] != "UNKNOWN")
                ]

                if valid.empty:
                    print("Insufficient regime history.")
                    continue

                first_valid = hourly.index.get_loc(
                    valid.index[0]
                )

                # Enter only on the next candle.
                start_index = max(55, first_valid + 1)

                # Ensure historical FX data is available.
                rates = fx_data["close"].copy().sort_index()

                rates.index = (
                    rates.index + pd.Timedelta(hours=1)
                )

                aligned_rates = rates.reindex(
                    hourly.index,
                    method="ffill"
                )

                valid_fx = aligned_rates.dropna()

                if valid_fx.empty:
                    print("No aligned FX data.")
                    continue

                first_fx = hourly.index.get_loc(
                    valid_fx.index[0]
                )

                start_index = max(
                    start_index,
                    first_fx + 55
                )

                if start_index >= len(hourly):
                    print("No valid evaluation window.")
                    continue

                evaluation_start = hourly.index[
                    start_index
                ]

                print(
                    f"Evaluation start: {evaluation_start}"
                )

                print(
                    f"Evaluation end: {hourly.index[-1]}"
                )

                # Benchmark 1: fully invested.
                benchmark_full = calculate_benchmark(
                    hourly,
                    fx_data,
                    evaluation_start,
                    allocation=1.0
                )

                # Benchmark 2: 20% invested,
                # with remaining capital held in cash.
                benchmark_matched = calculate_benchmark(
                    hourly,
                    fx_data,
                    evaluation_start,
                    allocation=MAX_ALLOCATION
                )

                asset_results = []

                for strategy in STRATEGIES:

                    engine = BacktestEngine(
                        initial_capital=INITIAL_CAPITAL,
                        risk_per_trade=RISK_PER_TRADE,
                        max_allocation=MAX_ALLOCATION,
                        fee_rate=FEE_RATE,
                        slippage=SLIPPAGE
                    )

                    # Preserve all historical observations.
                    results = engine.run(
                        data=hourly,
                        asset_type=asset_type,
                        strategy=strategy,
                        daily_data=daily,
                        fx_data=fx_data,
                        evaluation_start=evaluation_start
                    )

                    metrics = calculate_metrics(
                        results,
                        trading_days=trading_days
                    )

                    metrics["ticker"] = ticker
                    metrics["category"] = category
                    metrics["strategy"] = strategy

                    metrics["evaluation_start"] = (
                        evaluation_start
                    )

                    metrics["evaluation_end"] = (
                        hourly.index[-1]
                    )

                    metrics["benchmark_full_pct"] = (
                        benchmark_full
                    )

                    metrics["benchmark_matched_pct"] = (
                        benchmark_matched
                    )

                    metrics["cash_benchmark_pct"] = 0.0

                    metrics["excess_return_pct"] = round(
                        metrics["total_return_pct"] -
                        benchmark_matched,
                        2
                    )

                    asset_results.append(metrics)

                    results["trades"].to_csv(
                        f"{folder}/{ticker}_{strategy}_trades.csv",
                        index=False
                    )

                    results["equity_curve"].to_csv(
                        f"{folder}/{ticker}_{strategy}_equity.csv",
                        index=False
                    )

                    print(
                        f"{strategy.upper()} | "
                        f"Return: {metrics['total_return_pct']}% | "
                        f"Trades: {metrics['total_trades']} | "
                        f"Win rate: {metrics['win_rate_pct']}%"
                    )

                # Only include completed strategy pairs.
                summary.extend(asset_results)

                print(
                    f"BUY AND HOLD 100%: {benchmark_full}%"
                )

                print(
                    f"BUY AND HOLD 20%: {benchmark_matched}%"
                )

                print("CASH BENCHMARK: 0.0%")

            except Exception as error:

                print(f"[ERROR] {ticker}: {error}")

    if not summary:
        print("No comparison results available.")
        return

    report = pd.DataFrame(summary)

    report.to_csv(
        f"{folder}/summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("              STRATEGY RESULTS")
    print("=" * 70)

    columns = [
        "ticker",
        "strategy",
        "total_return_pct",
        "benchmark_full_pct",
        "benchmark_matched_pct",
        "total_trades",
        "win_rate_pct",
        "max_drawdown_pct",
        "sharpe_ratio"
    ]

    print(report[columns].to_string(index=False))

    aggregate = report.groupby("strategy").agg(
        average_return=("total_return_pct", "mean"),
        total_trades=("total_trades", "sum"),
        average_drawdown=("max_drawdown_pct", "mean"),
        average_excess_return=("excess_return_pct", "mean"),
        average_benchmark_20=("benchmark_matched_pct", "mean"),
        average_benchmark_100=("benchmark_full_pct", "mean")
    )

    print("\n" + "=" * 70)
    print("             STRATEGY SUMMARY")
    print("=" * 70)

    print(aggregate.round(2).to_string())

    aggregate.to_csv(
        f"{folder}/strategy_summary.csv"
    )

    print(f"\nReports saved to: {folder}")
    print("No real trades executed.")


if __name__ == "__main__":
    run_comparison()
