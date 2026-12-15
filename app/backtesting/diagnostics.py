from pathlib import Path

import pandas as pd


def analyse_trades(trades):

    profits = trades["profit"]

    winners = profits[profits > 0]
    losers = profits[profits < 0]

    gross_profit = winners.sum()
    gross_loss = abs(losers.sum())

    average_win = (
        winners.mean() if len(winners) else 0
    )

    average_loss = (
        abs(losers.mean()) if len(losers) else 0
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else None
    )

    reward_risk = (
        average_win / average_loss
        if average_loss > 0
        else None
    )

    return {
        "total_trades": len(trades),
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "breakeven_trades": int((profits == 0).sum()),
        "win_rate_pct": len(winners) / len(trades) * 100,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_profit": profits.sum(),
        "average_win": average_win,
        "average_loss": average_loss,
        "profit_factor": profit_factor,
        "reward_risk_ratio": reward_risk,
        "expectancy_zar": profits.mean(),
        "entry_fees": trades["entry_fee"].sum(),
        "exit_fees": trades["exit_fee"].sum(),
        "borrow_costs": trades["borrow_cost"].sum()
    }


def run_diagnostics():

    folders = list(
        Path("reports").glob("comparison_[vV]04_*")
    )

    if not folders:

        print("No v0.4 comparison reports found.")
        return

    folder = max(
        folders,
        key=lambda path: path.name.lower()
    )

    print("\n" + "=" * 70)
    print("       MAVQUANT AI - TRADE DIAGNOSTICS")
    print("=" * 70)

    print(f"Source: {folder}")

    strategies = [
        "original",
        "adaptive",
        "bearish"
    ]

    summary = []

    for strategy in strategies:

        frames = []

        for file in folder.glob(
            f"*_{strategy}_trades.csv"
        ):

            try:

                trades = pd.read_csv(file)

            except pd.errors.EmptyDataError:

                continue

            if trades.empty:
                continue

            ticker = file.name.replace(
                f"_{strategy}_trades.csv", ""
            )

            trades["ticker"] = ticker

            frames.append(trades)

        if not frames:
            continue

        combined = pd.concat(
            frames,
            ignore_index=True
        )

        metrics = analyse_trades(combined)

        metrics["strategy"] = strategy

        summary.append(metrics)

        print("\n" + "-" * 70)
        print(strategy.upper())
        print("-" * 70)

        for key, value in metrics.items():

            if isinstance(value, str):
                continue

            if value is None:

                print(f"{key}: N/A")

            else:

                print(f"{key}: {value:,.2f}")

        asset_performance = (
            combined.groupby("ticker")
            .agg(
                trades=("profit", "count"),
                net_profit=("profit", "sum"),
                average_profit=("profit", "mean")
            )
            .sort_values(
                "net_profit",
                ascending=False
            )
        )

        print("\nASSET CONTRIBUTION")
        print(
            asset_performance.round(2).to_string()
        )

        exit_performance = (
            combined.groupby("exit_reason")
            .agg(
                trades=("profit", "count"),
                net_profit=("profit", "sum"),
                average_profit=("profit", "mean")
            )
        )

        print("\nEXIT REASON ANALYSIS")
        print(
            exit_performance.round(2).to_string()
        )

        asset_performance.to_csv(
            folder / f"{strategy}_asset_diagnostics.csv"
        )

        exit_performance.to_csv(
            folder / f"{strategy}_exit_diagnostics.csv"
        )

        combined.to_csv(
            folder / f"{strategy}_combined_trades.csv",
            index=False
        )

    if summary:

        report = pd.DataFrame(summary)

        report.to_csv(
            folder / "trade_diagnostics.csv",
            index=False
        )

        print("\n" + "=" * 70)
        print("          DIAGNOSTICS SUMMARY")
        print("=" * 70)

        columns = [
            "strategy",
            "total_trades",
            "win_rate_pct",
            "net_profit",
            "profit_factor",
            "reward_risk_ratio",
            "expectancy_zar"
        ]

        print(
            report[columns]
            .round(2)
            .to_string(index=False)
        )

        print(f"\nDiagnostics saved to: {folder}")


if __name__ == "__main__":

    run_diagnostics()