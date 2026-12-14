import pandas as pd
import numpy as np


def calculate_metrics(results, trading_days=252):

    initial_capital = results["initial_capital"]
    final_capital = results["final_capital"]

    trades = results["trades"]
    equity = results["equity_curve"].copy()

    # 1. Total profit and return
    net_profit = final_capital - initial_capital

    total_return = (
        net_profit / initial_capital
    ) * 100

    # 2. Trade statistics
    total_trades = len(trades)

    winning_trades = 0
    losing_trades = 0
    win_rate = 0.0
    profit_factor = None
    average_profit = 0.0

    if total_trades > 0:

        winners = trades[trades["profit"] > 0]
        losers = trades[trades["profit"] < 0]

        winning_trades = len(winners)
        losing_trades = len(losers)

        win_rate = (
            winning_trades / total_trades
        ) * 100

        gross_profit = winners["profit"].sum()
        gross_loss = abs(losers["profit"].sum())

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss

        average_profit = trades["profit"].mean()

    # 3. Maximum drawdown
    equity_values = pd.concat([
        pd.Series([initial_capital]),
        equity["equity"]
    ], ignore_index=True)

    running_peak = equity_values.cummax()

    drawdown = (
        equity_values / running_peak - 1
    ) * 100

    max_drawdown = abs(drawdown.min())

    # 4. Daily portfolio returns
    equity["timestamp"] = pd.to_datetime(
        equity["timestamp"], utc=True
    )

    daily_equity = (
        equity.set_index("timestamp")["equity"]
        .resample("1D")
        .last()
        .dropna()
    )

    daily_returns = daily_equity.pct_change().dropna()

    # 5. Annualised volatility and Sharpe ratio
    volatility = None
    sharpe_ratio = None

    if len(daily_returns) > 1:

        daily_std = daily_returns.std()

        volatility = (
            daily_std * np.sqrt(trading_days) * 100
        )

        if daily_std > 0:

            sharpe_ratio = (
                daily_returns.mean() / daily_std
            ) * np.sqrt(trading_days)

    # 6. Final performance report
    return {
        "initial_capital": round(initial_capital, 2),
        "final_capital": round(final_capital, 2),
        "net_profit": round(net_profit, 2),
        "total_return_pct": round(total_return, 2),
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": (
            round(profit_factor, 2)
            if profit_factor is not None else None
        ),
        "average_profit_per_trade": round(
            average_profit, 2
        ),
        "max_drawdown_pct": round(max_drawdown, 2),
        "annualised_volatility_pct": (
            round(volatility, 2)
            if volatility is not None else None
        ),
        "sharpe_ratio": (
            round(sharpe_ratio, 2)
            if sharpe_ratio is not None else None
        )
    }