import pandas as pd
import numpy as np

from app.analysis.indicators import calculate_indicators
from app.analysis.screener import score_asset
from app.analysis.multi_timeframe import analyse_multi_timeframe
from app.analysis.adaptive_strategy import evaluate_adaptive_strategy
from app.analysis.bearish_strategy import evaluate_bearish_strategy


class BacktestEngine:

    def __init__(
        self,
        initial_capital=10000,
        risk_per_trade=0.01,
        max_allocation=0.20,
        fee_rate=0.001,
        slippage=0.0005,
        annual_borrow_rate=0.05
    ):

        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_allocation = max_allocation
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.annual_borrow_rate = annual_borrow_rate

        self.position = None
        self.trades = []
        self.equity_curve = []

    def open_position(
        self,
        price,
        atr,
        timestamp,
        side="LONG"
    ):

        if self.position is not None:
            return

        if side not in ["LONG", "SHORT"]:
            raise ValueError("Invalid position side")

        if (
            not np.isfinite(price)
            or not np.isfinite(atr)
            or price <= 0
            or atr <= 0
            or self.cash <= 0
        ):
            return

        if side == "LONG":

            entry_price = price * (1 + self.slippage)

            stop_loss = entry_price - 2 * atr
            take_profit = entry_price + 4 * atr

        else:

            entry_price = price * (1 - self.slippage)

            stop_loss = entry_price + 2 * atr
            take_profit = entry_price - 4 * atr

        if stop_loss <= 0 or take_profit <= 0:
            return

        risk_amount = self.cash * self.risk_per_trade

        risk_per_unit = abs(
            entry_price - stop_loss
        )

        risk_quantity = risk_amount / risk_per_unit

        max_quantity = (
            self.cash * self.max_allocation
        ) / (
            entry_price * (1 + self.fee_rate)
        )

        quantity = min(
            risk_quantity,
            max_quantity
        )

        if quantity <= 0:
            return

        notional = quantity * entry_price

        entry_fee = notional * self.fee_rate

        # Long: purchase cost.
        # Short: reserve equivalent cash collateral.

        collateral = notional

        if collateral + entry_fee > self.cash:
            return

        self.cash -= collateral + entry_fee

        self.position = {
            "side": side,
            "entry_time": timestamp,
            "entry_price": entry_price,
            "quantity": quantity,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "entry_fee": entry_fee,
            "collateral": collateral
        }

    def calculate_borrow_cost(self, timestamp):

        if self.position is None:
            return 0.0

        if self.position["side"] != "SHORT":
            return 0.0

        elapsed = (
            timestamp - self.position["entry_time"]
        ).total_seconds()

        years = max(
            0.0,
            elapsed / (365 * 24 * 60 * 60)
        )

        return (
            self.position["collateral"]
            * self.annual_borrow_rate
            * years
        )

    def close_position(
        self,
        price,
        timestamp,
        reason
    ):

        if self.position is None:
            return

        position = self.position

        side = position["side"]
        quantity = position["quantity"]

        if side == "LONG":

            exit_price = price * (1 - self.slippage)

            gross_profit = (
                exit_price - position["entry_price"]
            ) * quantity

        else:

            exit_price = price * (1 + self.slippage)

            gross_profit = (
                position["entry_price"] - exit_price
            ) * quantity

        exit_fee = (
            exit_price * quantity * self.fee_rate
        )

        borrow_cost = self.calculate_borrow_cost(
            timestamp
        )

        profit = (
            gross_profit
            - position["entry_fee"]
            - exit_fee
            - borrow_cost
        )

        self.cash += (
            position["collateral"]
            + gross_profit
            - exit_fee
            - borrow_cost
        )

        self.trades.append({
            "side": side,
            "entry_time": position["entry_time"],
            "exit_time": timestamp,
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "quantity": quantity,
            "gross_profit": gross_profit,
            "entry_fee": position["entry_fee"],
            "exit_fee": exit_fee,
            "borrow_cost": borrow_cost,
            "profit": profit,
            "return_pct": (
                profit / (
                    position["collateral"]
                    + position["entry_fee"]
                )
            ) * 100,
            "exit_reason": reason
        })

        self.position = None

    def manage_position(
        self,
        open_price,
        high_price,
        low_price,
        timestamp
    ):

        if self.position is None:
            return

        stop = self.position["stop_loss"]
        target = self.position["take_profit"]
        side = self.position["side"]

        if side == "LONG":

            if open_price <= stop:

                self.close_position(
                    open_price, timestamp, "STOP_GAP"
                )

            elif open_price >= target:

                self.close_position(
                    open_price, timestamp, "TARGET_GAP"
                )

            elif low_price <= stop:

                self.close_position(
                    stop, timestamp, "STOP_LOSS"
                )

            elif high_price >= target:

                self.close_position(
                    target, timestamp, "TAKE_PROFIT"
                )

        else:

            if open_price >= stop:

                self.close_position(
                    open_price, timestamp, "STOP_GAP"
                )

            elif open_price <= target:

                self.close_position(
                    open_price, timestamp, "TARGET_GAP"
                )

            elif high_price >= stop:

                self.close_position(
                    stop, timestamp, "STOP_LOSS"
                )

            elif low_price <= target:

                self.close_position(
                    target, timestamp, "TAKE_PROFIT"
                )

    def calculate_equity(
        self,
        price,
        timestamp
    ):

        equity = self.cash

        if self.position is not None:

            position = self.position

            direction = (
                1 if position["side"] == "LONG" else -1
            )

            unrealised_profit = (
                price - position["entry_price"]
            ) * position["quantity"] * direction

            equity += (
                position["collateral"]
                + unrealised_profit
                - self.calculate_borrow_cost(timestamp)
            )

        return equity

    def run(
        self,
        data,
        asset_type="stock",
        strategy="original",
        daily_data=None,
        fx_data=None,
        evaluation_start=None
    ):

        # Reset state for each independent simulation.
        self.cash = self.initial_capital
        self.position = None
        self.trades = []
        self.equity_curve = []

        if len(data) < 56:
            raise ValueError("Insufficient historical data")

        if strategy in ["adaptive", "bearish"]:

            if daily_data is None:
                raise ValueError("Daily data required")

            df = analyse_multi_timeframe(
                data, daily_data
            )

        elif strategy == "original":

            df = calculate_indicators(data)

        else:

            raise ValueError("Unknown strategy")

        if df.empty:
            raise ValueError("No analysed data")

        if fx_data is not None:

            rates = fx_data["close"].copy().sort_index()

            rates.index = (
                rates.index + pd.Timedelta(hours=1)
            )

            df["fx_rate"] = rates.reindex(
                df.index,
                method="ffill"
            )

        else:

            df["fx_rate"] = 1.0

        df = df.dropna(subset=["fx_rate"])

        df = df[
            np.isfinite(df["fx_rate"])
            & (df["fx_rate"] > 0)
        ]

        if len(df) < 56:
            raise ValueError("Insufficient aligned data")

        start_index = 55

        if evaluation_start is not None:

            start_index = max(
                55,
                int(
                    df.index.searchsorted(
                        evaluation_start
                    )
                )
            )

        if start_index >= len(df):
            raise ValueError("No evaluation data")

        for i in range(start_index, len(df)):

            current = df.iloc[i]
            previous = df.iloc[i - 1]

            timestamp = df.index[i]
            historical_data = df.iloc[:i]

            fx = float(current["fx_rate"])

            open_price = float(current["open"]) * fx
            high_price = float(current["high"]) * fx
            low_price = float(current["low"]) * fx
            close_price = float(current["close"]) * fx

            if self.position is None:

                if strategy == "adaptive":

                    result = evaluate_adaptive_strategy(
                        historical_data,
                        asset_type
                    )

                elif strategy == "bearish":

                    result = evaluate_bearish_strategy(
                        historical_data,
                        asset_type
                    )

                else:

                    result = score_asset(
                        historical_data,
                        asset_type
                    )

                signal = result.get("signal")

                if signal in [
                    "BUY_CANDIDATE",
                    "SHORT_CANDIDATE"
                ]:

                    side = (
                        "LONG"
                        if signal == "BUY_CANDIDATE"
                        else "SHORT"
                    )

                    atr_zar = (
                        float(previous["atr"]) * fx
                    )

                    self.open_position(
                        price=open_price,
                        atr=atr_zar,
                        timestamp=timestamp,
                        side=side
                    )

            self.manage_position(
                open_price,
                high_price,
                low_price,
                timestamp
            )

            self.equity_curve.append({
                "timestamp": timestamp,
                "equity": self.calculate_equity(
                    close_price,
                    timestamp
                )
            })

        if self.position is not None:

            final_price = (
                float(df.iloc[-1]["close"])
                * float(df.iloc[-1]["fx_rate"])
            )

            self.close_position(
                final_price,
                df.index[-1],
                "END_OF_TEST"
            )

            self.equity_curve[-1]["equity"] = self.cash

        return {
            "strategy": strategy,
            "initial_capital": self.initial_capital,
            "final_capital": self.cash,
            "trades": pd.DataFrame(self.trades),
            "equity_curve": pd.DataFrame(
                self.equity_curve
            )
        }