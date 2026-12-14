import pandas as pd

from app.analysis.indicators import calculate_indicators
from app.analysis.screener import score_asset


class BacktestEngine:

    def __init__(
        self,
        initial_capital=10000,
        risk_per_trade=0.01,
        max_allocation=0.20,
        fee_rate=0.001,
        slippage=0.0005
    ):

        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_allocation = max_allocation
        self.fee_rate = fee_rate
        self.slippage = slippage

        self.position = None
        self.trades = []
        self.equity_curve = []

    def open_position(self, price, atr, timestamp):

        entry_price = price * (1 + self.slippage)

        stop_loss = entry_price - (2 * atr)
        take_profit = entry_price + (4 * atr)

        if stop_loss <= 0 or atr <= 0:
            return

        risk_amount = self.cash * self.risk_per_trade
        risk_per_unit = entry_price - stop_loss

        risk_quantity = risk_amount / risk_per_unit

        max_quantity = (
            self.cash * self.max_allocation
        ) / (entry_price * (1 + self.fee_rate))

        quantity = min(risk_quantity, max_quantity)

        if quantity <= 0:
            return

        cost = quantity * entry_price
        fee = cost * self.fee_rate

        if cost + fee > self.cash:
            return

        self.cash -= cost + fee

        self.position = {
            "entry_time": timestamp,
            "entry_price": entry_price,
            "quantity": quantity,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "entry_fee": fee
        }

    def close_position(self, price, timestamp, reason):

        if self.position is None:
            return

        position = self.position

        exit_price = price * (1 - self.slippage)

        proceeds = exit_price * position["quantity"]
        exit_fee = proceeds * self.fee_rate

        entry_cost = (
            position["entry_price"] *
            position["quantity"]
        )

        profit = (
            proceeds
            - entry_cost
            - position["entry_fee"]
            - exit_fee
        )

        self.cash += proceeds - exit_fee

        self.trades.append({
            "entry_time": position["entry_time"],
            "exit_time": timestamp,
            "entry_price": position["entry_price"],
            "exit_price": exit_price,
            "quantity": position["quantity"],
            "profit": profit,
            "return_pct": (
                profit /
                (entry_cost + position["entry_fee"])
            ) * 100,
            "exit_reason": reason
        })

        self.position = None

    def run(self, data, asset_type="stock"):

        if len(data) < 56:
            raise ValueError("Insufficient historical data")

        df = calculate_indicators(data)

        for i in range(55, len(df)):

            current = df.iloc[i]
            previous = df.iloc[i - 1]
            timestamp = df.index[i]

            # Use only information available
            # before the current candle opens.
            historical_data = df.iloc[:i]

            if self.position is None:

                result = score_asset(
                    historical_data,
                    asset_type
                )

                if result.get("signal") == "BUY_CANDIDATE":

                    self.open_position(
                        price=float(current["open"]),
                        atr=float(previous["atr"]),
                        timestamp=timestamp
                    )

            # Check exit conditions.
            if self.position is not None:

                stop = self.position["stop_loss"]
                target = self.position["take_profit"]

                if current["open"] <= stop:

                    self.close_position(
                        float(current["open"]),
                        timestamp,
                        "STOP_GAP"
                    )

                elif current["open"] >= target:

                    self.close_position(
                        float(current["open"]),
                        timestamp,
                        "TARGET_GAP"
                    )

                elif current["low"] <= stop:

                    self.close_position(
                        stop,
                        timestamp,
                        "STOP_LOSS"
                    )

                elif current["high"] >= target:

                    self.close_position(
                        target,
                        timestamp,
                        "TAKE_PROFIT"
                    )

            equity = self.cash

            if self.position is not None:

                equity += (
                    self.position["quantity"] *
                    float(current["close"])
                )

            self.equity_curve.append({
                "timestamp": timestamp,
                "equity": equity
            })

        # Close any remaining position
        # at the end of the simulation.
        if self.position is not None:

            self.close_position(
                float(df.iloc[-1]["close"]),
                df.index[-1],
                "END_OF_TEST"
            )

            self.equity_curve[-1]["equity"] = self.cash

        return {
            "initial_capital": self.initial_capital,
            "final_capital": self.cash,
            "trades": pd.DataFrame(self.trades),
            "equity_curve": pd.DataFrame(self.equity_curve)
        }