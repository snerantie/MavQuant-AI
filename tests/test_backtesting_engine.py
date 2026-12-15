import pytest
import pandas as pd

from app.backtesting.engine import BacktestEngine


ENTRY_TIME = pd.Timestamp(
    "2026-01-01 10:00:00", tz="UTC"
)

EXIT_TIME = ENTRY_TIME + pd.Timedelta(hours=1)


def create_engine(
    fee_rate=0.0,
    slippage=0.0,
    annual_borrow_rate=0.0
):

    return BacktestEngine(
        initial_capital=10000,
        risk_per_trade=0.01,
        max_allocation=0.20,
        fee_rate=fee_rate,
        slippage=slippage,
        annual_borrow_rate=annual_borrow_rate
    )


def test_long_profit():

    engine = create_engine()

    engine.open_position(
        price=100,
        atr=2,
        timestamp=ENTRY_TIME,
        side="LONG"
    )

    engine.close_position(
        price=110,
        timestamp=EXIT_TIME,
        reason="TEST"
    )

    assert engine.cash == pytest.approx(10200)
    assert engine.trades[0]["profit"] == pytest.approx(200)
    assert engine.position is None


def test_long_loss():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="LONG"
    )

    engine.close_position(
        95, EXIT_TIME, "TEST"
    )

    assert engine.cash == pytest.approx(9900)
    assert engine.trades[0]["profit"] == pytest.approx(-100)


def test_short_profit():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    engine.close_position(
        90, EXIT_TIME, "TEST"
    )

    assert engine.cash == pytest.approx(10200)
    assert engine.trades[0]["profit"] == pytest.approx(200)
    assert engine.position is None


def test_short_loss():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    engine.close_position(
        105, EXIT_TIME, "TEST"
    )

    assert engine.cash == pytest.approx(9900)
    assert engine.trades[0]["profit"] == pytest.approx(-100)


def test_short_collateral():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    assert engine.cash == pytest.approx(8000)

    assert engine.position["collateral"] == pytest.approx(
        2000
    )

    assert engine.calculate_equity(
        100, ENTRY_TIME
    ) == pytest.approx(10000)


def test_short_unrealised_profit():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    equity = engine.calculate_equity(
        90, EXIT_TIME
    )

    assert equity == pytest.approx(10200)


def test_short_stop_loss():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    engine.manage_position(
        open_price=101,
        high_price=105,
        low_price=99,
        timestamp=EXIT_TIME
    )

    assert engine.position is None
    assert engine.cash == pytest.approx(9920)
    assert engine.trades[0]["exit_reason"] == "STOP_LOSS"


def test_short_take_profit():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    engine.manage_position(
        open_price=99,
        high_price=101,
        low_price=91,
        timestamp=EXIT_TIME
    )

    assert engine.position is None
    assert engine.cash == pytest.approx(10160)
    assert engine.trades[0]["exit_reason"] == "TAKE_PROFIT"


def test_short_gap_loss():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    engine.manage_position(
        open_price=110,
        high_price=112,
        low_price=108,
        timestamp=EXIT_TIME
    )

    assert engine.cash == pytest.approx(9800)
    assert engine.trades[0]["exit_reason"] == "STOP_GAP"


def test_short_borrowing_cost():

    engine = create_engine(
        annual_borrow_rate=0.05
    )

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    exit_time = ENTRY_TIME + pd.Timedelta(days=30)

    expected_cost = 2000 * 0.05 * (30 / 365)

    engine.close_position(
        100, exit_time, "TEST"
    )

    assert engine.trades[0]["borrow_cost"] == pytest.approx(
        expected_cost
    )

    assert engine.cash == pytest.approx(
        10000 - expected_cost
    )


def test_transaction_fees():

    engine = create_engine(
        fee_rate=0.001
    )

    engine.open_position(
        100, 2, ENTRY_TIME, side="LONG"
    )

    quantity = engine.position["quantity"]

    expected_fees = quantity * 100 * 0.001 * 2

    engine.close_position(
        100, EXIT_TIME, "TEST"
    )

    assert engine.cash == pytest.approx(
        10000 - expected_fees
    )


def test_short_slippage():

    engine = create_engine(
        slippage=0.0005
    )

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    quantity = engine.position["quantity"]

    assert engine.position["entry_price"] == pytest.approx(
        99.95
    )

    engine.close_position(
        100, EXIT_TIME, "TEST"
    )

    assert engine.trades[0]["exit_price"] == pytest.approx(
        100.05
    )

    assert engine.cash == pytest.approx(
        10000 - quantity * 0.10
    )


def test_ambiguous_candle():

    engine = create_engine()

    engine.open_position(
        100, 2, ENTRY_TIME, side="SHORT"
    )

    # Both stop-loss and take-profit are touched.
    # Assume the stop-loss occurred first.

    engine.manage_position(
        open_price=100,
        high_price=105,
        low_price=90,
        timestamp=EXIT_TIME
    )

    assert engine.cash == pytest.approx(9920)
    assert engine.trades[0]["exit_reason"] == "STOP_LOSS"


def test_invalid_atr():

    engine = create_engine()

    engine.open_position(
        100, 0, ENTRY_TIME, side="SHORT"
    )

    assert engine.position is None
    assert engine.cash == pytest.approx(10000)