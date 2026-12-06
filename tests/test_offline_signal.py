from pathlib import Path
from datetime import date

import pandas as pd

from quant_us.offline_signal import (
    audit_signal,
    build_signal_state,
    load_manual_portfolio,
    priced_manual_cleanup_symbols,
    qqq_ohlcv_from_prices,
    run_offline_signal,
    target_weight_frame,
    write_offline_signal_report,
)
from quant_us.signals import DEFAULT_EQUITY_MOMENTUM_SYMBOLS


def make_prices(qqq_values: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(qqq_values), freq="B")
    data = {symbol: [100.0 + index for index in range(len(dates))] for symbol in DEFAULT_EQUITY_MOMENTUM_SYMBOLS}
    data["QQQ"] = qqq_values
    return pd.DataFrame(data, index=dates)


def test_offline_signal_reduces_targets_when_qqq_below_200dma():
    prices = make_prices([300.0 - index * 0.5 for index in range(220)])

    signal = build_signal_state(prices, qqq_ohlcv_from_prices(prices), today=prices.index[-1].date())
    targets = target_weight_frame(list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS), signal)

    assert signal["risk_on"] is False
    assert signal["target_exposure"] <= 0.25
    assert targets["target_weight"].sum() <= 0.25
    assert targets["target_weight"].max() <= 0.025


def test_offline_signal_uses_full_exposure_when_qqq_above_200dma():
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])

    signal = build_signal_state(prices, qqq_ohlcv_from_prices(prices), today=prices.index[-1].date())
    targets = target_weight_frame(list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS), signal)

    assert signal["risk_on"] is True
    assert 0.0 < signal["target_exposure"] <= 0.8
    assert 0.0 < targets["target_weight"].sum() <= 0.8
    assert targets["target_weight"].max() <= 0.08


def test_run_offline_signal_writes_report_targets_rebalance_and_audit(tmp_path):
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])

    result = run_offline_signal(output_dir=tmp_path, price_data=prices, cash=100000, today=prices.index[-1].date())

    assert result.report_path.exists()
    assert result.target_weights_path.exists()
    assert result.rebalance_path.exists()
    assert result.audit_path.exists()
    assert result.dry_run_ledger_path.exists()
    assert result.operational_risk_path.exists()
    assert all(result.audit.values())
    assert result.operational_risk["passed"].all()
    assert set(result.rebalance["side"]) == {"BUY"}
    assert set(result.dry_run_ledger["human_decision"]) == {"PENDING"}
    assert set(result.dry_run_ledger["order_routed"]) == {False}
    assert set(result.dry_run_ledger["execution_authorized"]) == {False}
    text = result.report_path.read_text(encoding="utf-8")
    assert "No broker integration" in text
    assert "No automatic order execution" in text


def test_write_offline_signal_report_includes_manual_review_safety(tmp_path):
    signal = {
        "date": "2026-05-29",
        "risk_indicator_close": 500.0,
        "risk_indicator_ma": 450.0,
        "risk_indicator_ma_window": 200,
        "macd": 1.0,
        "macd_signal": 0.5,
        "rsi_14": 60.0,
        "boll_mid": 475.0,
        "boll_upper": 525.0,
        "boll_lower": 425.0,
        "atr_pct_14": 0.02,
        "volume_profile_price_60": 480.0,
        "risk_on": True,
        "raw_indicator_exposure": 0.8,
        "target_exposure": 0.8,
        "max_risk_on_exposure": 0.8,
        "indicator_score": 6,
        "month_start_equity": 100000.0,
        "month_start_equity_source": "manual_input",
        "current_equity": 100000.0,
        "month_to_date_return": 0.0,
        "monthly_loss_floor": -0.03,
        "monthly_stop_active": False,
        "missing_position_prices": [],
        "latest_market_date": "2026-05-29",
        "today": "2026-05-29",
        "data_age_calendar_days": 0,
        "max_data_age_calendar_days": 5,
        "market_data_fresh_enough": True,
    }
    targets = pd.DataFrame(
        [
            {"date": "2026-05-29", "strategy": "tech10_monthly_loss_constrained", "symbol": "AAPL", "target_weight": 0.08},
        ]
    )
    rebalance = pd.DataFrame(
        [
            {"symbol": "AAPL", "side": "BUY", "estimated_quantity": 10, "current_weight": 0.0, "target_weight": 0.1, "delta_value": 1000.0},
        ]
    )

    path = write_offline_signal_report(tmp_path / "signal.md", signal, targets, rebalance, {"order_routing_absent": True}, 100000)

    text = Path(path).read_text(encoding="utf-8")
    assert "offline signal and audit artifact only" in text
    assert "Manual review is required" in text


def test_audit_requires_available_risk_indicator_average():
    prices = make_prices([100.0 + index for index in range(20)])
    signal = build_signal_state(prices, qqq_ohlcv_from_prices(prices), today=prices.index[-1].date())
    targets = target_weight_frame(list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS), signal)

    audit = audit_signal(prices, list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS), signal, targets)

    assert audit["risk_indicator_ma_available"] is False


def test_load_manual_portfolio_reads_cash_and_month_start_equity(tmp_path):
    path = tmp_path / "positions.csv"
    path.write_text(
        "symbol,quantity,cash,month_start_equity\nAAPL,3,90000,95000\nMSFT,2,,\n",
        encoding="utf-8",
    )

    portfolio = load_manual_portfolio(path, list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS))

    assert portfolio.positions["AAPL"] == 3
    assert portfolio.positions["MSFT"] == 2
    assert portfolio.all_positions["AAPL"] == 3
    assert portfolio.cash == 90000
    assert portfolio.month_start_equity == 95000


def test_offline_signal_triggers_monthly_stop_from_manual_equity(tmp_path):
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])
    positions_path = tmp_path / "positions.csv"
    positions_path.write_text("symbol,quantity,cash,month_start_equity\nAAPL,0,97000,100000\n", encoding="utf-8")

    result = run_offline_signal(
        output_dir=tmp_path,
        positions_path=positions_path,
        price_data=prices,
        today=prices.index[-1].date(),
    )

    assert result.signal["monthly_stop_active"] is True
    assert result.target_weights["target_weight"].sum() == 0.0
    assert result.audit["monthly_stop_consistent"] is True


def test_offline_signal_flags_unpriced_non_strategy_positions(tmp_path):
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])
    positions_path = tmp_path / "positions.csv"
    positions_path.write_text("symbol,quantity,cash,month_start_equity\nNASA,10,100000,100000\nAAPL,1,,\n", encoding="utf-8")

    result = run_offline_signal(
        output_dir=tmp_path,
        positions_path=positions_path,
        price_data=prices,
        today=prices.index[-1].date(),
    )

    assert "NASA" in result.signal["missing_position_prices"]
    assert result.audit["all_nonzero_positions_priced"] is False
    assert "NASA" in set(result.position_snapshot["symbol"])


def test_offline_signal_keeps_priced_manual_positions_out_of_strategy_targets(tmp_path):
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])
    prices["ARM"] = [50.0 + index * 0.2 for index in range(220)]
    positions_path = tmp_path / "positions.csv"
    positions_path.write_text("symbol,quantity,cash,month_start_equity\nARM,10,100000,100000\n", encoding="utf-8")

    result = run_offline_signal(
        output_dir=tmp_path,
        positions_path=positions_path,
        price_data=prices,
        today=prices.index[-1].date(),
    )

    assert "ARM" not in set(result.target_weights["symbol"])
    cleanup = result.rebalance[result.rebalance["symbol"] == "ARM"].iloc[0]
    assert cleanup["side"] == "REVIEW_SELL"
    assert bool(cleanup["review_only"]) is True
    assert cleanup["reason"] == "manual_position_not_in_strategy_universe"
    assert bool(result.position_snapshot.set_index("symbol").loc["ARM", "in_strategy_universe"]) is False
    assert result.audit["all_required_symbols_present"] is True


def test_priced_manual_cleanup_symbols_skips_unpriced_manual_positions():
    prices = make_prices([100.0 + index * 0.5 for index in range(220)])
    all_positions = pd.Series({"ARM": 10.0})

    symbols = priced_manual_cleanup_symbols(list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS), all_positions, prices, prices.index[-1])

    assert "ARM" not in symbols
