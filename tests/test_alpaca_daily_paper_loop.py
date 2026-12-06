from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from alpaca_daily_paper_loop import offline_signal_gate_reasons, run_daily_paper_loop
from quant_us import offline_signal as offline_signal_module


@pytest.fixture(autouse=True)
def synthetic_prices(monkeypatch):
    dates = pd.bdate_range(end="2026-06-01", periods=260)
    close = pd.Series([100 + day * 0.25 for day in range(len(dates))], index=dates)
    prices = pd.DataFrame({symbol: close for symbol in [*offline_signal_module.DEFAULT_EQUITY_MOMENTUM_SYMBOLS, "QQQ"]})
    ohlcv = offline_signal_module.qqq_ohlcv_from_prices(prices)
    monkeypatch.setattr(offline_signal_module, "load_price_matrix", lambda *args, **kwargs: prices)
    monkeypatch.setattr(offline_signal_module, "load_yfinance_ohlcv", lambda *args, **kwargs: ohlcv)


class FakeDailyTransport:
    def __init__(self, open_orders=None, market_open=True, next_open="2026-06-02T09:30:00-04:00"):
        self.open_orders = open_orders or []
        self.market_open = market_open
        self.next_open = next_open
        self.posts = []

    def get_json(self, url, headers):
        if url.endswith("/v2/account"):
            return {"id": "acct", "status": "ACTIVE", "cash": "100000", "portfolio_value": "100000", "buying_power": "200000", "equity": "100000"}
        if url.endswith("/v2/positions"):
            return []
        if "/v2/orders?status=open" in url:
            return self.open_orders
        if url.endswith("/v2/clock"):
            return {"is_open": self.market_open, "next_open": self.next_open, "next_close": "close"}
        raise AssertionError(url)

    def post_json(self, url, headers, payload):
        self.posts.append(payload)
        return {"id": f"order-{len(self.posts)}", "status": "accepted", "submitted_at": "now"}


def write_policy(path):
    path.write_text(
        "safety:\n"
        "  allow_paper_account_read: true\n"
        "  allow_paper_trading: true\n"
        "  allow_order_execution: true\n"
        "  allow_live_trading: false\n"
        "scope:\n"
        "  auto_approve_strategy_target_orders: true\n",
        encoding="utf-8",
    )


def write_positions(path):
    path.write_text(
        "symbol,quantity,cash,month_start_equity\n"
        "AAPL,0,100000,100000\nMSFT,0,,\nNVDA,0,,\nAMD,0,,\nMU,0,,\nINTC,0,,\nQCOM,0,,\nTSLA,0,,\nMETA,0,,\nGOOGL,0,,\n",
        encoding="utf-8",
    )


def test_daily_loop_blocks_when_open_orders_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    positions = tmp_path / "positions.csv"
    write_policy(policy)
    write_positions(positions)

    result = run_daily_paper_loop(policy, tmp_path, positions, date(2026, 6, 1), FakeDailyTransport(open_orders=[{"id": "open-1", "symbol": "AAPL"}]))

    assert result["submitted_orders"] == 0
    assert "existing open Alpaca Paper orders block new submissions" in result["gate_reasons"]


def test_daily_loop_submits_with_fake_transport_when_all_gates_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    positions = tmp_path / "positions.csv"
    write_policy(policy)
    write_positions(positions)
    transport = FakeDailyTransport()
    result = run_daily_paper_loop(policy, tmp_path, positions, date(2026, 6, 1), transport)

    assert result["gate_reasons"] == []
    assert result["submitted_orders"] == 10
    assert len(transport.posts) == 10
    assert all(payload["client_order_id"].startswith("qus-20260601-") for payload in transport.posts)


def test_daily_loop_skips_when_same_day_report_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    positions = tmp_path / "positions.csv"
    write_policy(policy)
    write_positions(positions)
    report = tmp_path / "alpaca_daily_paper_loop_2026-06-01.md"
    report.write_text("# existing run\n", encoding="utf-8")
    transport = FakeDailyTransport()

    result = run_daily_paper_loop(policy, tmp_path, positions, date(2026, 6, 1), transport)

    assert result["submitted_orders"] == 0
    assert "daily loop already completed for 2026-06-01" in result["gate_reasons"][0]
    assert transport.posts == []


def test_daily_loop_skips_when_same_day_lock_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    positions = tmp_path / "positions.csv"
    write_policy(policy)
    write_positions(positions)
    lock = tmp_path / "alpaca_daily_paper_loop_2026-06-01.lock"
    lock.write_text("pid=other\n", encoding="utf-8")
    transport = FakeDailyTransport()

    result = run_daily_paper_loop(policy, tmp_path, positions, date(2026, 6, 1), transport)

    assert result["submitted_orders"] == 0
    assert result["gate_reasons"] == ["daily loop already in progress for 2026-06-01"]
    assert transport.posts == []


def test_preopen_check_does_not_consume_same_day_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    positions = tmp_path / "positions.csv"
    write_policy(policy)
    write_positions(positions)

    preopen_transport = FakeDailyTransport(
        market_open=False,
        next_open="2026-06-01T09:30:00-04:00",
    )
    preopen_result = run_daily_paper_loop(
        policy,
        tmp_path,
        positions,
        date(2026, 6, 1),
        preopen_transport,
    )

    assert preopen_result["submitted_orders"] == 0
    assert "retry at market open" in preopen_result["gate_reasons"][0]
    assert preopen_result["report_path"].name == "alpaca_daily_preopen_2026-06-01.md"
    assert not (tmp_path / "alpaca_daily_paper_loop_2026-06-01.md").exists()

    open_transport = FakeDailyTransport(market_open=True)
    open_result = run_daily_paper_loop(
        policy,
        tmp_path,
        positions,
        date(2026, 6, 1),
        open_transport,
    )

    assert not any("daily loop already completed" in reason for reason in open_result["gate_reasons"])
    assert (tmp_path / "alpaca_daily_paper_loop_2026-06-01.md").exists()


def test_offline_signal_gate_reasons_blocks_failed_audit_and_p0_risk():
    signal_result = SimpleNamespace(
        audit={"market_data_fresh_enough": False, "target_total_weight_ok": True},
        operational_risk=pd.DataFrame(
            [
                {"check": "market_data_fresh_enough", "passed": False, "severity": "P0"},
                {"check": "strategy_turnover_pct", "passed": False, "severity": "P1"},
            ]
        ),
    )

    reasons = offline_signal_gate_reasons(signal_result)

    assert "offline signal audit failed: market_data_fresh_enough" in reasons
    assert "operational risk P0 failed: market_data_fresh_enough" in reasons
    assert not any("strategy_turnover_pct" in reason for reason in reasons)
