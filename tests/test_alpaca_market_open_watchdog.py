from pathlib import Path

from alpaca_market_open_watchdog import run_watchdog


class FakeClockTransport:
    def __init__(self, is_open: bool):
        self.is_open = is_open

    def get_json(self, url, headers):
        assert url.endswith("/v2/clock")
        return {
            "is_open": self.is_open,
            "timestamp": "2026-08-12T09:31:00-04:00",
            "next_open": "2026-08-13T09:30:00-04:00",
            "next_close": "2026-08-12T16:00:00-04:00",
        }


def test_watchdog_does_not_create_canonical_report_while_market_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")

    result = run_watchdog(
        output_dir=tmp_path,
        log_path=tmp_path / "watchdog.log",
        transport=FakeClockTransport(False),
    )

    assert result["action"] == "WAIT_MARKET_OPEN"
    assert not (tmp_path / "alpaca_daily_paper_loop_2026-08-12.md").exists()
    assert (tmp_path / "alpaca_watchdog_2026-08-12.md").exists()


def test_watchdog_recovers_retryable_zero_order_canonical_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    canonical = tmp_path / "alpaca_daily_paper_loop_2026-08-12.md"
    canonical.write_text(
        "- gate_reasons: Alpaca market clock is not open\n- submitted_orders: 0\n",
        encoding="utf-8",
    )
    calls = []

    def fake_loop(**kwargs):
        calls.append(kwargs)
        canonical.write_text("- gate_reasons: None\n- submitted_orders: 3\n", encoding="utf-8")
        return {"report_path": canonical, "gate_reasons": [], "submitted_orders": 3}

    monkeypatch.setattr("alpaca_market_open_watchdog.run_daily_paper_loop", fake_loop)

    result = run_watchdog(
        output_dir=tmp_path,
        log_path=tmp_path / "watchdog.log",
        transport=FakeClockTransport(True),
    )

    assert result["action"] == "SUBMITTED"
    assert result["submitted_orders"] == 3
    assert calls[0]["force"] is True


def test_watchdog_does_not_repeat_successful_submission(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    canonical = tmp_path / "alpaca_daily_paper_loop_2026-08-12.md"
    canonical.write_text("- gate_reasons: None\n- submitted_orders: 4\n", encoding="utf-8")

    result = run_watchdog(
        output_dir=tmp_path,
        log_path=tmp_path / "watchdog.log",
        transport=FakeClockTransport(True),
    )

    assert result["action"] == "ALREADY_SUBMITTED"
    assert result["submitted_orders"] == 4
