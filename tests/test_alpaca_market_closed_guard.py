from datetime import date

from alpaca_daily_paper_loop import run_daily_paper_loop


class ClosedMarketTransport:
    def get_json(self, url, headers):
        if url.endswith("/v2/clock"):
            return {
                "is_open": False,
                "next_open": "2026-08-13T09:30:00-04:00",
                "next_close": "2026-08-13T16:00:00-04:00",
            }
        raise AssertionError(f"Market-closed run should not call {url}")


def test_postclose_check_does_not_consume_canonical_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "safety:\n"
        "  allow_paper_account_read: true\n"
        "  allow_paper_trading: true\n"
        "  allow_order_execution: true\n"
        "  allow_live_trading: false\n",
        encoding="utf-8",
    )

    result = run_daily_paper_loop(
        policy_path=policy,
        output_dir=tmp_path,
        today=date(2026, 8, 12),
        transport=ClosedMarketTransport(),
    )

    assert result["submitted_orders"] == 0
    assert result["report_path"].name == "alpaca_daily_market_closed_2026-08-12.md"
    assert not (tmp_path / "alpaca_daily_paper_loop_2026-08-12.md").exists()
