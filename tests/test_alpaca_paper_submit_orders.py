import pandas as pd

from alpaca_paper_submit_orders import submit_plan_orders, validate_submission_policy


class FakeTradingTransport:
    def __init__(self, is_open: bool) -> None:
        self.is_open = is_open
        self.posts = []

    def get_json(self, url, headers):
        return {"is_open": self.is_open, "next_open": "tomorrow", "next_close": "today"}

    def post_json(self, url, headers, payload):
        self.posts.append((url, payload))
        return {"id": f"order-{len(self.posts)}", "status": "accepted", "submitted_at": "now"}


def sample_plan() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"symbol": "AAPL", "side": "BUY", "planned_quantity": 1, "action": "PLAN_ORDER", "human_decision": "APPROVED", "execution_authorized": True},
        ]
    )


def sample_policy() -> dict:
    return {"safety": {"allow_paper_trading": True, "allow_order_execution": True, "allow_live_trading": False}}


def test_submission_policy_rejects_live_enabled():
    reasons = validate_submission_policy({"safety": {"allow_paper_trading": True, "allow_order_execution": True, "allow_live_trading": True}})

    assert "live trading must remain disabled" in reasons


def test_submit_plan_orders_blocks_when_market_closed(monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    transport = FakeTradingTransport(is_open=False)

    submissions, reasons, clock = submit_plan_orders(sample_plan(), sample_policy(), transport)

    assert submissions.empty
    assert "Alpaca market clock is not open" in reasons
    assert clock["is_open"] is False
    assert transport.posts == []


def test_submit_plan_orders_posts_when_market_open_with_fake_transport(monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY_ID", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "paper-secret")
    transport = FakeTradingTransport(is_open=True)

    submissions, reasons, _ = submit_plan_orders(sample_plan(), sample_policy(), transport)

    assert reasons == []
    assert len(submissions) == 1
    assert submissions.iloc[0]["status"] == "accepted"
    assert len(transport.posts) == 1
