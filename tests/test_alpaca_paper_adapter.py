import pytest

from quant_us.brokers.alpaca_paper import (
    ALPACA_LIVE_BASE_URL,
    ALPACA_PAPER_BASE_URL,
    AlpacaPaperAdapter,
    AlpacaPaperAdapterConfig,
    UrllibReadOnlyTransport,
    credential_headers,
    parse_account_snapshot,
    parse_position_snapshots,
    read_redacted_credentials,
    validate_observation_gate,
    validate_alpaca_paper_base_url,
    write_observation_report,
)
from quant_us.paper import PaperOrder


def test_validate_alpaca_paper_endpoint_allows_only_paper_domain():
    assert validate_alpaca_paper_base_url(ALPACA_PAPER_BASE_URL) == ALPACA_PAPER_BASE_URL


def test_validate_alpaca_paper_endpoint_rejects_live_domain():
    with pytest.raises(ValueError, match="live or broker endpoint is forbidden"):
        validate_alpaca_paper_base_url(ALPACA_LIVE_BASE_URL)


def test_validate_alpaca_paper_endpoint_rejects_unknown_domain():
    with pytest.raises(ValueError, match="Only the Alpaca paper trading endpoint"):
        validate_alpaca_paper_base_url("https://example.com")


def test_alpaca_order_request_is_blocked_by_default():
    adapter = AlpacaPaperAdapter()

    spec = adapter.order_request_spec(PaperOrder(symbol="aapl", quantity=3, side="buy"))

    assert spec["blocked"] is True
    assert spec["url"] == f"{ALPACA_PAPER_BASE_URL}/v2/orders"
    assert spec["payload"]["symbol"] == "AAPL"
    assert spec["routed_to_external_broker"] is False


def test_alpaca_submit_order_returns_blocked_design_response_even_if_flags_enabled():
    adapter = AlpacaPaperAdapter(AlpacaPaperAdapterConfig(network_enabled=True, allow_order_submission=True))

    response = adapter.submit_order(PaperOrder(symbol="MSFT", quantity=2, side="SELL"))

    assert response["status"] == "blocked_design_only"
    assert response["symbol"] == "MSFT"
    assert response["routed_to_external_broker"] is False


def test_account_sync_request_is_blocked_by_default():
    adapter = AlpacaPaperAdapter()

    spec = adapter.account_request_spec()

    assert spec["blocked"] is True
    assert spec["url"] == f"{ALPACA_PAPER_BASE_URL}/v2/account"
    assert "disabled" in spec["reason"]


def test_redacted_credentials_never_expose_secret_values():
    creds = read_redacted_credentials(environ={"ALPACA_PAPER_API_KEY_ID": "PKTEST123456", "ALPACA_PAPER_SECRET_KEY": "SECRET987654"})

    assert creds.key_id_present is True
    assert creds.secret_key_present is True
    assert creds.key_id_preview == "PK***56"
    assert creds.secret_key_preview == "***REDACTED***"


def test_parse_mock_account_snapshot():
    snapshot = parse_account_snapshot(
        {
            "id": "acct-1",
            "status": "ACTIVE",
            "currency": "USD",
            "cash": "1000.50",
            "portfolio_value": "2500.75",
            "buying_power": "3000.00",
            "equity": "2500.75",
            "pattern_day_trader": False,
        }
    )

    assert snapshot.account_id == "acct-1"
    assert snapshot.cash == 1000.50
    assert snapshot.pattern_day_trader is False


def test_parse_mock_position_snapshots():
    positions = parse_position_snapshots(
        [
            {"symbol": "aapl", "qty": "2", "market_value": "400.0", "current_price": "200.0", "avg_entry_price": "190.0"},
        ]
    )

    assert positions.iloc[0]["symbol"] == "AAPL"
    assert positions.iloc[0]["quantity"] == 2.0


def test_account_read_flag_does_not_enable_order_submission():
    adapter = AlpacaPaperAdapter(AlpacaPaperAdapterConfig(allow_account_read=True))

    account_spec = adapter.account_request_spec()
    order_response = adapter.submit_order(PaperOrder(symbol="AAPL", quantity=1, side="BUY"))

    assert account_spec["blocked"] is True
    assert "account sync is disabled" in account_spec["reason"]
    assert order_response["status"] == "blocked_design_only"
    assert order_response["routed_to_external_broker"] is False


def test_observation_report_redacts_credentials(tmp_path):
    account = parse_account_snapshot({"id": "acct-1", "status": "ACTIVE", "cash": "100", "portfolio_value": "200", "buying_power": "300", "equity": "200"})
    positions = parse_position_snapshots([{"symbol": "MSFT", "qty": "1", "market_value": "300", "current_price": "300", "avg_entry_price": "250"}])
    credentials = read_redacted_credentials(environ={"ALPACA_PAPER_API_KEY_ID": "PKVISIBLE", "ALPACA_PAPER_SECRET_KEY": "SUPERSECRET"})
    adapter = AlpacaPaperAdapter()

    path = write_observation_report(
        str(tmp_path / "observation.md"),
        account,
        positions,
        credentials,
        adapter.account_request_spec(),
        adapter.positions_request_spec(),
    )

    text = open(path, encoding="utf-8").read()
    assert "SUPERSECRET" not in text
    assert "PKVISIBLE" not in text
    assert "***REDACTED***" in text
    assert "does not connect to Alpaca" in text


def test_credential_headers_require_paper_env_values():
    headers = credential_headers(environ={"ALPACA_PAPER_API_KEY_ID": "paper-key", "ALPACA_PAPER_SECRET_KEY": "paper-secret"})

    assert headers["APCA-API-KEY-ID"] == "paper-key"
    assert headers["APCA-API-SECRET-KEY"] == "paper-secret"


def test_credential_headers_fail_when_missing_values():
    with pytest.raises(ValueError, match="credential environment variables are required"):
        credential_headers(environ={})


def test_observation_gate_blocks_by_default_policy_and_adapter_flags():
    policy = {"safety": {"allow_paper_account_read": False, "allow_paper_trading": False, "allow_order_execution": False}}
    config = AlpacaPaperAdapterConfig()
    credentials = read_redacted_credentials(environ={})

    reasons = validate_observation_gate(policy, config, credentials)

    assert "paper account read is disabled by policy" in reasons
    assert "adapter account read flag is disabled" in reasons
    assert "adapter network flag is disabled" in reasons
    assert "paper credentials are not present" in reasons


def test_observation_gate_requires_order_submission_to_stay_disabled():
    policy = {"safety": {"allow_paper_account_read": True, "allow_paper_trading": False, "allow_order_execution": False}}
    config = AlpacaPaperAdapterConfig(allow_account_read=True, network_enabled=True, allow_order_submission=True)
    credentials = read_redacted_credentials(environ={"ALPACA_PAPER_API_KEY_ID": "paper-key", "ALPACA_PAPER_SECRET_KEY": "paper-secret"})

    reasons = validate_observation_gate(policy, config, credentials)

    assert "order submission flag must remain disabled for read-only observation" in reasons


class FakeReadOnlyTransport:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def get_json(self, url: str, headers: dict[str, str]):
        self.urls.append(url)
        assert headers["APCA-API-KEY-ID"] == "paper-key"
        if url.endswith("/v2/account"):
            return {"id": "acct-read", "status": "ACTIVE", "cash": "10", "portfolio_value": "20", "buying_power": "30", "equity": "20"}
        if url.endswith("/v2/positions"):
            return [{"symbol": "AAPL", "qty": "1", "market_value": "200", "current_price": "200", "avg_entry_price": "190"}]
        raise AssertionError(url)


def test_read_account_and_positions_uses_fake_transport_when_all_read_only_gates_pass():
    policy = {"safety": {"allow_paper_account_read": True, "allow_paper_trading": False, "allow_order_execution": False}}
    adapter = AlpacaPaperAdapter(AlpacaPaperAdapterConfig(allow_account_read=True, allow_account_sync=True, network_enabled=True))
    transport = FakeReadOnlyTransport()

    account, positions, reasons = adapter.read_account_and_positions(
        transport,
        policy,
        environ={"ALPACA_PAPER_API_KEY_ID": "paper-key", "ALPACA_PAPER_SECRET_KEY": "paper-secret"},
    )

    assert reasons == []
    assert account is not None
    assert account.account_id == "acct-read"
    assert positions.iloc[0]["symbol"] == "AAPL"
    assert transport.urls == [f"{ALPACA_PAPER_BASE_URL}/v2/account", f"{ALPACA_PAPER_BASE_URL}/v2/positions"]


def test_read_account_and_positions_does_not_call_transport_when_gate_fails():
    adapter = AlpacaPaperAdapter()
    transport = FakeReadOnlyTransport()

    account, positions, reasons = adapter.read_account_and_positions(
        transport,
        {"safety": {"allow_paper_account_read": False, "allow_paper_trading": False, "allow_order_execution": False}},
        environ={},
    )

    assert account is None
    assert positions.empty
    assert reasons
    assert transport.urls == []


def test_urllib_transport_rejects_live_endpoint_before_network(monkeypatch):
    called = {"value": False}

    def fake_urlopen(*args, **kwargs):
        called["value"] = True
        raise AssertionError("network should not be called")

    monkeypatch.setattr("quant_us.brokers.alpaca_paper.urlopen", fake_urlopen)
    transport = UrllibReadOnlyTransport()

    with pytest.raises(ValueError, match="live or broker endpoint is forbidden"):
        transport.get_json(f"{ALPACA_LIVE_BASE_URL}/v2/account", {"APCA-API-KEY-ID": "x", "APCA-API-SECRET-KEY": "y"})

    assert called["value"] is False
