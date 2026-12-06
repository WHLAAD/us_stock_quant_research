from __future__ import annotations

from dataclasses import dataclass
import os
import json
from typing import Any, Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from quant_us.paper import PaperOrder


ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_BASE_URL = "https://api.alpaca.markets"
ALPACA_ALLOWED_PAPER_HOST = "paper-api.alpaca.markets"
ALPACA_FORBIDDEN_HOSTS = {"api.alpaca.markets", "broker-api.alpaca.markets"}


@dataclass(frozen=True)
class AlpacaPaperCredentials:
    key_id_env: str = "ALPACA_PAPER_API_KEY_ID"
    secret_key_env: str = "ALPACA_PAPER_SECRET_KEY"


@dataclass(frozen=True)
class AlpacaPaperAdapterConfig:
    base_url: str = ALPACA_PAPER_BASE_URL
    network_enabled: bool = False
    allow_account_read: bool = False
    allow_order_submission: bool = False
    allow_account_sync: bool = False
    credentials: AlpacaPaperCredentials = AlpacaPaperCredentials()


@dataclass(frozen=True)
class RedactedCredentials:
    key_id_present: bool
    secret_key_present: bool
    key_id_preview: str
    secret_key_preview: str = "***REDACTED***"


@dataclass(frozen=True)
class AlpacaAccountSnapshot:
    account_id: str
    status: str
    currency: str
    cash: float
    portfolio_value: float
    buying_power: float
    equity: float
    pattern_day_trader: bool


@dataclass(frozen=True)
class AlpacaPositionSnapshot:
    symbol: str
    quantity: float
    market_value: float
    current_price: float
    average_entry_price: float


class ReadOnlyTransport(Protocol):
    def get_json(self, url: str, headers: dict[str, str]) -> Any:
        ...


class UrllibReadOnlyTransport:
    """Minimal GET-only transport for approved read-only observation.

    This transport does not support POST, order submission, or live endpoints.
    """

    def __init__(self, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = float(timeout_seconds)

    def get_json(self, url: str, headers: dict[str, str]) -> Any:
        validate_alpaca_paper_base_url(url.split("/v2/", 1)[0])
        request = Request(url, headers=headers, method="GET")
        with urlopen(request, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))


class UrllibPaperTradingTransport(UrllibReadOnlyTransport):
    """Paper endpoint transport with GET and POST support.

    This transport still rejects live endpoints before any network call.
    """

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        validate_alpaca_paper_base_url(url.split("/v2/", 1)[0])
        body = json.dumps(payload).encode("utf-8")
        request_headers = {**headers, "Content-Type": "application/json"}
        request = Request(url, data=body, headers=request_headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="ignore")
            return {
                "status": "rejected_http_error",
                "http_status": exc.code,
                "error": error_body,
            }


def normalize_base_url(base_url: str) -> str:
    return str(base_url).strip().rstrip("/")


def validate_alpaca_paper_base_url(base_url: str) -> str:
    normalized = normalize_base_url(base_url)
    host = normalized.replace("https://", "").replace("http://", "").split("/", 1)[0].lower()
    if host in ALPACA_FORBIDDEN_HOSTS or normalized == ALPACA_LIVE_BASE_URL:
        raise ValueError("Alpaca live or broker endpoint is forbidden in paper adapter design.")
    if host != ALPACA_ALLOWED_PAPER_HOST:
        raise ValueError("Only the Alpaca paper trading endpoint is allowed in this adapter design.")
    if not normalized.startswith("https://"):
        raise ValueError("Alpaca paper endpoint must use https.")
    return normalized


def _redact_value(value: str | None) -> tuple[bool, str]:
    if not value:
        return False, ""
    if len(value) <= 4:
        return True, "***"
    return True, f"{value[:2]}***{value[-2:]}"


def read_redacted_credentials(
    credentials: AlpacaPaperCredentials = AlpacaPaperCredentials(),
    environ: dict[str, str] | None = None,
) -> RedactedCredentials:
    source = os.environ if environ is None else environ
    key = source.get(credentials.key_id_env)
    secret = source.get(credentials.secret_key_env)
    key_present, key_preview = _redact_value(key)
    secret_present, _ = _redact_value(secret)
    return RedactedCredentials(key_present, secret_present, key_preview)


def credential_headers(
    credentials: AlpacaPaperCredentials = AlpacaPaperCredentials(),
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if environ is None else environ
    key = source.get(credentials.key_id_env)
    secret = source.get(credentials.secret_key_env)
    if not key or not secret:
        raise ValueError("Alpaca paper credential environment variables are required for read-only observation.")
    return {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
    }


def validate_observation_gate(policy: dict[str, Any], config: AlpacaPaperAdapterConfig, credentials: RedactedCredentials) -> list[str]:
    safety = policy.get("safety", {})
    reasons: list[str] = []
    if not safety.get("allow_paper_account_read", False):
        reasons.append("paper account read is disabled by policy")
    if safety.get("allow_paper_trading", False):
        reasons.append("paper trading must remain disabled for read-only observation")
    if safety.get("allow_order_execution", False):
        reasons.append("order execution must remain disabled for read-only observation")
    if not config.allow_account_read:
        reasons.append("adapter account read flag is disabled")
    if not config.network_enabled:
        reasons.append("adapter network flag is disabled")
    if config.allow_order_submission:
        reasons.append("order submission flag must remain disabled for read-only observation")
    if not credentials.key_id_present or not credentials.secret_key_present:
        reasons.append("paper credentials are not present")
    return reasons


def parse_account_snapshot(payload: dict[str, Any]) -> AlpacaAccountSnapshot:
    return AlpacaAccountSnapshot(
        account_id=str(payload.get("id", "")),
        status=str(payload.get("status", "")),
        currency=str(payload.get("currency", "USD")),
        cash=float(payload.get("cash", 0.0)),
        portfolio_value=float(payload.get("portfolio_value", 0.0)),
        buying_power=float(payload.get("buying_power", 0.0)),
        equity=float(payload.get("equity", payload.get("portfolio_value", 0.0))),
        pattern_day_trader=bool(payload.get("pattern_day_trader", False)),
    )


def parse_position_snapshots(payload: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in payload:
        rows.append(
            {
                "symbol": str(item.get("symbol", "")).upper(),
                "quantity": float(item.get("qty", item.get("quantity", 0.0))),
                "market_value": float(item.get("market_value", 0.0)),
                "current_price": float(item.get("current_price", 0.0)),
                "average_entry_price": float(item.get("avg_entry_price", item.get("average_entry_price", 0.0))),
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "quantity", "market_value", "current_price", "average_entry_price"])


class AlpacaPaperAdapter:
    """Disabled-by-default Alpaca paper adapter scaffold.

    This class only builds request payloads and fake responses. It does not load
    credentials, create network sessions, or submit orders unless a future
    separately reviewed implementation replaces these guards.
    """

    def __init__(self, config: AlpacaPaperAdapterConfig | None = None) -> None:
        self.config = config or AlpacaPaperAdapterConfig()
        self.base_url = validate_alpaca_paper_base_url(self.config.base_url)

    def account_request_spec(self) -> dict[str, Any]:
        if not self.config.allow_account_read:
            return {
                "blocked": True,
                "reason": "paper account read is disabled",
                "method": "GET",
                "url": f"{self.base_url}/v2/account",
            }
        if not self.config.allow_account_sync:
            return {
                "blocked": True,
                "reason": "account sync is disabled",
                "method": "GET",
                "url": f"{self.base_url}/v2/account",
            }
        if not self.config.network_enabled:
            return {
                "blocked": True,
                "reason": "network is disabled",
                "method": "GET",
                "url": f"{self.base_url}/v2/account",
            }
        return {
            "blocked": True,
            "reason": "external connectivity requires separate human approval",
            "method": "GET",
            "url": f"{self.base_url}/v2/account",
        }

    def positions_request_spec(self) -> dict[str, Any]:
        if not self.config.allow_account_read:
            return {
                "blocked": True,
                "reason": "paper account read is disabled",
                "method": "GET",
                "url": f"{self.base_url}/v2/positions",
            }
        if not self.config.network_enabled:
            return {
                "blocked": True,
                "reason": "network is disabled",
                "method": "GET",
                "url": f"{self.base_url}/v2/positions",
            }
        return {
            "blocked": True,
            "reason": "external connectivity requires separate human approval",
            "method": "GET",
            "url": f"{self.base_url}/v2/positions",
        }

    def read_account_and_positions(
        self,
        transport: ReadOnlyTransport,
        policy: dict[str, Any],
        environ: dict[str, str] | None = None,
    ) -> tuple[AlpacaAccountSnapshot | None, pd.DataFrame, list[str]]:
        redacted = read_redacted_credentials(self.config.credentials, environ)
        gate_reasons = validate_observation_gate(policy, self.config, redacted)
        if gate_reasons:
            return None, parse_position_snapshots([]), gate_reasons
        headers = credential_headers(self.config.credentials, environ)
        account_payload = transport.get_json(f"{self.base_url}/v2/account", headers)
        positions_payload = transport.get_json(f"{self.base_url}/v2/positions", headers)
        return parse_account_snapshot(account_payload), parse_position_snapshots(positions_payload), []

    def order_request_spec(self, order: PaperOrder) -> dict[str, Any]:
        side = order.side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError("Alpaca paper order side must be BUY or SELL.")
        if int(order.quantity) <= 0:
            raise ValueError("Alpaca paper order quantity must be positive.")
        payload = {
            "symbol": order.symbol.upper(),
            "qty": int(order.quantity),
            "side": side.lower(),
            "type": order.order_type.lower(),
            "time_in_force": "day",
        }
        return {
            "blocked": not (self.config.network_enabled and self.config.allow_order_submission),
            "reason": "order submission is disabled" if not self.config.allow_order_submission else "network is disabled",
            "method": "POST",
            "url": f"{self.base_url}/v2/orders",
            "payload": payload,
            "routed_to_external_broker": False,
        }

    def submit_order(self, order: PaperOrder) -> dict[str, Any]:
        spec = self.order_request_spec(order)
        if spec["blocked"]:
            return {
                "status": "blocked_design_only",
                "symbol": spec["payload"]["symbol"],
                "side": spec["payload"]["side"].upper(),
                "quantity": spec["payload"]["qty"],
                "reason": spec["reason"],
                "routed_to_external_broker": False,
            }
        return {
            "status": "blocked_design_only",
            "symbol": spec["payload"]["symbol"],
            "side": spec["payload"]["side"].upper(),
            "quantity": spec["payload"]["qty"],
            "reason": "external order submission is not implemented in this review stage",
            "routed_to_external_broker": False,
        }


def write_observation_report(
    path: str,
    account: AlpacaAccountSnapshot,
    positions: pd.DataFrame,
    credentials: RedactedCredentials,
    account_spec: dict[str, Any],
    positions_spec: dict[str, Any],
) -> str:
    lines = [
        "# Alpaca Paper Observation Report",
        "",
        "This report is generated from mock or design-stage inputs only. It does not connect to Alpaca, submit paper orders, submit live orders, or route orders.",
        "",
        "## Endpoint Specs",
        f"- account_url: {account_spec['url']}",
        f"- account_blocked: {account_spec['blocked']}",
        f"- account_reason: {account_spec['reason']}",
        f"- positions_url: {positions_spec['url']}",
        f"- positions_blocked: {positions_spec['blocked']}",
        f"- positions_reason: {positions_spec['reason']}",
        "",
        "## Credentials",
        f"- key_id_present: {credentials.key_id_present}",
        f"- secret_key_present: {credentials.secret_key_present}",
        f"- key_id_preview: {credentials.key_id_preview}",
        f"- secret_key_preview: {credentials.secret_key_preview}",
        "",
        "## Account Snapshot",
        f"- account_id: {account.account_id}",
        f"- status: {account.status}",
        f"- currency: {account.currency}",
        f"- cash: {account.cash:.2f}",
        f"- portfolio_value: {account.portfolio_value:.2f}",
        f"- buying_power: {account.buying_power:.2f}",
        f"- equity: {account.equity:.2f}",
        f"- pattern_day_trader: {account.pattern_day_trader}",
        "",
        "## Positions",
        "| symbol | quantity | market value | current price | avg entry price |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in positions.iterrows():
        lines.append(
            f"| {row['symbol']} | {float(row['quantity']):.6f} | {float(row['market_value']):.2f} | "
            f"{float(row['current_price']):.2f} | {float(row['average_entry_price']):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Safety",
            "- Observation mode is read-only by design.",
            "- Order submission remains disabled.",
            "- Live endpoint remains forbidden.",
            "- Credential values are not written to this report.",
        ]
    )
    from pathlib import Path

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)
