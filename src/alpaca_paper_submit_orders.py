from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - depends on the local runtime.
    yaml = None

from quant_us.brokers.alpaca_paper import (
    ALPACA_PAPER_BASE_URL,
    AlpacaPaperCredentials,
    UrllibPaperTradingTransport,
    credential_headers,
)


def validate_submission_policy(policy: dict[str, Any]) -> list[str]:
    safety = policy.get("safety", {})
    reasons: list[str] = []
    if not safety.get("allow_paper_trading", False):
        reasons.append("paper trading is disabled by policy")
    if not safety.get("allow_order_execution", False):
        reasons.append("order execution is disabled by policy")
    if safety.get("allow_live_trading", False):
        reasons.append("live trading must remain disabled")
    return reasons


def _parse_policy_scalar(raw: str) -> Any:
    value = raw.strip().strip('"').strip("'")
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "none", "~"}:
        return None
    return value


def load_policy(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)

    policy: dict[str, Any] = {}
    current_section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or line.lstrip().startswith("-"):
            continue
        if not line.startswith(" ") and line.endswith(":"):
            current_section = line[:-1].strip()
            policy[current_section] = {}
            continue
        if current_section and ":" in line:
            key, value = line.strip().split(":", 1)
            if value.strip():
                policy[current_section][key.strip()] = _parse_policy_scalar(value)
    return policy


def validate_order_plan(plan: pd.DataFrame) -> list[str]:
    reasons: list[str] = []
    if plan.empty:
        reasons.append("order plan is empty")
    if not plan.empty and not (plan["action"].astype(str) == "PLAN_ORDER").all():
        reasons.append("order plan contains non-order rows")
    if not plan.empty and not (plan["human_decision"].astype(str).str.upper() == "APPROVED").all():
        reasons.append("not all plan rows are human approved")
    if not plan.empty and not plan["execution_authorized"].astype(bool).all():
        reasons.append("not all plan rows are execution authorized")
    return reasons


def build_client_order_id(row: pd.Series, execution_date: str | None = None) -> str:
    date_source = execution_date or str(row.get("date", ""))
    date_part = date_source.replace("-", "")[:8]
    symbol = str(row["symbol"]).upper()
    side = str(row["side"]).lower()
    return f"qus-{date_part}-{symbol}-{side}"[:48]


def submit_plan_orders(
    plan: pd.DataFrame,
    policy: dict[str, Any],
    transport: UrllibPaperTradingTransport,
    credentials: AlpacaPaperCredentials = AlpacaPaperCredentials(),
    execution_date: str | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    gate_reasons = validate_submission_policy(policy) + validate_order_plan(plan)
    headers = credential_headers(credentials)
    clock: dict[str, Any] = {}
    if not gate_reasons:
        clock = transport.get_json(f"{ALPACA_PAPER_BASE_URL}/v2/clock", headers)
        if not bool(clock.get("is_open", False)):
            gate_reasons.append("Alpaca market clock is not open")
    if gate_reasons:
        return pd.DataFrame(columns=["symbol", "side", "qty", "status", "id", "client_order_id", "submitted_at", "routed_to_external_broker"]), gate_reasons, clock

    rows = []
    for _, row in plan.iterrows():
        payload = {
            "symbol": str(row["symbol"]).upper(),
            "qty": int(row["planned_quantity"]),
            "side": str(row["side"]).lower(),
            "type": "market",
            "time_in_force": "day",
            "client_order_id": build_client_order_id(row, execution_date),
        }
        response = transport.post_json(f"{ALPACA_PAPER_BASE_URL}/v2/orders", headers, payload)
        rows.append(
            {
                "symbol": payload["symbol"],
                "side": payload["side"].upper(),
                "qty": payload["qty"],
                "status": response.get("status", ""),
                "id": response.get("id", ""),
                "client_order_id": response.get("client_order_id", payload["client_order_id"]),
                "submitted_at": response.get("submitted_at", ""),
                "routed_to_external_broker": True if response.get("id") else False,
            }
        )
    return pd.DataFrame(rows), [], clock


def write_submission_report(
    path: str | Path,
    submissions: pd.DataFrame,
    gate_reasons: list[str],
    clock: dict[str, Any],
) -> Path:
    lines = [
        "# Alpaca Paper Order Submission Report",
        "",
        "This report is for Alpaca Paper only. It does not use live trading endpoints.",
        "",
        "## Gate",
        f"- gate_passed: {not gate_reasons}",
        f"- gate_reasons: {', '.join(gate_reasons) if gate_reasons else 'None'}",
        f"- market_clock_is_open: {clock.get('is_open', '')}",
        f"- next_open: {clock.get('next_open', '')}",
        f"- next_close: {clock.get('next_close', '')}",
        f"- submitted_orders: {len(submissions)}",
        "",
        "## Submissions",
        "| symbol | side | qty | status | order id | client order id | routed |",
        "|---|---|---:|---|---|---|---|",
    ]
    for _, row in submissions.iterrows():
        lines.append(
            f"| {row['symbol']} | {row['side']} | {int(row['qty'])} | {row['status']} | "
            f"{row['id']} | {row.get('client_order_id', '')} | {bool(row['routed_to_external_broker'])} |"
        )
    lines.extend(
        [
            "",
            "## Safety",
            "- Paper endpoint only.",
            "- Live trading disabled.",
            "- Market orders are submitted only when Alpaca clock is open.",
            "- Credentials are not written to this report.",
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
