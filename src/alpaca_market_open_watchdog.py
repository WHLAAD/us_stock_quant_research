from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from alpaca_daily_paper_loop import (
    EXECUTION_TIMEZONE,
    default_execution_date,
    run_daily_paper_loop,
)
from quant_us.brokers.alpaca_paper import (
    ALPACA_PAPER_BASE_URL,
    UrllibPaperTradingTransport,
    credential_headers,
)


RETRYABLE_ZERO_ORDER_REASONS = (
    "market clock is not open",
    "market_data_fresh_enough",
    "kronos_forecast_ready",
    "existing open alpaca paper orders",
)


def _report_value(path: Path, key: str) -> str | None:
    if not path.exists():
        return None
    prefix = f"- {key}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith(prefix.lower()):
            return line.split(":", 1)[1].strip()
    return None


def _submitted_orders(path: Path) -> int | None:
    value = _report_value(path, "submitted_orders")
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _is_retryable_zero_order_report(path: Path) -> bool:
    if _submitted_orders(path) != 0:
        return False
    reasons = (_report_value(path, "gate_reasons") or "").lower()
    return any(reason in reasons for reason in RETRYABLE_ZERO_ORDER_REASONS)


def _clock_run_day(clock: dict[str, Any]) -> str:
    timestamp = clock.get("timestamp")
    if timestamp:
        try:
            return pd.Timestamp(timestamp).tz_convert(EXECUTION_TIMEZONE).date().isoformat()
        except (TypeError, ValueError):
            pass
    return default_execution_date()


def _append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {message}\n")


def write_watchdog_status(
    path: Path,
    run_day: str,
    market_open: bool,
    action: str,
    submitted_orders: int,
    gate_reasons: list[str],
    loop_report: Path | None,
    clock: dict[str, Any],
) -> Path:
    lines = [
        "# Alpaca Paper Market-Open Watchdog",
        "",
        "## Status",
        f"- run_date: {run_day}",
        f"- checked_at: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- market_open: {market_open}",
        f"- action: {action}",
        f"- submitted_orders: {submitted_orders}",
        f"- gate_reasons: {', '.join(gate_reasons) if gate_reasons else 'None'}",
        f"- loop_report: {loop_report or ''}",
        f"- next_open: {clock.get('next_open', '')}",
        f"- next_close: {clock.get('next_close', '')}",
        "",
        "## Safety",
        "- Alpaca Paper endpoint only.",
        "- Live trading remains disabled.",
        "- A zero-order completed strategy run is not converted into a forced churn trade.",
        "- Existing open orders, P0 gates, the atomic lock, and deterministic client order IDs remain enforced.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_watchdog(
    policy_path: str | Path = "config/alpaca_paper_order_submission_policy.yaml",
    output_dir: str | Path = "reports",
    positions_path: str | Path = "data/positions.csv",
    log_path: str | Path = "logs/alpaca_market_open_watchdog.log",
    transport: UrllibPaperTradingTransport | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_transport = transport or UrllibPaperTradingTransport()
    headers = credential_headers()
    clock = run_transport.get_json(f"{ALPACA_PAPER_BASE_URL}/v2/clock", headers)
    run_day = _clock_run_day(clock)
    status_path = output_dir / f"alpaca_watchdog_{run_day}.md"
    canonical_path = output_dir / f"alpaca_daily_paper_loop_{run_day}.md"

    if not bool(clock.get("is_open", False)):
        action = "WAIT_MARKET_OPEN"
        write_watchdog_status(status_path, run_day, False, action, 0, [], None, clock)
        _append_log(Path(log_path), f"run_day={run_day} market_open=False action={action}")
        return {"status_path": status_path, "action": action, "submitted_orders": 0, "gate_reasons": []}

    existing_orders = _submitted_orders(canonical_path)
    if existing_orders is not None and existing_orders > 0:
        action = "ALREADY_SUBMITTED"
        write_watchdog_status(status_path, run_day, True, action, existing_orders, [], canonical_path, clock)
        _append_log(Path(log_path), f"run_day={run_day} market_open=True action={action} submitted_orders={existing_orders}")
        return {
            "status_path": status_path,
            "action": action,
            "submitted_orders": existing_orders,
            "gate_reasons": [],
        }

    if canonical_path.exists() and existing_orders == 0 and not _is_retryable_zero_order_report(canonical_path):
        action = "COMPLETED_NO_ORDER_REQUIRED"
        reasons = [_report_value(canonical_path, "gate_reasons") or "completed strategy run produced zero orders"]
        write_watchdog_status(status_path, run_day, True, action, 0, reasons, canonical_path, clock)
        _append_log(Path(log_path), f"run_day={run_day} market_open=True action={action}")
        return {"status_path": status_path, "action": action, "submitted_orders": 0, "gate_reasons": reasons}

    force = canonical_path.exists() and _is_retryable_zero_order_report(canonical_path)
    result = run_daily_paper_loop(
        policy_path=policy_path,
        output_dir=output_dir,
        positions_path=positions_path,
        force=force,
    )
    submitted = int(result["submitted_orders"])
    reasons = list(result["gate_reasons"])
    action = "SUBMITTED" if submitted > 0 else "OPEN_RUN_ZERO_ORDERS"
    write_watchdog_status(
        status_path,
        run_day,
        True,
        action,
        submitted,
        reasons,
        Path(result["report_path"]),
        clock,
    )
    _append_log(
        Path(log_path),
        f"run_day={run_day} market_open=True action={action} submitted_orders={submitted} "
        f"gate_reasons={' | '.join(reasons) if reasons else 'None'}",
    )
    return {"status_path": status_path, "action": action, "submitted_orders": submitted, "gate_reasons": reasons}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Alpaca Paper market-open watchdog once.")
    parser.add_argument("--policy", default="config/alpaca_paper_order_submission_policy.yaml")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--positions", default="data/positions.csv")
    parser.add_argument("--log", default="logs/alpaca_market_open_watchdog.log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_watchdog(args.policy, args.output_dir, args.positions, args.log)
    if sys.stdout is not None:
        print(f"watchdog_status: {Path(result['status_path']).resolve()}")
        print(f"action: {result['action']}")
        print(f"submitted_orders: {result['submitted_orders']}")
        print(f"gate_reasons: {', '.join(result['gate_reasons']) if result['gate_reasons'] else 'None'}")


if __name__ == "__main__":
    main()
