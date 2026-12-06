from __future__ import annotations

import argparse
from datetime import date, datetime
import os
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised by local runtime variability.
    yaml = None

from alpaca_account_reconciliation import build_position_reconciliation, write_reconciliation_report
from alpaca_paper_order_planner import build_paper_order_plan, write_order_plan_report
from alpaca_paper_submit_orders import submit_plan_orders, write_submission_report
from quant_us.brokers.alpaca_paper import (
    ALPACA_PAPER_BASE_URL,
    AlpacaPaperAdapter,
    AlpacaPaperAdapterConfig,
    UrllibPaperTradingTransport,
    parse_account_snapshot,
    parse_position_snapshots,
    credential_headers,
    read_redacted_credentials,
)
from quant_us.offline_signal import run_offline_signal


LOCK_STALE_MINUTES = 60
EXECUTION_TIMEZONE = "America/New_York"


def open_orders_from_transport(transport: UrllibPaperTradingTransport, headers: dict[str, str]) -> pd.DataFrame:
    payload = transport.get_json(f"{ALPACA_PAPER_BASE_URL}/v2/orders?status=open&limit=50&direction=desc", headers)
    rows = []
    for item in payload:
        rows.append(
            {
                "id": item.get("id", ""),
                "symbol": item.get("symbol", ""),
                "side": item.get("side", ""),
                "qty": item.get("qty", ""),
                "status": item.get("status", ""),
            }
        )
    return pd.DataFrame(rows, columns=["id", "symbol", "side", "qty", "status"])


def maybe_auto_approve_ledger(dry_run_ledger: pd.DataFrame, policy: dict[str, Any]) -> pd.DataFrame:
    if not policy.get("scope", {}).get("auto_approve_strategy_target_orders", False):
        return dry_run_ledger
    ledger = dry_run_ledger.copy()
    mask = (ledger["reason"].astype(str) == "strategy_target") & (~ledger["review_only"].astype(bool))
    ledger.loc[mask, "human_decision"] = "APPROVED"
    ledger.loc[mask, "reviewer"] = "daily_loop_policy"
    ledger.loc[mask, "decision_timestamp"] = date.today().isoformat()
    ledger.loc[mask, "decision_notes"] = "auto-approved by paper submission policy"
    ledger.loc[mask, "execution_authorized"] = True
    return ledger


def offline_signal_gate_reasons(signal_result: Any) -> list[str]:
    reasons: list[str] = []
    failed_audit = [key for key, value in signal_result.audit.items() if not bool(value)]
    if failed_audit:
        reasons.append(f"offline signal audit failed: {', '.join(sorted(failed_audit))}")
    operational_risk = signal_result.operational_risk
    if not operational_risk.empty and {"check", "passed", "severity"}.issubset(operational_risk.columns):
        failed_p0 = operational_risk[
            operational_risk["severity"].astype(str).str.upper().eq("P0")
            & ~operational_risk["passed"].astype(bool)
        ]
        for _, row in failed_p0.iterrows():
            reasons.append(f"operational risk P0 failed: {row['check']}")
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


def write_daily_loop_report(
    path: str | Path,
    run_date: str,
    gate_reasons: list[str],
    signal_report: Path | None,
    reconciliation_report: Path | None,
    order_plan_report: Path | None,
    submission_report: Path | None,
    submitted_orders: int,
    open_orders: pd.DataFrame,
) -> Path:
    lines = [
        "# Alpaca Daily Paper Loop Report",
        "",
        "This report documents one automated Alpaca Paper daily loop run. It never uses live trading endpoints.",
        "",
        "## Result",
        f"- run_date: {run_date}",
        f"- gate_passed: {not gate_reasons}",
        f"- gate_reasons: {', '.join(gate_reasons) if gate_reasons else 'None'}",
        f"- submitted_orders: {submitted_orders}",
        f"- open_orders_before_submission: {len(open_orders)}",
        "",
        "## Artifacts",
        f"- signal_report: {signal_report or ''}",
        f"- reconciliation_report: {reconciliation_report or ''}",
        f"- order_plan_report: {order_plan_report or ''}",
        f"- submission_report: {submission_report or ''}",
        "",
        "## Open Orders Before Submission",
        "| id | symbol | side | qty | status |",
        "|---|---|---|---:|---|",
    ]
    for _, row in open_orders.iterrows():
        lines.append(f"| {row['id']} | {row['symbol']} | {row['side']} | {row['qty']} | {row['status']} |")
    lines.extend(
        [
            "",
            "## Safety",
            "- Paper endpoint only.",
            "- Live trading disabled.",
            "- Existing open orders block new submissions.",
            "- Submission is blocked unless market clock is open.",
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _acquire_daily_lock(lock_path: Path, stale_minutes: int = LOCK_STALE_MINUTES) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            mtime_age = time.time() - lock_path.stat().st_mtime
            if mtime_age > stale_minutes * 60:
                lock_path.unlink()
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            else:
                return False
        except OSError:
            return False
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(f"pid={os.getpid()}\n")
        file.write(f"created_at={pd.Timestamp.now().isoformat()}\n")
    return True


def _release_daily_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def default_execution_date(today: date | None = None) -> str:
    if today is not None:
        return today.isoformat()
    return datetime.now(ZoneInfo(EXECUTION_TIMEZONE)).date().isoformat()


def _is_preopen_for_run_day(clock: dict[str, Any], run_day: str) -> bool:
    if bool(clock.get("is_open", False)):
        return False
    next_open = clock.get("next_open")
    if not next_open:
        return False
    try:
        next_open_day = pd.Timestamp(next_open).tz_convert(EXECUTION_TIMEZONE).date().isoformat()
    except (TypeError, ValueError):
        return False
    return next_open_day == run_day


def write_preopen_report(path: str | Path, run_day: str, clock: dict[str, Any]) -> Path:
    lines = [
        "# Alpaca Daily Paper Pre-Open Check",
        "",
        "This check does not consume the same-day execution guard and never uses live trading endpoints.",
        "",
        "## Result",
        f"- run_date: {run_day}",
        "- market_clock_is_open: False",
        f"- next_open: {clock.get('next_open', '')}",
        f"- next_close: {clock.get('next_close', '')}",
        "- submitted_orders: 0",
        "- retry_at_market_open: True",
        "",
        "## Safety",
        "- Paper endpoint only.",
        "- Live trading disabled.",
        "- No canonical same-day report was created.",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_market_closed_report(path: str | Path, run_day: str, clock: dict[str, Any]) -> Path:
    lines = [
        "# Alpaca Daily Paper Market-Closed Check",
        "",
        "This check never consumes the canonical same-day execution guard and never uses live trading endpoints.",
        "",
        "## Result",
        f"- run_date: {run_day}",
        "- market_clock_is_open: False",
        f"- next_open: {clock.get('next_open', '')}",
        f"- next_close: {clock.get('next_close', '')}",
        "- submitted_orders: 0",
        "- retry_at_market_open: True",
        "",
        "## Safety",
        "- Paper endpoint only.",
        "- Live trading disabled.",
        "- No canonical same-day report was created.",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

def run_daily_paper_loop(
    policy_path: str | Path = "config/alpaca_paper_order_submission_policy.yaml",
    output_dir: str | Path = "reports",
    positions_path: str | Path = "data/positions.csv",
    today: date | None = None,
    transport: UrllibPaperTradingTransport | None = None,
    force: bool = False,
) -> dict[str, Any]:
    run_day = default_execution_date(today)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"alpaca_daily_paper_loop_{run_day}.md"
    lock_path = output_dir / f"alpaca_daily_paper_loop_{run_day}.lock"
    if report_path.exists() and not force:
        return {
            "report_path": report_path,
            "gate_reasons": [f"daily loop already completed for {run_day}; use --force to override"],
            "submitted_orders": 0,
        }
    if not _acquire_daily_lock(lock_path):
        return {
            "report_path": report_path,
            "gate_reasons": [f"daily loop already in progress for {run_day}"],
            "submitted_orders": 0,
        }
    try:
        return _run_daily_paper_loop_once(policy_path, output_dir, positions_path, today, transport, run_day, report_path)
    finally:
        _release_daily_lock(lock_path)


def _run_daily_paper_loop_once(
    policy_path: str | Path,
    output_dir: Path,
    positions_path: str | Path,
    today: date | None,
    transport: UrllibPaperTradingTransport | None,
    run_day: str,
    report_path: Path,
) -> dict[str, Any]:
    policy = load_policy(policy_path)
    safety = policy.get("safety", {})
    gate_reasons: list[str] = []
    if not safety.get("allow_paper_account_read", False):
        gate_reasons.append("paper account read is disabled by policy")
    if not safety.get("allow_paper_trading", False):
        gate_reasons.append("paper trading is disabled by policy")
    if not safety.get("allow_order_execution", False):
        gate_reasons.append("order execution is disabled by policy")
    if safety.get("allow_live_trading", False):
        gate_reasons.append("live trading must remain disabled")

    run_transport = transport or UrllibPaperTradingTransport()
    adapter = AlpacaPaperAdapter(AlpacaPaperAdapterConfig(allow_account_read=True, allow_account_sync=True, network_enabled=True))
    account = None
    alpaca_positions = parse_position_snapshots([])
    headers = {}
    open_orders = pd.DataFrame(columns=["id", "symbol", "side", "qty", "status"])
    if not gate_reasons:
        headers = credential_headers()
        clock = run_transport.get_json(f"{adapter.base_url}/v2/clock", headers)
        if _is_preopen_for_run_day(clock, run_day):
            preopen_report = output_dir / f"alpaca_daily_preopen_{run_day}.md"
            write_preopen_report(preopen_report, run_day, clock)
            return {
                "report_path": preopen_report,
                "gate_reasons": ["Alpaca market clock is not open; retry at market open"],
                "submitted_orders": 0,
            }
        if not bool(clock.get("is_open", False)):
            closed_report = output_dir / f"alpaca_daily_market_closed_{run_day}.md"
            write_market_closed_report(closed_report, run_day, clock)
            return {
                "report_path": closed_report,
                "gate_reasons": ["Alpaca market clock is not open; retry at next market open"],
                "submitted_orders": 0,
            }
        account_payload = run_transport.get_json(f"{adapter.base_url}/v2/account", headers)
        positions_payload = run_transport.get_json(f"{adapter.base_url}/v2/positions", headers)
        account = parse_account_snapshot(account_payload)
        alpaca_positions = parse_position_snapshots(positions_payload)
        open_orders = open_orders_from_transport(run_transport, headers)
        if not open_orders.empty:
            gate_reasons.append("existing open Alpaca Paper orders block new submissions")

    signal_result = None
    reconciliation_report = None
    order_plan_report = None
    submission_report = None
    submitted_orders = 0
    if not gate_reasons and account is not None:
        use_kronos_overlay = bool(policy.get("scope", {}).get("use_kronos_overlay", False))
        signal_result = run_offline_signal(
            output_dir=output_dir,
            positions_path=positions_path,
            today=today,
            kronos_enabled=use_kronos_overlay,
        )
        approved_ledger = maybe_auto_approve_ledger(signal_result.dry_run_ledger, policy)
        approved_ledger.to_csv(signal_result.dry_run_ledger_path, index=False)
        signal_reasons = offline_signal_gate_reasons(signal_result)
        gate_reasons.extend(signal_reasons)
        reconciliation = build_position_reconciliation(alpaca_positions, signal_result.target_weights, approved_ledger, float(account.equity))
        reconciliation_csv = output_dir / f"alpaca_daily_reconciliation_{run_day}.csv"
        reconciliation_report = output_dir / f"alpaca_daily_reconciliation_{run_day}.md"
        reconciliation.to_csv(reconciliation_csv, index=False)
        write_reconciliation_report(
            reconciliation_report,
            {
                "account_id": account.account_id,
                "status": account.status,
                "cash": account.cash,
                "portfolio_value": account.portfolio_value,
                "buying_power": account.buying_power,
                "equity": account.equity,
            },
            reconciliation,
            signal_result.target_weights,
            approved_ledger,
        )
        plan, plan_reasons = build_paper_order_plan(reconciliation, approved_ledger, float(account.equity), require_human_approval=True)
        order_plan_csv = output_dir / f"alpaca_daily_order_plan_{run_day}.csv"
        order_plan_report = output_dir / f"alpaca_daily_order_plan_{run_day}.md"
        plan.to_csv(order_plan_csv, index=False)
        write_order_plan_report(order_plan_report, plan, signal_reasons + plan_reasons)
        gate_reasons.extend(plan_reasons)
        if not gate_reasons:
            executable_plan = plan[plan["action"].astype(str) == "PLAN_ORDER"].copy()
            if executable_plan.empty:
                gate_reasons.append("no executable plan orders")
                submissions = pd.DataFrame(columns=["symbol", "side", "qty", "status", "id", "client_order_id", "submitted_at", "routed_to_external_broker"])
                submit_reasons = []
                clock = {}
            else:
                submissions, submit_reasons, clock = submit_plan_orders(executable_plan, policy, run_transport, execution_date=run_day)
            submission_csv = output_dir / f"alpaca_daily_order_submissions_{run_day}.csv"
            submission_report = output_dir / f"alpaca_daily_order_submission_{run_day}.md"
            submissions.to_csv(submission_csv, index=False)
            write_submission_report(submission_report, submissions, submit_reasons, clock)
            gate_reasons.extend(submit_reasons)
            submitted_orders = len(submissions)

    write_daily_loop_report(
        report_path,
        run_day,
        gate_reasons,
        signal_result.report_path if signal_result else None,
        reconciliation_report,
        order_plan_report,
        submission_report,
        submitted_orders,
        open_orders,
    )
    return {"report_path": report_path, "gate_reasons": gate_reasons, "submitted_orders": submitted_orders}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Alpaca Paper daily trading loop.")
    parser.add_argument("--policy", default="config/alpaca_paper_order_submission_policy.yaml")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--positions", default="data/positions.csv")
    parser.add_argument("--force", action="store_true", help="Override the same-day completion guard.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_daily_paper_loop(args.policy, args.output_dir, args.positions, force=args.force)
    print(f"alpaca_daily_paper_loop_report: {result['report_path']}")
    print(f"submitted_orders: {result['submitted_orders']}")
    print(f"gate_reasons: {', '.join(result['gate_reasons']) if result['gate_reasons'] else 'None'}")


if __name__ == "__main__":
    main()
