from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


MAX_SINGLE_ORDER_VALUE_PCT = 0.10
MAX_TOTAL_ORDER_VALUE_PCT = 0.80


def _first_row(frame: pd.DataFrame, symbol: str) -> pd.Series | None:
    if symbol not in frame.index:
        return None
    row = frame.loc[symbol]
    if isinstance(row, pd.DataFrame):
        return row.iloc[0]
    return row


def load_account_equity(account_report_path: str | Path) -> float:
    text = Path(account_report_path).read_text(encoding="utf-8")
    in_account = False
    for line in text.splitlines():
        if line.strip() == "## Account Snapshot":
            in_account = True
            continue
        if in_account and line.startswith("## "):
            break
        if in_account and line.startswith("- equity:"):
            return float(line.split(":", 1)[1].strip())
    raise ValueError("Could not find account equity in account report.")


def build_paper_order_plan(
    reconciliation: pd.DataFrame,
    dry_run_ledger: pd.DataFrame,
    account_equity: float,
    require_human_approval: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    reasons: list[str] = []
    if account_equity <= 0:
        reasons.append("account equity must be positive")
    pending = dry_run_ledger[dry_run_ledger["human_decision"].astype(str).str.upper() != "APPROVED"]
    unauthorized = dry_run_ledger[~dry_run_ledger["execution_authorized"].astype(bool)]
    routed = dry_run_ledger[dry_run_ledger["order_routed"].astype(bool)]
    if require_human_approval and not pending.empty:
        reasons.append(f"{len(pending)} ledger rows are not human approved")
    if require_human_approval and not unauthorized.empty:
        reasons.append(f"{len(unauthorized)} ledger rows are not execution authorized")
    if not routed.empty:
        reasons.append(f"{len(routed)} ledger rows were already routed")

    ledger = dry_run_ledger.copy()
    recon = reconciliation.set_index("symbol")
    rows = []
    for _, row in ledger.iterrows():
        symbol = str(row["symbol"])
        ledger_side = str(row["side"]).upper()
        ledger_quantity = int(row["estimated_quantity"])
        ledger_delta_value = float(row["delta_value"])
        review_only = bool(row["review_only"])
        recon_row = _first_row(recon, symbol)
        alpaca_quantity = 0.0 if recon_row is None else float(recon_row.get("alpaca_quantity", 0.0))
        price = 0.0 if recon_row is None else float(recon_row.get("alpaca_current_price", 0.0))
        reconciliation_gap = None if recon_row is None else recon_row.get("weight_gap", None)
        target_delta_value = (
            ledger_delta_value
            if reconciliation_gap is None or pd.isna(reconciliation_gap)
            else float(reconciliation_gap) * account_equity
        )
        if price <= 0 and ledger_quantity > 0:
            price = abs(ledger_delta_value) / ledger_quantity
        side = "BUY" if target_delta_value > 0 else "SELL" if target_delta_value < 0 else ledger_side
        quantity = int(abs(target_delta_value) / price) if price > 0 else 0
        if review_only:
            action = "SKIP_REVIEW_ONLY"
            planned_quantity = 0
        elif side == "SELL" and alpaca_quantity <= 0.0:
            action = "SKIP_NO_ALPACA_POSITION"
            planned_quantity = 0
        elif side not in {"BUY", "SELL"}:
            action = "SKIP_UNSUPPORTED_SIDE"
            planned_quantity = 0
        elif price <= 0:
            action = "SKIP_NO_PRICE"
            planned_quantity = 0
        elif quantity <= 0:
            action = "SKIP_SMALL_GAP"
            planned_quantity = 0
        else:
            action = "PLAN_ORDER"
            planned_quantity = min(quantity, int(alpaca_quantity)) if side == "SELL" else quantity
        rows.append(
            {
                "date": row["date"],
                "strategy": row["strategy"],
                "symbol": symbol,
                "side": side,
                "planned_quantity": planned_quantity,
                "delta_value": target_delta_value,
                "planned_order_value_pct": abs(target_delta_value) / account_equity if account_equity > 0 else 0.0,
                "action": action,
                "human_decision": row["human_decision"],
                "execution_authorized": bool(row["execution_authorized"]),
                "order_routed": bool(row["order_routed"]),
            }
        )
    plan = pd.DataFrame(rows)
    executable = plan[plan["action"] == "PLAN_ORDER"]
    if not executable.empty:
        max_single = float(executable["planned_order_value_pct"].max())
        total = float(executable["planned_order_value_pct"].sum())
        if max_single > MAX_SINGLE_ORDER_VALUE_PCT:
            reasons.append(f"max single planned order value pct {max_single:.6f} exceeds {MAX_SINGLE_ORDER_VALUE_PCT:.6f}")
        if total > MAX_TOTAL_ORDER_VALUE_PCT + 1e-12:
            reasons.append(f"total planned order value pct {total:.6f} exceeds {MAX_TOTAL_ORDER_VALUE_PCT:.6f}")
    return plan, reasons


def write_order_plan_report(
    path: str | Path,
    plan: pd.DataFrame,
    gate_reasons: list[str],
) -> Path:
    executable = plan[plan["action"] == "PLAN_ORDER"] if not plan.empty else pd.DataFrame()
    lines = [
        "# Alpaca Paper Order Plan",
        "",
        "This plan is generated from read-only Alpaca reconciliation and local dry-run ledger rows. It does not submit orders.",
        "",
        "## Gate",
        f"- ready_for_paper_order_submission: {not gate_reasons}",
        f"- gate_reasons: {', '.join(gate_reasons) if gate_reasons else 'None'}",
        f"- planned_orders: {len(executable)}",
        f"- submitted_orders: 0",
        f"- order_routing: False",
        "",
        "## Planned Rows",
        "| symbol | side | quantity | value pct | action | human decision | execution authorized |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for _, row in plan.iterrows():
        lines.append(
            f"| {row['symbol']} | {row['side']} | {int(row['planned_quantity'])} | "
            f"{float(row['planned_order_value_pct']):.6f} | {row['action']} | {row['human_decision']} | {bool(row['execution_authorized'])} |"
        )
    lines.extend(
        [
            "",
            "## Safety",
            "- No order submission.",
            "- No live trading.",
            "- No automatic execution.",
            "- A separate submission command and policy approval are required before any paper orders can be sent.",
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_order_planner(
    reconciliation_path: str | Path,
    dry_run_ledger_path: str | Path,
    account_report_path: str | Path,
    output_dir: str | Path = "reports",
) -> dict[str, Path | list[str]]:
    reconciliation = pd.read_csv(reconciliation_path)
    dry_run_ledger = pd.read_csv(dry_run_ledger_path)
    account_equity = load_account_equity(account_report_path)
    plan, gate_reasons = build_paper_order_plan(reconciliation, dry_run_ledger, account_equity)
    output_dir = Path(output_dir)
    csv_path = output_dir / "alpaca_paper_order_plan.csv"
    report_path = output_dir / "alpaca_paper_order_plan.md"
    plan.to_csv(csv_path, index=False)
    write_order_plan_report(report_path, plan, gate_reasons)
    return {"csv_path": csv_path, "report_path": report_path, "gate_reasons": gate_reasons}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a paper order plan without submitting orders.")
    parser.add_argument("--reconciliation", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--account-report", required=True)
    parser.add_argument("--output-dir", default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_order_planner(args.reconciliation, args.ledger, args.account_report, args.output_dir)
    print(f"alpaca_paper_order_plan_report: {result['report_path']}")
    print(f"alpaca_paper_order_plan_csv: {result['csv_path']}")
    print(f"gate_reasons: {', '.join(result['gate_reasons']) if result['gate_reasons'] else 'None'}")


if __name__ == "__main__":
    main()
