from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def load_account_snapshot_from_report(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    snapshot: dict[str, Any] = {}
    in_account = False
    for line in text.splitlines():
        if line.strip() == "## Account Snapshot":
            in_account = True
            continue
        if in_account and line.startswith("## "):
            break
        if in_account and line.startswith("- "):
            key, value = line[2:].split(":", 1)
            snapshot[key.strip()] = value.strip()
    for key in ["cash", "portfolio_value", "buying_power", "equity"]:
        if key in snapshot:
            snapshot[key] = float(snapshot[key])
    if "pattern_day_trader" in snapshot:
        snapshot["pattern_day_trader"] = snapshot["pattern_day_trader"] == "True"
    return snapshot


def load_alpaca_positions_from_report(path: str | Path) -> pd.DataFrame:
    text = Path(path).read_text(encoding="utf-8")
    rows = []
    in_positions = False
    for line in text.splitlines():
        if line.strip() == "## Positions":
            in_positions = True
            continue
        if in_positions and line.startswith("## "):
            break
        if not in_positions or not line.startswith("|") or line.startswith("|---") or "symbol" in line:
            continue
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) != 5:
            continue
        rows.append(
            {
                "symbol": parts[0],
                "alpaca_quantity": float(parts[1]),
                "alpaca_market_value": float(parts[2]),
                "alpaca_current_price": float(parts[3]),
                "alpaca_average_entry_price": float(parts[4]),
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "alpaca_quantity", "alpaca_market_value", "alpaca_current_price", "alpaca_average_entry_price"])


def build_position_reconciliation(
    alpaca_positions: pd.DataFrame,
    target_weights: pd.DataFrame,
    dry_run_ledger: pd.DataFrame,
    account_equity: float,
) -> pd.DataFrame:
    target = target_weights[["symbol", "target_weight"]].copy()
    ledger = dry_run_ledger[["symbol", "side", "estimated_quantity", "review_only", "human_decision", "execution_authorized", "order_routed"]].copy()
    alpaca = alpaca_positions.copy()
    if alpaca.empty:
        alpaca = pd.DataFrame(columns=["symbol", "alpaca_quantity", "alpaca_market_value", "alpaca_current_price", "alpaca_average_entry_price"])
    rename_map = {
        "quantity": "alpaca_quantity",
        "market_value": "alpaca_market_value",
        "current_price": "alpaca_current_price",
        "average_entry_price": "alpaca_average_entry_price",
    }
    alpaca = alpaca.rename(columns={source: target for source, target in rename_map.items() if source in alpaca.columns and target not in alpaca.columns})
    for column in ["alpaca_quantity", "alpaca_market_value", "alpaca_current_price", "alpaca_average_entry_price"]:
        if column not in alpaca.columns:
            alpaca[column] = 0.0
    symbols = sorted(set(target["symbol"].astype(str)).union(ledger["symbol"].astype(str)).union(alpaca["symbol"].astype(str)))
    rows = []
    target_index = target.set_index("symbol") if not target.empty else pd.DataFrame()
    ledger_index = ledger.set_index("symbol") if not ledger.empty else pd.DataFrame()
    alpaca_index = alpaca.set_index("symbol") if not alpaca.empty else pd.DataFrame()
    for symbol in symbols:
        target_weight = float(target_index.loc[symbol, "target_weight"]) if symbol in target_index.index else 0.0
        alpaca_quantity = float(alpaca_index.loc[symbol, "alpaca_quantity"]) if symbol in alpaca_index.index else 0.0
        alpaca_market_value = float(alpaca_index.loc[symbol, "alpaca_market_value"]) if symbol in alpaca_index.index else 0.0
        current_weight = alpaca_market_value / account_equity if account_equity > 0 else 0.0
        ledger_row = ledger_index.loc[symbol] if symbol in ledger_index.index else None
        rows.append(
            {
                "symbol": symbol,
                "alpaca_quantity": alpaca_quantity,
                "alpaca_market_value": alpaca_market_value,
                "alpaca_current_price": float(alpaca_index.loc[symbol, "alpaca_current_price"]) if symbol in alpaca_index.index else 0.0,
                "alpaca_average_entry_price": float(alpaca_index.loc[symbol, "alpaca_average_entry_price"]) if symbol in alpaca_index.index else 0.0,
                "alpaca_weight": current_weight,
                "target_weight": target_weight,
                "weight_gap": target_weight - current_weight,
                "ledger_side": "" if ledger_row is None else str(ledger_row["side"]),
                "ledger_estimated_quantity": 0 if ledger_row is None else int(ledger_row["estimated_quantity"]),
                "review_only": False if ledger_row is None else bool(ledger_row["review_only"]),
                "human_decision": "" if ledger_row is None else str(ledger_row["human_decision"]),
                "execution_authorized": False if ledger_row is None else bool(ledger_row["execution_authorized"]),
                "order_routed": False if ledger_row is None else bool(ledger_row["order_routed"]),
            }
        )
    return pd.DataFrame(rows)


def write_reconciliation_report(
    path: str | Path,
    account: dict[str, Any],
    reconciliation: pd.DataFrame,
    target_weights: pd.DataFrame,
    dry_run_ledger: pd.DataFrame,
) -> Path:
    strategy_targets = int(len(target_weights))
    pending_ledger = int((dry_run_ledger["human_decision"].astype(str).str.upper() == "PENDING").sum()) if not dry_run_ledger.empty else 0
    routed_orders = int(dry_run_ledger["order_routed"].astype(bool).sum()) if not dry_run_ledger.empty else 0
    alpaca_nonzero_positions = int((reconciliation["alpaca_quantity"].astype(float) != 0.0).sum()) if not reconciliation.empty else 0
    sells_without_position = reconciliation[
        reconciliation["ledger_side"].astype(str).str.upper().eq("SELL") & (reconciliation["alpaca_quantity"].astype(float) <= 0.0)
    ]
    review_cleanup_without_position = reconciliation[
        reconciliation["ledger_side"].astype(str).str.upper().eq("REVIEW_SELL") & (reconciliation["alpaca_quantity"].astype(float) <= 0.0)
    ]
    lines = [
        "# Alpaca Account Reconciliation",
        "",
        "This reconciliation compares read-only Alpaca Paper account state against local offline targets and dry-run ledger rows. It does not submit orders.",
        "",
        "## Account",
        f"- account_id: {account.get('account_id', '')}",
        f"- status: {account.get('status', '')}",
        f"- cash: {float(account.get('cash', 0.0)):.2f}",
        f"- portfolio_value: {float(account.get('portfolio_value', 0.0)):.2f}",
        f"- buying_power: {float(account.get('buying_power', 0.0)):.2f}",
        f"- equity: {float(account.get('equity', 0.0)):.2f}",
        "",
        "## Summary",
        f"- strategy_target_rows: {strategy_targets}",
        f"- alpaca_nonzero_positions: {alpaca_nonzero_positions}",
        f"- dry_run_ledger_rows: {len(dry_run_ledger)}",
        f"- pending_ledger_rows: {pending_ledger}",
        f"- routed_orders: {routed_orders}",
        f"- sells_without_alpaca_position: {len(sells_without_position)}",
        f"- review_cleanup_without_alpaca_position: {len(review_cleanup_without_position)}",
        f"- ready_for_order_submission: False",
        "",
        "## Position Reconciliation",
        "| symbol | alpaca qty | alpaca weight | target weight | weight gap | ledger side | review only | human decision | routed |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for _, row in reconciliation.iterrows():
        lines.append(
            f"| {row['symbol']} | {float(row['alpaca_quantity']):.6f} | {float(row['alpaca_weight']):.6f} | "
            f"{float(row['target_weight']):.6f} | {float(row['weight_gap']):.6f} | {row['ledger_side']} | "
            f"{bool(row['review_only'])} | {row['human_decision']} | {bool(row['order_routed'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- Alpaca Paper positions are the external read-only source of truth.",
            "- Local offline targets are desired research targets only.",
            "- Dry-run ledger rows remain pending and are not submitted orders.",
            "- A difference between Alpaca positions and target weights is expected before any manual or paper execution cycle.",
            "- SELL or REVIEW_SELL rows with no Alpaca position must be filtered or converted to no-op before any future paper order planning.",
            "",
            "## Safety",
            "- No order submission.",
            "- No live trading.",
            "- No automatic execution.",
            "- Reconciliation is informational only.",
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_reconciliation(
    account_report_path: str | Path,
    target_weights_path: str | Path,
    dry_run_ledger_path: str | Path,
    output_dir: str | Path = "reports",
) -> dict[str, Path]:
    account = load_account_snapshot_from_report(account_report_path)
    alpaca_positions = load_alpaca_positions_from_report(account_report_path)
    target_weights = pd.read_csv(target_weights_path)
    dry_run_ledger = pd.read_csv(dry_run_ledger_path)
    reconciliation = build_position_reconciliation(alpaca_positions, target_weights, dry_run_ledger, float(account.get("equity", 0.0)))
    output_dir = Path(output_dir)
    report_path = output_dir / "alpaca_account_reconciliation.md"
    csv_path = output_dir / "alpaca_account_reconciliation.csv"
    reconciliation.to_csv(csv_path, index=False)
    write_reconciliation_report(report_path, account, reconciliation, target_weights, dry_run_ledger)
    return {"report_path": report_path, "csv_path": csv_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconcile Alpaca read-only account state with offline signal artifacts.")
    parser.add_argument("--account-report", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--output-dir", default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_reconciliation(args.account_report, args.targets, args.ledger, args.output_dir)
    print(f"alpaca_account_reconciliation_report: {result['report_path']}")
    print(f"alpaca_account_reconciliation_csv: {result['csv_path']}")


if __name__ == "__main__":
    main()
