import pandas as pd

from alpaca_account_reconciliation import (
    build_position_reconciliation,
    load_account_snapshot_from_report,
    load_alpaca_positions_from_report,
    run_reconciliation,
)


def test_load_account_and_empty_positions_from_report(tmp_path):
    report = tmp_path / "account.md"
    report.write_text(
        "# Report\n\n"
        "## Account Snapshot\n"
        "- account_id: acct-1\n"
        "- status: ACTIVE\n"
        "- cash: 100.00\n"
        "- portfolio_value: 100.00\n"
        "- buying_power: 200.00\n"
        "- equity: 100.00\n"
        "- pattern_day_trader: False\n\n"
        "## Positions\n"
        "| symbol | quantity | market value | current price | avg entry price |\n"
        "|---|---:|---:|---:|---:|\n",
        encoding="utf-8",
    )

    account = load_account_snapshot_from_report(report)
    positions = load_alpaca_positions_from_report(report)

    assert account["account_id"] == "acct-1"
    assert account["equity"] == 100.0
    assert positions.empty


def test_build_position_reconciliation_includes_targets_and_review_rows():
    targets = pd.DataFrame([{"symbol": "AAPL", "target_weight": 0.08}])
    ledger = pd.DataFrame(
        [
            {"symbol": "AAPL", "side": "BUY", "estimated_quantity": 1, "review_only": False, "human_decision": "PENDING", "execution_authorized": False, "order_routed": False},
            {"symbol": "ARM", "side": "REVIEW_SELL", "estimated_quantity": 1, "review_only": True, "human_decision": "PENDING", "execution_authorized": False, "order_routed": False},
        ]
    )

    reconciliation = build_position_reconciliation(pd.DataFrame(), targets, ledger, 100000)

    assert set(reconciliation["symbol"]) == {"AAPL", "ARM"}
    assert reconciliation.set_index("symbol").loc["AAPL", "weight_gap"] == 0.08
    assert bool(reconciliation.set_index("symbol").loc["ARM", "review_only"]) is True


def test_run_reconciliation_writes_report_and_csv(tmp_path):
    account_report = tmp_path / "account.md"
    targets = tmp_path / "targets.csv"
    ledger = tmp_path / "ledger.csv"
    account_report.write_text(
        "# Report\n\n"
        "## Account Snapshot\n"
        "- account_id: acct-1\n"
        "- status: ACTIVE\n"
        "- cash: 100000.00\n"
        "- portfolio_value: 100000.00\n"
        "- buying_power: 200000.00\n"
        "- equity: 100000.00\n"
        "- pattern_day_trader: False\n\n"
        "## Positions\n"
        "| symbol | quantity | market value | current price | avg entry price |\n"
        "|---|---:|---:|---:|---:|\n",
        encoding="utf-8",
    )
    targets.write_text("date,strategy,symbol,target_weight\n2026-05-29,s,AAPL,0.08\n", encoding="utf-8")
    ledger.write_text(
        "date,strategy,symbol,side,estimated_quantity,current_weight,target_weight,delta_value,review_only,reason,human_decision,reviewer,decision_timestamp,decision_notes,execution_authorized,order_routed,broker_order_id\n"
        "2026-05-29,s,AAPL,BUY,1,0,0.08,8000,False,strategy_target,PENDING,,,,False,False,\n",
        encoding="utf-8",
    )

    result = run_reconciliation(account_report, targets, ledger, tmp_path)

    text = result["report_path"].read_text(encoding="utf-8")
    assert result["csv_path"].exists()
    assert "ready_for_order_submission: False" in text
    assert "sells_without_alpaca_position" in text
    assert "No order submission" in text
