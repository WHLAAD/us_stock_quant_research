import pandas as pd

from alpaca_paper_order_planner import build_paper_order_plan, run_order_planner


def test_order_plan_builds_buys_but_blocks_pending_ledger():
    reconciliation = pd.DataFrame(
        [
            {"symbol": "AAPL", "alpaca_quantity": 0.0},
            {"symbol": "MSFT", "alpaca_quantity": 0.0},
        ]
    )
    ledger = pd.DataFrame(
        [
            {"date": "2026-05-29", "strategy": "s", "symbol": "AAPL", "side": "BUY", "estimated_quantity": 1, "delta_value": 8000.0, "review_only": False, "human_decision": "PENDING", "execution_authorized": False, "order_routed": False},
            {"date": "2026-05-29", "strategy": "s", "symbol": "MSFT", "side": "BUY", "estimated_quantity": 1, "delta_value": 8000.0, "review_only": False, "human_decision": "PENDING", "execution_authorized": False, "order_routed": False},
        ]
    )

    plan, reasons = build_paper_order_plan(reconciliation, ledger, 100000)

    assert set(plan["action"]) == {"PLAN_ORDER"}
    assert len(plan) == 2
    assert "2 ledger rows are not human approved" in reasons
    assert "2 ledger rows are not execution authorized" in reasons


def test_order_plan_skips_sell_without_alpaca_position():
    reconciliation = pd.DataFrame([{"symbol": "MU", "alpaca_quantity": 0.0}])
    ledger = pd.DataFrame(
        [
            {"date": "2026-05-29", "strategy": "s", "symbol": "MU", "side": "SELL", "estimated_quantity": 1, "delta_value": -8000.0, "review_only": False, "human_decision": "APPROVED", "execution_authorized": True, "order_routed": False},
        ]
    )

    plan, reasons = build_paper_order_plan(reconciliation, ledger, 100000)

    assert plan.iloc[0]["action"] == "SKIP_NO_ALPACA_POSITION"
    assert reasons == []


def test_run_order_planner_writes_blocked_report(tmp_path):
    reconciliation_path = tmp_path / "recon.csv"
    ledger_path = tmp_path / "ledger.csv"
    account_report_path = tmp_path / "account.md"
    reconciliation_path.write_text("symbol,alpaca_quantity\nAAPL,0\n", encoding="utf-8")
    ledger_path.write_text(
        "date,strategy,symbol,side,estimated_quantity,delta_value,review_only,human_decision,execution_authorized,order_routed\n"
        "2026-05-29,s,AAPL,BUY,1,8000,False,PENDING,False,False\n",
        encoding="utf-8",
    )
    account_report_path.write_text("## Account Snapshot\n- equity: 100000.00\n\n## Positions\n", encoding="utf-8")

    result = run_order_planner(reconciliation_path, ledger_path, account_report_path, tmp_path)

    text = result["report_path"].read_text(encoding="utf-8")
    assert result["csv_path"].exists()
    assert "ready_for_paper_order_submission: False" in text
    assert "submitted_orders: 0" in text
