from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from quant_us.config import Config
from quant_us.data import load_yfinance_ohlcv
from quant_us.kronos_signal import (
    KronosSignalConfig,
    apply_kronos_adjustment,
    disabled_kronos_diagnostics,
    run_kronos_batch_forecast,
)
from quant_us.signals import (
    MAX_MONTHLY_LOSS,
    MAX_RISK_ON_EXPOSURE,
    STOP_BUFFER,
    indicator_exposure,
    technical_state,
)
from quant_us.signals import load_price_matrix
from quant_us.signals import DEFAULT_EQUITY_MOMENTUM_SYMBOLS


STRATEGY_NAME = "tech10_monthly_loss_constrained"
RISK_INDICATOR = "QQQ"
MAX_SINGLE_NAME_WEIGHT = 0.10
DEFAULT_POSITIONS_PATH = "data/positions.csv"
MAX_DATA_AGE_CALENDAR_DAYS = 5
MAX_STRATEGY_ORDER_VALUE_PCT = 0.25
MAX_STRATEGY_TURNOVER_PCT = 1.00


@dataclass(frozen=True)
class OfflineSignalResult:
    report_path: Path
    target_weights_path: Path
    rebalance_path: Path
    audit_path: Path
    dry_run_ledger_path: Path
    operational_risk_path: Path
    signal: dict[str, Any]
    target_weights: pd.DataFrame
    rebalance: pd.DataFrame
    audit: dict[str, bool]
    position_snapshot: pd.DataFrame
    dry_run_ledger: pd.DataFrame
    operational_risk: pd.DataFrame


@dataclass(frozen=True)
class ManualPortfolio:
    positions: pd.Series
    all_positions: pd.Series
    cash: float | None = None
    month_start_equity: float | None = None


def load_manual_portfolio(path: str | Path | None, symbols: list[str]) -> ManualPortfolio:
    if path is None:
        empty = pd.Series(0.0, index=symbols)
        return ManualPortfolio(positions=empty, all_positions=empty)
    frame = pd.read_csv(path)
    required = {"symbol", "quantity"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Positions CSV is missing required columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["symbol"] = frame["symbol"].astype(str).str.upper()
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="raise")
    all_positions = frame.groupby("symbol")["quantity"].sum().astype(float)
    positions = all_positions.reindex(symbols).fillna(0.0).astype(float)
    cash = _first_optional_float(frame, "cash")
    month_start_equity = _first_optional_float(frame, "month_start_equity")
    return ManualPortfolio(positions=positions, all_positions=all_positions, cash=cash, month_start_equity=month_start_equity)


def load_positions(path: str | Path | None, symbols: list[str]) -> pd.Series:
    return load_manual_portfolio(path, symbols).positions


def priced_manual_strategy_symbols(base_symbols: list[str], all_positions: pd.Series, prices: pd.DataFrame, run_date: pd.Timestamp) -> list[str]:
    symbols = list(dict.fromkeys(base_symbols))
    for symbol in all_positions.index:
        symbol = str(symbol)
        if symbol in symbols:
            continue
        if symbol in prices.columns and pd.notna(prices.at[run_date, symbol]):
            symbols.append(symbol)
    return symbols


def priced_manual_cleanup_symbols(base_symbols: list[str], all_positions: pd.Series, prices: pd.DataFrame, run_date: pd.Timestamp) -> list[str]:
    base = set(base_symbols)
    cleanup: list[str] = []
    for symbol, quantity in all_positions.items():
        symbol = str(symbol)
        if symbol in base or float(quantity) == 0.0:
            continue
        if symbol in prices.columns and pd.notna(prices.at[run_date, symbol]):
            cleanup.append(symbol)
    return cleanup


def _first_optional_float(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.iloc[0])


def latest_signal_date(prices: pd.DataFrame, as_of: str | None = None) -> pd.Timestamp:
    if prices.empty:
        raise ValueError("No prices available for offline signal generation.")
    if as_of is None:
        return pd.Timestamp(prices.index.max())
    as_of_timestamp = pd.Timestamp(as_of)
    eligible = prices.loc[:as_of_timestamp]
    if eligible.empty:
        raise ValueError(f"No prices available on or before {as_of}.")
    return pd.Timestamp(eligible.index.max())


def data_freshness(latest_date: pd.Timestamp, today: date | None = None, max_age_days: int = MAX_DATA_AGE_CALENDAR_DAYS) -> dict[str, Any]:
    today_date = today or date.today()
    age_days = (today_date - pd.Timestamp(latest_date).date()).days
    return {
        "latest_market_date": pd.Timestamp(latest_date).date().isoformat(),
        "today": today_date.isoformat(),
        "data_age_calendar_days": int(age_days),
        "max_data_age_calendar_days": int(max_age_days),
        "market_data_fresh_enough": 0 <= age_days <= int(max_age_days),
    }


def qqq_ohlcv_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices[RISK_INDICATOR].astype(float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adj_close": close,
            "volume": 1_000_000,
        },
        index=prices.index,
    )


def load_optional_extra_prices(
    symbols: list[str],
    start_date: str,
    end_date: str | None,
    cache_dir: str | Path,
    price_mode: str,
    refresh_latest: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    prices: dict[str, pd.Series] = {}
    missing: list[str] = []
    for symbol in symbols:
        try:
            frame = load_yfinance_ohlcv(symbol, start_date=start_date, end_date=end_date, cache_dir=cache_dir, use_cache=True, refresh_latest=refresh_latest)
        except Exception:
            missing.append(symbol)
            continue
        if price_mode not in frame.columns:
            missing.append(symbol)
            continue
        prices[symbol] = frame[price_mode]
    return pd.DataFrame(prices).sort_index(), missing


def position_snapshot(
    all_positions: pd.Series,
    prices: pd.DataFrame,
    run_date: pd.Timestamp,
    cash: float,
    strategy_symbols: list[str],
) -> tuple[pd.DataFrame, float, list[str]]:
    latest_prices = prices.reindex(columns=list(all_positions.index)).loc[run_date]
    rows = []
    missing_prices: list[str] = []
    total_value = 0.0
    for symbol, quantity in all_positions.items():
        price = latest_prices.get(symbol, pd.NA)
        has_price = pd.notna(price)
        if not has_price and float(quantity) != 0.0:
            missing_prices.append(str(symbol))
        market_value = float(quantity) * float(price) if has_price else pd.NA
        if has_price:
            total_value += float(market_value)
        rows.append(
            {
                "symbol": str(symbol),
                "quantity": float(quantity),
                "latest_price": float(price) if has_price else pd.NA,
                "market_value": market_value,
                "in_strategy_universe": str(symbol) in strategy_symbols,
            }
        )
    snapshot = pd.DataFrame(rows)
    equity = float(cash + total_value)
    if not snapshot.empty:
        snapshot["portfolio_weight"] = snapshot["market_value"].fillna(0.0) / equity if equity > 0 else 0.0
    return snapshot, equity, missing_prices


def build_signal_state(
    prices: pd.DataFrame,
    qqq_ohlcv: pd.DataFrame,
    as_of: str | None = None,
    current_equity: float = 100000.0,
    month_start_equity: float | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    run_date = latest_signal_date(prices, as_of)
    freshness = data_freshness(run_date, today)
    state = technical_state(qqq_ohlcv).reindex(prices.index).ffill()
    indicator_row = state.loc[run_date]
    raw_exposure, indicator_score = indicator_exposure(indicator_row, MAX_RISK_ON_EXPOSURE)
    month_start = float(current_equity if month_start_equity is None else month_start_equity)
    month_start_source = "current_equity_default" if month_start_equity is None else "manual_input"
    mtd_return = float(current_equity / month_start - 1.0) if month_start > 0 else 0.0
    monthly_stop_active = mtd_return <= MAX_MONTHLY_LOSS + STOP_BUFFER
    target_exposure = 0.0 if monthly_stop_active else raw_exposure
    risk_on = bool(indicator_row["qqq_close"] > indicator_row["ma_200"]) if pd.notna(indicator_row["ma_200"]) else True
    return {
        "date": run_date.date().isoformat(),
        "risk_indicator": RISK_INDICATOR,
        "risk_indicator_close": float(indicator_row["qqq_close"]),
        "risk_indicator_ma": float(indicator_row["ma_200"]) if pd.notna(indicator_row["ma_200"]) else None,
        "risk_indicator_ma_window": 200,
        "macd": float(indicator_row["macd"]) if pd.notna(indicator_row["macd"]) else None,
        "macd_signal": float(indicator_row["macd_signal"]) if pd.notna(indicator_row["macd_signal"]) else None,
        "rsi_14": float(indicator_row["rsi_14"]) if pd.notna(indicator_row["rsi_14"]) else None,
        "boll_mid": float(indicator_row["boll_mid"]) if pd.notna(indicator_row["boll_mid"]) else None,
        "boll_upper": float(indicator_row["boll_upper"]) if pd.notna(indicator_row["boll_upper"]) else None,
        "boll_lower": float(indicator_row["boll_lower"]) if pd.notna(indicator_row["boll_lower"]) else None,
        "atr_pct_14": float(indicator_row["atr_pct_14"]) if pd.notna(indicator_row["atr_pct_14"]) else None,
        "volume_profile_price_60": float(indicator_row["volume_profile_price_60"]) if pd.notna(indicator_row["volume_profile_price_60"]) else None,
        "risk_on": risk_on,
        "raw_indicator_exposure": raw_exposure,
        "target_exposure": target_exposure,
        "max_risk_on_exposure": MAX_RISK_ON_EXPOSURE,
        "indicator_score": indicator_score,
        "month_start_equity": month_start,
        "month_start_equity_source": month_start_source,
        "current_equity": float(current_equity),
        "month_to_date_return": mtd_return,
        "monthly_loss_floor": MAX_MONTHLY_LOSS,
        "monthly_stop_active": monthly_stop_active,
        **freshness,
    }


def target_weight_frame(symbols: list[str], signal_state: dict[str, Any]) -> pd.DataFrame:
    per_symbol_weight = float(signal_state["target_exposure"]) / len(symbols)
    rows = [
        {
            "date": signal_state["date"],
            "strategy": STRATEGY_NAME,
            "symbol": symbol,
            "target_weight": per_symbol_weight,
            "risk_on": bool(signal_state["risk_on"]),
            "target_exposure": float(signal_state["target_exposure"]),
            "monthly_stop_active": bool(signal_state["monthly_stop_active"]),
            "indicator_score": int(signal_state["indicator_score"]),
        }
        for symbol in symbols
    ]
    return pd.DataFrame(rows)


def build_rebalance_frame(
    prices: pd.DataFrame,
    signal_state: dict[str, Any],
    target_weights: pd.DataFrame,
    positions: pd.Series,
    cash: float,
    account_equity: float | None = None,
) -> pd.DataFrame:
    symbols = target_weights["symbol"].tolist()
    run_date = pd.Timestamp(signal_state["date"])
    latest_prices = prices.loc[run_date, symbols].astype(float)
    current_values = positions.reindex(symbols).fillna(0.0) * latest_prices
    equity = float(cash + current_values.sum()) if account_equity is None else float(account_equity)
    target = target_weights.set_index("symbol")["target_weight"].astype(float)
    rows = []
    for symbol in symbols:
        current_quantity = float(positions.get(symbol, 0.0))
        latest_price = float(latest_prices[symbol])
        current_value = float(current_values[symbol])
        current_weight = current_value / equity if equity > 0 else 0.0
        target_weight = float(target[symbol])
        target_value = target_weight * equity
        delta_value = target_value - current_value
        if abs(delta_value) < latest_price:
            side = "HOLD"
            estimated_quantity = 0
        else:
            side = "BUY" if delta_value > 0 else "SELL"
            estimated_quantity = int(abs(delta_value) / latest_price)
        rows.append(
            {
                "date": signal_state["date"],
                "symbol": symbol,
                "latest_price": latest_price,
                "current_quantity": current_quantity,
                "current_weight": current_weight,
                "target_weight": target_weight,
                "current_value": current_value,
                "target_value": target_value,
                "delta_value": delta_value,
                "side": side,
                "estimated_quantity": estimated_quantity,
                "review_only": False,
                "reason": "strategy_target",
            }
        )
    return pd.DataFrame(rows)


def build_cleanup_review_frame(
    prices: pd.DataFrame,
    signal_state: dict[str, Any],
    cleanup_symbols: list[str],
    all_positions: pd.Series,
    account_equity: float,
) -> pd.DataFrame:
    rows = []
    run_date = pd.Timestamp(signal_state["date"])
    for symbol in cleanup_symbols:
        quantity = float(all_positions.get(symbol, 0.0))
        latest_price = float(prices.at[run_date, symbol])
        current_value = quantity * latest_price
        current_weight = current_value / account_equity if account_equity > 0 else 0.0
        estimated_quantity = int(abs(quantity))
        rows.append(
            {
                "date": signal_state["date"],
                "symbol": symbol,
                "latest_price": latest_price,
                "current_quantity": quantity,
                "current_weight": current_weight,
                "target_weight": 0.0,
                "current_value": current_value,
                "target_value": 0.0,
                "delta_value": -current_value,
                "side": "REVIEW_SELL",
                "estimated_quantity": estimated_quantity,
                "review_only": True,
                "reason": "manual_position_not_in_strategy_universe",
            }
        )
    return pd.DataFrame(rows)


def build_dry_run_ledger(rebalance: pd.DataFrame, signal_state: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for _, row in rebalance.iterrows():
        rows.append(
            {
                "date": signal_state["date"],
                "strategy": STRATEGY_NAME,
                "symbol": row["symbol"],
                "side": row["side"],
                "estimated_quantity": int(row["estimated_quantity"]),
                "current_weight": float(row["current_weight"]),
                "target_weight": float(row["target_weight"]),
                "delta_value": float(row["delta_value"]),
                "review_only": bool(row.get("review_only", False)),
                "reason": row.get("reason", ""),
                "human_decision": "PENDING",
                "reviewer": "",
                "decision_timestamp": "",
                "decision_notes": "",
                "execution_authorized": False,
                "order_routed": False,
                "broker_order_id": "",
            }
        )
    return pd.DataFrame(rows)


def build_operational_risk_checks(
    signal_state: dict[str, Any],
    target_weights: pd.DataFrame,
    rebalance: pd.DataFrame,
    audit: dict[str, bool],
    account_equity: float,
    approved_symbols: list[str],
) -> pd.DataFrame:
    approved = set(approved_symbols)
    strategy_rows = rebalance[~rebalance.get("review_only", False).astype(bool)]
    cleanup_rows = rebalance[rebalance.get("review_only", False).astype(bool)]
    max_strategy_order_pct = 0.0
    strategy_turnover_pct = 0.0
    if account_equity > 0 and not strategy_rows.empty:
        max_strategy_order_pct = float(strategy_rows["delta_value"].abs().max() / account_equity)
        strategy_turnover_pct = float(strategy_rows["delta_value"].abs().sum() / account_equity)
    cleanup_review_only = True
    if not cleanup_rows.empty:
        cleanup_review_only = bool((cleanup_rows["review_only"].astype(bool)).all() and (cleanup_rows["target_weight"].astype(float) == 0.0).all())
    rows = [
        {
            "check": "market_data_fresh_enough",
            "passed": bool(audit.get("market_data_fresh_enough", False)),
            "severity": "P0",
            "observed_value": signal_state["data_age_calendar_days"],
            "limit": signal_state["max_data_age_calendar_days"],
            "notes": "Latest market date must be within the offline freshness limit.",
        },
        {
            "check": "kronos_forecast_ready",
            "passed": bool(audit.get("kronos_forecast_ready", False)),
            "severity": "P0",
            "observed_value": signal_state.get("kronos_status", "missing"),
            "limit": "ok when enabled; disabled is allowed only outside the production price path",
            "notes": "Enabled Kronos forecasts must be complete and aligned to the signal date before paper orders.",
        },
        {
            "check": "monthly_loss_state_available",
            "passed": bool(audit.get("monthly_loss_state_available", False)),
            "severity": "P0",
            "observed_value": signal_state["month_start_equity"],
            "limit": "> 0",
            "notes": "Manual month-start equity is required for monthly stop review.",
        },
        {
            "check": "strategy_target_universe_approved",
            "passed": set(target_weights["symbol"]).issubset(approved),
            "severity": "P0",
            "observed_value": ",".join(target_weights["symbol"].astype(str).tolist()),
            "limit": ",".join(approved_symbols),
            "notes": "Only the approved strategy universe may receive target weights.",
        },
        {
            "check": "cleanup_rows_review_only",
            "passed": cleanup_review_only,
            "severity": "P0",
            "observed_value": int(len(cleanup_rows)),
            "limit": "review_only=True,target_weight=0",
            "notes": "Manual positions outside the strategy universe must remain review-only.",
        },
        {
            "check": "max_strategy_order_value_pct",
            "passed": max_strategy_order_pct <= MAX_STRATEGY_ORDER_VALUE_PCT,
            "severity": "P1",
            "observed_value": round(max_strategy_order_pct, 6),
            "limit": MAX_STRATEGY_ORDER_VALUE_PCT,
            "notes": "Large strategy changes require staged manual review before any future adapter work.",
        },
        {
            "check": "strategy_turnover_pct",
            "passed": strategy_turnover_pct <= MAX_STRATEGY_TURNOVER_PCT,
            "severity": "P1",
            "observed_value": round(strategy_turnover_pct, 6),
            "limit": MAX_STRATEGY_TURNOVER_PCT,
            "notes": "High total turnover requires manual sequencing and cash review.",
        },
        {
            "check": "offline_only_no_order_routing",
            "passed": bool(audit.get("order_routing_absent", False) and audit.get("broker_connection_absent", False)),
            "severity": "P0",
            "observed_value": "broker_connection_absent,order_routing_absent",
            "limit": "True,True",
            "notes": "Offline artifacts must not connect to brokers or route orders.",
        },
    ]
    return pd.DataFrame(rows)


def audit_signal(
    prices: pd.DataFrame,
    symbols: list[str],
    signal_state: dict[str, Any],
    target_weights: pd.DataFrame,
    position_snapshot: pd.DataFrame | None = None,
    missing_position_prices: list[str] | None = None,
    max_single_name_weight: float = MAX_SINGLE_NAME_WEIGHT,
) -> dict[str, bool]:
    run_date = pd.Timestamp(signal_state["date"])
    required_symbols = list(dict.fromkeys(symbols + [RISK_INDICATOR]))
    latest_prices = prices.reindex(columns=required_symbols).loc[run_date]
    return {
        "price_data_not_empty": not prices.empty,
        "all_required_symbols_present": all(symbol in prices.columns for symbol in required_symbols),
        "latest_prices_complete": not latest_prices.isna().any(),
        "risk_indicator_ma_available": signal_state["risk_indicator_ma"] is not None,
        "market_data_fresh_enough": bool(signal_state["market_data_fresh_enough"]),
        "kronos_forecast_ready": (
            not bool(signal_state.get("kronos_enabled", False))
            or (
                signal_state.get("kronos_status") == "ok"
                and int(signal_state.get("kronos_forecast_count", 0)) == len(symbols)
            )
        ),
        "target_total_weight_ok": float(target_weights["target_weight"].sum()) <= MAX_RISK_ON_EXPOSURE + 1e-12,
        "single_name_weight_ok": float(target_weights["target_weight"].max()) <= max_single_name_weight + 1e-12,
        "no_short_targets": bool((target_weights["target_weight"] >= 0).all()),
        "monthly_loss_state_available": signal_state["month_start_equity"] > 0,
        "monthly_stop_consistent": (float(target_weights["target_weight"].sum()) == 0.0) if signal_state["monthly_stop_active"] else True,
        "all_nonzero_positions_priced": not missing_position_prices,
        "non_strategy_positions_reviewed": True,
        "broker_connection_absent": True,
        "order_routing_absent": True,
    }


def write_offline_signal_report(
    path: str | Path,
    signal_state: dict[str, Any],
    target_weights: pd.DataFrame,
    rebalance: pd.DataFrame,
    audit: dict[str, bool],
    cash: float,
    position_snapshot: pd.DataFrame | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit_passed = all(audit.values())
    lines = [
        f"# Offline Production Signal: {signal_state['date']}",
        "",
        "This file is an offline signal and audit artifact only. It does not connect a broker, enable paper trading, enable live trading, or route orders.",
        "",
        "## Strategy",
        f"- strategy: {STRATEGY_NAME}",
        f"- base_universe: {', '.join(target_weights['symbol'].astype(str).tolist())}",
        f"- max_risk_on_exposure: {float(signal_state['max_risk_on_exposure']):.2%}",
        f"- monthly_loss_floor: {float(signal_state['monthly_loss_floor']):.2%}",
        f"- risk_indicator: {RISK_INDICATOR} > {signal_state['risk_indicator_ma_window']}DMA",
        f"- risk_on: {signal_state['risk_on']}",
        f"- indicator_score: {int(signal_state['indicator_score'])}/6",
        f"- raw_indicator_exposure: {float(signal_state['raw_indicator_exposure']):.6f}",
        f"- target_exposure: {float(signal_state['target_exposure']):.6f}",
        f"- technical_target_exposure: {float(signal_state.get('technical_target_exposure', signal_state['target_exposure'])):.6f}",
        f"- monthly_stop_active: {signal_state['monthly_stop_active']}",
        f"- current_equity: {float(signal_state['current_equity']):.2f}",
        f"- month_start_equity: {float(signal_state['month_start_equity']):.2f}",
        f"- month_start_equity_source: {signal_state['month_start_equity_source']}",
        f"- month_to_date_return: {float(signal_state['month_to_date_return']):.6f}",
        f"- missing_position_prices: {', '.join(signal_state['missing_position_prices']) if signal_state['missing_position_prices'] else 'None'}",
        f"- cash_assumption: {float(cash):.2f}",
        "",
        "## Kronos Overlay",
        f"- enabled: {signal_state.get('kronos_enabled', False)}",
        f"- status: {signal_state.get('kronos_status', 'disabled')}",
        f"- error: {signal_state.get('kronos_error', '') or 'None'}",
        f"- forecast_path: {signal_state.get('kronos_forecast_path', '') or 'None'}",
        f"- horizon_days: {signal_state.get('kronos_horizon_days', 0)}",
        f"- positive_fraction: {signal_state.get('kronos_positive_fraction')}",
        f"- exposure_multiplier: {float(signal_state.get('kronos_exposure_multiplier', 1.0)):.6f}",
        f"- adjusted_exposure: {float(signal_state.get('kronos_adjusted_exposure', signal_state['target_exposure'])):.6f}",
        "- policy: Kronos may reduce total exposure and tilt long-only weights; it cannot increase technical exposure or bypass risk limits.",
        "",
        "## Data Freshness",
        f"- latest_market_date: {signal_state['latest_market_date']}",
        f"- today: {signal_state['today']}",
        f"- data_age_calendar_days: {signal_state['data_age_calendar_days']}",
        f"- max_data_age_calendar_days: {signal_state['max_data_age_calendar_days']}",
        f"- market_data_fresh_enough: {signal_state['market_data_fresh_enough']}",
        "",
        "## Technical State",
        f"- {RISK_INDICATOR}_close: {float(signal_state['risk_indicator_close']):.6f}",
        f"- {RISK_INDICATOR}_{signal_state['risk_indicator_ma_window']}dma: {signal_state['risk_indicator_ma']}",
        f"- macd: {signal_state['macd']}",
        f"- macd_signal: {signal_state['macd_signal']}",
        f"- rsi_14: {signal_state['rsi_14']}",
        f"- boll_mid: {signal_state['boll_mid']}",
        f"- boll_upper: {signal_state['boll_upper']}",
        f"- boll_lower: {signal_state['boll_lower']}",
        f"- atr_pct_14: {signal_state['atr_pct_14']}",
        f"- volume_profile_price_60: {signal_state['volume_profile_price_60']}",
        "",
        "## Target Weights",
        "| symbol | base target | Kronos return | tilt multiplier | final target |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in target_weights.iterrows():
        base_target = float(row.get("base_target_weight", row["target_weight"]))
        forecast_return = row.get("kronos_predicted_return", pd.NA)
        forecast_text = "" if pd.isna(forecast_return) else f"{float(forecast_return):.6f}"
        tilt = row.get("kronos_tilt_multiplier", pd.NA)
        tilt_text = "" if pd.isna(tilt) else f"{float(tilt):.6f}"
        lines.append(
            f"| {row['symbol']} | {base_target:.6f} | {forecast_text} | {tilt_text} | {float(row['target_weight']):.6f} |"
        )
    lines.extend(["", "## Current Account Positions", "| symbol | quantity | latest price | market value | weight | in strategy universe |", "|---|---:|---:|---:|---:|---|"])
    if position_snapshot is not None and not position_snapshot.empty:
        for _, row in position_snapshot.iterrows():
            latest_price = "" if pd.isna(row["latest_price"]) else f"{float(row['latest_price']):.6f}"
            market_value = "" if pd.isna(row["market_value"]) else f"{float(row['market_value']):.2f}"
            lines.append(
                f"| {row['symbol']} | {float(row['quantity']):.6f} | {latest_price} | {market_value} | "
                f"{float(row['portfolio_weight']):.6f} | {bool(row['in_strategy_universe'])} |"
            )
    else:
        lines.append("| None | 0 |  |  | 0.000000 | False |")
    lines.extend(
        [
            "",
            "## Rebalance Preview",
            "| symbol | side | estimated quantity | current weight | target weight | delta value | review only | reason |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for _, row in rebalance.iterrows():
        lines.append(
            f"| {row['symbol']} | {row['side']} | {int(row['estimated_quantity'])} | "
            f"{float(row['current_weight']):.6f} | {float(row['target_weight']):.6f} | {float(row['delta_value']):.2f} | "
            f"{bool(row.get('review_only', False))} | {row.get('reason', '')} |"
        )
    lines.extend(["", "## Audit", f"- audit_passed: {audit_passed}"])
    for key, value in audit.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Manual Review Checklist",
            f"- Confirm latest_market_date is acceptable: {signal_state['market_data_fresh_enough']}",
            f"- Confirm month_to_date_return is above the -3pct floor: {not signal_state['monthly_stop_active']}",
            f"- Confirm all nonzero positions have prices: {not signal_state['missing_position_prices']}",
            f"- Confirm target_exposure: {float(signal_state['target_exposure']):.6f}",
            "- Review the rebalance preview before any manual trade.",
            "- Do not use this signal if audit_passed is False.",
        ]
    )
    lines.extend(
        [
            "",
            "## Safety",
            "- No broker integration.",
            "- No paper trading activation.",
            "- No live trading activation.",
            "- No automatic order execution.",
            "- Manual review is required before any downstream execution system can use these targets.",
            "- Dry-run ledger rows are pending human review and are not routed orders.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_offline_signal(
    config_path: str | Path = "config.yaml",
    output_dir: str | Path = "reports",
    positions_path: str | Path | None = None,
    as_of: str | None = None,
    cash: float | None = None,
    price_data: pd.DataFrame | None = None,
    qqq_ohlcv: pd.DataFrame | None = None,
    month_start_equity: float | None = None,
    today: date | None = None,
    kronos_forecasts: pd.DataFrame | None = None,
    kronos_enabled: bool | None = None,
) -> OfflineSignalResult:
    config = Config.from_yaml(config_path)
    data_config = config.section("data")
    base_symbols = list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS)
    prices = price_data if price_data is not None else load_price_matrix(
        list(dict.fromkeys(base_symbols + [RISK_INDICATOR])),
        str(data_config.get("start_date", "2018-01-01")),
        data_config.get("end_date"),
        data_config.get("cache_dir", "data/cache"),
        data_config.get("price_mode", "adj_close"),
        refresh_latest=True,
    )
    prices = prices.sort_index()
    manual_portfolio = load_manual_portfolio(positions_path, base_symbols)
    run_cash = float(config.raw.get("initial_cash", 100000.0) if cash is None else cash)
    if cash is None and manual_portfolio.cash is not None:
        run_cash = float(manual_portfolio.cash)
    run_month_start_equity = month_start_equity if month_start_equity is not None else manual_portfolio.month_start_equity
    extra_symbols = [symbol for symbol in manual_portfolio.all_positions.index if symbol not in prices.columns]
    missing_extra_prices: list[str] = []
    if extra_symbols and price_data is None:
        extra_prices, missing_extra_prices = load_optional_extra_prices(
            extra_symbols,
            str(data_config.get("start_date", "2018-01-01")),
            data_config.get("end_date"),
            data_config.get("cache_dir", "data/cache"),
            data_config.get("price_mode", "adj_close"),
            refresh_latest=True,
        )
        if not extra_prices.empty:
            prices = prices.join(extra_prices, how="outer").sort_index()
    required_price_columns = list(dict.fromkeys(base_symbols + [RISK_INDICATOR]))
    strategy_price_window = prices[required_price_columns].dropna(how="any")
    run_date = latest_signal_date(strategy_price_window, as_of)
    strategy_symbols = list(dict.fromkeys(base_symbols))
    cleanup_symbols = priced_manual_cleanup_symbols(strategy_symbols, manual_portfolio.all_positions, prices, run_date)
    positions = manual_portfolio.all_positions.reindex(strategy_symbols).fillna(0.0).astype(float)
    position_view, current_equity, missing_position_prices = position_snapshot(
        manual_portfolio.all_positions,
        prices,
        run_date,
        run_cash,
        strategy_symbols,
    )
    missing_position_prices = sorted(set(missing_position_prices + [symbol for symbol in missing_extra_prices if float(manual_portfolio.all_positions.get(symbol, 0.0)) != 0.0]))
    if qqq_ohlcv is None:
        qqq_ohlcv = qqq_ohlcv_from_prices(prices) if price_data is not None else load_yfinance_ohlcv(
            RISK_INDICATOR,
            str(data_config.get("start_date", "2018-01-01")),
            data_config.get("end_date"),
            data_config.get("cache_dir", "data/cache"),
            use_cache=True,
            refresh_latest=True,
        )
    signal_as_of = run_date.date().isoformat()
    signal_state = build_signal_state(prices, qqq_ohlcv, signal_as_of, current_equity, run_month_start_equity, today)
    signal_state["missing_position_prices"] = missing_position_prices
    signal_state["cleanup_review_symbols"] = cleanup_symbols
    base_target_weights = target_weight_frame(strategy_symbols, signal_state)
    kronos_config = KronosSignalConfig.from_mapping(config.section("kronos"))
    if kronos_enabled is not None:
        kronos_config = replace(kronos_config, enabled=bool(kronos_enabled))
    elif price_data is not None and kronos_forecasts is None:
        # Injected price frames are deterministic fixtures without matching OHLCV caches.
        kronos_config = replace(kronos_config, enabled=False)

    kronos_forecast_path: Path | None = None
    if kronos_config.enabled:
        try:
            if kronos_forecasts is None:
                kronos_forecasts, kronos_forecast_path = run_kronos_batch_forecast(
                    strategy_symbols,
                    signal_as_of,
                    data_config.get("cache_dir", "data/cache"),
                    output_dir,
                    str(data_config.get("start_date", "2018-01-01")),
                    kronos_config,
                )
            target_weights, kronos_diagnostics = apply_kronos_adjustment(
                base_target_weights,
                kronos_forecasts,
                kronos_config,
            )
        except Exception as exc:
            target_weights = base_target_weights.copy()
            target_weights["base_target_weight"] = target_weights["target_weight"].astype(float)
            target_weights["kronos_predicted_return"] = pd.NA
            target_weights["kronos_tilt_multiplier"] = pd.NA
            target_weights["kronos_horizon_days"] = int(kronos_config.horizon_days)
            target_weights["kronos_status"] = "error"
            exposure = float(target_weights["target_weight"].sum())
            kronos_diagnostics = {
                "kronos_enabled": True,
                "kronos_status": "error",
                "kronos_error": f"{type(exc).__name__}: {exc}",
                "kronos_horizon_days": int(kronos_config.horizon_days),
                "kronos_positive_fraction": None,
                "kronos_exposure_multiplier": 1.0,
                "technical_target_exposure": exposure,
                "kronos_adjusted_exposure": exposure,
                "kronos_forecast_count": 0,
            }
    else:
        target_weights = base_target_weights
        kronos_diagnostics = disabled_kronos_diagnostics(base_target_weights)
    signal_state.update(kronos_diagnostics)
    signal_state["target_exposure"] = float(kronos_diagnostics["kronos_adjusted_exposure"])
    signal_state["kronos_forecast_path"] = str(kronos_forecast_path or "")
    strategy_rebalance = build_rebalance_frame(prices, signal_state, target_weights, positions, run_cash, current_equity)
    cleanup_rebalance = build_cleanup_review_frame(prices, signal_state, cleanup_symbols, manual_portfolio.all_positions, current_equity)
    rebalance = pd.concat([strategy_rebalance, cleanup_rebalance], ignore_index=True) if not cleanup_rebalance.empty else strategy_rebalance
    audit = audit_signal(prices, strategy_symbols, signal_state, target_weights, position_view, missing_position_prices)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    date_part = signal_state["date"]
    report_path = output_dir / f"offline_signal_{date_part}.md"
    target_weights_path = output_dir / f"offline_signal_targets_{date_part}.csv"
    rebalance_path = output_dir / f"offline_signal_rebalance_{date_part}.csv"
    audit_path = output_dir / f"offline_signal_audit_{date_part}.csv"
    dry_run_ledger_path = output_dir / f"offline_signal_dry_run_ledger_{date_part}.csv"
    operational_risk_path = output_dir / f"offline_signal_operational_risk_{date_part}.csv"
    dry_run_ledger = build_dry_run_ledger(rebalance, signal_state)
    operational_risk = build_operational_risk_checks(signal_state, target_weights, rebalance, audit, current_equity, strategy_symbols)
    target_weights.to_csv(target_weights_path, index=False)
    rebalance.to_csv(rebalance_path, index=False)
    pd.DataFrame([audit]).to_csv(audit_path, index=False)
    dry_run_ledger.to_csv(dry_run_ledger_path, index=False)
    operational_risk.to_csv(operational_risk_path, index=False)
    write_offline_signal_report(report_path, signal_state, target_weights, rebalance, audit, run_cash, position_view)
    return OfflineSignalResult(
        report_path,
        target_weights_path,
        rebalance_path,
        audit_path,
        dry_run_ledger_path,
        operational_risk_path,
        signal_state,
        target_weights,
        rebalance,
        audit,
        position_view,
        dry_run_ledger,
        operational_risk,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate offline targets for the approved research candidate.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--positions", default=DEFAULT_POSITIONS_PATH)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--cash", type=float, default=None)
    parser.add_argument("--month-start-equity", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positions_path = args.positions if args.positions and Path(args.positions).exists() else None
    result = run_offline_signal(args.config, args.output_dir, positions_path, args.as_of, args.cash, month_start_equity=args.month_start_equity)
    print(f"offline_signal_report: {result.report_path}")
    print(f"target_weights_csv: {result.target_weights_path}")
    print(f"rebalance_csv: {result.rebalance_path}")
    print(f"audit_csv: {result.audit_path}")
    print(f"dry_run_ledger_csv: {result.dry_run_ledger_path}")
    print(f"operational_risk_csv: {result.operational_risk_path}")


if __name__ == "__main__":
    main()
