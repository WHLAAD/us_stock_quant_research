from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_FORECAST_COLUMNS = {
    "symbol",
    "as_of",
    "horizon_days",
    "last_close",
    "predicted_close",
    "predicted_return",
    "status",
}


@dataclass(frozen=True)
class KronosSignalConfig:
    enabled: bool = False
    python_executable: str = "third_party/Kronos/.venv/Scripts/python.exe"
    batch_script: str = "src/research/kronos_batch_forecast.py"
    model_dir: str = "third_party/Kronos/models/Kronos-mini"
    tokenizer_dir: str = "third_party/Kronos/models/Kronos-Tokenizer-2k"
    lookback: int = 512
    horizon_days: int = 5
    sample_count: int = 8
    seed: int = 20260812
    timeout_seconds: int = 300
    tilt_strength: float = 0.20
    return_scale: float = 0.03
    minimum_exposure_multiplier: float = 0.75
    max_single_name_weight: float = 0.10

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "KronosSignalConfig":
        values = values or {}
        known = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in values.items() if key in known})

    def validate(self) -> None:
        if self.lookback < 64:
            raise ValueError("Kronos lookback must be at least 64 bars.")
        if self.horizon_days <= 0 or self.sample_count <= 0:
            raise ValueError("Kronos horizon_days and sample_count must be positive.")
        if self.timeout_seconds <= 0:
            raise ValueError("Kronos timeout_seconds must be positive.")
        if not 0.0 <= self.tilt_strength <= 1.0:
            raise ValueError("Kronos tilt_strength must be between 0 and 1.")
        if self.return_scale <= 0:
            raise ValueError("Kronos return_scale must be positive.")
        if not 0.0 <= self.minimum_exposure_multiplier <= 1.0:
            raise ValueError("Kronos minimum_exposure_multiplier must be between 0 and 1.")
        if not 0.0 < self.max_single_name_weight <= 1.0:
            raise ValueError("Kronos max_single_name_weight must be in (0, 1].")


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_kronos_batch_forecast(
    symbols: list[str],
    as_of: str,
    cache_dir: str | Path,
    output_dir: str | Path,
    start_date: str,
    config: KronosSignalConfig,
) -> tuple[pd.DataFrame, Path]:
    config.validate()
    python_executable = _resolve_project_path(config.python_executable)
    batch_script = _resolve_project_path(config.batch_script)
    model_dir = _resolve_project_path(config.model_dir)
    tokenizer_dir = _resolve_project_path(config.tokenizer_dir)
    cache_path = _resolve_project_path(cache_dir)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    forecast_path = output_path / f"kronos_forecasts_{as_of}.csv"

    required_paths = [python_executable, batch_script, model_dir, tokenizer_dir]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Kronos runtime is incomplete: {', '.join(missing)}")

    command = [
        str(python_executable),
        str(batch_script),
        "--symbols",
        ",".join(symbols),
        "--as-of",
        as_of,
        "--start-date",
        start_date,
        "--cache-dir",
        str(cache_path),
        "--output",
        str(forecast_path),
        "--model-dir",
        str(model_dir),
        "--tokenizer-dir",
        str(tokenizer_dir),
        "--lookback",
        str(config.lookback),
        "--horizon-days",
        str(config.horizon_days),
        "--sample-count",
        str(config.sample_count),
        "--seed",
        str(config.seed),
    ]
    environment = os.environ.copy()
    environment["HF_HUB_OFFLINE"] = "1"
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=config.timeout_seconds,
        check=False,
        creationflags=creation_flags,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[-2000:]
        raise RuntimeError(f"Kronos batch forecast failed with exit code {completed.returncode}: {detail}")
    if not forecast_path.exists():
        raise RuntimeError(f"Kronos batch forecast did not create {forecast_path}")
    forecasts = pd.read_csv(forecast_path)
    validate_kronos_forecasts(forecasts, symbols, as_of, config.horizon_days)
    return forecasts, forecast_path


def validate_kronos_forecasts(
    forecasts: pd.DataFrame,
    symbols: list[str],
    as_of: str,
    horizon_days: int,
) -> None:
    missing_columns = REQUIRED_FORECAST_COLUMNS.difference(forecasts.columns)
    if missing_columns:
        raise ValueError(f"Kronos forecast is missing columns: {', '.join(sorted(missing_columns))}")
    expected_symbols = {symbol.upper() for symbol in symbols}
    observed_symbols = set(forecasts["symbol"].astype(str).str.upper())
    if observed_symbols != expected_symbols:
        raise ValueError(
            f"Kronos forecast symbols do not match: expected {sorted(expected_symbols)}, got {sorted(observed_symbols)}"
        )
    if not forecasts["status"].astype(str).eq("ok").all():
        failed = forecasts.loc[~forecasts["status"].astype(str).eq("ok"), ["symbol", "status"]]
        raise ValueError(f"Kronos forecast contains failed rows: {failed.to_dict(orient='records')}")
    if not forecasts["as_of"].astype(str).eq(as_of).all():
        raise ValueError("Kronos forecast date does not match the signal date.")
    if not (pd.to_numeric(forecasts["horizon_days"], errors="coerce") == int(horizon_days)).all():
        raise ValueError("Kronos forecast horizon does not match configuration.")
    returns = pd.to_numeric(forecasts["predicted_return"], errors="coerce")
    if returns.isna().any() or not np.isfinite(returns).all():
        raise ValueError("Kronos forecast contains non-finite predicted returns.")


def _capped_proportional_weights(raw: pd.Series, total: float, cap: float) -> pd.Series:
    weights = pd.Series(0.0, index=raw.index, dtype=float)
    remaining = list(raw.index)
    remaining_total = float(total)
    while remaining and remaining_total > 1e-12:
        remaining_raw = raw.loc[remaining].clip(lower=0.0)
        if float(remaining_raw.sum()) <= 0:
            proposal = pd.Series(remaining_total / len(remaining), index=remaining)
        else:
            proposal = remaining_raw / float(remaining_raw.sum()) * remaining_total
        capped = proposal[proposal > cap + 1e-12]
        if capped.empty:
            weights.loc[remaining] = proposal
            break
        for symbol in capped.index:
            weights.loc[symbol] = cap
            remaining.remove(symbol)
            remaining_total -= cap
    return weights


def apply_kronos_adjustment(
    base_targets: pd.DataFrame,
    forecasts: pd.DataFrame,
    config: KronosSignalConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    symbols = base_targets["symbol"].astype(str).str.upper().tolist()
    as_of = str(base_targets["date"].iloc[0])
    validate_kronos_forecasts(forecasts, symbols, as_of, config.horizon_days)
    forecast_by_symbol = forecasts.assign(symbol=forecasts["symbol"].astype(str).str.upper()).set_index("symbol")
    predicted_returns = pd.to_numeric(forecast_by_symbol.loc[symbols, "predicted_return"], errors="raise")
    predicted_returns.index = symbols

    technical_exposure = float(base_targets["target_weight"].sum())
    positive_fraction = float((predicted_returns > 0.0).mean())
    exposure_multiplier = float(
        config.minimum_exposure_multiplier
        + (1.0 - config.minimum_exposure_multiplier) * positive_fraction
    )
    adjusted_exposure = technical_exposure * exposure_multiplier
    scaled_returns = (predicted_returns / config.return_scale).clip(lower=-1.0, upper=1.0)
    tilt_multipliers = 1.0 + config.tilt_strength * scaled_returns
    raw = tilt_multipliers.clip(lower=0.0)
    weights = _capped_proportional_weights(raw, adjusted_exposure, config.max_single_name_weight)

    adjusted = base_targets.copy()
    adjusted["base_target_weight"] = adjusted["target_weight"].astype(float)
    adjusted["kronos_predicted_return"] = adjusted["symbol"].map(predicted_returns)
    adjusted["kronos_tilt_multiplier"] = adjusted["symbol"].map(tilt_multipliers)
    adjusted["target_weight"] = adjusted["symbol"].map(weights).astype(float)
    adjusted["target_exposure"] = float(adjusted["target_weight"].sum())
    adjusted["kronos_horizon_days"] = int(config.horizon_days)
    adjusted["kronos_status"] = "ok"
    diagnostics = {
        "kronos_enabled": True,
        "kronos_status": "ok",
        "kronos_error": "",
        "kronos_horizon_days": int(config.horizon_days),
        "kronos_positive_fraction": positive_fraction,
        "kronos_exposure_multiplier": exposure_multiplier,
        "technical_target_exposure": technical_exposure,
        "kronos_adjusted_exposure": float(adjusted["target_weight"].sum()),
        "kronos_forecast_count": int(len(forecasts)),
    }
    return adjusted, diagnostics


def disabled_kronos_diagnostics(base_targets: pd.DataFrame) -> dict[str, Any]:
    exposure = float(base_targets["target_weight"].sum())
    return {
        "kronos_enabled": False,
        "kronos_status": "disabled",
        "kronos_error": "",
        "kronos_horizon_days": 0,
        "kronos_positive_fraction": None,
        "kronos_exposure_multiplier": 1.0,
        "technical_target_exposure": exposure,
        "kronos_adjusted_exposure": exposure,
        "kronos_forecast_count": 0,
    }
