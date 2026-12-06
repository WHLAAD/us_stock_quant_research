import pandas as pd
import pytest

from quant_us.kronos_signal import (
    KronosSignalConfig,
    apply_kronos_adjustment,
    validate_kronos_forecasts,
)


SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMD"]


def make_targets(exposure: float = 0.32) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-08-11"] * len(SYMBOLS),
            "strategy": ["test"] * len(SYMBOLS),
            "symbol": SYMBOLS,
            "target_weight": [exposure / len(SYMBOLS)] * len(SYMBOLS),
        }
    )


def make_forecasts(returns: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": SYMBOLS,
            "as_of": ["2026-08-11"] * len(SYMBOLS),
            "horizon_days": [5] * len(SYMBOLS),
            "last_close": [100.0] * len(SYMBOLS),
            "predicted_close": [100.0 * (1.0 + value) for value in returns],
            "predicted_return": returns,
            "status": ["ok"] * len(SYMBOLS),
        }
    )


def test_kronos_adjustment_reduces_exposure_and_tilts_toward_positive_forecasts():
    targets = make_targets()
    forecasts = make_forecasts([0.05, 0.02, -0.02, -0.05])
    config = KronosSignalConfig(
        enabled=True,
        tilt_strength=0.20,
        return_scale=0.03,
        minimum_exposure_multiplier=0.75,
        max_single_name_weight=0.10,
    )

    adjusted, diagnostics = apply_kronos_adjustment(targets, forecasts, config)
    weights = adjusted.set_index("symbol")["target_weight"]

    assert diagnostics["kronos_positive_fraction"] == 0.5
    assert diagnostics["kronos_exposure_multiplier"] == pytest.approx(0.875)
    assert weights.sum() == pytest.approx(0.32 * 0.875)
    assert adjusted["target_exposure"].nunique() == 1
    assert adjusted["target_exposure"].iloc[0] == pytest.approx(weights.sum())
    assert weights["AAPL"] > weights["NVDA"]
    assert weights["MSFT"] > weights["AMD"]
    assert weights.max() <= 0.10
    assert weights.min() >= 0.0


def test_kronos_adjustment_never_increases_technical_exposure():
    targets = make_targets()
    forecasts = make_forecasts([0.10, 0.08, 0.06, 0.04])
    config = KronosSignalConfig(enabled=True, max_single_name_weight=0.10)

    adjusted, diagnostics = apply_kronos_adjustment(targets, forecasts, config)

    assert diagnostics["kronos_exposure_multiplier"] == 1.0
    assert adjusted["target_weight"].sum() == pytest.approx(targets["target_weight"].sum())
    assert adjusted["target_weight"].max() <= 0.10


def test_kronos_forecast_validation_rejects_stale_dates():
    forecasts = make_forecasts([0.01, 0.01, 0.01, 0.01])
    forecasts["as_of"] = "2026-08-08"

    with pytest.raises(ValueError, match="date does not match"):
        validate_kronos_forecasts(forecasts, SYMBOLS, "2026-08-11", 5)


def test_kronos_forecast_validation_rejects_missing_symbol():
    forecasts = make_forecasts([0.01, 0.01, 0.01, 0.01]).iloc[:-1]

    with pytest.raises(ValueError, match="symbols do not match"):
        validate_kronos_forecasts(forecasts, SYMBOLS, "2026-08-11", 5)
