import pandas as pd

from quant_us.offline_signal import qqq_ohlcv_from_prices, run_offline_signal
from quant_us.signals import DEFAULT_EQUITY_MOMENTUM_SYMBOLS


def make_prices() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=220, freq="B")
    data = {
        symbol: [100.0 + index for index in range(len(dates))]
        for symbol in DEFAULT_EQUITY_MOMENTUM_SYMBOLS
    }
    data["QQQ"] = [100.0 + index * 0.5 for index in range(len(dates))]
    return pd.DataFrame(data, index=dates)


def make_forecasts(signal_date: str, symbols: list[str]) -> pd.DataFrame:
    forecast_returns = [0.04, 0.03, 0.02, 0.01, 0.005, -0.005, -0.01, -0.02, -0.03, -0.04]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "as_of": [signal_date] * len(symbols),
            "horizon_days": [5] * len(symbols),
            "last_close": [100.0] * len(symbols),
            "predicted_close": [100.0 * (1.0 + value) for value in forecast_returns],
            "predicted_return": forecast_returns,
            "status": ["ok"] * len(symbols),
        }
    )


def test_offline_signal_applies_injected_kronos_forecasts(tmp_path):
    prices = make_prices()
    signal_date = prices.index[-1].date().isoformat()
    symbols = list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS)

    result = run_offline_signal(
        output_dir=tmp_path,
        price_data=prices,
        qqq_ohlcv=qqq_ohlcv_from_prices(prices),
        cash=100000,
        today=prices.index[-1].date(),
        kronos_forecasts=make_forecasts(signal_date, symbols),
        kronos_enabled=True,
    )

    targets = result.target_weights.set_index("symbol")
    assert result.signal["kronos_status"] == "ok"
    assert result.signal["kronos_adjusted_exposure"] <= result.signal["technical_target_exposure"]
    assert targets.loc["AAPL", "target_weight"] > targets.loc["GOOGL", "target_weight"]
    assert result.audit["kronos_forecast_ready"] is True
    assert bool(result.operational_risk.set_index("check").loc["kronos_forecast_ready", "passed"]) is True


def test_offline_signal_fails_closed_when_kronos_forecast_is_incomplete(tmp_path):
    prices = make_prices()
    signal_date = prices.index[-1].date().isoformat()
    symbols = list(DEFAULT_EQUITY_MOMENTUM_SYMBOLS)
    incomplete = make_forecasts(signal_date, symbols).iloc[:-1]

    result = run_offline_signal(
        output_dir=tmp_path,
        price_data=prices,
        qqq_ohlcv=qqq_ohlcv_from_prices(prices),
        cash=100000,
        today=prices.index[-1].date(),
        kronos_forecasts=incomplete,
        kronos_enabled=True,
    )

    assert result.signal["kronos_status"] == "error"
    assert result.audit["kronos_forecast_ready"] is False
    kronos_check = result.operational_risk.set_index("check").loc["kronos_forecast_ready"]
    assert kronos_check["severity"] == "P0"
    assert bool(kronos_check["passed"]) is False
