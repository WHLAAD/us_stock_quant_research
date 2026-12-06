"""Indicators and price inputs used by the daily paper strategy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant_us.data import load_yfinance_ohlcv


DEFAULT_EQUITY_MOMENTUM_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMD", "MU", "INTC", "QCOM", "TSLA", "META", "GOOGL"]


MAX_MONTHLY_LOSS = -0.03


MAX_RISK_ON_EXPOSURE = 0.80


STOP_BUFFER = 0.001


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gains = delta.clip(lower=0.0).rolling(window).mean()
    losses = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gains / losses.replace(0.0, pd.NA)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def atr_percent(ohlcv: pd.DataFrame, window: int = 14) -> pd.Series:
    close = ohlcv["close"].astype(float)
    high = ohlcv.get("high", close).astype(float)
    low = ohlcv.get("low", close).astype(float)
    prev_close = close.shift(1)
    true_range = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return true_range.rolling(window).mean() / close


def volume_profile_price(ohlcv: pd.DataFrame, window: int = 60) -> pd.Series:
    close = ohlcv["close"].astype(float)
    volume = ohlcv.get("volume")
    if volume is None:
        return close.rolling(window).mean()
    volume = volume.astype(float).clip(lower=0.0)
    weighted_value = (close * volume).rolling(window).sum()
    weighted_volume = volume.rolling(window).sum().replace(0.0, pd.NA)
    return (weighted_value / weighted_volume).fillna(close.rolling(window).mean())


def technical_state(qqq_ohlcv: pd.DataFrame) -> pd.DataFrame:
    close = qqq_ohlcv["close"].astype(float)
    macd_line = ema(close, 12) - ema(close, 26)
    macd_signal = ema(macd_line, 9)
    boll_mid = close.rolling(20).mean()
    boll_std = close.rolling(20).std(ddof=0)
    state = pd.DataFrame(
        {
            "qqq_close": close,
            "ma_200": close.rolling(200).mean(),
            "macd": macd_line,
            "macd_signal": macd_signal,
            "rsi_14": rsi(close, 14),
            "boll_mid": boll_mid,
            "boll_upper": boll_mid + 2.0 * boll_std,
            "boll_lower": boll_mid - 2.0 * boll_std,
            "atr_pct_14": atr_percent(qqq_ohlcv, 14),
            "volume_profile_price_60": volume_profile_price(qqq_ohlcv, 60),
        },
        index=qqq_ohlcv.index,
    )
    return state


def indicator_exposure(row: pd.Series, max_exposure: float = MAX_RISK_ON_EXPOSURE) -> tuple[float, int]:
    checks = {
        "trend": bool(row["qqq_close"] > row["ma_200"]) if pd.notna(row["ma_200"]) else True,
        "macd": bool(row["macd"] > row["macd_signal"]) if pd.notna(row["macd_signal"]) else True,
        "rsi": bool(45.0 <= row["rsi_14"] <= 75.0),
        "boll": bool(row["qqq_close"] >= row["boll_mid"]) if pd.notna(row["boll_mid"]) else True,
        "atr": bool(row["atr_pct_14"] <= 0.035) if pd.notna(row["atr_pct_14"]) else True,
        "volume_profile": bool(row["qqq_close"] >= row["volume_profile_price_60"]) if pd.notna(row["volume_profile_price_60"]) else True,
    }
    score = sum(checks.values())
    exposure = float(max_exposure) * score / len(checks)
    if not checks["trend"]:
        exposure = min(exposure, 0.25)
    if row["rsi_14"] < 40.0 or row["qqq_close"] < row["boll_lower"] or row["atr_pct_14"] > 0.045:
        exposure = min(exposure, 0.15)
    if score <= 1:
        exposure = 0.0
    return round(float(exposure), 4), int(score)


def load_price_matrix(
    symbols: list[str],
    start_date: str,
    end_date: str | None,
    cache_dir: str | Path,
    price_mode: str,
    refresh_latest: bool = False,
) -> pd.DataFrame:
    prices: dict[str, pd.Series] = {}
    for symbol in symbols:
        frame = load_yfinance_ohlcv(symbol, start_date=start_date, end_date=end_date, cache_dir=cache_dir, use_cache=True, refresh_latest=refresh_latest)
        prices[symbol.upper()] = frame[price_mode]
    return pd.DataFrame(prices).sort_index().dropna(how="any")
