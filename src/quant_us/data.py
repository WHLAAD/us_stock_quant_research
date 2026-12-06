from __future__ import annotations

from pathlib import Path
import tempfile

import pandas as pd

REQUIRED_COLUMNS = {"date", "symbol", "open", "high", "low", "close", "volume"}
STANDARD_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load long-form US OHLCV data indexed by date and symbol."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"OHLCV CSV is missing required columns: {missing_text}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=False)
    frame["symbol"] = frame["symbol"].astype(str).str.upper()
    frame = frame.sort_values(["date", "symbol"])
    frame = frame.set_index(["date", "symbol"])

    numeric_columns = ["open", "high", "low", "close", "volume"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="raise")
    return frame


def close_matrix(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data.index, pd.MultiIndex) or data.index.names != ["date", "symbol"]:
        raise ValueError("Data must be indexed by ['date', 'symbol'].")
    return data["close"].unstack("symbol").sort_index()


def load_yfinance_ohlcv(
    symbol: str,
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    cache_dir: str | Path = "data/cache",
    use_cache: bool = True,
    refresh_latest: bool = False,
) -> pd.DataFrame:
    """Download one symbol of daily OHLCV data from yfinance with CSV caching."""
    symbol = symbol.upper()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    end_part = end_date or "latest"
    csv_path = cache_path / f"{symbol}_{start_date}_{end_part}.csv"

    should_refresh = bool(refresh_latest and end_date is None)
    if use_cache and csv_path.exists() and not should_refresh:
        return _read_cached_yfinance(csv_path)

    try:
        import yfinance as yf
    except ImportError as exc:
        if use_cache and csv_path.exists():
            return _read_cached_yfinance(csv_path)
        raise RuntimeError("yfinance is required to download market data. Install project dependencies first.") from exc

    yf_cache_path = Path(tempfile.gettempdir()) / "us_stock_quant_research_yfinance"
    yf_cache_path.mkdir(parents=True, exist_ok=True)
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(str(yf_cache_path))

    try:
        raw = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception:
        if use_cache and csv_path.exists():
            return _read_cached_yfinance(csv_path)
        raise
    if raw.empty:
        if use_cache and csv_path.exists():
            return _read_cached_yfinance(csv_path)
        raise ValueError(f"No yfinance data returned for {symbol}.")

    frame = _normalize_yfinance_frame(raw)
    validate_price_frame(frame, symbol)
    frame.to_csv(csv_path, index_label="date")
    return frame


def _read_cached_yfinance(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    frame = frame.sort_index()
    frame.columns = [str(column).lower() for column in frame.columns]
    return frame[STANDARD_COLUMNS]


def _normalize_yfinance_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    frame = frame.rename(columns=rename_map)
    missing = set(STANDARD_COLUMNS).difference(frame.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Downloaded data is missing required columns: {missing_text}")
    frame = frame[STANDARD_COLUMNS].apply(pd.to_numeric, errors="raise")
    # yfinance can expose an unfinished daily bar with missing OHLCV values while the market is open.
    # Paper signals must use completed bars only, so discard incomplete rows before validation/caching.
    frame = frame.dropna(subset=STANDARD_COLUMNS)
    frame.index = pd.to_datetime(frame.index)
    frame.index.name = "date"
    return frame.sort_index()


def validate_price_frame(frame: pd.DataFrame, symbol: str) -> None:
    if frame.empty:
        raise ValueError(f"No price data available for {symbol}.")
    if not frame.index.is_monotonic_increasing:
        raise ValueError(f"Price data dates are not increasing for {symbol}.")
    if frame["close"].isna().any():
        raise ValueError(f"Price data contains missing close values for {symbol}.")
    if (frame["close"] <= 0).any():
        raise ValueError(f"Price data contains non-positive close values for {symbol}.")
    if frame["volume"].isna().any():
        raise ValueError(f"Price data contains missing volume values for {symbol}.")
    if (frame["volume"] < 0).any():
        raise ValueError(f"Price data contains negative volume values for {symbol}.")
