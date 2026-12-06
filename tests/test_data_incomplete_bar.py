from types import SimpleNamespace

import pandas as pd

from quant_us.data import load_yfinance_ohlcv


def test_yfinance_incomplete_last_bar_is_discarded_before_cache(tmp_path, monkeypatch):
    raw = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, None],
            "Adj Close": [101.0, None],
            "Volume": [1000.0, 500.0],
        },
        index=pd.to_datetime(["2026-08-10", "2026-08-11"]),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "yfinance",
        SimpleNamespace(download=lambda *args, **kwargs: raw),
    )

    frame = load_yfinance_ohlcv(
        "TEST",
        start_date="2026-01-01",
        cache_dir=tmp_path,
        use_cache=True,
        refresh_latest=True,
    )

    assert frame.index.tolist() == [pd.Timestamp("2026-08-10")]
    cached = pd.read_csv(tmp_path / "TEST_2026-01-01_latest.csv")
    assert cached["date"].tolist() == ["2026-08-10"]
