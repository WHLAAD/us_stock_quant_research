from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KRONOS_ROOT = PROJECT_ROOT / "third_party" / "Kronos"
sys.path.insert(0, str(KRONOS_ROOT))

from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402


FEATURES = ["open", "high", "low", "close", "volume"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate local Kronos forecasts for a stock universe.")
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--start-date", default="2018-01-01")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--lookback", type=int, default=512)
    parser.add_argument("--horizon-days", type=int, default=5)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260812)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_symbol_history(cache_dir: Path, symbol: str, start_date: str, as_of: str, lookback: int) -> pd.DataFrame:
    path = cache_dir / f"{symbol}_{start_date}_latest.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    missing = set(FEATURES + ["date"]).difference(frame.columns)
    if missing:
        raise ValueError(f"{symbol} cache is missing columns: {sorted(missing)}")
    frame = frame.loc[frame["date"] <= pd.Timestamp(as_of)].dropna(subset=FEATURES).tail(lookback).reset_index(drop=True)
    if len(frame) < min(64, lookback):
        raise ValueError(f"{symbol} only has {len(frame)} usable rows")
    if frame["date"].iloc[-1].date().isoformat() != as_of:
        raise ValueError(f"{symbol} latest cache date {frame['date'].iloc[-1].date()} does not match {as_of}")
    return frame


def main() -> None:
    args = parse_args()
    symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
    tokenizer = KronosTokenizer.from_pretrained(Path(args.tokenizer_dir), local_files_only=True)
    model = Kronos.from_pretrained(Path(args.model_dir), local_files_only=True)
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=2048)
    rows: list[dict[str, object]] = []

    for symbol in symbols:
        try:
            history = load_symbol_history(Path(args.cache_dir), symbol, args.start_date, args.as_of, args.lookback)
            future_dates = pd.Series(
                pd.bdate_range(history["date"].iloc[-1] + pd.offsets.BDay(1), periods=args.horizon_days)
            )
            symbol_seed = int(args.seed) + int(zlib.crc32(symbol.encode("utf-8")))
            set_seed(symbol_seed)
            with torch.inference_mode():
                forecast = predictor.predict(
                    df=history[FEATURES],
                    x_timestamp=history["date"],
                    y_timestamp=future_dates,
                    pred_len=args.horizon_days,
                    T=1.0,
                    top_p=0.9,
                    sample_count=args.sample_count,
                    verbose=False,
                )
            last_close = float(history["close"].iloc[-1])
            predicted_close = float(forecast["close"].iloc[-1])
            rows.append(
                {
                    "symbol": symbol,
                    "as_of": args.as_of,
                    "horizon_days": args.horizon_days,
                    "last_close": last_close,
                    "predicted_close": predicted_close,
                    "predicted_return": predicted_close / last_close - 1.0,
                    "sample_count": args.sample_count,
                    "lookback": len(history),
                    "status": "ok",
                    "error": "",
                }
            )
        except Exception as exc:  # One failed symbol is recorded so the caller can fail closed.
            rows.append(
                {
                    "symbol": symbol,
                    "as_of": args.as_of,
                    "horizon_days": args.horizon_days,
                    "last_close": np.nan,
                    "predicted_close": np.nan,
                    "predicted_return": np.nan,
                    "sample_count": args.sample_count,
                    "lookback": 0,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
