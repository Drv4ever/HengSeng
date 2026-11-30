"""Market OHLCV bar fetcher via yfinance with strict UTC normalization."""

from __future__ import annotations

from datetime import UTC

import pandas as pd
import yfinance as yf

from hengseng.schemas import AssetConfig, PriceBar


def fetch_ohlcv_bars(
    asset: AssetConfig,
    interval: str = "1h",
    lookback_days: int = 45,
) -> list[PriceBar]:
    """Download OHLCV price bars from yfinance and normalize timestamps to UTC."""
    period = f"{max(lookback_days, 30)}d" if interval != "1d" else f"{max(lookback_days, 90)}d"
    df = yf.download(
        tickers=asset.ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    if df is None or df.empty:
        return []

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df.index = idx

    bars: list[PriceBar] = []
    for ts, row in df.iterrows():
        close_val = float(row["Close"])
        if pd.isna(close_val) or close_val <= 0:
            continue
        bars.append(
            PriceBar(
                ticker=asset.ticker,
                exchange=asset.exchange,
                timestamp_utc=ts.to_pydatetime().astimezone(UTC),
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=close_val,
                volume=float(row.get("Volume", 0.0) or 0.0),
            )
        )
    return bars


def bars_to_dataframe(bars: list[PriceBar]) -> pd.DataFrame:
    """Convert PriceBar list into a UTC-indexed pandas DataFrame."""
    if not bars:
        return pd.DataFrame(columns=["timestamp_utc", "open", "high", "low", "close", "volume"])
    records = [b.model_dump() for b in bars]
    df = pd.DataFrame(records)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).reset_index(drop=True)
    return df
