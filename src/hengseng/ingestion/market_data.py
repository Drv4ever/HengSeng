"""Market OHLCV bar fetcher via yfinance with strict UTC normalization."""

from __future__ import annotations

import re
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from hengseng.schemas import AssetConfig, PriceBar


def _bar_close_time(bar_open_utc: datetime, asset: AssetConfig, interval: str) -> datetime | None:
    """Calculate when a provider's open-time-indexed bar is complete."""
    if interval == "1d":
        local_day = bar_open_utc.astimezone(ZoneInfo(asset.timezone)).date()
        sessions = asset.market_sessions_utc or ["00:00-23:59"]
        session_end = sessions[-1].split("-", maxsplit=1)[1]
        hh, mm = map(int, session_end.split(":"))
        return datetime.combine(local_day, time(hh, mm), tzinfo=UTC)

    match = re.fullmatch(r"(\d+)(m|h)", interval)
    if not match:
        raise ValueError(f"Unsupported interval: {interval}")
    value, unit = int(match.group(1)), match.group(2)
    duration = timedelta(minutes=value) if unit == "m" else timedelta(hours=value)
    proposed_close = bar_open_utc + duration

    for session in asset.market_sessions_utc:
        start_text, end_text = session.split("-", maxsplit=1)
        sh, sm = map(int, start_text.split(":"))
        eh, em = map(int, end_text.split(":"))
        session_start = datetime.combine(bar_open_utc.date(), time(sh, sm), tzinfo=UTC)
        session_end = datetime.combine(bar_open_utc.date(), time(eh, em), tzinfo=UTC)
        if session_start <= bar_open_utc < session_end:
            return min(proposed_close, session_end)
    return proposed_close if not asset.market_sessions_utc else None


def next_scheduled_bar_close(
    last_completed_utc: datetime,
    asset: AssetConfig,
    interval: str,
) -> datetime | None:
    """Return the next weekday session bar close; exchange holidays are not modeled."""
    sessions = asset.market_sessions_utc or ["00:00-23:59"]
    if interval == "1d":
        cursor = last_completed_utc.astimezone(UTC).date() + timedelta(days=1)
        for _ in range(14):
            if cursor.weekday() < 5:
                hh, mm = map(int, sessions[-1].split("-", maxsplit=1)[1].split(":"))
                return datetime.combine(cursor, time(hh, mm), tzinfo=UTC)
            cursor += timedelta(days=1)
        return None

    match = re.fullmatch(r"(\d+)(m|h)", interval)
    if not match:
        raise ValueError(f"Unsupported interval: {interval}")
    value, unit = int(match.group(1)), match.group(2)
    duration = timedelta(minutes=value) if unit == "m" else timedelta(hours=value)
    last_completed_utc = last_completed_utc.astimezone(UTC)
    for day_offset in range(15):
        day = last_completed_utc.date() + timedelta(days=day_offset)
        if day.weekday() >= 5:
            continue
        for session in sessions:
            start_text, end_text = session.split("-", maxsplit=1)
            sh, sm = map(int, start_text.split(":"))
            eh, em = map(int, end_text.split(":"))
            cursor = datetime.combine(day, time(sh, sm), tzinfo=UTC)
            session_end = datetime.combine(day, time(eh, em), tzinfo=UTC)
            while cursor < session_end:
                close_time = min(cursor + duration, session_end)
                if close_time > last_completed_utc:
                    return close_time
                cursor = close_time
    return None


def fetch_ohlcv_bars(
    asset: AssetConfig,
    interval: str = "1h",
    lookback_days: int = 45,
    as_of_utc: datetime | None = None,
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
    now_utc = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    for ts, row in df.iterrows():
        close_val = float(row["Close"])
        if pd.isna(close_val) or close_val <= 0:
            continue
        bar_open = ts.to_pydatetime().astimezone(UTC)
        bar_close = _bar_close_time(bar_open, asset, interval)
        if bar_close is None or bar_close > now_utc:
            continue
        bars.append(
            PriceBar(
                ticker=asset.ticker,
                exchange=asset.exchange,
                timestamp_utc=bar_close,
                bar_open_utc=bar_open,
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
