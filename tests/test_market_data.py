from datetime import UTC, datetime

import pandas as pd

from hengseng.config import load_universe
from hengseng.ingestion.market_data import fetch_ohlcv_bars


def test_market_fetch_uses_bar_close_and_drops_incomplete_latest(monkeypatch) -> None:
    asset = load_universe()["HKEX"].assets[0]
    index = pd.DatetimeIndex(
        [datetime(2026, 11, 27, 1, 30, tzinfo=UTC), datetime(2026, 11, 27, 2, 30, tzinfo=UTC)]
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000, 1100],
        },
        index=index,
    )
    monkeypatch.setattr("hengseng.ingestion.market_data.yf.download", lambda **_kwargs: frame)

    bars = fetch_ohlcv_bars(
        asset,
        interval="1h",
        lookback_days=3,
        as_of_utc=datetime(2026, 11, 27, 3, 0, tzinfo=UTC),
    )

    assert len(bars) == 1
    assert bars[0].bar_open_utc == datetime(2026, 11, 27, 1, 30, tzinfo=UTC)
    assert bars[0].timestamp_utc == datetime(2026, 11, 27, 2, 30, tzinfo=UTC)
