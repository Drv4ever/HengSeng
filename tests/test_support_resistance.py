"""Tests for hybrid Support/Resistance levels and multilingual sentiment scoring."""

from datetime import UTC, datetime, timedelta

import pandas as pd

from hengseng.config import load_universe
from hengseng.features.sentiment_agent import extract_mentioned_levels, score_text_lexicon
from hengseng.features.support_resistance import compute_support_resistance
from hengseng.ingestion.utils import matches_asset


def test_multilingual_lexicon_scoring() -> None:
    assert score_text_lexicon("騰訊今日資金淨流入勁強，突破阻力爆升") > 0.3
    assert score_text_lexicon("삼성전자 외국인 매수 유입 강세 돌파 기대") > 0.3
    assert score_text_lexicon("공매도 급락 악재 이탈 손절") < -0.3
    assert score_text_lexicon("Regular market update without directional opinion") == 0.0


def test_asset_matching_uses_numeric_token_boundaries() -> None:
    assets = load_universe()["HKEX"].assets
    tencent, alibaba = assets[0], assets[1]
    assert matches_asset("$0700.HK Tencent rally", tencent)
    assert matches_asset("700 looks strong", tencent)
    assert not matches_asset("1700 turnover increased", tencent)
    assert not matches_asset("9988", tencent)
    assert matches_asset("Alibaba 9988", alibaba)


def test_crowd_level_filtering_and_sr_ordering() -> None:
    levels = extract_mentioned_levels(
        "2026年 0700 睇上 440 蚊，支持位 385 蚊",
        reference_price=410.0,
        excluded_codes={"0700"},
    )
    assert 440.0 in levels
    assert 385.0 in levels
    assert 2026.0 not in levels
    assert 700.0 not in levels

    t0 = datetime(2026, 11, 20, 1, 0, tzinfo=UTC)
    rows = []
    for i in range(40):
        c = 405.0 + (i % 7) * 2.0
        rows.append(
            {
                "timestamp_utc": t0 + timedelta(hours=i),
                "open": c - 1.0,
                "high": c + 3.0,
                "low": c - 3.0,
                "close": c,
                "volume": 500_000.0,
            }
        )
    df = pd.DataFrame(rows)
    sr = compute_support_resistance(df, crowd_targets=levels)
    curr = float(df["close"].iloc[-1])

    assert sr.support_2 <= sr.support_1 < curr
    assert curr < sr.resistance_1 <= sr.resistance_2
