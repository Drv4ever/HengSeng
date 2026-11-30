"""Tests for UTC timestamp normalization and strict causal zero-leakage alignment."""

from datetime import UTC, datetime, timedelta

from hengseng.config import load_universe
from hengseng.features.aligner import align_asset_features
from hengseng.features.sentiment_agent import score_text_lexicon
from hengseng.ingestion.market_data import _bar_close_time, next_scheduled_bar_close
from hengseng.ingestion.utils import parse_timestamp_utc
from hengseng.schemas import NewsArticle, PriceBar, ScoredPost


def test_parse_multilingual_timestamps_to_utc() -> None:
    ref = datetime(2026, 11, 29, 10, 0, tzinfo=UTC)

    # KST (UTC+9) 14:30 -> 05:30 UTC
    ts_naver = parse_timestamp_utc("2026.11.29 14:30", default_tz="Asia/Seoul", reference_utc=ref)
    assert ts_naver == datetime(2026, 11, 29, 5, 30, tzinfo=UTC)

    # HKT (UTC+8) naive ISO -> 02:00 UTC
    ts_hk = parse_timestamp_utc("2026-11-29T10:00:00", default_tz="Asia/Hong_Kong", reference_utc=ref)
    assert ts_hk == datetime(2026, 11, 29, 2, 0, tzinfo=UTC)

    # Korean relative
    ts_rel_ko = parse_timestamp_utc("15분 전", default_tz="Asia/Seoul", reference_utc=ref)
    assert ts_rel_ko == datetime(2026, 11, 29, 9, 45, tzinfo=UTC)

    # Cantonese/Chinese relative
    ts_rel_zh = parse_timestamp_utc("2小時前", default_tz="Asia/Hong_Kong", reference_utc=ref)
    assert ts_rel_zh == datetime(2026, 11, 29, 8, 0, tzinfo=UTC)


def test_causal_bar_alignment_zero_lookahead() -> None:
    t0 = datetime(2026, 11, 28, 1, 0, tzinfo=UTC)
    bars = [
        PriceBar(
            ticker="0700.HK",
            exchange="HKEX",
            timestamp_utc=t0 + timedelta(hours=i),
            open=400.0 + i,
            high=402.0 + i,
            low=399.0 + i,
            close=401.0 + i,
            volume=100_000.0,
        )
        for i in range(5)
    ]

    # Post arrives at t0 + 1h + 5m -> MUST NOT appear in bar index 1 (t0 + 1h), MUST appear in bar index 2 (t0 + 2h)
    future_post = ScoredPost(
        post_id="p_leak_check",
        exchange="HKEX",
        ticker="0700.HK",
        source="lihkg",
        actor_id="test",
        timestamp_utc=t0 + timedelta(hours=1, minutes=5),
        text="睇好爆升",
        sentiment_score=0.95,
        direction="BULLISH",
        engagement_weight=2.0,
    )
    news = NewsArticle(
        article_id="n1",
        exchange="HKEX",
        ticker="0700.HK",
        published_utc=t0 + timedelta(hours=2, minutes=10),
        title="Tencent earnings beat",
        url="https://example.com/1",
        snippet="Strong cloud growth",
        sentiment_score=0.8,
    )

    df = align_asset_features(bars, [future_post], [news])
    assert df.loc[1, "mention_count_bar"] == 0.0
    assert df.loc[1, "social_sent_bar"] == 0.0
    assert df.loc[2, "mention_count_bar"] == 1.0
    assert df.loc[2, "social_sent_bar"] > 0.9
    # News at 2h10m must NOT affect bar 2 (2h00m), only bar 3 (3h00m)
    assert df.loc[2, "news_sent_24b"] == 0.0
    assert df.loc[3, "news_sent_24b"] == 0.8


def test_event_at_bar_close_is_available_in_that_completed_bar() -> None:
    t0 = datetime(2026, 11, 28, 1, 0, tzinfo=UTC)
    bars = [
        PriceBar(
            ticker="0700.HK",
            exchange="HKEX",
            timestamp_utc=t0 + timedelta(hours=i),
            open=100,
            high=102,
            low=99,
            close=101 + i,
            volume=1000,
        )
        for i in range(3)
    ]
    post = ScoredPost(
        post_id="at-close",
        exchange="HKEX",
        ticker="0700.HK",
        source="lihkg",
        actor_id="test",
        timestamp_utc=t0 + timedelta(hours=1),
        text="睇好",
        sentiment_score=0.8,
        direction="BULLISH",
    )

    aligned = align_asset_features(bars, [post], [])
    assert aligned.loc[1, "mention_count_bar"] == 1


def test_after_hours_and_weekend_events_wait_for_next_completed_bar() -> None:
    fri = datetime(2026, 11, 27, 4, 0, tzinfo=UTC)
    mon = datetime(2026, 11, 30, 2, 30, tzinfo=UTC)
    bars = [
        PriceBar(
            ticker="0700.HK",
            exchange="HKEX",
            timestamp_utc=fri,
            open=100,
            high=102,
            low=99,
            close=101,
            volume=1000,
        ),
        PriceBar(
            ticker="0700.HK",
            exchange="HKEX",
            timestamp_utc=mon,
            open=101,
            high=103,
            low=100,
            close=102,
            volume=1200,
        ),
    ]
    post = ScoredPost(
        post_id="weekend-post",
        exchange="HKEX",
        ticker="0700.HK",
        source="lihkg",
        actor_id="test",
        timestamp_utc=datetime(2026, 11, 28, 10, 0, tzinfo=UTC),
        text="睇好",
        sentiment_score=0.8,
        direction="BULLISH",
    )

    aligned = align_asset_features(bars, [post], [])
    assert aligned.loc[0, "mention_count_bar"] == 0
    assert aligned.loc[1, "mention_count_bar"] == 1


def test_exchange_session_bar_close_times() -> None:
    universe = load_universe()
    hk = universe["HKEX"].assets[0]
    kr = universe["KRX"].assets[0]
    assert _bar_close_time(datetime(2026, 11, 27, 3, 30, tzinfo=UTC), hk, "1h") == datetime(
        2026, 11, 27, 4, 0, tzinfo=UTC
    )
    assert _bar_close_time(datetime(2026, 11, 27, 4, 30, tzinfo=UTC), hk, "1h") is None
    assert _bar_close_time(datetime(2026, 11, 27, 6, 0, tzinfo=UTC), kr, "1h") == datetime(
        2026, 11, 27, 6, 30, tzinfo=UTC
    )
    assert next_scheduled_bar_close(datetime(2026, 11, 27, 8, 0, tzinfo=UTC), hk, "1h") == datetime(
        2026, 11, 30, 2, 30, tzinfo=UTC
    )


def test_multilingual_negation_flips_lexicon_polarity() -> None:
    assert score_text_lexicon("not bullish") < 0
    assert score_text_lexicon("唔睇好") < 0
    assert score_text_lexicon("매수 안 함") < 0
