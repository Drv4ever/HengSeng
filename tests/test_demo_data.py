from datetime import UTC, datetime

from hengseng.config import load_universe
from hengseng.ingestion.demo_data import generate_demo_social_and_news, generate_synthetic_bars


def test_demo_market_social_and_news_data_are_repeatable() -> None:
    as_of = datetime(2026, 11, 27, 8, 0, tzinfo=UTC)
    exchange = load_universe()["HKEX"]
    asset = exchange.assets[0]
    bars_a = generate_synthetic_bars(asset, days=14, as_of_utc=as_of, interval="1h")
    bars_b = generate_synthetic_bars(asset, days=14, as_of_utc=as_of, interval="1h")
    assert [b.model_dump(mode="json") for b in bars_a] == [b.model_dump(mode="json") for b in bars_b]
    assert all(b.timestamp_utc <= as_of for b in bars_a)
    assert all(b.bar_open_utc and b.bar_open_utc < b.timestamp_utc for b in bars_a)

    posts_a, news_a = generate_demo_social_and_news(exchange, {asset.ticker: bars_a}, 10, as_of)
    posts_b, news_b = generate_demo_social_and_news(exchange, {asset.ticker: bars_b}, 10, as_of)
    assert [p.model_dump(mode="json") for p in posts_a] == [p.model_dump(mode="json") for p in posts_b]
    assert [n.model_dump(mode="json") for n in news_a] == [n.model_dump(mode="json") for n in news_b]
