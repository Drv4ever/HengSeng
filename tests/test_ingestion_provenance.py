from datetime import UTC, datetime

from hengseng.config import load_universe
from hengseng.ingestion import apify_scraper, exa_news
from hengseng.schemas import NewsArticle, SocialPost


def test_social_ingestion_records_direct_fallback(monkeypatch) -> None:
    exchange = load_universe()["HKEX"]
    first_source = exchange.social_sources[0]
    post = SocialPost(
        post_id="fallback-post",
        exchange="HKEX",
        ticker="0700.HK",
        source=first_source.id,
        actor_id=f"{first_source.apify_actor_id} (free-direct)",
        timestamp_utc=datetime(2026, 11, 27, 3, 0, tzinfo=UTC),
        text="Tencent 0700",
    )

    def apify_failure(**_kwargs):
        raise RuntimeError("request failed")

    monkeypatch.setattr(apify_scraper, "scrape_with_apify_source", apify_failure)
    monkeypatch.setattr(apify_scraper, "scrape_free_lihkg", lambda **_kwargs: [post])
    monkeypatch.setattr(apify_scraper, "scrape_free_telegram_hk", lambda **_kwargs: [])

    posts, statuses = apify_scraper.ingest_exchange_social_with_status(
        exchange, apify_token="test-token", mode="auto"
    )

    lihkg = next(status for status in statuses if status.source_id == "lihkg")
    assert len(posts) == 1
    assert lihkg.provider == "public_direct"
    assert lihkg.status == "fallback"
    assert lihkg.item_count == 1
    assert lihkg.error == "Apify request failed"


def test_news_ingestion_records_exa_to_rss_fallback(monkeypatch) -> None:
    asset = load_universe()["HKEX"].assets[0]
    article = NewsArticle(
        article_id="rss-article",
        exchange=asset.exchange,
        ticker=asset.ticker,
        source="google_news_rss",
        published_utc=datetime(2026, 11, 27, 3, 0, tzinfo=UTC),
        title="News title",
        url="https://example.com/news",
        snippet="News snippet",
    )
    monkeypatch.setattr(exa_news, "fetch_exa_news", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(exa_news, "fetch_free_rss_news", lambda *_args, **_kwargs: [article])

    articles, status = exa_news.ingest_asset_news_with_status(
        asset, exa_api_key="test-key", mode="auto"
    )

    assert articles == [article]
    assert status.provider == "google_news_rss"
    assert status.status == "fallback"
    assert status.item_count == 1
