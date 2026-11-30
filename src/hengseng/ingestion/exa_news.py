"""Recent asset news ingestion via Exa.com (primary), Tavily (optional), and free RSS fallback."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from urllib.parse import quote_plus

import httpx

from hengseng.ingestion.utils import parse_timestamp_utc
from hengseng.schemas import AssetConfig, IngestionStatus, NewsArticle


def fetch_exa_news(
    asset: AssetConfig,
    exa_api_key: str,
    lookback_days: int = 10,
    num_results: int = 8,
) -> list[NewsArticle]:
    """Query Exa.com for recent asset news within the last N days."""
    from exa_py import Exa

    client = Exa(api_key=exa_api_key)
    start_dt = (datetime.now(UTC) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    query = f"{asset.name} {asset.local_name} {asset.ticker} stock earnings news"

    response = client.search_and_contents(
        query=query,
        category="news",
        start_published_date=start_dt,
        num_results=num_results,
        text={"max_characters": 800},
        highlights=True,
    )

    articles: list[NewsArticle] = []
    for item in getattr(response, "results", []):
        url = getattr(item, "url", "") or ""
        title = getattr(item, "title", "") or asset.name
        pub_raw = getattr(item, "published_date", None)
        highlights = getattr(item, "highlights", None) or []
        text_body = getattr(item, "text", "") or ""
        snippet = " ".join(highlights) if highlights else text_body[:500]
        aid = hashlib.sha256(f"exa:{asset.ticker}:{url}".encode()).hexdigest()[:16]
        articles.append(
            NewsArticle(
                article_id=aid,
                exchange=asset.exchange,
                ticker=asset.ticker,
                source="exa",
                published_utc=parse_timestamp_utc(pub_raw),
                title=title.strip(),
                url=url,
                snippet=(snippet or title).strip(),
            )
        )
    return articles


def fetch_tavily_news(
    asset: AssetConfig,
    tavily_api_key: str,
    lookback_days: int = 10,
    num_results: int = 6,
) -> list[NewsArticle]:
    """Optional Tavily news search fallback when EXA_API_KEY is not used."""
    payload = {
        "api_key": tavily_api_key,
        "query": f"{asset.name} {asset.ticker} stock market news",
        "topic": "news",
        "days": lookback_days,
        "max_results": num_results,
    }
    resp = httpx.post("https://api.tavily.com/search", json=payload, timeout=20.0)
    resp.raise_for_status()
    data = resp.json()
    articles: list[NewsArticle] = []
    for item in data.get("results", []):
        url = item.get("url", "")
        title = item.get("title", asset.name)
        aid = hashlib.sha256(f"tavily:{asset.ticker}:{url}".encode()).hexdigest()[:16]
        articles.append(
            NewsArticle(
                article_id=aid,
                exchange=asset.exchange,
                ticker=asset.ticker,
                source="tavily",
                published_utc=parse_timestamp_utc(item.get("published_date")),
                title=title.strip(),
                url=url,
                snippet=(item.get("content") or title)[:500],
            )
        )
    return articles


def fetch_free_rss_news(
    asset: AssetConfig,
    lookback_days: int = 10,
    num_results: int = 8,
) -> list[NewsArticle]:
    """Zero-cost fallback using Google News RSS for recent localized & English asset news."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    if asset.exchange == "HKEX":
        q = quote_plus(f"{asset.name} OR {asset.local_name} {asset.local_code}")
        rss_url = f"https://news.google.com/rss/search?q={q}&hl=zh-HK&gl=HK&ceid=HK:zh-Hant"
    else:
        q = quote_plus(f"{asset.name} OR {asset.local_name} {asset.local_code}")
        rss_url = f"https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"

    headers = {"User-Agent": "Mozilla/5.0 (compatible; HengSengAgent/0.1)"}
    resp = httpx.get(rss_url, headers=headers, timeout=15.0, follow_redirects=True)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    articles: list[NewsArticle] = []
    for item in root.findall("./channel/item")[: num_results * 2]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = item.findtext("pubDate")
        pub_dt = parse_timestamp_utc(pub_raw)
        if pub_dt < cutoff:
            continue
        aid = hashlib.sha256(f"rss:{asset.ticker}:{link}".encode()).hexdigest()[:16]
        articles.append(
            NewsArticle(
                article_id=aid,
                exchange=asset.exchange,
                ticker=asset.ticker,
                source="google_news_rss",
                published_utc=pub_dt,
                title=title,
                url=link,
                snippet=title,
            )
        )
        if len(articles) >= num_results:
            break
    return articles


def ingest_asset_news(
    asset: AssetConfig,
    exa_api_key: str = "",
    tavily_api_key: str = "",
    lookback_days: int = 10,
    mode: str = "auto",
) -> list[NewsArticle]:
    """Compatibility wrapper returning articles from the provenance-aware API."""
    articles, _status = ingest_asset_news_with_status(
        asset=asset,
        exa_api_key=exa_api_key,
        tavily_api_key=tavily_api_key,
        lookback_days=lookback_days,
        mode=mode,
    )
    return articles


def ingest_asset_news_with_status(
    asset: AssetConfig,
    exa_api_key: str = "",
    tavily_api_key: str = "",
    lookback_days: int = 10,
    mode: str = "auto",
) -> tuple[list[NewsArticle], IngestionStatus]:
    """Fetch recent ticker news and report the selected provider without secret data."""
    attempted: list[str] = []
    error: str | None = None
    if mode != "free" and exa_api_key:
        attempted.append("exa")
        try:
            res = fetch_exa_news(asset, exa_api_key=exa_api_key, lookback_days=lookback_days)
            if res:
                return res, _news_status(asset, "exa", res, "success")
        except Exception:
            error = "Exa request failed"

    if mode != "free" and tavily_api_key:
        attempted.append("tavily")
        try:
            res = fetch_tavily_news(asset, tavily_api_key=tavily_api_key, lookback_days=lookback_days)
            if res:
                return res, _news_status(asset, "tavily", res, "fallback" if attempted[0] == "exa" else "success", error)
        except Exception:
            error = "Tavily request failed"

    try:
        res = fetch_free_rss_news(asset, lookback_days=lookback_days)
        status = "fallback" if attempted else ("success" if res else "empty")
        if not res and error:
            status = "failed"
        return res, _news_status(asset, "google_news_rss", res, status, error)
    except Exception:
        message = f"{error}; RSS request failed" if error else "RSS request failed"
        return [], _news_status(asset, "google_news_rss", [], "failed", message)


def _news_status(
    asset: AssetConfig,
    provider: str,
    articles: list[NewsArticle],
    status: str,
    error: str | None = None,
) -> IngestionStatus:
    timestamps = [article.published_utc for article in articles]
    return IngestionStatus(
        exchange=asset.exchange,
        source_id=f"news:{asset.ticker}",
        source_label=f"News ({asset.ticker})",
        provider=provider,
        status=status,  # type: ignore[arg-type]
        item_count=len(articles),
        first_item_utc=min(timestamps) if timestamps else None,
        last_item_utc=max(timestamps) if timestamps else None,
        error=error,
    )
