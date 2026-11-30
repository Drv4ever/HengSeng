"""Apify actor orchestration and zero-cost public web scrapers for HKEX & KRX social sources."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from bs4 import BeautifulSoup

from hengseng.ingestion.utils import matches_asset, parse_timestamp_utc
from hengseng.schemas import ExchangeConfig, IngestionStatus, SocialPost, SocialSourceConfig

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-HK,zh-TW,ko-KR,ko,en-US;q=0.9,en;q=0.8",
}


def _make_post_id(source: str, ticker: str, raw_id: str) -> str:
    return hashlib.sha256(f"{source}:{ticker}:{raw_id}".encode()).hexdigest()[:16]


def _run_apify_actor(
    apify_token: str,
    actor_id: str,
    run_input: dict[str, Any],
    max_items: int = 80,
) -> list[dict[str, Any]]:
    """Invoke an Apify Actor and return its dataset items."""
    from apify_client import ApifyClient

    client = ApifyClient(apify_token)
    run = client.actor(actor_id).call(run_input=run_input, timeout_secs=120)
    dataset_id = run.get("defaultDatasetId")
    if not dataset_id:
        return []
    items = list(client.dataset(dataset_id).iterate_items(limit=max_items))
    return items


# ---------------------------------------------------------------------------
# Apify-backed scrapers (with Actor IDs preserved for reproducibility)
# ---------------------------------------------------------------------------

def scrape_with_apify_source(
    apify_token: str,
    exchange: ExchangeConfig,
    source: SocialSourceConfig,
    lookback_days: int = 10,
) -> list[SocialPost]:
    """Run the configured Apify Actor for a social source and normalize to SocialPost."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    posts: list[SocialPost] = []

    if source.id == "telegram_hk":
        channels = source.channels or ["hkstocknews"]
        run_input = {
            "channels": [f"https://t.me/s/{ch}" for ch in channels],
            "postsCount": 60,
        }
        items = _run_apify_actor(apify_token, source.apify_actor_id, run_input)
        for item in items:
            text = (item.get("text") or item.get("message") or "").strip()
            if not text:
                continue
            ts = parse_timestamp_utc(item.get("date") or item.get("timestamp"), default_tz="UTC")
            if ts < cutoff:
                continue
            for asset in exchange.assets:
                if matches_asset(text, asset):
                    posts.append(
                        SocialPost(
                            post_id=_make_post_id(source.id, asset.ticker, str(item.get("id", text[:40]))),
                            exchange=exchange.id,
                            ticker=asset.ticker,
                            source=source.id,
                            actor_id=source.apify_actor_id,
                            timestamp_utc=ts,
                            author=str(item.get("channel") or "telegram_channel"),
                            author_followers=item.get("subscribers") or item.get("followers"),
                            text=text,
                            likes=int(item.get("reactions") or 0),
                            reposts=int(item.get("forwards") or 0),
                            views=int(item.get("views") or 0),
                            url=item.get("url"),
                            language="zh",
                        )
                    )
        return posts

    if source.id == "lihkg":
        run_input = {
            "categoryId": 15,  # 財經台 (Finance channel)
            "maxThreads": 40,
            "includeReplies": True,
        }
        items = _run_apify_actor(apify_token, source.apify_actor_id, run_input)
        for item in items:
            title = item.get("title") or ""
            body = item.get("content") or item.get("msg") or ""
            text = f"{title} {body}".strip()
            if not text:
                continue
            ts = parse_timestamp_utc(
                item.get("last_reply_time") or item.get("create_time") or item.get("timestamp"),
                default_tz=exchange.timezone,
            )
            if ts < cutoff:
                continue
            for asset in exchange.assets:
                if matches_asset(text, asset):
                    posts.append(
                        SocialPost(
                            post_id=_make_post_id(source.id, asset.ticker, str(item.get("thread_id", text[:40]))),
                            exchange=exchange.id,
                            ticker=asset.ticker,
                            source=source.id,
                            actor_id=source.apify_actor_id,
                            timestamp_utc=ts,
                            author=str(item.get("user_nickname") or "lihkg_anon"),
                            author_followers=None,
                            text=text[:1000],
                            likes=int(item.get("like_count") or 0),
                            reposts=int(item.get("no_of_reply") or 0),
                            views=0,
                            url=item.get("url"),
                            language="zh-HK",
                        )
                    )
        return posts

    if source.id == "naver_finance":
        start_urls = [
            {
                "url": (source.board_url_template or "https://finance.naver.com/item/board.naver?code={local_code}").format(
                    local_code=a.local_code
                ),
                "userData": {"ticker": a.ticker},
            }
            for a in exchange.assets
        ]
        page_function = """
        async function pageFunction(context) {
            const { $, request } = context;
            const rows = [];
            $('table.type2 tbody tr').each((_, el) => {
                const title = $(el).find('td.title a').text().trim();
                const dateText = $(el).find('td:first-child span').text().trim();
                const views = parseInt($(el).find('td:nth-child(4) span').text().replace(/,/g, ''), 10) || 0;
                const likes = parseInt($(el).find('td:nth-child(5) strong').text().replace(/,/g, ''), 10) || 0;
                if (title) {
                    rows.push({
                        ticker: request.userData.ticker,
                        title,
                        dateText,
                        views,
                        likes,
                        url: request.url
                    });
                }
            });
            return rows;
        }
        """
        items = _run_apify_actor(
            apify_token,
            source.apify_actor_id,
            {"startUrls": start_urls, "pageFunction": page_function, "maxRequestsPerCrawl": 15},
            max_items=200,
        )
        for item in items:
            ticker = item.get("ticker", "")
            text = (item.get("title") or "").strip()
            if not ticker or not text:
                continue
            ts = parse_timestamp_utc(item.get("dateText"), default_tz=exchange.timezone)
            if ts < cutoff:
                continue
            posts.append(
                SocialPost(
                    post_id=_make_post_id(source.id, ticker, f"{text}:{ts.isoformat()}"),
                    exchange=exchange.id,
                    ticker=ticker,
                    source=source.id,
                    actor_id=source.apify_actor_id,
                    timestamp_utc=ts,
                    author="naver_anon",
                    author_followers=None,
                    text=text,
                    likes=int(item.get("likes") or 0),
                    reposts=0,
                    views=int(item.get("views") or 0),
                    url=item.get("url"),
                    language="ko",
                )
            )
        return posts

    if source.id == "daum_finance":
        start_urls = [
            {
                "url": (source.talks_api_template or "https://finance.daum.net/api/talk/A{local_code}?page=1&perPage=30").format(
                    local_code=a.local_code
                ),
                "userData": {"ticker": a.ticker},
            }
            for a in exchange.assets
        ]
        page_function = """
        async function pageFunction(context) {
            const { body, request } = context;
            const json = JSON.parse(body.toString());
            return (json.data || []).map(d => ({
                ticker: request.userData.ticker,
                id: d.id,
                text: (d.title || '') + ' ' + (d.content || ''),
                createdAt: d.createdAt,
                likes: d.likeCount || 0,
                comments: d.commentCount || 0,
                views: d.readCount || 0
            }));
        }
        """
        items = _run_apify_actor(
            apify_token,
            source.apify_actor_id,
            {"startUrls": start_urls, "pageFunction": page_function, "maxRequestsPerCrawl": 15},
            max_items=200,
        )
        for item in items:
            ticker = item.get("ticker", "")
            text = (item.get("text") or "").strip()
            if not ticker or not text:
                continue
            ts = parse_timestamp_utc(item.get("createdAt"), default_tz=exchange.timezone)
            if ts < cutoff:
                continue
            posts.append(
                SocialPost(
                    post_id=_make_post_id(source.id, ticker, str(item.get("id", text[:40]))),
                    exchange=exchange.id,
                    ticker=ticker,
                    source=source.id,
                    actor_id=source.apify_actor_id,
                    timestamp_utc=ts,
                    author="daum_user",
                    author_followers=None,
                    text=text[:1000],
                    likes=int(item.get("likes") or 0),
                    reposts=int(item.get("comments") or 0),
                    views=int(item.get("views") or 0),
                    language="ko",
                )
            )
        return posts

    return posts


# ---------------------------------------------------------------------------
# Free direct public scrapers (zero-cost fallback when APIFY_API_TOKEN is empty)
# ---------------------------------------------------------------------------

def _parse_human_count(raw: str) -> int:
    s = raw.strip().upper().replace(",", "")
    if not s:
        return 0
    try:
        if s.endswith("K"):
            return int(float(s[:-1]) * 1_000)
        if s.endswith("M"):
            return int(float(s[:-1]) * 1_000_000)
        return int(float(s))
    except ValueError:
        return 0


def scrape_free_telegram_hk(
    exchange: ExchangeConfig,
    source: SocialSourceConfig,
    lookback_days: int = 10,
) -> list[SocialPost]:
    """Fetch public Telegram channel preview HTML (t.me/s/<channel>) at zero cost."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    posts: list[SocialPost] = []
    channels = source.channels or ["hkstocknews"]

    with httpx.Client(headers=_HEADERS, timeout=15.0, follow_redirects=True) as client:
        for ch in channels:
            try:
                resp = client.get(f"https://t.me/s/{ch}")
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, "html.parser")
                subs_el = soup.select_one(".tgme_channel_info_counter .counter_value")
                followers = _parse_human_count(subs_el.text) if subs_el else None

                for msg in soup.select(".tgme_widget_message"):
                    text_el = msg.select_one(".tgme_widget_message_text")
                    time_el = msg.select_one("time[datetime]")
                    views_el = msg.select_one(".tgme_widget_message_views")
                    if not text_el or not time_el:
                        continue
                    text = text_el.get_text(" ", strip=True)
                    ts = parse_timestamp_utc(time_el.get("datetime"), default_tz="UTC")
                    if ts < cutoff:
                        continue
                    views = _parse_human_count(views_el.text) if views_el else 0
                    msg_id = msg.get("data-post", text[:30])

                    for asset in exchange.assets:
                        if matches_asset(text, asset):
                            posts.append(
                                SocialPost(
                                    post_id=_make_post_id(source.id, asset.ticker, msg_id),
                                    exchange=exchange.id,
                                    ticker=asset.ticker,
                                    source=source.id,
                                    actor_id=f"{source.apify_actor_id} (free-direct)",
                                    timestamp_utc=ts,
                                    author=ch,
                                    author_followers=followers,
                                    text=text[:1000],
                                    likes=0,
                                    reposts=0,
                                    views=views,
                                    url=f"https://t.me/{msg_id}",
                                    language="zh",
                                )
                            )
            except Exception:
                continue
    return posts


def scrape_free_lihkg(
    exchange: ExchangeConfig,
    source: SocialSourceConfig,
    lookback_days: int = 10,
) -> list[SocialPost]:
    """Fetch public LIHKG Finance (cat_id=15) thread titles via public JSON endpoint."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    posts: list[SocialPost] = []
    headers = {**_HEADERS, "Referer": "https://lihkg.com/category/15"}

    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
        for page in (1, 2):
            try:
                resp = client.get(
                    f"https://lihkg.com/api_v2/thread/category?cat_id=15&page={page}&count=60&type=now"
                )
                if resp.status_code != 200:
                    break
                payload = resp.json()
                items = payload.get("response", {}).get("items", [])
                for item in items:
                    title = str(item.get("title") or "").strip()
                    if not title:
                        continue
                    ts = parse_timestamp_utc(
                        item.get("last_reply_time") or item.get("create_time"),
                        default_tz=exchange.timezone,
                    )
                    if ts < cutoff:
                        continue
                    tid = str(item.get("thread_id") or title[:25])
                    for asset in exchange.assets:
                        if matches_asset(title, asset):
                            posts.append(
                                SocialPost(
                                    post_id=_make_post_id(source.id, asset.ticker, tid),
                                    exchange=exchange.id,
                                    ticker=asset.ticker,
                                    source=source.id,
                                    actor_id=f"{source.apify_actor_id} (free-direct)",
                                    timestamp_utc=ts,
                                    author=str(item.get("user_nickname") or "lihkg_anon"),
                                    author_followers=None,
                                    text=title,
                                    likes=int(item.get("like_count") or 0),
                                    reposts=int(item.get("no_of_reply") or 0),
                                    views=0,
                                    url=f"https://lihkg.com/thread/{tid}/page/1",
                                    language="zh-HK",
                                )
                            )
            except Exception:
                break
    return posts


def scrape_free_naver_finance(
    exchange: ExchangeConfig,
    source: SocialSourceConfig,
    lookback_days: int = 10,
) -> list[SocialPost]:
    """Fetch public Naver Finance 종목토론실 board posts at zero cost."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    posts: list[SocialPost] = []
    headers = {**_HEADERS, "Referer": "https://finance.naver.com/"}

    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
        for asset in exchange.assets:
            for page in (1, 2):
                url = f"https://finance.naver.com/item/board.naver?code={asset.local_code}&page={page}"
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        break
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for tr in soup.select("table.type2 tbody tr"):
                        title_el = tr.select_one("td.title a")
                        date_el = tr.select_one("td:first-child span")
                        if not title_el or not date_el:
                            continue
                        title = title_el.get_text(" ", strip=True)
                        ts = parse_timestamp_utc(date_el.get_text(strip=True), default_tz=exchange.timezone)
                        if ts < cutoff:
                            continue
                        tds = tr.select("td")
                        views = _parse_human_count(tds[3].get_text(strip=True)) if len(tds) > 3 else 0
                        likes = _parse_human_count(tds[4].get_text(strip=True)) if len(tds) > 4 else 0
                        href = title_el.get("href") or ""
                        posts.append(
                            SocialPost(
                                post_id=_make_post_id(source.id, asset.ticker, f"{href}:{title[:20]}"),
                                exchange=exchange.id,
                                ticker=asset.ticker,
                                source=source.id,
                                actor_id=f"{source.apify_actor_id} (free-direct)",
                                timestamp_utc=ts,
                                author="naver_anon",
                                author_followers=None,
                                text=title,
                                likes=likes,
                                reposts=0,
                                views=views,
                                url=f"https://finance.naver.com{href}" if href.startswith("/") else url,
                                language="ko",
                            )
                        )
                except Exception:
                    break
    return posts


def scrape_free_daum_finance(
    exchange: ExchangeConfig,
    source: SocialSourceConfig,
    lookback_days: int = 10,
) -> list[SocialPost]:
    """Fetch public Daum Finance stock discussion JSON feed at zero cost."""
    cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
    posts: list[SocialPost] = []

    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        for asset in exchange.assets:
            headers = {
                **_HEADERS,
                "Referer": f"https://finance.daum.net/quotes/A{asset.local_code}",
            }
            api_url = f"https://finance.daum.net/api/talk/A{asset.local_code}?page=1&perPage=30"
            try:
                resp = client.get(api_url, headers=headers)
                if resp.status_code != 200:
                    continue
                data = resp.json().get("data", [])
                for row in data:
                    title = str(row.get("title") or "").strip()
                    body = str(row.get("content") or "").strip()
                    text = f"{title} {body}".strip()
                    if not text:
                        continue
                    ts = parse_timestamp_utc(row.get("createdAt"), default_tz=exchange.timezone)
                    if ts < cutoff:
                        continue
                    posts.append(
                        SocialPost(
                            post_id=_make_post_id(source.id, asset.ticker, str(row.get("id", text[:30]))),
                            exchange=exchange.id,
                            ticker=asset.ticker,
                            source=source.id,
                            actor_id=f"{source.apify_actor_id} (free-direct)",
                            timestamp_utc=ts,
                            author=str(row.get("nickname") or "daum_user"),
                            author_followers=None,
                            text=text[:1000],
                            likes=int(row.get("likeCount") or 0),
                            reposts=int(row.get("commentCount") or 0),
                            views=int(row.get("readCount") or 0),
                            language="ko",
                        )
                    )
            except Exception:
                continue
    return posts


def ingest_exchange_social(
    exchange: ExchangeConfig,
    apify_token: str = "",
    lookback_days: int = 10,
    mode: str = "auto",
) -> list[SocialPost]:
    """Compatibility wrapper returning posts from the provenance-aware ingestion API."""
    posts, _statuses = ingest_exchange_social_with_status(
        exchange=exchange,
        apify_token=apify_token,
        lookback_days=lookback_days,
        mode=mode,
    )
    return posts


def ingest_exchange_social_with_status(
    exchange: ExchangeConfig,
    apify_token: str = "",
    lookback_days: int = 10,
    mode: str = "auto",
) -> tuple[list[SocialPost], list[IngestionStatus]]:
    """Ingest each configured social source and return safe provider provenance."""
    all_posts: list[SocialPost] = []
    statuses: list[IngestionStatus] = []
    free_dispatch = {
        "telegram_hk": scrape_free_telegram_hk,
        "lihkg": scrape_free_lihkg,
        "naver_finance": scrape_free_naver_finance,
        "daum_finance": scrape_free_daum_finance,
    }

    for source in exchange.social_sources:
        source_posts: list[SocialPost] = []
        provider = "none"
        status = "empty"
        error_type: str | None = None
        actor_id: str | None = None
        if mode != "free" and apify_token:
            try:
                source_posts = scrape_with_apify_source(
                    apify_token=apify_token,
                    exchange=exchange,
                    source=source,
                    lookback_days=lookback_days,
                )
                if source_posts:
                    provider = "apify"
                    actor_id = source.apify_actor_id
                    status = "success"
            except Exception:
                source_posts = []
                error_type = "Apify request failed"

        if not source_posts and source.id in free_dispatch:
            try:
                source_posts = free_dispatch[source.id](
                    exchange=exchange,
                    source=source,
                    lookback_days=lookback_days,
                )
                provider = "public_direct"
                actor_id = source.apify_actor_id
                status = "fallback" if error_type or (mode != "free" and apify_token) else "success"
            except Exception:
                source_posts = []
                provider = "public_direct"
                status = "failed"
                error_type = (
                    f"{error_type}; public source request failed"
                    if error_type
                    else "Public source request failed"
                )

        if source_posts:
            observed_actors = {p.actor_id for p in source_posts}
            actor_id = sorted(observed_actors)[0]
            if provider == "none":
                provider = "public_direct"
                status = "success"
        elif status != "failed":
            status = "empty"
            if provider == "none":
                provider = "public_direct" if mode == "free" or not apify_token else "apify_and_public"

        timestamps = [p.timestamp_utc for p in source_posts]
        statuses.append(
            IngestionStatus(
                exchange=exchange.id,
                source_id=source.id,
                source_label=source.label,
                provider=provider,
                actor_id=actor_id,
                status=status,
                item_count=len(source_posts),
                first_item_utc=min(timestamps) if timestamps else None,
                last_item_utc=max(timestamps) if timestamps else None,
                error=error_type,
            )
        )

        all_posts.extend(source_posts)

    # Deduplicate by post_id
    dedup: dict[str, SocialPost] = {}
    for p in all_posts:
        dedup[p.post_id] = p
    return sorted(dedup.values(), key=lambda x: x.timestamp_utc), statuses
