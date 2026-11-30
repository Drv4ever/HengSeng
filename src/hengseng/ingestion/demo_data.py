"""Deterministic multilingual demo/fixture generator anchored to real market bars."""

from __future__ import annotations

import hashlib
import random
import re
from datetime import UTC, datetime, time, timedelta

import numpy as np

from hengseng.schemas import AssetConfig, ExchangeConfig, NewsArticle, PriceBar, SocialPost

_HK_BULL_TEMPLATES = [
    "{name} ({code}) 今日資金淨流入勁強，大行上調目標價睇上 {target}，短期突破阻力位！",
    "{code} {name} AI 同雲業務增長超預期，連登巴打睇好中線繼續升，目標 {target}。",
    "Bullish accumulation on {ticker}! Strong support holding near {support}, eyeing {target} next.",
    "{name} 回購力度好大，成交配合升勢，{support} 蚊鐵底支持。",
]

_HK_BEAR_TEMPLATES = [
    "{name} ({code}) 成交縮水兼受壓，小心回吐試 {support} 支持位，短線減倉觀望。",
    "{code} 升唔穿 {target} 阻力位，外資流走壓力大，睇淡。",
    "Bearish divergence on {ticker}; fading bounce near {target}, downside risk to {support}.",
]

_KR_BULL_TEMPLATES = [
    "{name} ({code}) 외국인 수급 유입 강세! 목표가 {target}원 돌파 기대, {support}원 강한 지지선.",
    "{name} 실적 서프라이즈 전망에 개인 매수세 폭발, 롱 포지션 홀딩 갑니다.",
    "HBM/AI 모멘텀으로 {name} ({code}) 상승 추세 전환 확인, 저항선 {target} 돌파 시 추가 급등.",
]

_KR_BEAR_TEMPLATES = [
    "{name} ({code}) 공매도 압력과 차익 실현 매물 출회. {support}원 이탈 시 추가 하락 주의.",
    "{name} {target}원 저항 맞고 밀리네요. 단기 약세 관망 및 비중 축소 추천.",
]


def generate_synthetic_bars(
    asset: AssetConfig,
    days: int = 35,
    as_of_utc: datetime | None = None,
    interval: str = "1h",
) -> list[PriceBar]:
    """Generate deterministic hourly OHLCV bars when offline (yfinance unreachable)."""
    seed = int(hashlib.md5(asset.ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    base_price = 120.0 if asset.exchange == "HKEX" else 75000.0
    if "0700" in asset.ticker:
        base_price = 410.0
    elif "9988" in asset.ticker:
        base_price = 88.0
    elif "3690" in asset.ticker:
        base_price = 165.0
    elif "1810" in asset.ticker:
        base_price = 28.0
    elif "1211" in asset.ticker:
        base_price = 265.0
    elif "005930" in asset.ticker:
        base_price = 58000.0
    elif "000660" in asset.ticker:
        base_price = 185000.0
    elif "035420" in asset.ticker:
        base_price = 195000.0
    elif "035720" in asset.ticker:
        base_price = 42000.0
    elif "005380" in asset.ticker:
        base_price = 225000.0

    end_dt = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    start_dt = end_dt - timedelta(days=days)
    bars: list[PriceBar] = []
    price = base_price

    interval_match = re.fullmatch(r"(\d+)(m|h|d)", interval)
    if not interval_match:
        raise ValueError(f"Unsupported interval: {interval}")
    interval_value, interval_unit = int(interval_match.group(1)), interval_match.group(2)
    duration = (
        timedelta(minutes=interval_value)
        if interval_unit == "m"
        else timedelta(hours=interval_value)
        if interval_unit == "h"
        else None
    )
    sessions = asset.market_sessions_utc or (["01:30-08:00"] if asset.exchange == "HKEX" else ["00:00-06:30"])
    day_count = (end_dt.date() - start_dt.date()).days
    for day_offset in range(day_count + 1):
        cur_day = start_dt.date() + timedelta(days=day_offset)
        if cur_day.weekday() >= 5:
            continue
        for session in sessions:
            start_text, end_text = session.split("-", maxsplit=1)
            sh, sm = map(int, start_text.split(":"))
            eh, em = map(int, end_text.split(":"))
            session_start = datetime.combine(cur_day, time(sh, sm), tzinfo=UTC)
            session_end = datetime.combine(cur_day, time(eh, em), tzinfo=UTC)
            cur = session_start
            if duration is None:
                bar_open = session_start
                bar_close = session_end
                if bar_close > end_dt or bar_open < start_dt:
                    continue
                times = [(bar_open, bar_close)]
            else:
                times = []
                while cur < session_end:
                    close_time = min(cur + duration, session_end)
                    if close_time <= end_dt and cur >= start_dt:
                        times.append((cur, close_time))
                    cur = close_time
            for bar_open, bar_close in times:
                ret = float(rng.normal(0.0003, 0.0085))
                o = price
                c = max(o * (1.0 + ret), 1.0)
                hi = max(o, c) * (1.0 + abs(float(rng.normal(0, 0.004))))
                lo = min(o, c) * (1.0 - abs(float(rng.normal(0, 0.004))))
                vol = float(rng.integers(150_000, 1_800_000))
                bars.append(
                    PriceBar(
                        ticker=asset.ticker,
                        exchange=asset.exchange,
                        timestamp_utc=bar_close,
                        bar_open_utc=bar_open,
                        open=round(o, 2),
                        high=round(hi, 2),
                        low=round(lo, 2),
                        close=round(c, 2),
                        volume=vol,
                    )
                )
                price = c
    return bars


def generate_demo_social_and_news(
    exchange: ExchangeConfig,
    bars_by_ticker: dict[str, list[PriceBar]],
    lookback_days: int = 10,
    as_of_utc: datetime | None = None,
) -> tuple[list[SocialPost], list[NewsArticle]]:
    """Create realistic multilingual social posts & news aligned to actual bar volatility/returns."""
    posts: list[SocialPost] = []
    articles: list[NewsArticle] = []
    now = as_of_utc or datetime.now(UTC)
    cutoff = now - timedelta(days=lookback_days)

    for asset in exchange.assets:
        seed = int(hashlib.md5(f"demo:{asset.ticker}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        bars = [b for b in bars_by_ticker.get(asset.ticker, []) if b.timestamp_utc >= cutoff]
        if not bars:
            continue

        sources = exchange.social_sources
        for idx, bar in enumerate(bars):
            # Look at actual forward bar move weakly with noise so demo OOS signal is realistic (~58% hit rate)
            next_ret = (
                (bars[idx + 1].close - bar.close) / bar.close
                if idx + 1 < len(bars)
                else rng.uniform(-0.01, 0.012)
            )
            n_posts = rng.randint(1, 3)
            for j in range(n_posts):
                src = sources[(idx + j) % len(sources)]
                bullish_prob = 0.62 if next_ret >= 0 else 0.38
                is_bull = rng.random() < bullish_prob
                target = round(bar.close * (1.06 if is_bull else 1.03), 1)
                support = round(bar.close * 0.95, 1)

                if exchange.id == "HKEX":
                    tpl = rng.choice(_HK_BULL_TEMPLATES if is_bull else _HK_BEAR_TEMPLATES)
                    lang = "zh-HK"
                else:
                    tpl = rng.choice(_KR_BULL_TEMPLATES if is_bull else _KR_BEAR_TEMPLATES)
                    lang = "ko"

                text = tpl.format(
                    name=asset.local_name,
                    code=asset.local_code,
                    ticker=asset.ticker,
                    target=target,
                    support=support,
                )
                post_ts = bar.timestamp_utc - timedelta(minutes=rng.randint(5, 50))
                posts.append(
                    SocialPost(
                        post_id=f"demo_{asset.local_code}_{src.id}_{idx}_{j}",
                        exchange=exchange.id,
                        ticker=asset.ticker,
                        source=src.id,
                        actor_id=f"{src.apify_actor_id} (demo)",
                        timestamp_utc=post_ts,
                        author=f"trader_{rng.randint(100, 999)}",
                        author_followers=rng.randint(150, 12000) if "telegram" in src.id else None,
                        text=text,
                        likes=rng.randint(2, 140),
                        reposts=rng.randint(0, 35),
                        views=rng.randint(80, 4500),
                        language=lang,
                    )
                )

        # Generate 5 recent Exa-style news articles over the 10-day window
        for k in range(5):
            day_offset = k * 2 + 1
            pub_ts = now - timedelta(days=day_offset, hours=rng.randint(1, 6))
            is_pos = rng.random() < 0.58
            headline = (
                f"{asset.name} ({asset.ticker}) beats quarterly margin outlook on AI & export demand"
                if is_pos
                else f"{asset.name} ({asset.ticker}) faces regulatory & FX headwinds ahead of guidance"
            )
            articles.append(
                NewsArticle(
                    article_id=f"demo_exa_{asset.local_code}_{k}",
                    exchange=exchange.id,
                    ticker=asset.ticker,
                    source="exa (demo)",
                    published_utc=pub_ts,
                    title=headline,
                    url=f"https://example.com/news/{asset.local_code}/{k}",
                    snippet=f"Analysts review {asset.name} momentum, institutional flows, and near-term catalysts.",
                )
            )

    return posts, articles
