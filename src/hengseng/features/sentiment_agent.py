"""Multilingual (Cantonese/ZH, Korean, EN) sentiment scoring + batched Groq LLM analyst."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from hengseng.schemas import AssetConfig, NewsArticle, ScoredPost, SocialPost

_BULLISH_TERMS = [
    # English
    "bullish", "buy", "long", "breakout", "surge", "rally", "upside", "beat", "strong",
    "support holding", "accumulation", "outperform", "upgrade", "growth",
    # Cantonese / Traditional Chinese
    "睇好", "爆升", "突破", "升", "勁強", "淨流入", "上調", "目標價", "回購", "鐵底",
    "超預期", "吸納", "買入", "長揸", "利好", "強勢",
    # Korean
    "상승", "급등", "돌파", "강세", "매수", "롱", "호재", "서프라이즈", "유입", "지지선",
    "저평가", "홀딩", "추가 매수", "기대", "반등",
]

_BEARISH_TERMS = [
    # English
    "bearish", "sell", "short", "breakdown", "crash", "dump", "downside", "miss", "weak",
    "resistance", "headwinds", "downgrade", "fade", "risk",
    # Cantonese / Traditional Chinese
    "睇淡", "跌", "散水", "穿底", "受壓", "回吐", "流走", "減倉", "利淡", "沽空",
    "縮水", "大跌", "見頂", "走貨",
    # Korean
    "하락", "급락", "약세", "매도", "숏", "공매도", "악재", "이탈", "비중 축소", "손절",
    "차익 실현", "밀리", "고평가", "위험",
]

_PRICE_TARGET_RE = re.compile(r"(?:목표가|지지선|저항선|目標價|支持|阻力|near|to|at|睇上)?\s*(\d{2,6}(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:원|蚊|hkd|krw)?", re.IGNORECASE)


def extract_mentioned_levels(text: str, reference_price: float | None = None, excluded_codes: set[str] | None = None) -> list[float]:
    """Extract plausible price levels discussed in posts, filtering out ticker codes and years."""
    excluded = excluded_codes or set()
    levels: list[float] = []
    for match in _PRICE_TARGET_RE.findall(text):
        cleaned = match.replace(",", "")
        if cleaned in excluded or cleaned in {"2024", "2025", "2026", "2027"}:
            continue
        try:
            val = float(cleaned)
        except ValueError:
            continue
        if reference_price and reference_price > 0:
            if 0.65 * reference_price <= val <= 1.45 * reference_price:
                levels.append(val)
        elif val > 5:
            levels.append(val)
    return sorted(set(levels))


def compute_engagement_weight(post: SocialPost) -> float:
    """Log-clipped engagement weight tolerant of anonymous boards without follower counts."""
    eng = max(0, post.likes) + 2 * max(0, post.reposts) + 0.05 * max(0, post.views)
    base_w = math.log1p(eng) + 0.5
    follower_factor = (
        max(1.0, math.log(2.0 + post.author_followers) / 3.0)
        if post.author_followers and post.author_followers > 0
        else 1.0
    )
    return round(min(base_w * follower_factor, 15.0), 4)


def score_text_lexicon(text: str) -> float:
    """Fast deterministic multilingual lexicon scorer returning [-1.0, 1.0]."""
    lowered = text.lower()
    bull_hits = 0
    bear_hits = 0
    for term, polarity in [*((t, 1) for t in _BULLISH_TERMS), *((t, -1) for t in _BEARISH_TERMS)]:
        term_lower = term.lower()
        position = lowered.find(term_lower)
        if position < 0:
            continue
        negated = _term_is_negated(lowered, position, position + len(term_lower))
        effective_polarity = -polarity if negated else polarity
        if effective_polarity > 0:
            bull_hits += 1
        else:
            bear_hits += 1
    total = bull_hits + bear_hits
    if total == 0:
        return 0.0
    raw = (bull_hits - bear_hits) / math.sqrt(total + 1.0)
    return round(max(-1.0, min(1.0, raw)), 4)


def _term_is_negated(text: str, start: int, end: int) -> bool:
    """Recognize short English, Chinese, and Korean negation contexts."""
    before = text[max(0, start - 16) : start]
    after = text[end : end + 10]
    if re.search(r"\b(?:not|no|never|without|isn't|doesn't|can't|won't)(?:\s+\w+){0,2}\s*$", before):
        return True
    if re.search(r"\b(?:not|no|never|without|isn't|doesn't|can't|won't)\b", after):
        return True
    if any(mark in before[-5:] for mark in ("唔", "不", "冇", "未", "無", "没有", "並非")):
        return True
    if any(mark in before[-8:] + after[:6] for mark in ("안", "못", "않", "없", "아니")):
        return True
    return False


def score_posts(
    posts: list[SocialPost],
    reference_prices: dict[str, float] | None = None,
    asset_codes: dict[str, set[str]] | None = None,
) -> list[ScoredPost]:
    """Score every social post deterministically for high-resolution time-series alignment."""
    ref_map = reference_prices or {}
    code_map = asset_codes or {}
    scored: list[ScoredPost] = []
    for p in posts:
        s = score_text_lexicon(p.text)
        direction = "BULLISH" if s > 0.12 else "BEARISH" if s < -0.12 else "NEUTRAL"
        pos = "LONG" if s > 0.2 else "SHORT" if s < -0.2 else "NEUTRAL"
        levels = extract_mentioned_levels(
            p.text,
            reference_price=ref_map.get(p.ticker),
            excluded_codes=code_map.get(p.ticker),
        )
        scored.append(
            ScoredPost(
                **p.model_dump(),
                sentiment_score=s,
                direction=direction,
                implied_position=pos,
                engagement_weight=compute_engagement_weight(p),
                mentioned_levels=levels,
                scoring_method="multilingual_lexicon",
            )
        )
    return scored


def score_news_articles(articles: list[NewsArticle]) -> list[NewsArticle]:
    """Score news titles and snippets with deterministic lexicon baseline."""
    out: list[NewsArticle] = []
    for art in articles:
        combined = f"{art.title}. {art.snippet}"
        score = score_text_lexicon(combined)
        out.append(
            art.model_copy(
                update={
                    "sentiment_score": score,
                    "scoring_method": "multilingual_lexicon",
                }
            )
        )
    return out


def analyze_ticker_with_groq(
    asset: AssetConfig,
    top_posts: list[ScoredPost],
    articles: list[NewsArticle],
    current_price: float,
    groq_api_key: str,
    groq_model: str = "llama-3.3-70b-versatile",
) -> dict[str, Any]:
    """Use Groq LLM once per ticker (rate-limit friendly) for deep multilingual synthesis."""
    fallback_social = (
        sum(p.sentiment_score * p.engagement_weight for p in top_posts)
        / max(1e-6, sum(p.engagement_weight for p in top_posts))
        if top_posts
        else 0.0
    )
    fallback_news = (
        sum(a.sentiment_score for a in articles) / len(articles) if articles else 0.0
    )
    fallback = {
        "social_sentiment": round(fallback_social, 4),
        "news_sentiment": round(fallback_news, 4),
        "implied_position": (
            "LONG" if fallback_social > 0.12 else "SHORT" if fallback_social < -0.12 else "NEUTRAL"
        ),
        "crowd_price_targets": sorted(
            {lvl for p in top_posts for lvl in p.mentioned_levels}
        )[:4],
        "top_catalysts": [a.title for a in articles[:3]] or ["Retail forum momentum & technical flow"],
        "narrative_summary": (
            f"{asset.name} ({asset.ticker}) shows {len(top_posts)} recent social discussions "
            f"with aggregate sentiment {fallback_social:+.2f} and news tone {fallback_news:+.2f}."
        ),
        "llm_used": False,
    }

    if not groq_api_key or (not top_posts and not articles):
        return fallback

    try:
        from groq import Groq

        client = Groq(api_key=groq_api_key)
        posts_text = "\n".join(
            f"- [{p.source} | likes:{p.likes} views:{p.views}] {p.text[:220]}"
            for p in sorted(top_posts, key=lambda x: x.engagement_weight, reverse=True)[:12]
        )
        news_text = "\n".join(f"- [{a.source}] {a.title}: {a.snippet[:160]}" for a in articles[:6])

        prompt = f"""Analyze retail social posts (Cantonese/Traditional Chinese or Korean/English) and recent news for {asset.name} ({asset.ticker}, current price {current_price:.2f} {asset.currency}).

SOCIAL POSTS:
{posts_text or 'None'}

RECENT NEWS:
{news_text or 'None'}

Return ONLY valid JSON with exact keys:
{{
  "social_sentiment": float between -1.0 and 1.0,
  "news_sentiment": float between -1.0 and 1.0,
  "implied_position": "LONG" | "SHORT" | "NEUTRAL",
  "crowd_price_targets": [list of up to 4 numeric price levels mentioned near current price],
  "top_catalysts": [list of 2-3 concise English catalyst strings],
  "narrative_summary": "2 concise sentences explaining retail vs news sentiment and key price levels."
}}"""

        completion = client.chat.completions.create(
            model=groq_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a quantitative Asian equities sentiment analyst. Output strict JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=450,
            response_format={"type": "json_object"},
        )
        raw_content = completion.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
        targets = [
            float(x)
            for x in parsed.get("crowd_price_targets", [])
            if isinstance(x, (int, float)) and 0.65 * current_price <= float(x) <= 1.45 * current_price
        ]
        return {
            "social_sentiment": max(-1.0, min(1.0, float(parsed.get("social_sentiment", fallback_social)))),
            "news_sentiment": max(-1.0, min(1.0, float(parsed.get("news_sentiment", fallback_news)))),
            "implied_position": parsed.get("implied_position", fallback["implied_position"])
            if parsed.get("implied_position") in {"LONG", "SHORT", "NEUTRAL"}
            else fallback["implied_position"],
            "crowd_price_targets": targets or fallback["crowd_price_targets"],
            "top_catalysts": [str(c) for c in parsed.get("top_catalysts", [])[:3]] or fallback["top_catalysts"],
            "narrative_summary": str(parsed.get("narrative_summary") or fallback["narrative_summary"]),
            "llm_used": True,
        }
    except Exception:
        return fallback
