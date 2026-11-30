"""End-to-end orchestration pipeline for HengSeng & KRX sentiment price prediction."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hengseng.config import Settings, load_universe
from hengseng.features.aligner import align_asset_features
from hengseng.features.sentiment_agent import (
    analyze_ticker_with_groq,
    score_news_articles,
    score_posts,
)
from hengseng.features.support_resistance import compute_support_resistance
from hengseng.ingestion.apify_scraper import ingest_exchange_social
from hengseng.ingestion.demo_data import (
    generate_demo_social_and_news,
    generate_synthetic_bars,
)
from hengseng.ingestion.exa_news import ingest_asset_news
from hengseng.ingestion.market_data import bars_to_dataframe, fetch_ohlcv_bars
from hengseng.modeling.predictor import predict_next_frontier
from hengseng.modeling.walk_forward import WalkForwardOutput, run_walk_forward_validation
from hengseng.reporting.report_generator import generate_visual_report
from hengseng.schemas import (
    NewsArticle,
    OOSModelComparison,
    PriceBar,
    SocialPost,
    TickerSignal,
)


@dataclass
class PipelineResult:
    signals: list[TickerSignal]
    comparisons: list[OOSModelComparison]
    panel_df: pd.DataFrame
    wf_output: WalkForwardOutput
    report_html: Path
    report_json: Path
    effective_mode: str


def _resolve_mode(requested_mode: str, settings: Settings) -> str:
    if requested_mode in {"demo", "free", "live"}:
        return requested_mode
    if settings.apify_api_token and settings.exa_api_key:
        return "live"
    return "free"


def run_pipeline(
    mode: str = "auto",
    interval: str | None = None,
    lookback_days: int | None = None,
    settings: Settings | None = None,
) -> PipelineResult:
    """Execute ingestion, multilingual scoring, UTC alignment, OOS validation, and reporting."""
    cfg = settings or Settings()
    eff_mode = _resolve_mode(mode, cfg)
    bar_interval = interval or cfg.hengseng_bar_interval
    days = lookback_days or cfg.hengseng_lookback_days
    universe = load_universe()

    bars_by_ticker: dict[str, list[PriceBar]] = {}
    all_posts: list[SocialPost] = []
    all_articles: list[NewsArticle] = []

    # Stage 1: Ingestion
    for _ex_id, ex_cfg in universe.items():
        for asset in ex_cfg.assets:
            bars: list[PriceBar] = []
            try:
                bars = fetch_ohlcv_bars(asset, interval=bar_interval, lookback_days=max(days * 4, 40))
            except Exception:
                bars = []
            if not bars:
                bars = generate_synthetic_bars(asset, days=max(days * 3, 35))
            bars_by_ticker[asset.ticker] = bars

        if eff_mode == "demo":
            ex_posts, ex_articles = generate_demo_social_and_news(
                ex_cfg, bars_by_ticker=bars_by_ticker, lookback_days=days
            )
        else:
            ex_posts = ingest_exchange_social(
                exchange=ex_cfg,
                apify_token=cfg.apify_api_token,
                lookback_days=days,
                mode=eff_mode,
            )
            ex_articles = []
            for asset in ex_cfg.assets:
                ex_articles.extend(
                    ingest_asset_news(
                        asset=asset,
                        exa_api_key=cfg.exa_api_key,
                        tavily_api_key=cfg.tavily_api_key,
                        lookback_days=days,
                        mode=eff_mode,
                    )
                )

        all_posts.extend(ex_posts)
        all_articles.extend(ex_articles)

    # Cache raw ingested artifacts
    (cfg.data_raw_dir / "social_posts.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in all_posts], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (cfg.data_raw_dir / "news_articles.json").write_text(
        json.dumps([a.model_dump(mode="json") for a in all_articles], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Stage 2: Score posts/news & build causal UTC panel
    ref_prices = {
        t: b[-1].close for t, b in bars_by_ticker.items() if b
    }
    code_exclusions = {
        a.ticker: {a.local_code, a.ticker.split(".")[0]}
        for ex in universe.values()
        for a in ex.assets
    }
    scored_posts = score_posts(all_posts, reference_prices=ref_prices, asset_codes=code_exclusions)
    scored_news = score_news_articles(all_articles)

    posts_by_ticker: dict[str, list] = {}
    for p in scored_posts:
        posts_by_ticker.setdefault(p.ticker, []).append(p)

    news_by_ticker: dict[str, list] = {}
    for a in scored_news:
        news_by_ticker.setdefault(a.ticker, []).append(a)

    panel_frames: list[pd.DataFrame] = []
    for ex_cfg in universe.values():
        for asset in ex_cfg.assets:
            df_asset = align_asset_features(
                bars=bars_by_ticker[asset.ticker],
                posts=posts_by_ticker.get(asset.ticker, []),
                articles=news_by_ticker.get(asset.ticker, []),
            )
            if not df_asset.empty:
                panel_frames.append(df_asset)

    panel_df = pd.concat(panel_frames, ignore_index=True)
    panel_df.to_csv(cfg.data_processed_dir / "aligned_panel.csv", index=False)

    # Stage 3: Purged Walk-Forward Validation + n+1 Prediction
    wf_output = run_walk_forward_validation(panel_df)
    forecasts = predict_next_frontier(panel_df, wf_output)

    # Stage 4: Groq Analyst Synthesis + Hybrid S/R + Signal Assembly
    signals: list[TickerSignal] = []
    for ex_id, ex_cfg in universe.items():
        actor_ids = [s.apify_actor_id for s in ex_cfg.social_sources]
        for asset in ex_cfg.assets:
            t_posts = posts_by_ticker.get(asset.ticker, [])
            t_news = news_by_ticker.get(asset.ticker, [])
            df_bars = bars_to_dataframe(bars_by_ticker[asset.ticker])
            curr_price = float(df_bars["close"].iloc[-1])

            llm_summary = analyze_ticker_with_groq(
                asset=asset,
                top_posts=t_posts,
                articles=t_news,
                current_price=curr_price,
                groq_api_key=cfg.groq_api_key,
                groq_model=cfg.groq_model,
            )

            crowd_targets = list(llm_summary.get("crowd_price_targets", []))
            for p in t_posts:
                crowd_targets.extend(p.mentioned_levels)
            sr = compute_support_resistance(df_bars, crowd_targets=crowd_targets)

            fc = forecasts.get(
                asset.ticker,
                {
                    "current_price": curr_price,
                    "predicted_next_price": curr_price,
                    "predicted_return_pct": 0.0,
                    "prediction_low": round(curr_price * 0.985, 2),
                    "prediction_high": round(curr_price * 1.015, 2),
                    "position": "NEUTRAL",
                    "position_size_pct": 0.0,
                },
            )

            soc_sent = float(llm_summary["social_sentiment"])
            news_sent = float(llm_summary["news_sentiment"])
            direction = (
                "BULLISH" if soc_sent > 0.10 else "BEARISH" if soc_sent < -0.10 else "NEUTRAL"
            )
            src_counts = dict(Counter(p.source for p in t_posts))
            total_eng = sum(p.likes + p.reposts + p.views for p in t_posts)
            used_actors = sorted({p.actor_id for p in t_posts}) or actor_ids

            signals.append(
                TickerSignal(
                    exchange=ex_id,
                    ticker=asset.ticker,
                    asset_name=asset.name,
                    local_name=asset.local_name,
                    currency=asset.currency,
                    current_price=float(fc["current_price"]),
                    predicted_next_price=float(fc["predicted_next_price"]),
                    predicted_return_pct=float(fc["predicted_return_pct"]),
                    prediction_low=float(fc["prediction_low"]),
                    prediction_high=float(fc["prediction_high"]),
                    horizon_label=f"n+1 ({bar_interval})",
                    sentiment_score=round(soc_sent, 4),
                    news_sentiment_score=round(news_sent, 4),
                    sentiment_divergence=round(soc_sent - news_sent, 4),
                    direction=direction,
                    position=str(fc["position"]),
                    position_size_pct=float(fc["position_size_pct"]),
                    mention_count=len(t_posts),
                    source_breakdown=src_counts,
                    total_engagement=total_eng,
                    support_resistance=sr,
                    top_catalysts=list(llm_summary["top_catalysts"]),
                    narrative_summary=str(llm_summary["narrative_summary"]),
                    actor_ids_used=used_actors,
                )
            )

    report_html = cfg.reports_dir / "hengseng_report.html"
    report_json = cfg.reports_dir / "signals_summary.json"
    generate_visual_report(
        signals=signals,
        comparisons=wf_output.comparisons,
        panel_df=panel_df,
        oos_df=wf_output.oos_predictions,
        output_html=report_html,
        output_json=report_json,
        run_mode=eff_mode,
    )

    return PipelineResult(
        signals=signals,
        comparisons=wf_output.comparisons,
        panel_df=panel_df,
        wf_output=wf_output,
        report_html=report_html,
        report_json=report_json,
        effective_mode=eff_mode,
    )
