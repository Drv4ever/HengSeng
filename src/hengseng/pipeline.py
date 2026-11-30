"""End-to-end orchestration pipeline for HengSeng & KRX sentiment price prediction."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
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
from hengseng.ingestion.apify_scraper import ingest_exchange_social_with_status
from hengseng.ingestion.demo_data import (
    generate_demo_social_and_news,
    generate_synthetic_bars,
)
from hengseng.ingestion.exa_news import ingest_asset_news_with_status
from hengseng.ingestion.market_data import (
    bars_to_dataframe,
    fetch_ohlcv_bars,
    next_scheduled_bar_close,
)
from hengseng.modeling.predictor import predict_next_frontier
from hengseng.modeling.walk_forward import WalkForwardOutput, run_walk_forward_validation
from hengseng.reporting.report_generator import generate_visual_report
from hengseng.schemas import (
    IngestionStatus,
    NewsArticle,
    OOSModelComparison,
    PriceBar,
    RunManifest,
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
    run_manifest: RunManifest


def _resolve_mode(requested_mode: str, settings: Settings) -> str:
    if requested_mode in {"demo", "free", "live", "auto"}:
        return requested_mode
    raise ValueError("mode must be one of: auto, live, free, demo")


def run_pipeline(
    mode: str = "auto",
    interval: str | None = None,
    lookback_days: int | None = None,
    settings: Settings | None = None,
) -> PipelineResult:
    """Execute ingestion, multilingual scoring, UTC alignment, OOS validation, and reporting."""
    cfg = settings or Settings()
    eff_mode = _resolve_mode(mode, cfg)
    if eff_mode == "live" and (not cfg.apify_api_token or not cfg.exa_api_key):
        missing = [
            name
            for name, value in (("APIFY_API_TOKEN", cfg.apify_api_token), ("EXA_API_KEY", cfg.exa_api_key))
            if not value
        ]
        raise ValueError(f"live mode requires credentials: {', '.join(missing)}")
    bar_interval = interval or cfg.hengseng_bar_interval
    days = lookback_days or cfg.hengseng_lookback_days
    universe = load_universe()
    demo_as_of = datetime(2026, 11, 27, 8, 0, tzinfo=UTC)
    run_as_of = demo_as_of if eff_mode == "demo" else datetime.now(UTC)

    bars_by_ticker: dict[str, list[PriceBar]] = {}
    all_posts: list[SocialPost] = []
    all_articles: list[NewsArticle] = []
    ingestion_statuses: list[IngestionStatus] = []

    # Stage 1: Ingestion
    for ex_id, ex_cfg in universe.items():
        for asset in ex_cfg.assets:
            if eff_mode == "demo":
                bars = generate_synthetic_bars(
                    asset, days=max(days * 3, 35), as_of_utc=demo_as_of, interval=bar_interval
                )
                provider = "synthetic_demo"
                bar_status = "success"
                bar_error = None
            else:
                bars = []
                try:
                    bars = fetch_ohlcv_bars(asset, interval=bar_interval, lookback_days=max(days * 4, 40))
                    provider = "yfinance"
                    bar_status = "success" if bars else "empty"
                    bar_error = None
                except Exception as exc:
                    provider = "yfinance"
                    bar_status = "fallback"
                    bar_error = f"Market data request failed ({type(exc).__name__})"
                if not bars:
                    bars = generate_synthetic_bars(
                        asset, days=max(days * 3, 35), as_of_utc=run_as_of, interval=bar_interval
                    )
                    if bar_status == "empty":
                        bar_status = "fallback"
                        bar_error = "No market bars returned; synthetic bars used"
                if bars:
                    bars = [b for b in bars if b.timestamp_utc <= run_as_of]
            bar_times = [b.timestamp_utc for b in bars]
            ingestion_statuses.append(
                IngestionStatus(
                    exchange=ex_id,
                    source_id=f"market:{asset.ticker}",
                    source_label=f"Market bars ({asset.ticker})",
                    provider=provider,
                    status=bar_status,
                    item_count=len(bars),
                    first_item_utc=min(bar_times) if bar_times else None,
                    last_item_utc=max(bar_times) if bar_times else None,
                    error=bar_error,
                )
            )
            bars_by_ticker[asset.ticker] = bars

        if eff_mode == "demo":
            ex_posts, ex_articles = generate_demo_social_and_news(
                ex_cfg, bars_by_ticker=bars_by_ticker, lookback_days=days, as_of_utc=demo_as_of
            )
            for source in ex_cfg.social_sources:
                items = [p for p in ex_posts if p.source == source.id]
                timestamps = [p.timestamp_utc for p in items]
                ingestion_statuses.append(
                    IngestionStatus(
                        exchange=ex_id,
                        source_id=source.id,
                        source_label=source.label,
                        provider="synthetic_demo",
                        actor_id=source.apify_actor_id,
                        status="success" if items else "empty",
                        item_count=len(items),
                        first_item_utc=min(timestamps) if timestamps else None,
                        last_item_utc=max(timestamps) if timestamps else None,
                    )
                )
            for asset in ex_cfg.assets:
                items = [a for a in ex_articles if a.ticker == asset.ticker]
                timestamps = [a.published_utc for a in items]
                ingestion_statuses.append(
                    IngestionStatus(
                        exchange=ex_id,
                        source_id=f"news:{asset.ticker}",
                        source_label=f"News ({asset.ticker})",
                        provider="synthetic_demo",
                        status="success" if items else "empty",
                        item_count=len(items),
                        first_item_utc=min(timestamps) if timestamps else None,
                        last_item_utc=max(timestamps) if timestamps else None,
                    )
                )
        else:
            ex_posts, social_statuses = ingest_exchange_social_with_status(
                exchange=ex_cfg,
                apify_token=cfg.apify_api_token,
                lookback_days=days,
                mode=eff_mode,
            )
            ingestion_statuses.extend(social_statuses)
            ex_articles = []
            for asset in ex_cfg.assets:
                articles, status = ingest_asset_news_with_status(
                    asset=asset,
                    exa_api_key=cfg.exa_api_key,
                    tavily_api_key=cfg.tavily_api_key,
                    lookback_days=days,
                    mode=eff_mode,
                )
                ex_articles.extend(articles)
                ingestion_statuses.append(status)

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
        for asset in ex_cfg.assets:
            t_posts = posts_by_ticker.get(asset.ticker, [])
            t_news = news_by_ticker.get(asset.ticker, [])
            df_bars = bars_to_dataframe(bars_by_ticker[asset.ticker])
            curr_price = float(df_bars["close"].iloc[-1])
            last_bar_utc = pd.to_datetime(df_bars["timestamp_utc"].iloc[-1], utc=True).to_pydatetime()

            llm_summary = analyze_ticker_with_groq(
                asset=asset,
                top_posts=t_posts,
                articles=t_news,
                current_price=curr_price,
                groq_api_key="" if eff_mode == "demo" else cfg.groq_api_key,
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
            used_actors = sorted({p.actor_id for p in t_posts})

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
                    horizon_label=f"Next completed {bar_interval} bar",
                    last_completed_bar_utc=last_bar_utc,
                    expected_next_bar_utc=next_scheduled_bar_close(last_bar_utc, asset, bar_interval),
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
    run_manifest = RunManifest(
        requested_mode=mode,
        effective_mode=eff_mode,
        interval=bar_interval,
        lookback_days=days,
        generated_at_utc=datetime.now(UTC),
        data_as_of_utc=run_as_of,
        ingestion=ingestion_statuses,
    )
    generate_visual_report(
        signals=signals,
        comparisons=wf_output.comparisons,
        panel_df=panel_df,
        oos_df=wf_output.oos_predictions,
        output_html=report_html,
        output_json=report_json,
        run_mode=eff_mode,
        run_manifest=run_manifest,
    )

    return PipelineResult(
        signals=signals,
        comparisons=wf_output.comparisons,
        panel_df=panel_df,
        wf_output=wf_output,
        report_html=report_html,
        report_json=report_json,
        effective_mode=eff_mode,
        run_manifest=run_manifest,
    )
