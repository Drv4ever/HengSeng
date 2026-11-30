"""Tests for purged expanding-window walk-forward out-of-sample validation."""

import numpy as np
import pandas as pd

from hengseng.config import load_universe
from hengseng.features.aligner import align_asset_features
from hengseng.features.sentiment_agent import score_news_articles, score_posts
from hengseng.ingestion.demo_data import generate_demo_social_and_news, generate_synthetic_bars
from hengseng.modeling.walk_forward import run_walk_forward_validation


def test_walk_forward_produces_three_baselines_without_leakage() -> None:
    universe = load_universe()
    ex = universe["HKEX"]
    bars_map = {a.ticker: generate_synthetic_bars(a, days=25) for a in ex.assets}
    posts, news = generate_demo_social_and_news(ex, bars_map, lookback_days=10)

    scored_posts = score_posts(posts)
    scored_news = score_news_articles(news)

    frames = []
    for a in ex.assets:
        ap = [p for p in scored_posts if p.ticker == a.ticker]
        an = [n for n in scored_news if n.ticker == a.ticker]
        frames.append(align_asset_features(bars_map[a.ticker], ap, an))

    panel = pd.concat(frames, ignore_index=True)
    wf = run_walk_forward_validation(panel, n_splits=4, purge_bars=1)

    assert len(wf.comparisons) == 3
    assert not wf.oos_predictions.empty
    assert wf.comparisons[0].directional_accuracy_pct is None
    assert wf.comparisons[0].evaluation_start_utc is not None
    mm_returns = wf.oos_predictions.groupby("timestamp_utc")["strategy_ret_multimodal"].mean()
    assert np.isclose(
        wf.comparisons[2].cumulative_return_pct,
        (np.prod(1.0 + mm_returns.to_numpy()) - 1.0) * 100.0,
        atol=0.02,
    )
    for comp in wf.comparisons:
        assert comp.n_oos_samples > 20
        assert comp.rmse >= 0.0
