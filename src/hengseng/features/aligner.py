"""Causal UTC alignment engine joining social posts & Exa news onto market price bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hengseng.schemas import NewsArticle, PriceBar, ScoredPost

FEATURE_COLUMNS_TECH = [
    "ret_1",
    "ret_4",
    "ret_12",
    "volatility_12",
    "rsi_14",
    "atr_pct",
    "vol_zscore",
    "dist_s1_pct",
    "dist_r1_pct",
]

FEATURE_COLUMNS_SENTIMENT = [
    "social_sent_bar",
    "social_sent_6b",
    "social_sent_24b",
    "sent_momentum",
    "mention_count_bar",
    "mention_zscore",
    "news_sent_24b",
    "sent_divergence",
]

FEATURE_COLUMNS_ALL = FEATURE_COLUMNS_TECH + FEATURE_COLUMNS_SENTIMENT


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period, min_periods=2).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period, min_periods=2).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def align_asset_features(
    bars: list[PriceBar],
    posts: list[ScoredPost],
    articles: list[NewsArticle],
) -> pd.DataFrame:
    """Causally align UTC social posts & news strictly prior to each bar close T_n."""
    if not bars:
        return pd.DataFrame()

    df = pd.DataFrame([b.model_dump() for b in bars])
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).reset_index(drop=True)

    # Technical features (strictly causal using data <= T_n)
    df["ret_1"] = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    df["ret_4"] = np.log(df["close"] / df["close"].shift(4)).fillna(0.0)
    df["ret_12"] = np.log(df["close"] / df["close"].shift(12)).fillna(0.0)
    df["volatility_12"] = df["ret_1"].rolling(12, min_periods=2).std().fillna(0.01)
    df["rsi_14"] = (_compute_rsi(df["close"], 14) - 50.0) / 50.0

    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ),
    )
    df["atr_pct"] = (tr.rolling(14, min_periods=2).mean() / df["close"]).fillna(0.01)

    vol_mean = df["volume"].rolling(24, min_periods=3).mean()
    vol_std = df["volume"].rolling(24, min_periods=3).std().replace(0.0, np.nan)
    df["vol_zscore"] = ((df["volume"] - vol_mean) / vol_std).fillna(0.0).clip(-4.0, 4.0)

    # Strictly causal rolling Support/Resistance proxies (no future bars used)
    rolling_s1 = df["low"].rolling(24, min_periods=2).min()
    rolling_r1 = df["high"].rolling(24, min_periods=2).max()
    df["dist_s1_pct"] = ((df["close"] - rolling_s1) / df["close"].replace(0.0, np.nan)).fillna(0.0)
    df["dist_r1_pct"] = ((rolling_r1 - df["close"]) / df["close"].replace(0.0, np.nan)).fillna(0.0)

    # Causal bucket assignment: post/news at t_utc maps to earliest bar T_n >= t_utc
    bar_times = df[["timestamp_utc"]].copy()
    bar_times["bar_idx"] = np.arange(len(bar_times))

    social_sent_bar = np.zeros(len(df), dtype=float)
    mention_count_bar = np.zeros(len(df), dtype=float)

    if posts:
        pdf = pd.DataFrame(
            [
                {
                    "event_ts": pd.to_datetime(p.timestamp_utc, utc=True),
                    "weighted_sent": p.sentiment_score * p.engagement_weight,
                    "weight": p.engagement_weight,
                }
                for p in posts
            ]
        ).sort_values("event_ts")

        matched = pd.merge_asof(
            pdf,
            bar_times,
            left_on="event_ts",
            right_on="timestamp_utc",
            direction="forward",
        ).dropna(subset=["bar_idx"])

        if not matched.empty:
            grouped = matched.groupby("bar_idx").agg(
                w_sum=("weighted_sent", "sum"),
                wt=("weight", "sum"),
                cnt=("weight", "count"),
            )
            for idx, row in grouped.iterrows():
                b_i = int(idx)
                social_sent_bar[b_i] = row["w_sum"] / max(row["wt"], 1e-6)
                mention_count_bar[b_i] = float(row["cnt"])

    news_sent_bar = np.zeros(len(df), dtype=float)
    news_has_obs = np.zeros(len(df), dtype=float)
    if articles:
        ndf = pd.DataFrame(
            [
                {
                    "event_ts": pd.to_datetime(a.published_utc, utc=True),
                    "sent": a.sentiment_score,
                }
                for a in articles
            ]
        ).sort_values("event_ts")

        n_matched = pd.merge_asof(
            ndf,
            bar_times,
            left_on="event_ts",
            right_on="timestamp_utc",
            direction="forward",
        ).dropna(subset=["bar_idx"])

        if not n_matched.empty:
            ngrp = n_matched.groupby("bar_idx")["sent"].mean()
            for idx, val in ngrp.items():
                b_i = int(idx)
                news_sent_bar[b_i] = float(val)
                news_has_obs[b_i] = 1.0

    df["social_sent_bar"] = social_sent_bar
    df["mention_count_bar"] = mention_count_bar

    df["social_sent_6b"] = pd.Series(social_sent_bar).rolling(6, min_periods=1).mean()
    df["social_sent_24b"] = pd.Series(social_sent_bar).rolling(24, min_periods=1).mean()
    sent_72b = pd.Series(social_sent_bar).rolling(72, min_periods=1).mean()
    df["sent_momentum"] = df["social_sent_24b"] - sent_72b

    m_mean = df["mention_count_bar"].rolling(24, min_periods=2).mean()
    m_std = df["mention_count_bar"].rolling(24, min_periods=2).std().replace(0.0, np.nan)
    df["mention_zscore"] = ((df["mention_count_bar"] - m_mean) / m_std).fillna(0.0).clip(-4.0, 4.0)

    # Carry forward recent news tone over a 24-bar decay window
    news_series = pd.Series(np.where(news_has_obs > 0, news_sent_bar, np.nan))
    df["news_sent_24b"] = news_series.ffill(limit=24).fillna(0.0)
    df["sent_divergence"] = df["social_sent_24b"] - df["news_sent_24b"]

    # Forward n+1 target (NaN on the live frontier bar where we predict n+1!)
    df["next_close"] = df["close"].shift(-1)
    df["target_log_ret_next"] = np.log(df["next_close"] / df["close"])

    return df
