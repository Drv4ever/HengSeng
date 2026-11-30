"""Purged expanding-window walk-forward out-of-sample validation across pooled panel data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hengseng.features.aligner import FEATURE_COLUMNS_ALL, FEATURE_COLUMNS_TECH
from hengseng.schemas import OOSModelComparison


@dataclass
class WalkForwardOutput:
    oos_predictions: pd.DataFrame
    comparisons: list[OOSModelComparison]


def _strategy_returns(df_eval: pd.DataFrame, pred_col: str) -> pd.Series:
    """Return per-row simple strategy returns with turnover charged per ticker."""
    result = pd.Series(index=df_eval.index, dtype=float)
    for _ticker, ticker_rows in df_eval.groupby("ticker", sort=False):
        ticker_rows = ticker_rows.sort_values("timestamp_utc")
        position = np.sign(ticker_rows[pred_col].to_numpy(dtype=float))
        actual = np.expm1(ticker_rows["target_log_ret_next"].to_numpy(dtype=float))
        turnover = np.abs(np.diff(position, prepend=0.0))
        result.loc[ticker_rows.index] = position * actual - 0.0005 * turnover
    return result


def _fit_ridge(X: np.ndarray, y: np.ndarray) -> Pipeline:
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
    pipe.fit(X, y)
    return pipe


def _fit_lgbm(X: np.ndarray, y: np.ndarray) -> LGBMRegressor:
    model = LGBMRegressor(
        n_estimators=55,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        min_child_samples=12,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def _compute_metrics(df_eval: pd.DataFrame, pred_col: str, model_name: str) -> OOSModelComparison:
    actual_close = df_eval["next_close"].to_numpy(dtype=float)
    base_close = df_eval["close"].to_numpy(dtype=float)
    actual_ret = df_eval["target_log_ret_next"].to_numpy(dtype=float)
    pred_ret = df_eval[pred_col].to_numpy(dtype=float)
    pred_close = base_close * np.exp(np.clip(pred_ret, -0.15, 0.15))

    # Scale-normalized RMSE/MAE as % of base price so HKEX & KRX are comparable, plus actual price RMSE
    rel_err = (pred_close - actual_close) / np.maximum(base_close, 1e-6)
    rmse_pct = float(np.sqrt(np.mean(rel_err**2)) * 100.0)
    mae_pct = float(np.mean(np.abs(rel_err)) * 100.0)
    mape = float(np.mean(np.abs(pred_close - actual_close) / np.maximum(actual_close, 1e-6)) * 100.0)

    non_zero = np.abs(actual_ret) > 1e-8
    hit_rate = (
        float(np.mean(np.sign(pred_ret[non_zero]) == np.sign(actual_ret[non_zero])) * 100.0)
        if np.any(non_zero) and not model_name.startswith("Naive")
        else None
    )

    # Apply turnover costs within each asset's own time series, then equal-weight
    # the available asset returns at each bar timestamp.
    strat_frame = df_eval[["timestamp_utc"]].copy()
    strat_frame["strategy_return"] = _strategy_returns(df_eval, pred_col)
    portfolio_returns = (
        strat_frame
        .groupby("timestamp_utc")["strategy_return"]
        .mean()
        .sort_index()
        .to_numpy(dtype=float)
    )
    periods_per_session = (
        df_eval.assign(session_date=pd.to_datetime(df_eval["timestamp_utc"], utc=True).dt.date)
        .groupby(["ticker", "session_date"])
        .size()
        .median()
    )
    if pd.isna(periods_per_session):
        periods_per_session = 1.0
    annualization_periods = 252.0 * max(1.0, float(periods_per_session))
    std_r = float(np.std(portfolio_returns))
    sharpe = (
        float((np.mean(portfolio_returns) / std_r) * np.sqrt(annualization_periods))
        if std_r > 1e-9
        else 0.0
    )
    cum_ret = float((np.prod(1.0 + portfolio_returns) - 1.0) * 100.0)

    return OOSModelComparison(
        model_name=model_name,
        rmse=round(rmse_pct, 4),
        mae=round(mae_pct, 4),
        mape_pct=round(mape, 4),
        directional_accuracy_pct=round(hit_rate, 2) if hit_rate is not None else None,
        strategy_sharpe=round(sharpe, 2),
        cumulative_return_pct=round(cum_ret, 2),
        n_oos_samples=len(df_eval),
        evaluation_start_utc=pd.to_datetime(df_eval["timestamp_utc"], utc=True).min().to_pydatetime(),
        evaluation_end_utc=pd.to_datetime(df_eval["timestamp_utc"], utc=True).max().to_pydatetime(),
    )


def run_walk_forward_validation(
    panel_df: pd.DataFrame,
    n_splits: int = 5,
    purge_bars: int = 1,
    min_train_fraction: float = 0.45,
) -> WalkForwardOutput:
    """Execute strictly causal purged expanding-window walk-forward validation."""
    trainable = panel_df.dropna(subset=["target_log_ret_next", "next_close"]).copy()
    trainable["timestamp_utc"] = pd.to_datetime(trainable["timestamp_utc"], utc=True)
    trainable = trainable.sort_values("timestamp_utc").reset_index(drop=True)

    unique_times = np.sort(trainable["timestamp_utc"].unique())
    if len(unique_times) < 12:
        raise ValueError(f"Insufficient unique timestamps ({len(unique_times)}) for walk-forward validation.")

    start_idx = max(6, int(len(unique_times) * min_train_fraction))
    test_times = unique_times[start_idx:]
    fold_chunks = np.array_split(test_times, min(n_splits, max(2, len(test_times) // 2)))

    oos_frames: list[pd.DataFrame] = []
    for chunk in fold_chunks:
        if len(chunk) == 0:
            continue
        test_start = chunk[0]
        test_end = chunk[-1]

        # Enforce purge gap strictly before test_start
        train_cutoff_idx = max(0, int(np.searchsorted(unique_times, test_start)) - purge_bars)
        if train_cutoff_idx < 4:
            continue
        train_cutoff_ts = unique_times[train_cutoff_idx - 1]

        train_df = trainable[trainable["timestamp_utc"] <= train_cutoff_ts]
        test_df = trainable[
            (trainable["timestamp_utc"] >= test_start) & (trainable["timestamp_utc"] <= test_end)
        ].copy()

        if len(train_df) < 20 or test_df.empty:
            continue

        assert train_df["timestamp_utc"].max() < test_df["timestamp_utc"].min(), "Lookahead leakage detected!"

        y_train = train_df["target_log_ret_next"].to_numpy(dtype=float)

        # 1. Price/Technical-Only Baseline
        X_train_tech = train_df[FEATURE_COLUMNS_TECH].fillna(0.0).to_numpy(dtype=float)
        X_test_tech = test_df[FEATURE_COLUMNS_TECH].fillna(0.0).to_numpy(dtype=float)
        ridge_tech = _fit_ridge(X_train_tech, y_train)
        lgbm_tech = _fit_lgbm(X_train_tech, y_train)
        test_df["pred_ret_tech"] = 0.5 * ridge_tech.predict(X_test_tech) + 0.5 * lgbm_tech.predict(X_test_tech)

        # 2. Full Multimodal (Technical + Apify Social + Exa News)
        X_train_all = train_df[FEATURE_COLUMNS_ALL].fillna(0.0).to_numpy(dtype=float)
        X_test_all = test_df[FEATURE_COLUMNS_ALL].fillna(0.0).to_numpy(dtype=float)
        ridge_all = _fit_ridge(X_train_all, y_train)
        lgbm_all = _fit_lgbm(X_train_all, y_train)
        test_df["pred_ret_multimodal"] = 0.45 * ridge_all.predict(X_test_all) + 0.55 * lgbm_all.predict(X_test_all)
        test_df["pred_ret_naive"] = 0.0

        oos_frames.append(test_df)

    if not oos_frames:
        raise ValueError("Walk-forward validation produced 0 out-of-sample folds.")

    oos_df = pd.concat(oos_frames, ignore_index=True).sort_values(["timestamp_utc", "ticker"]).reset_index(drop=True)
    oos_df["strategy_ret_tech"] = _strategy_returns(oos_df, "pred_ret_tech")
    oos_df["strategy_ret_multimodal"] = _strategy_returns(oos_df, "pred_ret_multimodal")
    oos_df["strategy_ret_naive"] = _strategy_returns(oos_df, "pred_ret_naive")
    oos_df["pred_close_multimodal"] = oos_df["close"] * np.exp(np.clip(oos_df["pred_ret_multimodal"], -0.15, 0.15))

    comparisons = [
        _compute_metrics(oos_df, "pred_ret_naive", "Naive Persistence (P_n+1 = P_n)"),
        _compute_metrics(oos_df, "pred_ret_tech", "Price & Technicals Only (Ridge+LGBM)"),
        _compute_metrics(oos_df, "pred_ret_multimodal", "Multimodal: Price + Apify Social + Exa News"),
    ]
    return WalkForwardOutput(oos_predictions=oos_df, comparisons=comparisons)
