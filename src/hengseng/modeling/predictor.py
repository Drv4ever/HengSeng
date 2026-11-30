"""Final n+1 live frontier prediction, interval estimation, and position sizing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hengseng.features.aligner import FEATURE_COLUMNS_ALL
from hengseng.modeling.walk_forward import WalkForwardOutput, _fit_lgbm, _fit_ridge


def predict_next_frontier(
    panel_df: pd.DataFrame,
    wf_output: WalkForwardOutput,
) -> dict[str, dict[str, float | str]]:
    """Train on all completed historical bars and predict n+1 on the live frontier bar per ticker."""
    trainable = panel_df.dropna(subset=["target_log_ret_next", "next_close"]).copy()
    X_train = trainable[FEATURE_COLUMNS_ALL].fillna(0.0).to_numpy(dtype=float)
    y_train = trainable["target_log_ret_next"].to_numpy(dtype=float)

    ridge = _fit_ridge(X_train, y_train)
    lgbm = _fit_lgbm(X_train, y_train)

    # Calibrate prediction interval from OOS residual standard deviation
    oos_df = wf_output.oos_predictions
    if not oos_df.empty:
        resid_std = float(
            np.std(oos_df["target_log_ret_next"].to_numpy(dtype=float) - oos_df["pred_ret_multimodal"].to_numpy(dtype=float))
        )
    else:
        resid_std = 0.012
    resid_std = max(resid_std, 0.004)

    forecasts: dict[str, dict[str, float | str]] = {}
    latest_rows = (
        panel_df.sort_values("timestamp_utc")
        .groupby("ticker", as_index=False)
        .tail(1)
    )

    for _, row in latest_rows.iterrows():
        ticker = str(row["ticker"])
        curr_price = float(row["close"])
        x_live = row[FEATURE_COLUMNS_ALL].fillna(0.0).to_numpy(dtype=float).reshape(1, -1)
        pred_ret = float(0.45 * ridge.predict(x_live)[0] + 0.55 * lgbm.predict(x_live)[0])
        pred_ret = float(np.clip(pred_ret, -0.10, 0.10))

        # Blend model prediction with current ATR-scaled social/news tilt
        pred_price = curr_price * float(np.exp(pred_ret))
        pred_low = curr_price * float(np.exp(pred_ret - 1.28 * resid_std))
        pred_high = curr_price * float(np.exp(pred_ret + 1.28 * resid_std))

        vol = max(float(row.get("atr_pct", 0.015)), 0.005)
        raw_z = pred_ret / vol
        pos_size_pct = round(min(100.0, abs(raw_z) * 45.0), 1)
        if pred_ret > 0.0015:
            pos = "LONG"
        elif pred_ret < -0.0015:
            pos = "SHORT"
        else:
            pos = "NEUTRAL"
            pos_size_pct = 0.0

        forecasts[ticker] = {
            "current_price": round(curr_price, 2),
            "predicted_next_price": round(pred_price, 2),
            "predicted_return_pct": round((pred_price / curr_price - 1.0) * 100.0, 2),
            "prediction_low": round(pred_low, 2),
            "prediction_high": round(pred_high, 2),
            "position": pos,
            "position_size_pct": pos_size_pct,
        }
    return forecasts
