"""Hybrid Support & Resistance calculator combining Swings, Pivots, Volume Nodes, and Crowd Targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hengseng.schemas import SupportResistance


def _cluster_levels(levels: list[float], tolerance_pct: float = 0.008) -> list[float]:
    """Merge nearby price levels into representative cluster centers."""
    if not levels:
        return []
    sorted_lvls = sorted(levels)
    clusters: list[list[float]] = [[sorted_lvls[0]]]
    for lvl in sorted_lvls[1:]:
        if abs(lvl - clusters[-1][-1]) / max(clusters[-1][-1], 1e-6) <= tolerance_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [float(np.mean(c)) for c in clusters]


def compute_support_resistance(
    df_bars: pd.DataFrame,
    crowd_targets: list[float] | None = None,
) -> SupportResistance:
    """Compute Support (S1, S2) and Resistance (R1, R2) around the latest close price."""
    if df_bars.empty:
        return SupportResistance(
            support_1=0.0,
            support_2=0.0,
            resistance_1=0.0,
            resistance_2=0.0,
            pivot=0.0,
            crowd_targets=[],
        )

    df = df_bars.sort_values("timestamp_utc").reset_index(drop=True)
    current = float(df["close"].iloc[-1])
    recent = df.tail(min(len(df), 120))

    # 1. Classic Floor Pivot from recent session window (last 10 bars)
    sess = recent.tail(min(len(recent), 10))
    hi_s = float(sess["high"].max())
    lo_s = float(sess["low"].min())
    cl_s = float(sess["close"].iloc[-1])
    pivot = (hi_s + lo_s + cl_s) / 3.0
    piv_r1 = 2.0 * pivot - lo_s
    piv_s1 = 2.0 * pivot - hi_s
    piv_r2 = pivot + (hi_s - lo_s)
    piv_s2 = pivot - (hi_s - lo_s)

    # 2. Local Swing Highs / Lows (window=5)
    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)
    swing_highs: list[float] = []
    swing_lows: list[float] = []
    w = 3
    for i in range(w, len(recent) - w):
        if highs[i] == np.max(highs[i - w : i + w + 1]):
            swing_highs.append(float(highs[i]))
        if lows[i] == np.min(lows[i - w : i + w + 1]):
            swing_lows.append(float(lows[i]))

    # 3. Volume-by-Price high-volume nodes
    vol_nodes: list[float] = []
    if len(recent) >= 10 and recent["volume"].sum() > 0:
        hist, edges = np.histogram(
            recent["close"].to_numpy(dtype=float),
            bins=min(12, max(4, len(recent) // 6)),
            weights=recent["volume"].to_numpy(dtype=float),
        )
        top_bins = np.argsort(hist)[-3:]
        for b in top_bins:
            vol_nodes.append(float((edges[b] + edges[b + 1]) / 2.0))

    valid_crowd = [
        float(t)
        for t in (crowd_targets or [])
        if 0.70 * current <= float(t) <= 1.35 * current
    ]

    candidate_supports = [
        x for x in [piv_s1, piv_s2, *swing_lows, *vol_nodes, *valid_crowd] if 0 < x < current * 0.997
    ]
    candidate_resists = [
        x for x in [piv_r1, piv_r2, *swing_highs, *vol_nodes, *valid_crowd] if x > current * 1.003
    ]

    supports = sorted(_cluster_levels(candidate_supports), reverse=True)
    resists = sorted(_cluster_levels(candidate_resists))

    s1 = supports[0] if len(supports) >= 1 else round(current * 0.975, 2)
    s2 = supports[1] if len(supports) >= 2 else round(s1 * 0.975, 2)
    r1 = resists[0] if len(resists) >= 1 else round(current * 1.025, 2)
    r2 = resists[1] if len(resists) >= 2 else round(r1 * 1.025, 2)

    return SupportResistance(
        support_1=round(min(s1, current * 0.998), 2),
        support_2=round(min(s2, s1 * 0.995), 2),
        resistance_1=round(max(r1, current * 1.002), 2),
        resistance_2=round(max(r2, r1 * 1.005), 2),
        pivot=round(pivot, 2),
        crowd_targets=sorted({round(t, 2) for t in valid_crowd}),
    )
