"""Generates a self-contained interactive Plotly + Jinja2 HTML visual report sorted per exchange."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from hengseng.schemas import OOSModelComparison, TickerSignal

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def sort_signals_for_exchange(signals: list[TickerSignal]) -> list[TickerSignal]:
    """Sort tickers by social mentions, sentiment strength, and directional conviction."""
    return sorted(
        signals,
        key=lambda s: (
            round(abs(s.sentiment_score) * np.log1p(s.mention_count), 4),
            s.mention_count,
            s.sentiment_score,
        ),
        reverse=True,
    )


def build_chart_payloads(
    signals_by_exchange: dict[str, list[TickerSignal]],
    panel_df: pd.DataFrame,
    oos_df: pd.DataFrame,
) -> dict[str, object]:
    """Prepare JSON-serializable Plotly payloads for the visual report."""
    exchange_bar_data: dict[str, dict[str, list]] = {}
    for ex_id, sigs in signals_by_exchange.items():
        exchange_bar_data[ex_id] = {
            "tickers": [f"{s.ticker} ({s.local_name})" for s in sigs],
            "mentions": [s.mention_count for s in sigs],
            "social_sent": [round(s.sentiment_score, 3) for s in sigs],
            "news_sent": [round(s.news_sentiment_score, 3) for s in sigs],
            "pred_ret": [round(s.predicted_return_pct, 2) for s in sigs],
            "directions": [s.direction for s in sigs],
        }

    # Per-ticker recent price + S/R + n+1 forecast series
    ticker_series: dict[str, dict[str, object]] = {}
    for _ex_id, sigs in signals_by_exchange.items():
        for s in sigs:
            tdf = panel_df[panel_df["ticker"] == s.ticker].sort_values("timestamp_utc").tail(72)
            if tdf.empty:
                continue
            last_ts = pd.to_datetime(tdf["timestamp_utc"].iloc[-1], utc=True)
            next_ts = (last_ts + pd.Timedelta(hours=1)).isoformat()
            ticker_series[s.ticker] = {
                "timestamps": [pd.to_datetime(t, utc=True).isoformat() for t in tdf["timestamp_utc"]],
                "closes": [round(float(c), 2) for c in tdf["close"]],
                "social_sent": [round(float(v), 3) for v in tdf["social_sent_24b"]],
                "next_ts": next_ts,
                "pred_next": s.predicted_next_price,
                "pred_low": s.prediction_low,
                "pred_high": s.prediction_high,
                "s1": s.support_resistance.support_1,
                "s2": s.support_resistance.support_2,
                "r1": s.support_resistance.resistance_1,
                "r2": s.support_resistance.resistance_2,
                "currency": s.currency,
                "label": f"{s.ticker} — {s.asset_name} ({s.local_name})",
            }

    # Walk-forward cumulative strategy return series (Multimodal vs Technical-Only)
    oos_curve = {"timestamps": [], "multimodal_cum_pct": [], "tech_cum_pct": []}
    if not oos_df.empty:
        grouped = oos_df.sort_values("timestamp_utc").groupby("timestamp_utc", as_index=False).agg(
            actual_ret=("target_log_ret_next", "mean"),
            pred_mm=("pred_ret_multimodal", "mean"),
            pred_tech=("pred_ret_tech", "mean"),
        )
        mm_strat = np.sign(grouped["pred_mm"].to_numpy()) * grouped["actual_ret"].to_numpy()
        tech_strat = np.sign(grouped["pred_tech"].to_numpy()) * grouped["actual_ret"].to_numpy()
        oos_curve = {
            "timestamps": [pd.to_datetime(t, utc=True).isoformat() for t in grouped["timestamp_utc"]],
            "multimodal_cum_pct": [round(float(x), 2) for x in (np.exp(np.cumsum(mm_strat)) - 1.0) * 100.0],
            "tech_cum_pct": [round(float(x), 2) for x in (np.exp(np.cumsum(tech_strat)) - 1.0) * 100.0],
        }

    return {
        "exchange_bars": exchange_bar_data,
        "ticker_series": ticker_series,
        "oos_curve": oos_curve,
    }


def generate_visual_report(
    signals: list[TickerSignal],
    comparisons: list[OOSModelComparison],
    panel_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    output_html: Path,
    output_json: Path,
    run_mode: str,
) -> Path:
    """Render the interactive visual HTML report and export structured JSON signals."""
    signals_by_exchange: dict[str, list[TickerSignal]] = {}
    for ex_id in ["HKEX", "KRX"]:
        ex_sigs = [s for s in signals if s.exchange == ex_id]
        if ex_sigs:
            signals_by_exchange[ex_id] = sort_signals_for_exchange(ex_sigs)

    payloads = build_chart_payloads(signals_by_exchange, panel_df, oos_df)

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html.j2")
    html = template.render(
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        run_mode=run_mode,
        signals_by_exchange=signals_by_exchange,
        comparisons=comparisons,
        chart_payloads_json=json.dumps(payloads),
        total_mentions=sum(s.mention_count for s in signals),
        total_assets=len(signals),
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")

    export_doc = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "run_mode": run_mode,
        "oos_validation": [c.model_dump() for c in comparisons],
        "exchanges": {
            ex: [s.model_dump() for s in sigs] for ex, sigs in signals_by_exchange.items()
        },
    }
    output_json.write_text(json.dumps(export_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_html
