"""End-to-end deterministic pipeline test verifying all 10 assets and sorted HTML report."""

import json
from pathlib import Path

import pytest

import hengseng.pipeline as pipeline
from hengseng.config import Settings
from hengseng.pipeline import run_pipeline


def test_end_to_end_demo_pipeline(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(
        apify_api_token="",
        exa_api_key="",
        groq_api_key="demo-must-stay-offline",
        hengseng_lookback_days=10,
        hengseng_bar_interval="1h",
    )
    def network_must_not_run(*_args, **_kwargs):
        raise AssertionError("demo mode must not call market data providers")

    monkeypatch.setattr("hengseng.pipeline.fetch_ohlcv_bars", network_must_not_run)
    monkeypatch.setattr("hengseng.pipeline.ingest_exchange_social_with_status", network_must_not_run)
    monkeypatch.setattr("hengseng.pipeline.ingest_asset_news_with_status", network_must_not_run)
    analyze = pipeline.analyze_ticker_with_groq

    def offline_summary(*args, **kwargs):
        assert kwargs["groq_api_key"] == ""
        return analyze(*args, **kwargs)

    monkeypatch.setattr(pipeline, "analyze_ticker_with_groq", offline_summary)
    result = run_pipeline(mode="demo", settings=settings)

    assert result.effective_mode == "demo"
    assert result.run_manifest.effective_mode == "demo"
    assert result.run_manifest.interval == "1h"
    assert len(result.signals) == 10
    hk_sigs = [s for s in result.signals if s.exchange == "HKEX"]
    kr_sigs = [s for s in result.signals if s.exchange == "KRX"]
    assert len(hk_sigs) == 5
    assert len(kr_sigs) == 5
    social_statuses = [s for s in result.run_manifest.ingestion if s.source_id in {"lihkg", "telegram_hk", "naver_finance", "daum_finance"}]
    assert len(social_statuses) == 4
    assert {s.provider for s in social_statuses} == {"synthetic_demo"}
    assert all(s.item_count > 0 for s in social_statuses)

    assert result.report_html.exists()
    html_text = result.report_html.read_text(encoding="utf-8")
    assert "HKEX Exchange" in html_text
    assert "KRX Exchange" in html_text
    assert "0700.HK" in html_text
    assert "005930.KS" in html_text
    assert "Run provenance" in html_text
    assert "Last complete" in html_text

    assert result.report_json.exists()
    payload = json.loads(result.report_json.read_text(encoding="utf-8"))
    assert "HKEX" in payload["exchanges"]
    assert "KRX" in payload["exchanges"]
    assert len(payload["oos_validation"]) == 3
    assert payload["run_manifest"]["effective_mode"] == "demo"
    assert len(payload["run_manifest"]["ingestion"]) == 24


def test_live_mode_reports_missing_provider_credentials() -> None:
    settings = Settings(apify_api_token="", exa_api_key="")
    with pytest.raises(ValueError, match="APIFY_API_TOKEN, EXA_API_KEY"):
        run_pipeline(mode="live", settings=settings)


def test_auto_mode_remains_provider_independent_with_partial_credentials() -> None:
    settings = Settings(apify_api_token="configured", exa_api_key="")
    assert pipeline._resolve_mode("auto", settings) == "auto"
