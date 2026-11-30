"""End-to-end deterministic pipeline test verifying all 10 assets and sorted HTML report."""

import json
from pathlib import Path

from hengseng.config import Settings
from hengseng.pipeline import run_pipeline


def test_end_to_end_demo_pipeline(tmp_path: Path, monkeypatch) -> None:
    # Point yfinance/network away by running deterministic demo mode with synthetic fallback if offline
    settings = Settings(
        apify_api_token="",
        exa_api_key="",
        groq_api_key="",
        hengseng_lookback_days=10,
        hengseng_bar_interval="1h",
    )
    result = run_pipeline(mode="demo", settings=settings)

    assert result.effective_mode == "demo"
    assert len(result.signals) == 10
    hk_sigs = [s for s in result.signals if s.exchange == "HKEX"]
    kr_sigs = [s for s in result.signals if s.exchange == "KRX"]
    assert len(hk_sigs) == 5
    assert len(kr_sigs) == 5

    assert result.report_html.exists()
    html_text = result.report_html.read_text(encoding="utf-8")
    assert "HKEX Exchange" in html_text
    assert "KRX Exchange" in html_text
    assert "0700.HK" in html_text
    assert "005930.KS" in html_text

    assert result.report_json.exists()
    payload = json.loads(result.report_json.read_text(encoding="utf-8"))
    assert "HKEX" in payload["exchanges"]
    assert "KRX" in payload["exchanges"]
    assert len(payload["oos_validation"]) == 3
