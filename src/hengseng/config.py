"""Configuration loader combining .env secrets and config/assets.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from hengseng.schemas import AssetConfig, ExchangeConfig, SocialSourceConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    apify_api_token: str = ""
    exa_api_key: str = ""
    tavily_api_key: str = ""
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    hengseng_lookback_days: int = 10
    hengseng_bar_interval: str = "1h"
    hengseng_mode: str = "auto"

    @property
    def data_raw_dir(self) -> Path:
        p = PROJECT_ROOT / "data" / "raw"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_processed_dir(self) -> Path:
        p = PROJECT_ROOT / "data" / "processed"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_dir(self) -> Path:
        p = PROJECT_ROOT / "reports"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def fixtures_dir(self) -> Path:
        p = PROJECT_ROOT / "data" / "fixtures"
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_universe(config_path: Path | None = None) -> dict[str, ExchangeConfig]:
    """Load HKEX and KRX exchange/asset/source definitions from YAML."""
    path = config_path or (PROJECT_ROOT / "config" / "assets.yaml")
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    exchanges: dict[str, ExchangeConfig] = {}
    for ex_id, ex_data in raw.get("exchanges", {}).items():
        sources = [SocialSourceConfig(**s) for s in ex_data.get("social_sources", [])]
        assets = [
            AssetConfig(
                **a,
                exchange=ex_id,
                currency=ex_data["currency"],
                timezone=ex_data["timezone"],
                market_sessions_utc=ex_data.get("market_sessions_utc", []),
            )
            for a in ex_data.get("assets", [])
        ]
        exchanges[ex_id] = ExchangeConfig(
            id=ex_id,
            name=ex_data["name"],
            timezone=ex_data["timezone"],
            currency=ex_data["currency"],
            market_hours_utc=ex_data["market_hours_utc"],
            market_sessions_utc=ex_data.get("market_sessions_utc", []),
            social_sources=sources,
            assets=assets,
        )
    return exchanges
