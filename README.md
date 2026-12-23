<div align="center">

# HengSeng & KRX Multilingual Sentiment Agent

**Multilingual Cantonese/Traditional Chinese & Korean sentiment + quantitative price-prediction pipeline for HKEX and KRX equities.**

[![Design Doc](https://img.shields.io/badge/Architecture-DECISION.md-2563EB?style=flat-square&logo=markdown&logoColor=white)](DECISION.md)
![Python](https://img.shields.io/badge/Python-uv-3776AB?style=flat-square&logo=python&logoColor=white)
![Markets](https://img.shields.io/badge/Markets-HKEX_%26_KRX_(10_tickers)-0F172A?style=flat-square)
![Validation](https://img.shields.io/badge/Validation-Purged_Walk--Forward-16A34A?style=flat-square)

</div>

---

A Python sentiment and quantitative forecasting pipeline covering **5 HKEX (Hong Kong)** and **5 KRX (South Korea)** equities, two configured social sources per exchange, recent news, hybrid support/resistance detection, and purged walk-forward out-of-sample validation. `n+1` means the next completed bar at the selected interval (one hour by default).

### Highlights

* **Multi-Source Ingestion with Fallbacks:** Apify actor adapters with automatic fallback to public direct endpoints (`LIHKG`, `Telegram`, `Naver Finance`, `Daum Finance`), plus Exa / yfinance news and market data.
* **Leakage-Safe Time-Series Design:** Strict UTC causal alignment across `UTC+8` (HKT) and `UTC+9` (KST) forums, paired with purged walk-forward out-of-sample validation.
* **Deterministic Offline Mode:** Run the full pipeline end-to-end with `--mode demo` using synthetic bars, posts, and news — zero API keys or network required.
* **Test Coverage:** 8 `pytest` test modules covering CLI, provenance, market data, UTC alignment, support/resistance, walk-forward splits, and E2E pipeline execution.

## Asset Universe & Apify Actor IDs

| Exchange | Social Source | Primary Apify Actor ID | Fallback / Direct Endpoint |
| :--- | :--- | :--- | :--- |
| **HKEX** | LIHKG (`財經台`) | `thescrapelab/lihkg-posts-replies` | `apify/playwright-scraper` / Public LIHKG JSON |
| **HKEX** | Telegram (HK Channels) | `tri_angle/telegram-scraper` | `apify/cheerio-scraper` / `t.me/s/<channel>` |
| **KRX** | Naver Finance (`종목토론실`) | `apify/cheerio-scraper` (`parseforge/naver-finance-scraper`) | Public Naver Finance HTML |
| **KRX** | Daum Finance Forums | `apify/cheerio-scraper` | `apify/playwright-scraper` / Public Daum Talk API |

- **HKEX Tickers**: `0700.HK` (Tencent), `9988.HK` (Alibaba), `3690.HK` (Meituan), `1810.HK` (Xiaomi), `1211.HK` (BYD)
- **KRX Tickers**: `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor)

## Quickstart

```powershell
# 1. Create virtual environment & install dependencies
uv sync --extra dev

# 2. Configure API keys (copy .env.example -> .env)
copy .env.example .env
# Add GROQ_API_KEY (free tier), and optionally APIFY_API_TOKEN & EXA_API_KEY

# 3. Inspect configuration & Actor IDs
uv run --extra dev hengseng check-config

# 4. Run pipeline:
#    --mode auto  -> selects Apify and Exa independently when each key is present; otherwise uses public sources
#    --mode free  -> public social/news sources + yfinance; optional Groq summaries
#    --mode demo  -> deterministic offline synthetic bars, posts, and news (no network calls)
uv run hengseng run --mode free
```

`live` mode requires both `APIFY_API_TOKEN` and `EXA_API_KEY`; it falls back to public sources when a provider call fails and records the selected adapter in the report. `auto` selects each provider independently. Keep real API tokens in `.env` or environment variables; never commit them.

Open `reports/hengseng_report.html` in any browser to view the interactive visual report sorted by social mentions, sentiment score, and direction per exchange. The report includes a run provenance table, source coverage, forecast horizon and last completed bar, plus out-of-sample results. Lexicon scores are the timestamped model sentiment features; Groq is used only to summarize the current ticker window.

## Running Tests

```powershell
uv run --extra dev pytest -v
```

See [DECISION.md](DECISION.md) for architectural decisions, UTC causal alignment details, and out-of-sample validation methodology.
