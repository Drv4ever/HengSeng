# HengSeng & KRX Multilingual Sentiment Price Prediction Agent

A Python-based agentic sentiment & quantitative forecasting pipeline covering **5 HKEX (Hong Kong)** and **5 KRX (South Korea)** equities across **2 social sources per exchange**, **Exa.com news**, **Groq LLM multilingual extraction**, **hybrid Support/Resistance detection**, and **purged Walk-Forward out-of-sample validation** predicting `n+1` prices.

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
uv venv
uv pip install -e ".[dev]"

# 2. Configure API keys (copy .env.example -> .env)
copy .env.example .env
# Add GROQ_API_KEY (free tier), and optionally APIFY_API_TOKEN & EXA_API_KEY

# 3. Inspect configuration & Actor IDs
uv run hengseng check-config

# 4. Run pipeline:
#    --mode auto  -> uses Apify + Exa if keys present, else free public web + RSS + yfinance + Groq
#    --mode free  -> zero-cost live scraping + yfinance + Groq/lexicon
#    --mode demo  -> deterministic offline/yfinance-anchored multilingual demo run
uv run hengseng run --mode free
```

Open `reports/hengseng_report.html` in any browser to view the interactive visual report sorted by social mentions, sentiment score, and direction per exchange.

## Running Tests

```powershell
uv run pytest -v
```

See [DECISION.md](DECISION.md) for architectural decisions, UTC causal alignment details, and out-of-sample validation methodology.
