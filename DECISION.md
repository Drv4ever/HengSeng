# Architectural & Engineering Decision Log (`DECISION.md`)

# 1. What We Built & Overview

**HengSeng** is an end-to-end **Multilingual Social Sentiment & News Price Prediction Agent** built in Python for two major Asian equity exchanges:
1. **HKEX (Hong Kong Stock Exchange / Hang Seng)** — 5 liquid equities (`0700.HK` Tencent, `9988.HK` Alibaba, `3690.HK` Meituan, `1810.HK` Xiaomi, `1211.HK` BYD) scraped across **LIHKG (財經台)** and **Telegram HK Stock Channels**.
2. **KRX (Korea Exchange / KOSPI)** — 5 liquid equities (`005930.KS` Samsung Electronics, `000660.KS` SK Hynix, `035420.KS` NAVER, `035720.KS` Kakao, `005380.KS` Hyundai Motor) scraped across **Naver Finance (`종목토론실`)** and **Daum Finance Forums**.

### Problem Solved
Retail investor flow dominates short-term momentum in Hong Kong and South Korean equities, yet existing English-only sentiment tools miss Cantonese/Traditional Chinese and Korean forum signals. Furthermore, naive sentiment scripts suffer from **lookahead bias**, **timezone misalignment** (HKT `UTC+8` vs KST `UTC+9` vs UTC server timestamps), and **small-sample overfitting** over short 10-day scrape windows.

### Core Functional Scope
- **Multi-Source Ingestion**: 10-day social post scraping via **Apify** (with free direct-web public scrapers and deterministic replay fallbacks) + 10-day recent news via **Exa.com** (`exa-py`, with free RSS fallback) + OHLCV bars via **`yfinance`**.
- **UTC Point-in-Time Alignment**: Every post/news item is converted to strict UTC and causally bucketed to the next market bar close $T_n \ge t_{\text{utc}}$.
- **Multilingual Agentic Feature Extraction**: Uses **Groq (`llama-3.3-70b-versatile`)** structured JSON extraction (with a zero-cost Cantonese/Korean/English lexicon fallback) to compute engagement-weighted sentiment, directional bias, implied crowd position, and crowd-mentioned price targets.
- **Hybrid Support & Resistance (S/R) Engine**: Fuses Swing Highs/Lows, Classic Floor Pivots, Volume-at-Price nodes, and crowd-discussed price levels.
- **Rigorous Out-of-Sample Prediction (`n+1`)**: Expanding-window Walk-Forward validation (with purge gap) comparing a **Multimodal Ensemble (LightGBM + Ridge)** against **Price-Only** and **Naive Persistence** baselines.
- **Sorted Visual HTML Report**: Interactive Plotly + Jinja2 dashboard sorting tickers by mention volume / sentiment score and direction per exchange.

---

# 2. Engineering Approach

We designed the system as a **Modular Typed Pipeline** with strict Pydantic v2 data contracts (`src/hengseng/schemas.py`) separating 4 deterministic/agentic stages:
1. **Ingestion Layer (`ingestion/`)**: Decoupled source adapters normalizing heterogeneous forum payloads (LIHKG, Telegram, Naver, Daum, Exa) into canonical `SocialPost` and `NewsArticle` models with UTC timestamps.
2. **Feature & Agent Layer (`features/`)**: Stateless transformations + batched LLM inference (to respect free-tier RPM/TPM limits) producing `ScoredPost`, `SupportResistance`, and causally aligned feature matrices.
3. **Quantitative Modeling Layer (`modeling/`)**: Strictly causal Walk-Forward panel validation predicting forward log-returns $r_{n+1} = \ln(P_{n+1}/P_n)$ rather than raw non-stationary price levels.
4. **Reporting & CLI Layer (`reporting/`, `cli.py`)**: Self-contained interactive HTML report + Typer CLI supporting `live` (Apify+Exa+Groq), `free` (direct public web + RSS + Groq/lexicon), `auto`, and `--demo` modes.

### Key Design Principles
- **Zero Lookahead Leakage**: Causal bar bucketing (`t_utc <= T_n`) and purged expanding-window CV (`max(train_time) < min(test_time)`).
- **Graceful Degradation & Cost Efficiency**: Works seamlessly on Apify/Exa/Groq free tiers *and* degrades cleanly to free public endpoints or deterministic fixtures when tokens are absent or rate-limited.
- **Reproducibility**: All Apify Actor IDs, timestamps, and model hyperparameters are logged and exported alongside the visual report.

---

# 3. Decision Log ("Why This, Not That")

### 3.1 Bar Frequency & Sample Size: Hourly (`1h`) Pooled Panel vs. Daily (`1d`) Per-Ticker
- **Decision**: Align social & news events to **hourly (`1h`) market bars** over the 10-day window and train a **pooled cross-sectional panel model** across all 10 assets, then derive both hourly OOS evaluation and the `n+1` forecast.
- **Alternatives Considered**: Daily (`1d`) bars trained independently per ticker.
- **Rationale**: A 10-calendar-day window contains only ~6–8 trading days per exchange. Training an ML model on 7 rows per ticker causes catastrophic overfitting and makes out-of-sample validation meaningless. Hourly bars yield ~60–70 bars per asset (~600–700 panel rows total), enabling statistically valid Walk-Forward splits while preserving intraday sentiment-to-price lead-lag dynamics.

### 3.2 Prediction Target: Forward Log-Return ($\hat{r}_{n+1}$) vs. Raw Price ($\hat{P}_{n+1}$)
- **Decision**: Predict forward log-return $y_n = \ln(P_{n+1}/P_n)$ and reconstruct $\hat{P}_{n+1} = P_n \cdot \exp(\hat{y}_n)$.
- **Alternatives Considered**: Direct regression on raw closing price $P_{n+1}$.
- **Rationale**: Raw equity prices are non-stationary ($I(1)$) and span vastly different scales (`~12–450 HKD` vs `~40,000–200,000 KRW`). Pooled cross-sectional training requires a scale-invariant, stationary target like log-returns, and residual standard deviation yields calibrated prediction intervals $[\hat{P}_{\text{low}}, \hat{P}_{\text{high}}]$.

### 3.3 Multilingual Sentiment: Batched Groq LLM + Lexicon Fallback vs. LLM-Per-Post
- **Decision**: Batch high-engagement posts per asset/window into **Groq (`llama-3.3-70b-versatile`)** for structured JSON extraction (sentiment, conviction, crowd price targets), backed by a fast **Cantonese/Traditional Chinese/Korean/English financial lexicon & regex extractor** for every individual post.
- **Alternatives Considered**: (a) Calling an LLM once per scraped post; (b) Heavy local GPU transformer weights (`xlm-roberta`).
- **Rationale**: Calling an LLM per post burns free-tier rate limits on hundreds of noisy messages. Hybrid scoring guarantees 100% post coverage at near-zero latency/cost while leveraging Groq's multilingual reasoning on top posts and Exa news catalysts.

### 3.4 Social Sources: LIHKG + Telegram (HK) & Naver + Daum (KR) vs. Blind / KakaoTalk
- **Decision**: Primary sources are **LIHKG + Telegram** for HKEX and **Naver Finance (`종목토론실`) + Daum Finance** for KRX.
- **Alternatives Considered**: KakaoTalk Open Chats, Blind, Futu/Moomoo.
- **Rationale**: KakaoTalk Open Chats and Blind require authenticated mobile sessions / corporate email verification and aggressively block automated scrapers, hurting pipeline reproducibility. LIHKG, public Telegram channels (`t.me/s/...`), Naver Finance boards, and Daum Finance boards are publicly accessible via Apify Actors (`thescrapelab/lihkg-posts-replies`, `tri_angle/telegram-scraper`, `apify/cheerio-scraper`, `parseforge/naver-finance-scraper`) and direct HTTP fallbacks.

### 3.5 Model Architecture: Regularized Linear (Ridge) + LightGBM Ensemble vs. Deep Neural Networks
- **Decision**: Blend **Ridge Regression** (L2-regularized linear model) and **shallow LightGBM** (`max_depth=3`, `n_estimators=60`), evaluated against **Naive Persistence** and **Price-Only** baselines.
- **Alternatives Considered**: LSTM / Transformer time-series networks.
- **Rationale**: On ~600 noisy financial panel bars, deep sequence models heavily overfit. A regularized linear + shallow tree ensemble captures non-linear interactions (e.g., extreme mention Z-score × sentiment divergence) without memorizing noise.

---

# 4. System Architecture & Data Flow

```mermaid
flowchart TD
    CFG["config/assets.yaml\n(5 HKEX + 5 KRX Assets)"] --> ING
    subgraph ING["Stage 1: Ingestion & UTC Normalization"]
        AP["Apify Client / Free Direct Scrapers\n(LIHKG, Telegram, Naver, Daum)"]
        EX["Exa News Client / RSS Fallback\n(10-Day Asset News)"]
        YF["yfinance OHLCV\n(1h & 1d Market Bars)"]
    end

    AP & EX --> NORM["UTC Timestamp Parser\n& Language Tagging"]
    NORM --> NLP["Groq + Multilingual Lexicon Agent\n(Sentiment, Position, Crowd Targets)"]
    YF --> SR["Hybrid S/R Engine\n(Swings + Pivots + Volume + Crowd)"]
    NLP --> SR
    NLP & YF --> ALIGN["Causal Bar Aligner\n(Strict T_{n-1} < t_utc <= T_n)"]

    ALIGN --> WF["Expanding-Window Walk-Forward CV\n(Purged 1-Bar Gap)"]
    WF --> ENS["Ensemble: Ridge + LightGBM\nvs Price-Only & Naive Baselines"]
    ENS --> PRED["n+1 Price Forecast & Kelly-Scaled Position"]
    PRED & SR --> RPT["Plotly + Jinja2 Visual Report\n(Sorted per Exchange)"]
```

### Data Flow & State Lifecycle
1. **Ingress**: Raw posts and news carry heterogeneous timestamps (`HKT`, `KST`, ISO-8601, Unix epoch, relative strings). `aligner.py` parses all timestamps into timezone-aware `datetime(..., tzinfo=UTC)`.
2. **Enrichment**: Each post receives an engagement weight $w_i = \ln(1 + \text{likes}_i + 2\cdot\text{reposts}_i + 0.1\cdot\text{views}_i) \cdot \ln(2 + \text{followers}_i)$ (falling back to $1.0$ follower factor on anonymous boards like LIHKG/Naver).
3. **Causal Bucketing**: Using `pandas.merge_asof(..., direction="forward")` onto exchange trading bar timestamps $T_n$, posts arriving *after* bar close $T_n$ are strictly assigned to bar $T_{n+1}$ or later.
4. **Out-of-Sample Walk-Forward**: Features at $T_n$ (rolling 6h/24h/72h sentiment, mention Z-score, social-news divergence, lagged returns, RSI-14, ATR-14, normalized distance to S1/R1) predict $r_{n+1}$. Models are re-trained strictly on $[0, T_k - \text{gap}]$ before evaluating on $T_{k+1}$.
5. **Egress**: Outputs `reports/hengseng_report.html` (sorted per exchange by social mentions & sentiment score/direction) and `reports/signals_summary.json`.

---

# 5. How to Explain in an Interview

### The 60-Second Elevator Pitch
> "I built HengSeng, an end-to-end multilingual sentiment and price prediction agent covering 10 major equities across Hong Kong (HKEX) and South Korea (KRX). Instead of relying on English-only tweets, it scrapes real local retail forums—LIHKG and Telegram in Hong Kong, Naver and Daum Finance in Korea—via Apify Actors and combines them with Exa.com news. To make a 10-day window statistically valid for machine learning without lookahead bias, I aligned all multilingual posts in strict UTC to hourly market bars, built a hybrid Groq + lexicon NLP agent that extracts both sentiment and crowd-mentioned support/resistance levels, and trained a pooled walk-forward ensemble predicting `n+1` returns. The pipeline outputs an interactive visual report sorting tickers by social momentum and validating whether sentiment actually beats price-only and naive baselines out-of-sample."

### STAR Framework
- **Situation**: Needed to predict `n+1` prices across HKEX and KRX using 10 days of multilingual social posts (Apify) and news (Exa) with rigorous out-of-sample validation.
- **Task**: Overcome three core obstacles—(1) noisy Cantonese/Korean slang and missing follower metadata on anonymous forums, (2) timezone mismatches across HKT/KST/UTC, and (3) only ~7 daily bars in a 10-day window.
- **Action**: Built a UTC-causal hourly alignment engine, designed an engagement-weighted multilingual scorer (Groq structured extraction + domain lexicon), engineered creative features like Social-vs-News Divergence and Crowd-Fused S/R levels, and implemented purged expanding-window Walk-Forward validation on pooled log-returns.
- **Result**: A fully reproducible, zero-leakage pipeline with automated pytest verification (`test_utc_alignment`, `test_walk_forward`, `test_pipeline_e2e`) and a self-contained Plotly visual report.

### Key Engineering Challenges Overcome
1. **Anonymous Forum Engagement Skew**: LIHKG and Naver Finance boards do not expose author follower counts like Twitter/X. We designed a dynamic weighting schema using post upvotes/dislikes, comment/view ratios, and logarithmic clipping so viral threads don't saturate the score.
2. **Lookahead Bias in Async Scraping**: Relative timestamps like `"15분 전"` (15 mins ago) or market-closed weekend posts can accidentally leak into Friday's close if bucketed naively by calendar date. Strict UTC `merge_asof(..., direction="forward")` guarantees weekend/after-hours sentiment only informs the *next* open trading bar.
3. **LLM Free-Tier Rate Limits**: Batching top posts & news per ticker into structured Groq prompts (with deterministic multilingual fallback) keeps inference fast and free while handling Traditional Chinese, Korean, and English code-switching.

### Anticipated Technical Questions & Model Answers
- **Q: Why predict log-returns instead of raw price, and why pool HKEX + KRX?**
  - *A*: HKEX stocks trade in HKD (~15–450) and KRX stocks trade in KRW (~40,000–200,000). Raw price regression fails cross-sectionally and violates stationarity. Log-returns normalize across currencies and asset prices, giving ~600+ hourly observations for Walk-Forward validation.
- **Q: How do you prove the social + news features aren't just noise?**
  - *A*: The validation module runs an explicit ablation on identical OOS folds: **Naive Persistence** vs. **Price/Technical-Only** vs. **Full Multimodal (Price + Social + Exa News)**, comparing RMSE, Directional Hit-Rate, and simulated Sharpe side-by-side.
- **Q: What happens if a stock gaps overnight on news after market close?**
  - *A*: Any post or Exa article published after `08:00 UTC` (HKEX close) or `06:30 UTC` (KRX close) is causally aligned to the first bar of the next session, capturing overnight sentiment accumulation right before the opening auction.
