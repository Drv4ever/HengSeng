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
- **Multilingual Sentiment Features**: Uses a deterministic Cantonese/Traditional Chinese/Korean/English lexicon for timestamped model inputs. Optional **Groq (`llama-3.3-70b-versatile`)** calls synthesize a current per-ticker narrative; they are not historical model features.
- **Hybrid Support & Resistance (S/R) Engine**: Fuses Swing Highs/Lows, Classic Floor Pivots, Volume-at-Price nodes, and crowd-discussed price levels.
- **Rigorous Out-of-Sample Prediction (`n+1`)**: Expanding-window Walk-Forward validation (with purge gap) comparing a **Multimodal Ensemble (LightGBM + Ridge)** against **Price-Only** and **Naive Persistence** baselines.
- **Sorted Visual HTML Report**: Interactive Plotly + Jinja2 dashboard sorting tickers by mention volume / sentiment score and direction per exchange.

---

# 2. Engineering Approach

We designed the system as a **Modular Typed Pipeline** with strict Pydantic v2 data contracts (`src/hengseng/schemas.py`) separating 4 deterministic/agentic stages:
1. **Ingestion Layer (`ingestion/`)**: Decoupled source adapters normalizing heterogeneous forum payloads (LIHKG, Telegram, Naver, Daum, Exa) into canonical `SocialPost` and `NewsArticle` models with UTC timestamps.
2. **Feature & Agent Layer (`features/`)**: Stateless transformations + batched LLM inference (to respect free-tier RPM/TPM limits) producing `ScoredPost`, `SupportResistance`, and causally aligned feature matrices.
3. **Quantitative Modeling Layer (`modeling/`)**: Strictly causal Walk-Forward panel validation predicting forward log-returns $r_{n+1} = \ln(P_{n+1}/P_n)$ rather than raw non-stationary price levels.
4. **Reporting & CLI Layer (`reporting/`, `cli.py`)**: Interactive HTML report + Typer CLI supporting explicit `live`, `free`, provider-selecting `auto`, and network-free deterministic `demo` modes.

### Key Design Principles
- **Point-in-Time Features**: Provider bar-open times are converted to completed-bar availability times using configured exchange sessions; events are assigned to the first completed bar at or after their UTC timestamp. Walk-forward folds keep the purge gap between train and test.
- **Graceful Degradation & Cost Efficiency**: Uses public source fallbacks when provider credentials are absent or a call fails, while the offline demo uses generated market, social, and news fixtures.
- **Reproducibility**: The exported run manifest records selected providers, actor IDs, source status, item counts, UTC coverage, interval, and lookback window. Model configuration is versioned in source.

---

# 3. Decision Log ("Why This, Not That")

### 3.1 Bar Frequency & Sample Size: Hourly (`1h`) Pooled Panel vs. Daily (`1d`) Per-Ticker
- **Decision**: Collect social/news over a 10-day window and retain at least 40 days of market bars for a pooled hourly panel over all 10 assets. `n+1` is the next completed configured bar.
- **Alternatives Considered**: Daily (`1d`) bars trained independently per ticker.
- **Rationale**: The longer price history provides enough temporal rows for an expanding-window comparison while sentiment remains limited to the assignment's recent window. Pooled panel rows are correlated across time and assets, so the report labels them as samples and does not claim they are independent observations or proof of predictive value.

### 3.2 Prediction Target: Forward Log-Return ($\hat{r}_{n+1}$) vs. Raw Price ($\hat{P}_{n+1}$)
- **Decision**: Predict forward log-return $y_n = \ln(P_{n+1}/P_n)$ and reconstruct $\hat{P}_{n+1} = P_n \cdot \exp(\hat{y}_n)$.
- **Alternatives Considered**: Direct regression on raw closing price $P_{n+1}$.
- **Rationale**: Raw equity prices are non-stationary ($I(1)$) and span vastly different scales (`~12–450 HKD` vs `~40,000–200,000 KRW`). Pooled cross-sectional training requires a scale-invariant, stationary target like log-returns, and residual standard deviation yields calibrated prediction intervals $[\hat{P}_{\text{low}}, \hat{P}_{\text{high}}]$.

### 3.3 Multilingual Sentiment: Timestamped Lexicon Features + Optional Current Summary
- **Decision**: Score every post and article with the deterministic Cantonese/Traditional Chinese/Korean/English lexicon for model features. Optionally call Groq once per ticker for the current narrative summary only.
- **Alternatives Considered**: (a) LLM scoring for every historical post; (b) Heavy local GPU transformer weights (`xlm-roberta`).
- **Rationale**: A current-window LLM response cannot be replayed point-in-time for historical walk-forward rows without storing timestamped scored outputs. Keeping model inputs deterministic avoids that lookahead and reproducibility problem.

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
    NORM --> NLP["Timestamped Multilingual Lexicon\n(Model Sentiment Features)"]
    NLP --> LLM["Optional Groq Current-Window Summary"]
    YF --> SR["Hybrid S/R Engine\n(Swings + Pivots + Volume + Crowd)"]
    NLP --> SR
    NLP & YF --> ALIGN["Causal Bar Aligner\n(Strict T_{n-1} < t_utc <= T_n)"]

    ALIGN --> WF["Expanding-Window Walk-Forward CV\n(Purged 1-Bar Gap)"]
    WF --> ENS["Ensemble: Ridge + LightGBM\nvs Price-Only & Naive Baselines"]
    ENS --> PRED["Next Completed-Bar Forecast & ATR-Scaled Position"]
    PRED & SR --> RPT["Plotly + Jinja2 Visual Report\n(Sorted per Exchange)"]
```

### Data Flow & State Lifecycle
1. **Ingress**: Raw posts and news carry heterogeneous timestamps (`HKT`, `KST`, ISO-8601, Unix epoch, relative strings). They are normalized to UTC. Price provider timestamps are treated as bar opens and converted to bar-completion times using configured exchange sessions; incomplete bars are excluded.
2. **Enrichment**: Each post receives a capped engagement weight based on $\ln(1 + \text{likes}_i + 2\cdot\text{reposts}_i + 0.05\cdot\text{views}_i) + 0.5$, multiplied by a log-scaled follower factor when available.
3. **Causal Bucketing**: Using `pandas.merge_asof(..., direction="forward")` onto completed-bar times $T_n$, each post/news item is assigned to the first bar complete at or after its UTC publication time. After-hours and weekend items therefore map to a later available trading bar.
4. **Out-of-Sample Walk-Forward**: Features at $T_n$ (rolling 6h/24h/72h sentiment, mention Z-score, social-news divergence, lagged returns, RSI-14, ATR-14, normalized distance to S1/R1) predict $r_{n+1}$. Models are re-trained strictly on $[0, T_k - \text{gap}]$ before evaluating on $T_{k+1}$.
5. **Egress**: Outputs `reports/hengseng_report.html` (sorted per exchange by social mentions & sentiment score/direction) and `reports/signals_summary.json`.

---

# 5. How to Explain in an Interview

### The 60-Second Elevator Pitch
> "I built HengSeng, a multilingual sentiment and price prediction pipeline for 10 Hong Kong and South Korean equities. It collects local retail forum posts and recent news, aligns them to completed hourly market bars in UTC, and trains a pooled walk-forward ensemble using timestamped lexicon sentiment features alongside price and technical features. Optional Groq calls summarize the current ticker window, while the report records source provenance and compares multimodal forecasts with technical-only and naive baselines."

### STAR Framework
- **Situation**: Needed to predict `n+1` prices across HKEX and KRX using 10 days of multilingual social posts (Apify) and news (Exa) with rigorous out-of-sample validation.
- **Task**: Overcome three core obstacles—(1) noisy Cantonese/Korean slang and missing follower metadata on anonymous forums, (2) timezone mismatches across HKT/KST/UTC, and (3) only ~7 daily bars in a 10-day window.
- **Action**: Built UTC normalization and exchange-session bar completion, a deterministic multilingual lexicon scorer, source-level provenance, hybrid technical/crowd S/R levels, and purged expanding-window walk-forward validation on pooled log-returns.
- **Result**: A repeatable offline demo and a provider-aware live pipeline with automated tests for point-in-time alignment, provider fallback, model evaluation, and report generation.

### Key Engineering Challenges Overcome
1. **Anonymous Forum Engagement Skew**: LIHKG and Naver Finance boards do not expose author follower counts like Twitter/X. We designed a dynamic weighting schema using post upvotes/dislikes, comment/view ratios, and logarithmic clipping so viral threads don't saturate the score.
2. **Lookahead Bias in Async Scraping**: Relative timestamps like `"15분 전"` and market-closed weekend posts are normalized to UTC and assigned to the first completed bar at or after publication. This relies on the configured exchange session schedule and the timestamps supplied by the price provider.
3. **LLM Free-Tier Rate Limits and Historical Replay**: Groq is limited to a current-window summary. Historical model features stay deterministic and timestamped so walk-forward evaluation does not reuse present-day LLM judgments as past information.

### Anticipated Technical Questions & Model Answers
- **Q: Why predict log-returns instead of raw price, and why pool HKEX + KRX?**
  - *A*: HKEX stocks trade in HKD (~15–450) and KRX stocks trade in KRW (~40,000–200,000). Raw price regression fails cross-sectionally and violates stationarity. Log-returns normalize across currencies and asset prices, giving ~600+ hourly observations for Walk-Forward validation.
- **Q: How do you prove the social + news features aren't just noise?**
  - *A*: The validation module runs an explicit ablation on identical OOS folds: **Naive Persistence** vs. **Price/Technical-Only** vs. **Full Multimodal (Price + Social + Exa News)**, comparing RMSE, Directional Hit-Rate, and simulated Sharpe side-by-side.
- **Q: What happens if a stock gaps overnight on news after market close?**
  - *A*: Any post or Exa article published after `08:00 UTC` (HKEX close) or `06:30 UTC` (KRX close) is causally aligned to the first bar of the next session, capturing overnight sentiment accumulation right before the opening auction.
