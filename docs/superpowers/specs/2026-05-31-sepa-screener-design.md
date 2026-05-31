# SEPA Stock Screener — Design Spec

**Date:** 2026-05-31  
**Market:** NSE India (Nifty 500)  
**Stack:** Python + Streamlit + SQLite  
**Methodology:** Minervini SEPA (Specific Entry Point Analysis)

---

## 1. Architecture

```
sepa_screener/
├── data/
│   ├── fetcher.py        # price data (yfinance), fundamentals (screener.in scrape)
│   ├── nse.py            # Nifty 500 symbol list from NSE official CSV
│   └── db.py             # SQLite read/write helpers
├── engine/
│   ├── trend_template.py # 8-criteria Trend Template check
│   ├── fundamentals.py   # Code 33 + earnings quality scoring
│   ├── regime.py         # Market regime classification via Nifty 50 index
│   ├── scoring.py        # 0–100 composite score + signal assignment
│   └── vcp.py            # VCP heuristic detection (automated proxy)
├── scheduler.py          # APScheduler — runs pipeline daily at 4 PM IST
├── app.py                # Streamlit dashboard
├── sepa.db               # SQLite database
└── requirements.txt
```

**Data flow:**
```
scheduler.py (4 PM IST daily)
  → fetcher.py   → pulls 500 stocks price + fundamentals
  → engine/*     → scores each stock 0–100
  → db.py        → stores results in sepa.db
  → app.py       → reads sepa.db → Streamlit renders dashboard
```

---

## 2. Data Layer

### Price Data — yfinance
- Symbol format: `TCS.NS`, `RELIANCE.NS`
- History: 1 year daily OHLCV per stock via `yf.download` (batch)
- Computed: 50dma, 150dma, 200dma, 52-week high/low, ATR-14, 50-day avg volume

### Fundamentals — screener.in scrape
- URL: `https://www.screener.in/company/{SYMBOL}/`
- Extracts: quarterly EPS, revenue, net margin (last 6 quarters)
- Also: ROE, debt/equity where available
- Rate limit: 1 request per 2 seconds
- Fallback: yfinance `.info` dict if screener.in blocked

### NSE Symbol List — NSE official
- Source: `https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv`
- Refresh: monthly (index rebalance happens quarterly)

### Company Category (A/B/C/D) — manual lookup
- Cannot be automated; requires judgment per Minervini's classification
- Seeded via `data/company_categories.csv` (symbol, category, notes)
- Default for all Nifty 500 stocks: Category B (established grower)
- User edits CSV to promote stocks to Category A (IPO ≤10yr, new paradigm) or demote to C/D
- Dashboard shows "B*" (asterisk) when using default; solid letter when manually set

### Market Regime — index data
- Pull `^NSEI` (Nifty 50) via yfinance
- Compute: index vs 200dma, new 52-week highs vs lows count across universe
- Classify: Bull / Late-Stage Bull / Correction / Bear

### SQLite Schema

```sql
CREATE TABLE stocks (
    symbol TEXT PRIMARY KEY,
    name TEXT,
    sector TEXT,
    industry_group TEXT,
    company_category TEXT  -- A/B/C/D per Minervini classification
);

CREATE TABLE daily_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT,
    date TEXT,
    score_momentum INTEGER,
    score_technical INTEGER,
    score_fundamental INTEGER,
    score_company INTEGER,
    score_regime INTEGER,
    total_score INTEGER,
    signal TEXT,               -- STRONG BUY / BUY / WATCHLIST / HOLD / AVOID
    trend_template_count INTEGER,
    vcp_contractions INTEGER,
    vcp_confidence TEXT,       -- LOW / MED / HIGH
    code33_quarters INTEGER,
    eps_surprise_pct REAL,
    quality_flags INTEGER,
    data_missing INTEGER DEFAULT 0,
    UNIQUE(symbol, date)
);

CREATE TABLE price_cache (
    symbol TEXT,
    date TEXT,
    open REAL, high REAL, low REAL, close REAL, volume INTEGER,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE fundamentals_cache (
    symbol TEXT PRIMARY KEY,
    fetched_date TEXT,
    eps_q1 REAL, eps_q2 REAL, eps_q3 REAL, eps_q4 REAL, eps_q5 REAL, eps_q6 REAL,
    rev_q1 REAL, rev_q2 REAL, rev_q3 REAL, rev_q4 REAL, rev_q5 REAL, rev_q6 REAL,
    margin_q1 REAL, margin_q2 REAL, margin_q3 REAL, margin_q4 REAL, margin_q5 REAL, margin_q6 REAL,
    roe REAL,
    debt_equity REAL
);
```

---

## 3. Scoring Engine

Each module returns a points value and metadata dict. `scoring.py` assembles all 5 categories.

### trend_template.py — max 25 pts (Technical category)
8 binary checks:
1. `price > 150dma AND price > 200dma`
2. `150dma > 200dma`
3. `200dma slope positive ≥ 1 month` (linear regression on last 21 trading days)
4. `50dma > 150dma AND 50dma > 200dma`
5. `price > 50dma`
6. `price ≥ 130% of 52-week low`
7. `price ≥ 75% of 52-week high`
8. `RS Rank ≥ 70` (6-month return percentile rank vs Nifty 500 universe)

Gate: count < 8 → technical score capped at 6pts; VCP bonus unavailable.

### vcp.py — contributes to technical score
Automated heuristic proxy:
- Detect 2–4 successive lower-high swings within a base (last 6 months)
- Each swing's high-low range < prior swing's range (volatility contraction)
- Volume declining on each pullback leg
- Returns: `contraction_count` (0–4), `confidence` (LOW/MED/HIGH)
- Flags candidates for human confirmation; not a hard trading signal alone

### fundamentals.py — max 25 pts
- **Code 33:** 3 consecutive quarters of simultaneous EPS + Revenue + Margin acceleration
- EPS acceleration: QoQ AND YoY growth both increasing
- Revenue acceleration: QoQ AND YoY growth both increasing
- Margin: expanding vs same quarter prior year
- EPS surprise: `(actual_eps - prior_year_same_qtr) / abs(prior_year_same_qtr) * 100`
- Earnings quality: flag if inventory growth > revenue growth OR receivables growth > revenue growth

### regime.py — max 15 pts
| Regime | Points | Criteria |
|--------|--------|----------|
| Bull | 15 | Nifty 50 > 200dma, new highs > new lows |
| Late-Stage Bull | 10 | New highs declining, breadth narrowing |
| Correction | 5 | Nifty 50 -5% to -15% from high |
| Bear | 0 | Nifty 50 below 200dma |

### scoring.py — 0–100 composite
| Category | Max Points |
|----------|-----------|
| Momentum (RS Rank proxy) | 20 |
| Technical Pattern (Trend Template + VCP) | 25 |
| Fundamental Quality (Code 33 + earnings) | 25 |
| Company Quality (Category A/B/C/D) | 15 |
| Market Regime | 15 |
| **Total** | **100** |

**Signal thresholds:**
| Score | Signal |
|-------|--------|
| 85–100 | STRONG BUY |
| 70–84 | BUY |
| 55–69 | WATCHLIST |
| 40–54 | HOLD |
| < 40 | AVOID |

**Hard gates (override score):**
- Trend Template count < 8 → signal ceiling = WATCHLIST
- Earnings quality flags ≥ 3 → signal forced to AVOID
- Market regime = Bear → signal ceiling = WATCHLIST

---

## 4. Dashboard (Streamlit — app.py)

### Main Table
Ranked by total score descending. Columns:
`Symbol | Name | Signal | Score | Momentum | Technical | Fundamental | Company | Regime | VCP | Code33 | Last Updated`

Signal badge colors:
- STRONG BUY → green
- BUY → light green
- WATCHLIST → yellow
- HOLD → orange
- AVOID → red

### Sidebar Filters
- Signal checkboxes (Strong Buy / Buy / Watchlist / Hold / Avoid)
- Min score slider (0–100)
- Sector dropdown
- Current market regime display (auto-computed)
- Last run timestamp + next scheduled run time
- "Run Now" manual override button

### Stock Detail View
Click any row → expands detail panel:
- Score breakdown horizontal bar chart (5 categories, colored)
- Trend Template criteria checklist (✅ / ❌ for each of 8)
- VCP detection result: contraction count + confidence level
- Code 33 quarterly table: EPS / Revenue / Margin for last 6 quarters, acceleration highlighted
- Earnings quality flags list
- Price chart: daily close + 50dma / 150dma / 200dma overlay (Plotly)

### Stale Data Warning
If last successful run > 24 hours ago → yellow banner: "Data may be stale — last updated {timestamp}"

---

## 5. Scheduler (scheduler.py)

- Library: `APScheduler` (runs inside Python process — no OS cron required on Windows)
- Trigger: daily cron at 16:00 IST (10:30 UTC)
- Pipeline sequence:
  1. Fetch Nifty 500 symbol list (monthly refresh, cached)
  2. Batch price download via `yf.download` (all 500 symbols, 1 year)
  3. Scrape fundamentals from screener.in (1 req/2 sec, ~17 min for 500 stocks)
  4. Compute regime from index data
  5. Score each stock → write to `daily_scores` table
  6. Log run status, timestamp, stocks processed count
- Estimated runtime: 15–25 minutes for 500 stocks
- Log file: `scheduler.log`

### Error Handling
- Per-stock try/except → failed stock logged and skipped; pipeline continues
- Price fetch failure → score NULL; stock excluded from dashboard with "data missing" flag
- Fundamentals unavailable → fundamental score = 0; flagged in UI
- DB writes atomic per stock → partial run safe; existing scores intact
- screener.in block detected → fall back to yfinance `.info` fundamentals
- Old scores preserved until new run fully succeeds

---

## 6. Out of Scope (v1)

- Portfolio tracking / position management
- Alerts / email notifications
- VCP fully automated entry trigger (human confirmation required)
- Multi-user authentication
- Cloud deployment (local Windows machine only)
- Stocks outside Nifty 500 (planned for v2)

---

## 7. Dependencies

```
yfinance
streamlit
pandas
numpy
scipy
plotly
requests
beautifulsoup4
apscheduler
```

---

*Research and education only. Not financial advice. Backtest before live deployment.*
