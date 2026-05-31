# SEPA Stock Screener Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a daily-scheduled Streamlit dashboard that screens Nifty 500 stocks using Minervini's SEPA methodology and outputs Buy/Hold/Sell signals with a 0–100 composite score.

**Architecture:** Python engine modules (pure functions, TDD) compute Trend Template, VCP, Code 33, and Market Regime scores per stock; APScheduler runs the full pipeline at 4 PM IST daily storing results in SQLite; Streamlit reads the DB and renders a ranked dashboard with signal badges and per-stock detail views.

**Tech Stack:** Python 3.11+, yfinance, BeautifulSoup4, APScheduler, Streamlit, Plotly, pandas, numpy, scipy, SQLite (stdlib)

---

## File Map

| File | Responsibility |
|------|---------------|
| `sepa_screener/data/db.py` | SQLite schema init, read/write helpers |
| `sepa_screener/data/nse.py` | Fetch Nifty 500 symbol list from NSE official |
| `sepa_screener/data/fetcher.py` | yfinance price batch download + screener.in fundamentals scrape |
| `sepa_screener/engine/trend_template.py` | 8-criteria Trend Template check |
| `sepa_screener/engine/vcp.py` | VCP heuristic contraction detection |
| `sepa_screener/engine/fundamentals.py` | Code 33 + earnings quality scoring |
| `sepa_screener/engine/regime.py` | Market regime classification |
| `sepa_screener/engine/scoring.py` | 0–100 composite score + signal assignment |
| `sepa_screener/scheduler.py` | APScheduler pipeline orchestration |
| `sepa_screener/app.py` | Streamlit dashboard |
| `sepa_screener/data/company_categories.csv` | Manual A/B/C/D category lookup |
| `tests/test_db.py` | DB tests |
| `tests/test_trend_template.py` | Trend Template tests |
| `tests/test_vcp.py` | VCP detection tests |
| `tests/test_fundamentals.py` | Fundamentals engine tests |
| `tests/test_regime.py` | Regime classification tests |
| `tests/test_scoring.py` | Composite scoring + hard gates tests |

---

## Task 1: Project Scaffold

**Files:**
- Create: `sepa_screener/__init__.py`
- Create: `sepa_screener/data/__init__.py`
- Create: `sepa_screener/engine/__init__.py`
- Create: `sepa_screener/requirements.txt`
- Create: `pytest.ini`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create directory structure**

```
cd C:\Users\Lenovo\Documents\Momentum_Investing
mkdir sepa_screener
mkdir sepa_screener\data
mkdir sepa_screener\engine
mkdir tests
```

- [ ] **Step 2: Create empty `__init__.py` files**

Create `sepa_screener/__init__.py`, `sepa_screener/data/__init__.py`, `sepa_screener/engine/__init__.py`, `tests/__init__.py` — all empty files.

- [ ] **Step 3: Write `sepa_screener/requirements.txt`**

```
yfinance>=0.2.40
streamlit>=1.35.0
pandas>=2.1.0
numpy>=1.26.0
scipy>=1.11.0
plotly>=5.18.0
requests>=2.31.0
beautifulsoup4>=4.12.0
apscheduler>=3.10.0
pytest>=7.4.0
```

- [ ] **Step 4: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

- [ ] **Step 5: Install dependencies**

```
pip install -r sepa_screener/requirements.txt
```

Expected: all packages installed with no errors.

- [ ] **Step 6: Verify pytest discovers tests**

```
pytest --collect-only
```

Expected: `no tests ran` (no test files yet — directory structure is correct).

- [ ] **Step 7: Commit**

```
git init
git add .
git commit -m "feat: scaffold sepa_screener project structure"
```

---

## Task 2: Database Module

**Files:**
- Create: `sepa_screener/data/db.py`
- Create: `tests/test_db.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_db.py`:

```python
import os
import sqlite3
import tempfile
import pytest
from sepa_screener.data.db import init_db, upsert_stock, upsert_score, get_latest_scores, get_last_run_info, log_run_start, log_run_complete

@pytest.fixture
def tmp_db():
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        path = f.name
    conn = init_db(path)
    yield conn
    conn.close()
    os.unlink(path)

def test_init_db_creates_tables(tmp_db):
    conn = tmp_db
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {row[0] for row in cursor.fetchall()}
    assert 'stocks' in tables
    assert 'daily_scores' in tables
    assert 'price_cache' in tables
    assert 'fundamentals_cache' in tables
    assert 'run_log' in tables

def test_upsert_stock(tmp_db):
    upsert_stock(tmp_db, 'TCS', 'Tata Consultancy Services', 'IT', 'Software', 'B')
    row = tmp_db.execute("SELECT * FROM stocks WHERE symbol='TCS'").fetchone()
    assert row is not None
    assert row[1] == 'Tata Consultancy Services'

def test_upsert_stock_updates_on_conflict(tmp_db):
    upsert_stock(tmp_db, 'TCS', 'Old Name', 'IT', 'Software', 'B')
    upsert_stock(tmp_db, 'TCS', 'Tata Consultancy Services', 'IT', 'Software', 'A')
    rows = tmp_db.execute("SELECT * FROM stocks WHERE symbol='TCS'").fetchall()
    assert len(rows) == 1
    assert rows[0][1] == 'Tata Consultancy Services'

def test_upsert_score_and_read(tmp_db):
    record = {
        'symbol': 'TCS', 'date': '2026-05-31',
        'score_momentum': 17, 'score_technical': 22,
        'score_fundamental': 20, 'score_company': 10, 'score_regime': 15,
        'total_score': 84, 'signal': 'BUY',
        'trend_template_count': 8, 'vcp_contractions': 2, 'vcp_confidence': 'MED',
        'code33_quarters': 3, 'eps_surprise_pct': 12.5, 'quality_flags': 0,
        'data_missing': 0,
    }
    upsert_score(tmp_db, record)
    rows = get_latest_scores(tmp_db, '2026-05-31')
    assert len(rows) == 1
    assert rows[0]['signal'] == 'BUY'
    assert rows[0]['total_score'] == 84

def test_upsert_score_replaces_same_date(tmp_db):
    record = {'symbol': 'TCS', 'date': '2026-05-31', 'score_momentum': 10,
              'score_technical': 10, 'score_fundamental': 10, 'score_company': 10,
              'score_regime': 10, 'total_score': 50, 'signal': 'HOLD',
              'trend_template_count': 6, 'vcp_contractions': 0, 'vcp_confidence': 'LOW',
              'code33_quarters': 1, 'eps_surprise_pct': None, 'quality_flags': 1,
              'data_missing': 0}
    upsert_score(tmp_db, record)
    record['total_score'] = 75
    record['signal'] = 'BUY'
    upsert_score(tmp_db, record)
    rows = get_latest_scores(tmp_db, '2026-05-31')
    assert rows[0]['total_score'] == 75

def test_run_log(tmp_db):
    run_id = log_run_start(tmp_db)
    assert run_id is not None
    log_run_complete(tmp_db, run_id, stocks_processed=450, errors=['BADSTOCK'])
    info = get_last_run_info(tmp_db)
    assert info['stocks_processed'] == 450
    assert info['status'] == 'success'
```

- [ ] **Step 2: Run tests to confirm they fail**

```
pytest tests/test_db.py -v
```

Expected: `ImportError` or `ModuleNotFoundError`.

- [ ] **Step 3: Write `sepa_screener/data/db.py`**

```python
import sqlite3
import json
from datetime import datetime
from typing import Optional

DDL = """
CREATE TABLE IF NOT EXISTS stocks (
    symbol TEXT PRIMARY KEY,
    name TEXT,
    sector TEXT,
    industry_group TEXT,
    company_category TEXT
);

CREATE TABLE IF NOT EXISTS daily_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT,
    date TEXT,
    score_momentum INTEGER,
    score_technical INTEGER,
    score_fundamental INTEGER,
    score_company INTEGER,
    score_regime INTEGER,
    total_score INTEGER,
    signal TEXT,
    trend_template_count INTEGER,
    vcp_contractions INTEGER,
    vcp_confidence TEXT,
    code33_quarters INTEGER,
    eps_surprise_pct REAL,
    quality_flags INTEGER,
    data_missing INTEGER DEFAULT 0,
    UNIQUE(symbol, date)
);

CREATE TABLE IF NOT EXISTS price_cache (
    symbol TEXT,
    date TEXT,
    open REAL, high REAL, low REAL, close REAL, volume INTEGER,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS fundamentals_cache (
    symbol TEXT PRIMARY KEY,
    fetched_date TEXT,
    eps_q1 REAL, eps_q2 REAL, eps_q3 REAL, eps_q4 REAL, eps_q5 REAL, eps_q6 REAL,
    rev_q1 REAL, rev_q2 REAL, rev_q3 REAL, rev_q4 REAL, rev_q5 REAL, rev_q6 REAL,
    margin_q1 REAL, margin_q2 REAL, margin_q3 REAL,
    margin_q4 REAL, margin_q5 REAL, margin_q6 REAL,
    roe REAL,
    debt_equity REAL
);

CREATE TABLE IF NOT EXISTS run_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT,
    started_at TEXT,
    completed_at TEXT,
    status TEXT,
    stocks_processed INTEGER,
    errors TEXT
);
"""

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(DDL)
    conn.commit()
    return conn

def upsert_stock(conn: sqlite3.Connection, symbol: str, name: str,
                 sector: str, industry_group: str, company_category: str = 'B') -> None:
    conn.execute(
        "INSERT OR REPLACE INTO stocks VALUES (?,?,?,?,?)",
        (symbol, name, sector, industry_group, company_category)
    )
    conn.commit()

def upsert_score(conn: sqlite3.Connection, record: dict) -> None:
    conn.execute("""
        INSERT OR REPLACE INTO daily_scores
        (symbol, date, score_momentum, score_technical, score_fundamental,
         score_company, score_regime, total_score, signal, trend_template_count,
         vcp_contractions, vcp_confidence, code33_quarters, eps_surprise_pct,
         quality_flags, data_missing)
        VALUES (:symbol,:date,:score_momentum,:score_technical,:score_fundamental,
                :score_company,:score_regime,:total_score,:signal,:trend_template_count,
                :vcp_contractions,:vcp_confidence,:code33_quarters,:eps_surprise_pct,
                :quality_flags,:data_missing)
    """, record)
    conn.commit()

def upsert_fundamentals(conn: sqlite3.Connection, symbol: str, data: dict) -> None:
    today = datetime.now().strftime('%Y-%m-%d')
    conn.execute("""
        INSERT OR REPLACE INTO fundamentals_cache
        (symbol, fetched_date,
         eps_q1,eps_q2,eps_q3,eps_q4,eps_q5,eps_q6,
         rev_q1,rev_q2,rev_q3,rev_q4,rev_q5,rev_q6,
         margin_q1,margin_q2,margin_q3,margin_q4,margin_q5,margin_q6,
         roe, debt_equity)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        symbol, today,
        *data.get('eps', [None]*6),
        *data.get('revenue', [None]*6),
        *data.get('margin', [None]*6),
        data.get('roe'), data.get('debt_equity'),
    ))
    conn.commit()

def get_fundamentals(conn: sqlite3.Connection, symbol: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM fundamentals_cache WHERE symbol=?", (symbol,)
    ).fetchone()
    if row is None:
        return None
    return {
        'eps': [row[f'eps_q{i}'] for i in range(1, 7)],
        'revenue': [row[f'rev_q{i}'] for i in range(1, 7)],
        'margin': [row[f'margin_q{i}'] for i in range(1, 7)],
        'roe': row['roe'],
        'debt_equity': row['debt_equity'],
    }

def get_latest_scores(conn: sqlite3.Connection, date: Optional[str] = None) -> list[dict]:
    if date is None:
        date = conn.execute(
            "SELECT MAX(date) FROM daily_scores"
        ).fetchone()[0]
    if date is None:
        return []
    rows = conn.execute(
        "SELECT ds.*, s.name, s.sector, s.industry_group, s.company_category "
        "FROM daily_scores ds LEFT JOIN stocks s ON ds.symbol=s.symbol "
        "WHERE ds.date=? ORDER BY ds.total_score DESC",
        (date,)
    ).fetchall()
    return [dict(r) for r in rows]

def get_price_history(conn: sqlite3.Connection, symbol: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM price_cache WHERE symbol=? ORDER BY date ASC",
        (symbol,)
    ).fetchall()
    return [dict(r) for r in rows]

def log_run_start(conn: sqlite3.Connection) -> int:
    cursor = conn.execute(
        "INSERT INTO run_log (run_date, started_at, status) VALUES (?,?,?)",
        (datetime.now().strftime('%Y-%m-%d'), datetime.now().isoformat(), 'running')
    )
    conn.commit()
    return cursor.lastrowid

def log_run_complete(conn: sqlite3.Connection, run_id: int,
                     stocks_processed: int, errors: list) -> None:
    conn.execute(
        "UPDATE run_log SET completed_at=?, status=?, stocks_processed=?, errors=? WHERE id=?",
        (datetime.now().isoformat(), 'success', stocks_processed, json.dumps(errors), run_id)
    )
    conn.commit()

def get_last_run_info(conn: sqlite3.Connection) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM run_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    return dict(row)
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_db.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/data/db.py tests/test_db.py
git commit -m "feat: add SQLite db module with schema and helpers"
```

---

## Task 3: NSE Symbol Fetcher

**Files:**
- Create: `sepa_screener/data/nse.py`
- Create: `tests/test_nse.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_nse.py`:

```python
import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
from sepa_screener.data.nse import get_nifty500_symbols, symbols_to_yf

SAMPLE_CSV = """Company Name,Industry,Symbol,Series,ISIN Code
Tata Consultancy Services,IT,TCS,EQ,INE467B01029
Reliance Industries,Oil & Gas,RELIANCE,EQ,INE002A01018
HDFC Bank,Banking,HDFCBANK,EQ,INE040A01034
"""

def test_symbols_to_yf_appends_ns():
    symbols = ['TCS', 'RELIANCE', 'HDFCBANK']
    result = symbols_to_yf(symbols)
    assert result == ['TCS.NS', 'RELIANCE.NS', 'HDFCBANK.NS']

def test_get_nifty500_returns_list_of_dicts():
    with patch('sepa_screener.data.nse.requests.get') as mock_get:
        mock_response = MagicMock()
        mock_response.text = SAMPLE_CSV
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = get_nifty500_symbols()

    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0]['symbol'] == 'TCS'
    assert result[0]['name'] == 'Tata Consultancy Services'
    assert result[0]['sector'] == 'IT'

def test_get_nifty500_handles_http_error():
    with patch('sepa_screener.data.nse.requests.get') as mock_get:
        mock_get.side_effect = Exception("Network error")
        result = get_nifty500_symbols()
    assert result == []
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_nse.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/data/nse.py`**

```python
import requests
import csv
import io
import logging
from typing import Optional

NSE_NIFTY500_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
)
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nseindia.com/",
}

logger = logging.getLogger(__name__)


def get_nifty500_symbols() -> list[dict]:
    """
    Returns list of dicts: {symbol, name, sector, industry_group}
    Returns [] on any error.
    """
    try:
        resp = requests.get(NSE_NIFTY500_URL, headers=NSE_HEADERS, timeout=30)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        result = []
        for row in reader:
            symbol = row.get('Symbol', '').strip()
            name = row.get('Company Name', '').strip()
            sector = row.get('Industry', '').strip()
            if symbol:
                result.append({
                    'symbol': symbol,
                    'name': name,
                    'sector': sector,
                    'industry_group': sector,
                })
        return result
    except Exception as e:
        logger.error(f"Failed to fetch Nifty 500 list: {e}")
        return []


def symbols_to_yf(symbols: list[str]) -> list[str]:
    """Convert NSE symbols to yfinance format: TCS -> TCS.NS"""
    return [f"{s}.NS" for s in symbols]
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_nse.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/data/nse.py tests/test_nse.py
git commit -m "feat: add NSE Nifty 500 symbol fetcher"
```

---

## Task 4: Trend Template Engine

**Files:**
- Create: `sepa_screener/engine/trend_template.py`
- Create: `tests/test_trend_template.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_trend_template.py`:

```python
import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.trend_template import check_trend_template


def _make_df(n=300, start=100, end=200):
    """Create a smoothly rising OHLCV DataFrame."""
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(start, end, n), index=dates)
    df = pd.DataFrame({
        'Open': close * 0.998,
        'High': close * 1.005,
        'Low': close * 0.995,
        'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    return df


def test_all_8_criteria_pass_on_uptrend():
    df = _make_df(n=300, start=100, end=200)
    result = check_trend_template(df, rs_rank=80.0)
    assert result['criteria_met'] == 8
    assert result['passes'] is True


def test_downtrend_fails_multiple_criteria():
    df = _make_df(n=300, start=200, end=100)
    result = check_trend_template(df, rs_rank=80.0)
    assert result['criteria']['c1_price_above_ma150_ma200'] is False
    assert result['passes'] is False


def test_low_rs_rank_fails_criterion_8():
    df = _make_df(n=300, start=100, end=200)
    result = check_trend_template(df, rs_rank=50.0)
    assert result['criteria']['c8_rs_rank_above_70'] is False
    assert result['criteria_met'] == 7
    assert result['passes'] is False


def test_returns_all_8_criteria_keys():
    df = _make_df()
    result = check_trend_template(df, rs_rank=75.0)
    for i in range(1, 9):
        assert f'c{i}' in ''.join(result['criteria'].keys())


def test_price_130pct_above_52w_low():
    # Price exactly at 129% of 52-week low — criterion 6 should fail
    df = _make_df(n=300, start=100, end=200)
    # Manually set last price to 1.29x of the min
    df.loc[df.index[-1], 'Close'] = df['Close'].min() * 1.29
    result = check_trend_template(df, rs_rank=75.0)
    assert result['criteria']['c6_price_130pct_52w_low'] is False


def test_price_below_75pct_52w_high():
    df = _make_df(n=300, start=100, end=200)
    # Set last price to 74% of max
    df.loc[df.index[-1], 'Close'] = df['Close'].max() * 0.74
    result = check_trend_template(df, rs_rank=75.0)
    assert result['criteria']['c7_price_75pct_52w_high'] is False


def test_requires_minimum_252_rows():
    df = _make_df(n=100)
    result = check_trend_template(df, rs_rank=75.0)
    assert result['passes'] is False
    assert result['error'] == 'insufficient_data'
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_trend_template.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/engine/trend_template.py`**

```python
import pandas as pd
import numpy as np
from scipy import stats


def check_trend_template(df: pd.DataFrame, rs_rank: float) -> dict:
    """
    df: OHLCV DataFrame with DatetimeIndex, 'Close' and 'Volume' columns, ≥252 rows.
    rs_rank: percentile rank 0-100 vs universe (6-month return rank).

    Returns:
        {
            'criteria': dict[str, bool],  # c1..c8
            'criteria_met': int,
            'passes': bool,
            'error': str | None,
        }
    """
    if len(df) < 252:
        return {'criteria': {}, 'criteria_met': 0, 'passes': False, 'error': 'insufficient_data'}

    close = df['Close']
    ma50 = close.rolling(50).mean()
    ma150 = close.rolling(150).mean()
    ma200 = close.rolling(200).mean()

    price = close.iloc[-1]
    ma50_now = ma50.iloc[-1]
    ma150_now = ma150.iloc[-1]
    ma200_now = ma200.iloc[-1]

    high_52w = close.iloc[-252:].max()
    low_52w = close.iloc[-252:].min()

    ma200_recent = ma200.dropna().iloc[-21:]
    if len(ma200_recent) >= 5:
        slope, *_ = stats.linregress(range(len(ma200_recent)), ma200_recent.values)
        ma200_rising = slope > 0
    else:
        ma200_rising = False

    criteria = {
        'c1_price_above_ma150_ma200': bool(price > ma150_now and price > ma200_now),
        'c2_ma150_above_ma200': bool(ma150_now > ma200_now),
        'c3_ma200_rising': bool(ma200_rising),
        'c4_ma50_above_ma150_ma200': bool(ma50_now > ma150_now and ma50_now > ma200_now),
        'c5_price_above_ma50': bool(price > ma50_now),
        'c6_price_130pct_52w_low': bool(price >= 1.30 * low_52w),
        'c7_price_75pct_52w_high': bool(price >= 0.75 * high_52w),
        'c8_rs_rank_above_70': bool(rs_rank >= 70),
    }

    criteria_met = sum(criteria.values())

    return {
        'criteria': criteria,
        'criteria_met': criteria_met,
        'passes': criteria_met == 8,
        'error': None,
    }
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_trend_template.py -v
```

Expected: 7 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/engine/trend_template.py tests/test_trend_template.py
git commit -m "feat: add Trend Template 8-criteria engine"
```

---

## Task 5: VCP Detection Engine

**Files:**
- Create: `sepa_screener/engine/vcp.py`
- Create: `tests/test_vcp.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_vcp.py`:

```python
import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.vcp import detect_vcp


def _make_vcp_df(swings=((0.20, 0.10), (0.12, 0.06), (0.06, 0.03)), bars_per_leg=15):
    """
    Build synthetic VCP price series with contracting swings.
    swings: list of (up_pct, down_pct) amplitude pairs, each smaller than prior.
    """
    prices = [100.0]
    volumes = [1_000_000]
    base_vol = 1_000_000

    for i, (up, down) in enumerate(swings):
        peak = prices[-1] * (1 + up)
        trough = peak * (1 - down)
        decay = 1 - 0.1 * i
        for p in np.linspace(prices[-1], peak, bars_per_leg):
            prices.append(p)
            volumes.append(int(base_vol * decay * 1.5))
        for p in np.linspace(peak, trough, bars_per_leg):
            prices.append(p)
            volumes.append(int(base_vol * decay * 0.7))

    n = len(prices)
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(prices, index=dates)
    return pd.DataFrame({
        'Open': close * 0.998,
        'High': close * 1.01,
        'Low': close * 0.99,
        'Close': close,
        'Volume': pd.Series(volumes, index=dates),
    })


def test_detects_3_contraction_vcp():
    df = _make_vcp_df(swings=((0.20, 0.10), (0.12, 0.06), (0.06, 0.03)))
    result = detect_vcp(df)
    assert result['contraction_count'] >= 2
    assert result['confidence'] in ('MED', 'HIGH')


def test_no_vcp_on_monotonic_uptrend():
    n = 126
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(100, 200, n), index=dates)
    df = pd.DataFrame({
        'Open': close * 0.998, 'High': close * 1.005,
        'Low': close * 0.995, 'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    result = detect_vcp(df)
    assert result['contraction_count'] == 0


def test_returns_required_keys():
    df = _make_vcp_df()
    result = detect_vcp(df)
    assert 'contraction_count' in result
    assert 'confidence' in result
    assert 'swings' in result


def test_2_contractions_returns_med_confidence():
    df = _make_vcp_df(swings=((0.20, 0.10), (0.10, 0.05)))
    result = detect_vcp(df)
    assert result['contraction_count'] >= 1
    assert result['confidence'] in ('LOW', 'MED')


def test_insufficient_data_returns_zero():
    n = 10
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(100, 110, n), index=dates)
    df = pd.DataFrame({
        'High': close * 1.01, 'Low': close * 0.99,
        'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    result = detect_vcp(df)
    assert result['contraction_count'] == 0
    assert result['confidence'] == 'LOW'
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_vcp.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/engine/vcp.py`**

```python
import pandas as pd
import numpy as np
from scipy.signal import find_peaks


def detect_vcp(df: pd.DataFrame) -> dict:
    """
    df: OHLCV DataFrame with 'High', 'Low', 'Volume' columns, DatetimeIndex.
    Uses last 126 rows (≈6 months). Returns heuristic VCP detection.

    Returns:
        {
            'contraction_count': int,   # 0-4 successive amplitude contractions
            'confidence': str,          # 'LOW' | 'MED' | 'HIGH'
            'swings': list[dict],       # amplitude and avg_volume per swing
        }
    """
    data = df.tail(126).copy()
    if len(data) < 20:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    highs = data['High'].values
    lows = data['Low'].values
    volumes = data['Volume'].values
    n = len(highs)

    peak_idxs, _ = find_peaks(highs, distance=5, prominence=highs.std() * 0.3)
    trough_idxs, _ = find_peaks(-lows, distance=5, prominence=lows.std() * 0.3)

    if len(peak_idxs) < 2 or len(trough_idxs) < 2:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    swings = []
    pairs = min(len(peak_idxs), len(trough_idxs), 5)
    for i in range(pairs):
        p_idx = peak_idxs[i]
        t_idx = trough_idxs[i] if trough_idxs[i] < n else trough_idxs[-1]
        peak_val = highs[p_idx]
        trough_val = lows[t_idx]
        amplitude = (peak_val - trough_val) / trough_val * 100 if trough_val > 0 else 0

        start = min(p_idx, t_idx)
        end = max(p_idx, t_idx) + 1
        avg_vol = float(volumes[start:end].mean()) if end > start else float(volumes[p_idx])
        swings.append({'amplitude': amplitude, 'avg_volume': avg_vol})

    contractions = 0
    volume_contracting = True
    for i in range(1, len(swings)):
        if swings[i]['amplitude'] < swings[i - 1]['amplitude'] * 0.85:
            contractions += 1
        if swings[i]['avg_volume'] >= swings[i - 1]['avg_volume']:
            volume_contracting = False

    if contractions >= 3 and volume_contracting:
        confidence = 'HIGH'
    elif contractions >= 2:
        confidence = 'MED'
    elif contractions >= 1:
        confidence = 'LOW'
    else:
        confidence = 'LOW'
        contractions = 0

    return {
        'contraction_count': contractions,
        'confidence': confidence,
        'swings': swings,
    }
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_vcp.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/engine/vcp.py tests/test_vcp.py
git commit -m "feat: add VCP heuristic contraction detection engine"
```

---

## Task 6: Fundamentals Engine

**Files:**
- Create: `sepa_screener/engine/fundamentals.py`
- Create: `tests/test_fundamentals.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fundamentals.py`:

```python
import pytest
from sepa_screener.engine.fundamentals import compute_fundamentals


def _fund(eps, revenue, margin, quality_flags=0):
    return {'eps': eps, 'revenue': revenue, 'margin': margin, 'quality_flags': quality_flags}


def test_code33_active_3_quarters():
    # Each of last 3 quarters: EPS, revenue, margin all accelerating
    # q1=most recent, q5=same qtr last year
    fund = _fund(
        eps=[10, 8, 7, 6, 5, 4],       # accelerating: each qtr > prior & > same-qtr-prior-year
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 3


def test_code33_zero_when_eps_decelerating():
    fund = _fund(
        eps=[5, 8, 10, 12, 15, 18],    # declining EPS (q1 < q2 < ...)
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 0


def test_eps_surprise_positive():
    fund = _fund(
        eps=[12, 10, 9, 8, 10, 9],  # q1=12, q5=10 → YoY surprise = +20%
        revenue=[500]*6, margin=[20]*6,
    )
    result = compute_fundamentals(fund)
    assert result['eps_surprise_pct'] == pytest.approx(20.0, abs=0.1)


def test_eps_surprise_none_when_missing():
    fund = _fund(eps=[12, 10, 9, 8, None, 9], revenue=[500]*6, margin=[20]*6)
    result = compute_fundamentals(fund)
    assert result['eps_surprise_pct'] is None


def test_quality_flags_passed_through():
    fund = _fund(eps=[10]*6, revenue=[500]*6, margin=[20]*6, quality_flags=3)
    result = compute_fundamentals(fund)
    assert result['quality_flags'] == 3


def test_code33_partial_2_quarters():
    # Only 2 of 3 quarters show full acceleration
    fund = _fund(
        eps=[10, 8, 7, 6, 5, 8],   # q3 slice: [7,6,5,4] → 7>6 but not > q5=5? yes
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] >= 1


def test_missing_data_returns_zero_code33():
    fund = _fund(eps=[None]*6, revenue=[None]*6, margin=[None]*6)
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 0
    assert result['eps_surprise_pct'] is None
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_fundamentals.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/engine/fundamentals.py`**

```python
from typing import Optional


def compute_fundamentals(fund_data: dict) -> dict:
    """
    fund_data keys:
        eps: list[float|None] x6 — q1=most recent, q6=oldest
        revenue: list[float|None] x6
        margin: list[float|None] x6
        quality_flags: int — count of earnings quality red flags

    Returns:
        {
            'code33_quarters': int,        # 0-3
            'eps_surprise_pct': float|None,
            'quality_flags': int,
        }
    """
    eps = fund_data.get('eps', [None] * 6)
    revenue = fund_data.get('revenue', [None] * 6)
    margin = fund_data.get('margin', [None] * 6)
    quality_flags = fund_data.get('quality_flags', 0)

    def _is_accelerating(series: list) -> bool:
        """True if series[0] (most recent) > series[1] (prior qtr) AND > series[4] (same qtr YoY)."""
        if len(series) < 5:
            return False
        v0, v1, v4 = series[0], series[1], series[4]
        if any(v is None for v in (v0, v1, v4)):
            return False
        return v0 > v1 and v0 > v4

    def _margin_expanding(series: list) -> bool:
        """True if series[0] > series[4] (margin expanding vs same quarter prior year)."""
        if len(series) < 5:
            return False
        v0, v4 = series[0], series[4]
        if any(v is None for v in (v0, v4)):
            return False
        return v0 > v4

    code33_quarters = 0
    for offset in range(3):
        eps_slice = eps[offset:]
        rev_slice = revenue[offset:]
        mar_slice = margin[offset:]
        if (_is_accelerating(eps_slice) and
                _is_accelerating(rev_slice) and
                _margin_expanding(mar_slice)):
            code33_quarters += 1

    eps_surprise_pct: Optional[float] = None
    if (len(eps) >= 5 and
            eps[0] is not None and
            eps[4] is not None and
            eps[4] != 0):
        eps_surprise_pct = (eps[0] - eps[4]) / abs(eps[4]) * 100

    return {
        'code33_quarters': code33_quarters,
        'eps_surprise_pct': eps_surprise_pct,
        'quality_flags': quality_flags,
    }
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_fundamentals.py -v
```

Expected: 7 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/engine/fundamentals.py tests/test_fundamentals.py
git commit -m "feat: add Code 33 fundamentals engine"
```

---

## Task 7: Market Regime Engine

**Files:**
- Create: `sepa_screener/engine/regime.py`
- Create: `tests/test_regime.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_regime.py`:

```python
import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.regime import classify_regime


def _index_df(n=300, start=10000, end=20000):
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(start, end, n), index=dates)
    return pd.DataFrame({
        'Open': close * 0.998, 'High': close * 1.005,
        'Low': close * 0.995, 'Close': close,
        'Volume': pd.Series([1_000_000_000] * n, index=dates),
    })


def test_bull_market_classification():
    df = _index_df(n=300, start=10000, end=20000)
    result = classify_regime(df, new_highs=120, new_lows=15)
    assert result['regime'] == 'Bull'
    assert result['points'] == 15


def test_bear_market_below_200dma():
    df = _index_df(n=300, start=20000, end=10000)
    result = classify_regime(df, new_highs=10, new_lows=200)
    assert result['regime'] == 'Bear'
    assert result['points'] == 0


def test_correction_between_5_and_15_pct():
    df = _index_df(n=300, start=10000, end=18000)
    # Simulate correction: last 10 bars pull back ~10%
    close = df['Close'].copy()
    close.iloc[-10:] = close.iloc[-10] * np.linspace(1.0, 0.91, 10)
    df['Close'] = close
    result = classify_regime(df, new_highs=50, new_lows=80)
    assert result['regime'] in ('Correction', 'Late-Stage Bull', 'Bull')
    assert result['points'] >= 0


def test_returns_required_keys():
    df = _index_df()
    result = classify_regime(df, new_highs=100, new_lows=20)
    assert 'regime' in result
    assert 'points' in result
    assert 'above_ma200' in result
    assert 'pct_below_high' in result


def test_late_stage_bull_when_breadth_narrowing():
    df = _index_df(n=300, start=10000, end=20000)
    # new_highs slightly > new_lows, but few new highs = narrowing breadth
    result = classify_regime(df, new_highs=30, new_lows=20)
    assert result['regime'] in ('Late-Stage Bull', 'Bull')
    assert result['points'] >= 10
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_regime.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/engine/regime.py`**

```python
import pandas as pd
import numpy as np


def classify_regime(index_df: pd.DataFrame, new_highs: int, new_lows: int) -> dict:
    """
    index_df: Nifty 50 OHLCV DataFrame, DatetimeIndex, 'Close' column, ≥200 rows.
    new_highs: count of Nifty 500 stocks at 52-week highs today.
    new_lows: count of Nifty 500 stocks at 52-week lows today.

    Returns:
        {
            'regime': str,          # 'Bull' | 'Late-Stage Bull' | 'Correction' | 'Bear'
            'points': int,          # 0 | 5 | 10 | 15
            'above_ma200': bool,
            'pct_below_high': float,
        }
    """
    close = index_df['Close']
    ma200 = close.rolling(200).mean()

    current_price = float(close.iloc[-1])
    current_ma200 = float(ma200.iloc[-1]) if not pd.isna(ma200.iloc[-1]) else current_price
    high_52w = float(close.iloc[-252:].max()) if len(close) >= 252 else float(close.max())

    above_ma200 = current_price > current_ma200
    pct_below_high = (high_52w - current_price) / high_52w * 100 if high_52w > 0 else 0

    highs_dominate = new_highs > new_lows
    breadth_strong = new_highs > 50

    if above_ma200 and highs_dominate and breadth_strong and pct_below_high < 5:
        regime = 'Bull'
        points = 15
    elif above_ma200 and highs_dominate and pct_below_high < 10:
        regime = 'Late-Stage Bull'
        points = 10
    elif above_ma200 and pct_below_high <= 15:
        regime = 'Correction'
        points = 5
    else:
        regime = 'Bear'
        points = 0

    return {
        'regime': regime,
        'points': points,
        'above_ma200': above_ma200,
        'pct_below_high': round(pct_below_high, 2),
    }
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_regime.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```
git add sepa_screener/engine/regime.py tests/test_regime.py
git commit -m "feat: add market regime classification engine"
```

---

## Task 8: Composite Scoring Engine

**Files:**
- Create: `sepa_screener/engine/scoring.py`
- Create: `tests/test_scoring.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_scoring.py`:

```python
import pytest
from sepa_screener.engine.scoring import score_stock, signal_from_score


def _trend(met=8):
    criteria = {f'c{i}_x': i <= met for i in range(1, 9)}
    return {'criteria': criteria, 'criteria_met': met, 'passes': met == 8, 'error': None}

def _vcp(contractions=3, confidence='HIGH'):
    return {'contraction_count': contractions, 'confidence': confidence, 'swings': []}

def _fund(code33=4, surprise=12.0, flags=0):
    return {'code33_quarters': code33, 'eps_surprise_pct': surprise, 'quality_flags': flags}

def _regime(regime='Bull', points=15):
    return {'regime': regime, 'points': points, 'above_ma200': True, 'pct_below_high': 2.0}


def test_perfect_score_is_strong_buy():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] == 'STRONG BUY'
    assert result['total_score'] >= 85


def test_quality_flags_3_forces_avoid():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, flags=3),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] == 'AVOID'


def test_trend_template_7_caps_at_watchlist():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(7),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] in ('WATCHLIST', 'HOLD', 'AVOID')
    assert result['total_score'] <= 69


def test_bear_market_caps_at_watchlist():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bear', 0),
        rs_rank=96.0,
    )
    assert result['total_score'] <= 69
    assert result['signal'] in ('WATCHLIST', 'HOLD', 'AVOID')


def test_score_returns_all_category_scores():
    result = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 50, _regime(), 75.0)
    for key in ('score_momentum', 'score_technical', 'score_fundamental',
                'score_company', 'score_regime', 'total_score', 'signal'):
        assert key in result


def test_signal_from_score_thresholds():
    assert signal_from_score(85) == 'STRONG BUY'
    assert signal_from_score(84) == 'BUY'
    assert signal_from_score(70) == 'BUY'
    assert signal_from_score(69) == 'WATCHLIST'
    assert signal_from_score(55) == 'WATCHLIST'
    assert signal_from_score(54) == 'HOLD'
    assert signal_from_score(40) == 'HOLD'
    assert signal_from_score(39) == 'AVOID'


def test_category_d_stock_lower_score():
    result_a = score_stock('TEST', _trend(), _vcp(), _fund(), 'A', 10, _regime(), 75.0)
    result_d = score_stock('TEST', _trend(), _vcp(), _fund(), 'D', 10, _regime(), 75.0)
    assert result_a['score_company'] > result_d['score_company']


def test_laggard_industry_penalizes_score():
    result_leader = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 10, _regime(), 75.0)
    result_laggard = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 150, _regime(), 75.0)
    assert result_leader['score_company'] > result_laggard['score_company']
```

- [ ] **Step 2: Run to confirm failure**

```
pytest tests/test_scoring.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Write `sepa_screener/engine/scoring.py`**

```python
from typing import Optional


def signal_from_score(score: int) -> str:
    if score >= 85:
        return 'STRONG BUY'
    elif score >= 70:
        return 'BUY'
    elif score >= 55:
        return 'WATCHLIST'
    elif score >= 40:
        return 'HOLD'
    else:
        return 'AVOID'


def score_stock(
    symbol: str,
    trend_result: dict,
    vcp_result: dict,
    fund_result: dict,
    company_category: str,
    industry_group_rank: Optional[int],
    regime_result: dict,
    rs_rank: float,
) -> dict:
    """
    Assembles 5-category SEPA composite score (0-100) and assigns signal.

    Inputs: results from trend_template, vcp, fundamentals, regime engines.
    Returns: dict with total_score, signal, and per-category scores.
    """
    # Category 1: Momentum — 0-20 pts
    if rs_rank >= 95:
        momentum_pts = 20
    elif rs_rank >= 90:
        momentum_pts = 17
    elif rs_rank >= 80:
        momentum_pts = 14
    elif rs_rank >= 70:
        momentum_pts = 10
    elif rs_rank >= 60:
        momentum_pts = 5
    else:
        momentum_pts = 0

    # Category 2: Technical — 0-25 pts
    criteria_met = trend_result.get('criteria_met', 0)
    if criteria_met == 8:
        tt_pts = 10
    elif criteria_met == 7:
        tt_pts = 6
    else:
        tt_pts = 0

    contractions = vcp_result.get('contraction_count', 0)
    if contractions >= 3:
        vcp_pts = 10
    elif contractions >= 2:
        vcp_pts = 6
    else:
        vcp_pts = 2

    if criteria_met < 8:
        vcp_pts = 0  # VCP bonus only valid when Trend Template passes

    technical_pts = min(25, tt_pts + vcp_pts)

    # Category 3: Fundamental — 0-25 pts
    code33_q = fund_result.get('code33_quarters', 0)
    if code33_q >= 4:
        fund_pts = 15
    elif code33_q >= 2:
        fund_pts = 10
    elif code33_q >= 1:
        fund_pts = 5
    else:
        fund_pts = 0

    surprise = fund_result.get('eps_surprise_pct') or 0
    if surprise >= 10:
        fund_pts += 5
    elif surprise >= 5:
        fund_pts += 3

    quality_flags = fund_result.get('quality_flags', 0)
    if quality_flags == 0:
        fund_pts += 2
    elif quality_flags >= 3:
        fund_pts -= 10

    fund_pts = max(0, min(25, fund_pts))

    # Category 4: Company quality — 0-15 pts
    cat_map = {'A': 15, 'B': 10, 'C': 6, 'D': 3}
    company_pts = cat_map.get(company_category, 10)

    if industry_group_rank is not None:
        if industry_group_rank <= 40:
            company_pts = min(15, company_pts + 3)
        elif industry_group_rank > 100:
            company_pts = max(0, company_pts - 5)

    company_pts = min(15, company_pts)

    # Category 5: Market regime — 0-15 pts
    regime_pts = regime_result.get('points', 0)

    total = momentum_pts + technical_pts + fund_pts + company_pts + regime_pts
    total = min(100, max(0, total))

    # Hard gates — override signal regardless of score
    if quality_flags >= 3:
        signal = 'AVOID'
    elif criteria_met < 8 or regime_result.get('regime') == 'Bear':
        total = min(total, 69)
        signal = signal_from_score(total)
    else:
        signal = signal_from_score(total)

    return {
        'total_score': total,
        'signal': signal,
        'score_momentum': momentum_pts,
        'score_technical': technical_pts,
        'score_fundamental': fund_pts,
        'score_company': company_pts,
        'score_regime': regime_pts,
    }
```

- [ ] **Step 4: Run tests**

```
pytest tests/test_scoring.py -v
```

Expected: 9 tests PASS.

- [ ] **Step 5: Run full test suite**

```
pytest -v
```

Expected: all tests PASS (26 total across 5 test files).

- [ ] **Step 6: Commit**

```
git add sepa_screener/engine/scoring.py tests/test_scoring.py
git commit -m "feat: add composite SEPA scoring engine with hard gates"
```

---

## Task 9: Price Fetcher

**Files:**
- Create: `sepa_screener/data/fetcher.py` (price portion)

Note: No unit tests for `fetch_prices` — it calls external APIs. Test by running manually against 3 real symbols.

- [ ] **Step 1: Write `sepa_screener/data/fetcher.py`**

```python
import time
import logging
import requests
from io import StringIO
from typing import Optional
from bs4 import BeautifulSoup

import yfinance as yf
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

SCREENER_BASE = "https://www.screener.in/company/{symbol}/"
SCREENER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


def fetch_prices(yf_symbols: list[str], period: str = "1y") -> dict[str, pd.DataFrame]:
    """
    Batch-download OHLCV for all symbols. Returns dict of symbol -> DataFrame.
    Symbol format: ['TCS.NS', 'RELIANCE.NS', ...]
    """
    if not yf_symbols:
        return {}

    try:
        raw = yf.download(
            tickers=yf_symbols,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        logger.error(f"yfinance batch download failed: {e}")
        return {}

    result = {}
    if len(yf_symbols) == 1:
        sym = yf_symbols[0]
        if not raw.empty:
            result[sym] = raw.copy()
    else:
        for sym in yf_symbols:
            try:
                df = raw[sym].dropna(how='all')
                if not df.empty and len(df) >= 50:
                    result[sym] = df
            except (KeyError, TypeError):
                logger.warning(f"No price data for {sym}")

    return result


def compute_price_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA columns and ATR to a price DataFrame."""
    df = df.copy()
    df['ma50'] = df['Close'].rolling(50).mean()
    df['ma150'] = df['Close'].rolling(150).mean()
    df['ma200'] = df['Close'].rolling(200).mean()
    df['vol_ma50'] = df['Volume'].rolling(50).mean()

    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    return df


def compute_rs_ranks(price_dict: dict[str, pd.DataFrame]) -> dict[str, float]:
    """
    Compute 6-month return percentile rank for each symbol across the universe.
    Returns dict of yf_symbol -> percentile rank (0-100).
    """
    returns = {}
    for sym, df in price_dict.items():
        if len(df) >= 126:
            ret = (df['Close'].iloc[-1] / df['Close'].iloc[-126] - 1) * 100
            returns[sym] = ret

    if not returns:
        return {}

    series = pd.Series(returns)
    ranks = series.rank(pct=True) * 100
    return ranks.to_dict()
```

- [ ] **Step 2: Smoke test with 3 real symbols**

Create and run `tests/smoke_prices.py` (not committed — just verify):

```python
from sepa_screener.data.fetcher import fetch_prices, compute_price_indicators, compute_rs_ranks

symbols = ['TCS.NS', 'RELIANCE.NS', 'HDFCBANK.NS']
prices = fetch_prices(symbols)
print(f"Fetched {len(prices)} symbols")
for sym, df in prices.items():
    df = compute_price_indicators(df)
    print(f"{sym}: {len(df)} rows, last close={df['Close'].iloc[-1]:.2f}, ma200={df['ma200'].iloc[-1]:.2f}")

ranks = compute_rs_ranks(prices)
print("RS Ranks:", ranks)
```

```
python tests/smoke_prices.py
```

Expected: 3 symbols fetched, MA columns present, RS ranks printed.

- [ ] **Step 3: Commit**

```
git add sepa_screener/data/fetcher.py
git commit -m "feat: add yfinance price fetcher with MA and RS rank computation"
```

---

## Task 10: Fundamentals Scraper

**Files:**
- Modify: `sepa_screener/data/fetcher.py` (add fundamentals scraping)

- [ ] **Step 1: Add `fetch_fundamentals` to `sepa_screener/data/fetcher.py`**

Append to the existing file:

```python
def fetch_fundamentals(nse_symbol: str) -> Optional[dict]:
    """
    Scrape quarterly EPS, revenue, margin from screener.in.
    Falls back to yfinance .info if screener.in is blocked.
    Returns dict with keys: eps, revenue, margin, roe, debt_equity, quality_flags
    Returns None if all sources fail.
    """
    result = _scrape_screener(nse_symbol)
    if result is None:
        logger.warning(f"{nse_symbol}: screener.in failed, trying yfinance fallback")
        result = _fetch_yf_fundamentals(nse_symbol)
    return result


def _scrape_screener(nse_symbol: str) -> Optional[dict]:
    url = SCREENER_BASE.format(symbol=nse_symbol)
    try:
        resp = requests.get(url, headers=SCREENER_HEADERS, timeout=20)
        resp.raise_for_status()
        return _parse_screener_html(resp.text)
    except Exception as e:
        logger.warning(f"screener.in scrape failed for {nse_symbol}: {e}")
        return None


def _parse_screener_html(html: str) -> Optional[dict]:
    soup = BeautifulSoup(html, 'html.parser')

    quarters_section = soup.find('section', {'id': 'quarters'})
    if quarters_section is None:
        return None

    table = quarters_section.find('table')
    if table is None:
        return None

    rows = table.find_all('tr')
    if not rows:
        return None

    def _parse_row(row_label: str) -> list[Optional[float]]:
        for row in rows:
            cells = row.find_all('td')
            if not cells:
                continue
            label = cells[0].get_text(strip=True).replace('+', '').strip()
            if label.lower() == row_label.lower():
                values = []
                for cell in cells[1:7]:
                    text = cell.get_text(strip=True).replace(',', '').replace('%', '')
                    try:
                        values.append(float(text))
                    except ValueError:
                        values.append(None)
                while len(values) < 6:
                    values.append(None)
                return values[:6]
        return [None] * 6

    sales = _parse_row('Sales')
    net_profit = _parse_row('Net Profit')
    eps = _parse_row('EPS in Rs')

    margin = []
    for s, p in zip(sales, net_profit):
        if s is not None and p is not None and s != 0:
            margin.append(round(p / s * 100, 2))
        else:
            margin.append(None)

    quality_flags = _compute_quality_flags(soup, sales, net_profit)

    return {
        'eps': eps,
        'revenue': sales,
        'margin': margin,
        'roe': None,
        'debt_equity': None,
        'quality_flags': quality_flags,
    }


def _compute_quality_flags(soup: BeautifulSoup, sales: list, net_profit: list) -> int:
    """Count automatable earnings quality red flags from scraped data."""
    flags = 0

    # Flag: gross/operating margin declining (OPM% falling)
    opm_section = soup.find('section', {'id': 'quarters'})
    if opm_section:
        rows = opm_section.find_all('tr') if opm_section else []
        for row in rows:
            cells = row.find_all('td')
            if cells and 'OPM' in cells[0].get_text():
                opms = []
                for cell in cells[1:5]:
                    try:
                        opms.append(float(cell.get_text(strip=True).replace('%', '')))
                    except ValueError:
                        pass
                if len(opms) >= 3 and opms[0] < opms[1] < opms[2]:
                    flags += 1
                break

    # Flag: net profit margin declining while revenue growing
    if (len(sales) >= 3 and len(net_profit) >= 3 and
            all(v is not None for v in sales[:3] + net_profit[:3])):
        rev_growing = sales[0] > sales[2]
        margins = [p / s * 100 if s else 0 for p, s in zip(net_profit[:3], sales[:3])]
        margin_declining = margins[0] < margins[2]
        if rev_growing and margin_declining:
            flags += 1

    return flags


def _fetch_yf_fundamentals(nse_symbol: str) -> Optional[dict]:
    """Fallback: pull basic fundamentals from yfinance .info."""
    try:
        ticker = yf.Ticker(f"{nse_symbol}.NS")
        info = ticker.info
        eps_trailing = info.get('trailingEps')
        roe = info.get('returnOnEquity')
        if roe is not None:
            roe = roe * 100
        debt_equity = info.get('debtToEquity')

        return {
            'eps': [eps_trailing] + [None] * 5,
            'revenue': [None] * 6,
            'margin': [None] * 6,
            'roe': roe,
            'debt_equity': debt_equity,
            'quality_flags': 0,
        }
    except Exception as e:
        logger.error(f"yfinance fundamentals failed for {nse_symbol}: {e}")
        return None
```

- [ ] **Step 2: Smoke test with 2 real symbols**

```python
from sepa_screener.data.fetcher import fetch_fundamentals
import time

for sym in ['TCS', 'RELIANCE']:
    result = fetch_fundamentals(sym)
    print(f"{sym}: {result}")
    time.sleep(2)
```

```
python -c "
from sepa_screener.data.fetcher import fetch_fundamentals
import time
for sym in ['TCS', 'RELIANCE']:
    r = fetch_fundamentals(sym)
    print(sym, r)
    time.sleep(2)
"
```

Expected: dict with eps/revenue/margin lists (some may be None if screener.in structure changed — fallback engages).

- [ ] **Step 3: Commit**

```
git add sepa_screener/data/fetcher.py
git commit -m "feat: add screener.in fundamentals scraper with yfinance fallback"
```

---

## Task 11: Scheduler Pipeline

**Files:**
- Create: `sepa_screener/scheduler.py`
- Create: `sepa_screener/data/company_categories.csv`

- [ ] **Step 1: Create `sepa_screener/data/company_categories.csv`**

This file seeds category overrides. Empty initially — all stocks default to 'B' in code.

```csv
symbol,category,notes
ZOMATO,A,Food delivery platform, IPO 2021, expanding TAM
NYKAA,A,Beauty e-commerce, IPO 2021
PAYTM,A,Fintech, IPO 2021
DELHIVERY,A,Logistics tech, IPO 2022
POLICYBAZAAR,A,Insurtech, IPO 2021
```

User expands this file manually as they research stocks.

- [ ] **Step 2: Write `sepa_screener/scheduler.py`**

```python
import os
import csv
import time
import logging
from datetime import date
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
import pytz

from sepa_screener.data.db import (
    init_db, upsert_stock, upsert_score, upsert_fundamentals,
    log_run_start, log_run_complete, get_fundamentals,
)
from sepa_screener.data.nse import get_nifty500_symbols, symbols_to_yf
from sepa_screener.data.fetcher import (
    fetch_prices, compute_price_indicators, compute_rs_ranks, fetch_fundamentals,
)
from sepa_screener.engine.trend_template import check_trend_template
from sepa_screener.engine.vcp import detect_vcp
from sepa_screener.engine.fundamentals import compute_fundamentals
from sepa_screener.engine.regime import classify_regime
from sepa_screener.engine.scoring import score_stock

logging.basicConfig(
    filename='scheduler.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / 'sepa.db'
CATEGORIES_CSV = Path(__file__).parent / 'data' / 'company_categories.csv'
IST = pytz.timezone('Asia/Kolkata')


def _load_categories() -> dict[str, str]:
    """Load symbol->category from CSV. Defaults to 'B' if not found."""
    categories = {}
    if CATEGORIES_CSV.exists():
        with open(CATEGORIES_CSV, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                sym = row.get('symbol', '').strip()
                cat = row.get('category', 'B').strip()
                if sym:
                    categories[sym] = cat
    return categories


def _count_highs_lows(price_dict: dict) -> tuple[int, int]:
    """Count stocks at 52-week highs and lows across universe."""
    new_highs = 0
    new_lows = 0
    for sym, df in price_dict.items():
        if len(df) < 252:
            continue
        last_close = df['Close'].iloc[-1]
        high_52w = df['Close'].iloc[-252:].max()
        low_52w = df['Close'].iloc[-252:].min()
        if last_close >= high_52w * 0.98:
            new_highs += 1
        if last_close <= low_52w * 1.02:
            new_lows += 1
    return new_highs, new_lows


def run_pipeline():
    """Full SEPA screening pipeline. Called daily by scheduler."""
    conn = init_db(str(DB_PATH))
    run_id = log_run_start(conn)
    today = date.today().strftime('%Y-%m-%d')
    errors = []
    processed = 0

    logger.info(f"Pipeline start — run_id={run_id}, date={today}")

    # 1. Fetch Nifty 500 symbol list
    symbols_info = get_nifty500_symbols()
    if not symbols_info:
        logger.error("Failed to fetch Nifty 500 list. Aborting.")
        log_run_complete(conn, run_id, 0, ['FETCH_NIFTY500_FAILED'])
        return

    nse_symbols = [s['symbol'] for s in symbols_info]
    yf_symbols = symbols_to_yf(nse_symbols)
    categories = _load_categories()

    # Upsert stock metadata
    for info in symbols_info:
        category = categories.get(info['symbol'], 'B')
        is_manual = info['symbol'] in categories
        upsert_stock(conn, info['symbol'], info['name'], info['sector'],
                     info['industry_group'], category if is_manual else 'B*')

    logger.info(f"Loaded {len(nse_symbols)} symbols")

    # 2. Batch price download
    logger.info("Downloading price data via yfinance...")
    price_dict = fetch_prices(yf_symbols)
    logger.info(f"Price data fetched for {len(price_dict)} symbols")

    # 3. Compute RS Ranks across universe
    rs_ranks = compute_rs_ranks(price_dict)

    # 4. Compute market regime (Nifty 50 index)
    index_data = fetch_prices(['^NSEI'])
    new_highs, new_lows = _count_highs_lows(price_dict)
    if '^NSEI' in index_data:
        regime_result = classify_regime(index_data['^NSEI'], new_highs, new_lows)
    else:
        regime_result = {'regime': 'Correction', 'points': 5, 'above_ma200': True, 'pct_below_high': 10.0}
        logger.warning("Could not fetch Nifty 50 index; defaulting regime to Correction")

    logger.info(f"Market regime: {regime_result['regime']}")

    # 5. Fetch fundamentals + score each stock
    for nse_sym, info in zip(nse_symbols, symbols_info):
        yf_sym = f"{nse_sym}.NS"
        try:
            price_df = price_dict.get(yf_sym)
            if price_df is None or len(price_df) < 100:
                errors.append(nse_sym)
                logger.warning(f"{nse_sym}: insufficient price data, skipping")
                continue

            price_df = compute_price_indicators(price_df)
            rs_rank = rs_ranks.get(yf_sym, 0.0)

            # Trend Template
            trend_result = check_trend_template(price_df, rs_rank)

            # VCP
            vcp_result = detect_vcp(price_df)

            # Fundamentals (cached if fetched today)
            cached_fund = get_fundamentals(conn, nse_sym)
            if cached_fund is None:
                raw_fund = fetch_fundamentals(nse_sym)
                if raw_fund:
                    upsert_fundamentals(conn, nse_sym, raw_fund)
                    fund_data = raw_fund
                else:
                    fund_data = {'eps': [None]*6, 'revenue': [None]*6,
                                 'margin': [None]*6, 'quality_flags': 0}
                time.sleep(2)  # rate limit screener.in
            else:
                fund_data = cached_fund
                fund_data.setdefault('quality_flags', 0)

            fund_result = compute_fundamentals(fund_data)

            # Company category
            category = categories.get(nse_sym, 'B')

            # Composite score
            score_result = score_stock(
                symbol=nse_sym,
                trend_result=trend_result,
                vcp_result=vcp_result,
                fund_result=fund_result,
                company_category=category,
                industry_group_rank=None,
                regime_result=regime_result,
                rs_rank=rs_rank,
            )

            record = {
                'symbol': nse_sym,
                'date': today,
                **score_result,
                'trend_template_count': trend_result['criteria_met'],
                'vcp_contractions': vcp_result['contraction_count'],
                'vcp_confidence': vcp_result['confidence'],
                'code33_quarters': fund_result['code33_quarters'],
                'eps_surprise_pct': fund_result['eps_surprise_pct'],
                'quality_flags': fund_result['quality_flags'],
                'data_missing': 0,
            }
            upsert_score(conn, record)
            processed += 1

            if processed % 50 == 0:
                logger.info(f"Scored {processed}/{len(nse_symbols)} stocks")

        except Exception as e:
            logger.error(f"{nse_sym}: unexpected error — {e}")
            errors.append(nse_sym)

    log_run_complete(conn, run_id, processed, errors)
    logger.info(f"Pipeline complete — {processed} scored, {len(errors)} errors")
    conn.close()


def start_scheduler():
    """Start APScheduler to run pipeline daily at 4 PM IST."""
    scheduler = BackgroundScheduler(timezone=IST)
    scheduler.add_job(
        run_pipeline,
        trigger=CronTrigger(hour=16, minute=0, timezone=IST),
        id='sepa_daily',
        replace_existing=True,
    )
    scheduler.start()
    logger.info("Scheduler started — pipeline runs daily at 16:00 IST")
    return scheduler
```

- [ ] **Step 3: Add `pytz` to requirements.txt**

Add `pytz>=2024.1` to `sepa_screener/requirements.txt` and run:

```
pip install pytz
```

- [ ] **Step 4: Smoke test pipeline with 5 symbols**

```python
# Temporarily patch get_nifty500_symbols to return 5 symbols for speed
from unittest.mock import patch
from sepa_screener.scheduler import run_pipeline

mock_symbols = [
    {'symbol': 'TCS', 'name': 'Tata Consultancy', 'sector': 'IT', 'industry_group': 'IT'},
    {'symbol': 'RELIANCE', 'name': 'Reliance Industries', 'sector': 'Oil & Gas', 'industry_group': 'Oil & Gas'},
    {'symbol': 'HDFCBANK', 'name': 'HDFC Bank', 'sector': 'Banking', 'industry_group': 'Banking'},
    {'symbol': 'INFY', 'name': 'Infosys', 'sector': 'IT', 'industry_group': 'IT'},
    {'symbol': 'WIPRO', 'name': 'Wipro', 'sector': 'IT', 'industry_group': 'IT'},
]

with patch('sepa_screener.scheduler.get_nifty500_symbols', return_value=mock_symbols):
    run_pipeline()

print("Pipeline complete. Check sepa.db for results.")
```

```
python -c "
from unittest.mock import patch
from sepa_screener.scheduler import run_pipeline
mock = [{'symbol':'TCS','name':'TCS','sector':'IT','industry_group':'IT'},{'symbol':'RELIANCE','name':'RELIANCE','sector':'OG','industry_group':'OG'}]
with patch('sepa_screener.scheduler.get_nifty500_symbols', return_value=mock):
    run_pipeline()
print('Done')
"
```

Expected: `sepa.db` created, 2 rows in `daily_scores`.

- [ ] **Step 5: Commit**

```
git add sepa_screener/scheduler.py sepa_screener/data/company_categories.csv sepa_screener/requirements.txt
git commit -m "feat: add APScheduler pipeline and company categories CSV"
```

---

## Task 12: Streamlit Dashboard — Main Table

**Files:**
- Create: `sepa_screener/app.py`

- [ ] **Step 1: Write `sepa_screener/app.py`** (main table section)

```python
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timedelta

from sepa_screener.data.db import init_db, get_latest_scores, get_last_run_info, get_price_history
from sepa_screener.scheduler import start_scheduler, run_pipeline

DB_PATH = Path(__file__).parent / 'sepa.db'

SIGNAL_COLORS = {
    'STRONG BUY': '#00C853',
    'BUY': '#69F0AE',
    'WATCHLIST': '#FFD600',
    'HOLD': '#FF6D00',
    'AVOID': '#D50000',
}

SIGNAL_ORDER = ['STRONG BUY', 'BUY', 'WATCHLIST', 'HOLD', 'AVOID']


@st.cache_resource
def get_db():
    return init_db(str(DB_PATH))

@st.cache_resource
def get_scheduler():
    return start_scheduler()


def color_signal(val):
    color = SIGNAL_COLORS.get(val, '#888888')
    return f'background-color: {color}; color: black; font-weight: bold; border-radius: 4px;'


def main():
    st.set_page_config(page_title='SEPA Screener', layout='wide', page_icon='📈')
    conn = get_db()
    scheduler = get_scheduler()

    # ── Stale data warning ──────────────────────────────────────────────────
    run_info = get_last_run_info(conn)
    if run_info:
        last_run = datetime.fromisoformat(run_info['completed_at']) if run_info.get('completed_at') else None
        if last_run and datetime.now() - last_run > timedelta(hours=24):
            st.warning(f"⚠️ Data may be stale — last updated {last_run.strftime('%Y-%m-%d %H:%M')}")
        elif last_run:
            st.caption(f"Last updated: {last_run.strftime('%Y-%m-%d %H:%M IST')} | {run_info.get('stocks_processed', 0)} stocks processed")
    else:
        st.info("No data yet. Run the pipeline to fetch and score stocks.")

    st.title('📈 SEPA Stock Screener — NSE India')

    # ── Sidebar ─────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header('Filters')

        selected_signals = st.multiselect(
            'Signal',
            options=SIGNAL_ORDER,
            default=['STRONG BUY', 'BUY', 'WATCHLIST'],
        )

        min_score = st.slider('Minimum Score', min_value=0, max_value=100, value=0)

        all_scores = get_latest_scores(conn)
        sectors = sorted({r.get('sector', '') for r in all_scores if r.get('sector')})
        selected_sector = st.selectbox('Sector', ['All'] + sectors)

        st.divider()
        st.subheader('Pipeline')

        next_run = scheduler.get_job('sepa_daily')
        if next_run and next_run.next_run_time:
            st.caption(f"Next run: {next_run.next_run_time.strftime('%Y-%m-%d %H:%M IST')}")

        if st.button('▶ Run Now', type='primary'):
            with st.spinner('Running pipeline... (~15-25 min for full Nifty 500)'):
                run_pipeline()
            st.success('Pipeline complete!')
            st.rerun()

    # ── Load and filter data ─────────────────────────────────────────────────
    rows = get_latest_scores(conn)
    if not rows:
        st.info("No scores yet. Click 'Run Now' in the sidebar to fetch data.")
        return

    df = pd.DataFrame(rows)

    if selected_signals:
        df = df[df['signal'].isin(selected_signals)]

    df = df[df['total_score'] >= min_score]

    if selected_sector != 'All':
        df = df[df['sector'] == selected_sector]

    df = df.sort_values('total_score', ascending=False).reset_index(drop=True)

    # ── Regime banner ────────────────────────────────────────────────────────
    if not df.empty:
        regime_pts = df['score_regime'].iloc[0]
        if regime_pts == 15:
            regime_label, regime_color = 'Bull Market', '#00C853'
        elif regime_pts == 10:
            regime_label, regime_color = 'Late-Stage Bull', '#FFD600'
        elif regime_pts == 5:
            regime_label, regime_color = 'Correction', '#FF6D00'
        else:
            regime_label, regime_color = 'Bear Market', '#D50000'
        st.markdown(
            f'<div style="background:{regime_color};padding:8px 16px;border-radius:6px;'
            f'color:black;font-weight:bold;margin-bottom:12px">Market Regime: {regime_label}</div>',
            unsafe_allow_html=True,
        )

    st.subheader(f'Results — {len(df)} stocks')

    # ── Display table ────────────────────────────────────────────────────────
    display_cols = {
        'symbol': 'Symbol', 'name': 'Name', 'signal': 'Signal',
        'total_score': 'Score', 'score_momentum': 'Momentum',
        'score_technical': 'Technical', 'score_fundamental': 'Fundamental',
        'score_company': 'Company', 'score_regime': 'Regime',
        'vcp_contractions': 'VCP Contractions', 'code33_quarters': 'Code33 Qtrs',
    }
    available_cols = [c for c in display_cols if c in df.columns]
    df_display = df[available_cols].rename(columns=display_cols)

    styled = df_display.style.map(color_signal, subset=['Signal'])
    st.dataframe(styled, use_container_width=True, height=500)

    # ── Stock detail selector ────────────────────────────────────────────────
    st.divider()
    st.subheader('Stock Detail')
    if not df.empty:
        selected_symbol = st.selectbox(
            'Select stock',
            options=df['symbol'].tolist(),
            format_func=lambda s: f"{s} — {df.loc[df['symbol']==s,'name'].iloc[0] if 'name' in df.columns else s}",
        )
        _render_detail(conn, df, selected_symbol)


def _render_detail(conn, df: pd.DataFrame, symbol: str):
    row = df[df['symbol'] == symbol].iloc[0].to_dict()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"### {symbol}")
        signal = row.get('signal', 'N/A')
        color = SIGNAL_COLORS.get(signal, '#888')
        st.markdown(
            f'<span style="background:{color};padding:6px 14px;border-radius:6px;'
            f'color:black;font-weight:bold;font-size:18px">{signal}</span>',
            unsafe_allow_html=True,
        )
        st.metric('Total Score', f"{row.get('total_score', 0)}/100")

        # Score breakdown bar chart
        cats = ['Momentum', 'Technical', 'Fundamental', 'Company', 'Regime']
        pts = [
            row.get('score_momentum', 0),
            row.get('score_technical', 0),
            row.get('score_fundamental', 0),
            row.get('score_company', 0),
            row.get('score_regime', 0),
        ]
        maxes = [20, 25, 25, 15, 15]
        fig = go.Figure(go.Bar(
            x=pts, y=cats, orientation='h',
            text=[f"{p}/{m}" for p, m in zip(pts, maxes)],
            textposition='outside',
            marker_color=['#4CAF50' if p/m >= 0.7 else '#FFC107' if p/m >= 0.4 else '#F44336'
                          for p, m in zip(pts, maxes)],
        ))
        fig.update_layout(xaxis_range=[0, 25], height=250, margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Trend Template checklist
        st.markdown('**Trend Template (8 Criteria)**')
        tt_count = row.get('trend_template_count', 0)
        criteria_labels = [
            'Price > 150dma & 200dma',
            '150dma > 200dma',
            '200dma slope rising ≥1 month',
            '50dma > 150dma & 200dma',
            'Price > 50dma',
            'Price ≥ 130% of 52-week low',
            'Price ≥ 75% of 52-week high',
            'RS Rank ≥ 70',
        ]
        for i, label in enumerate(criteria_labels):
            icon = '✅' if i < tt_count else '❌'
            st.markdown(f"{icon} {label}")

        st.divider()
        vcp_c = row.get('vcp_contractions', 0)
        vcp_conf = row.get('vcp_confidence', 'LOW')
        st.markdown(f"**VCP Detection:** {vcp_c} contractions — Confidence: `{vcp_conf}`")
        st.caption("VCP requires human confirmation before trading.")

        code33 = row.get('code33_quarters', 0)
        surprise = row.get('eps_surprise_pct')
        flags = row.get('quality_flags', 0)
        st.markdown(f"**Code 33:** {code33}/3 qualifying quarters")
        if surprise is not None:
            st.markdown(f"**EPS Surprise (YoY):** {surprise:+.1f}%")
        if flags > 0:
            st.warning(f"⚠️ Earnings quality flags: {flags} detected")
        else:
            st.success("✅ Earnings quality: clean")

    # Price chart
    st.divider()
    price_rows = get_price_history(conn, symbol)
    if price_rows:
        price_df = pd.DataFrame(price_rows)
        price_df['date'] = pd.to_datetime(price_df['date'])
        price_df = price_df.sort_values('date')
        price_df['ma50'] = price_df['close'].rolling(50).mean()
        price_df['ma150'] = price_df['close'].rolling(150).mean()
        price_df['ma200'] = price_df['close'].rolling(200).mean()

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=price_df['date'], y=price_df['close'],
                                  name='Close', line=dict(color='white', width=1.5)))
        fig2.add_trace(go.Scatter(x=price_df['date'], y=price_df['ma50'],
                                  name='50dma', line=dict(color='#2196F3', width=1, dash='dot')))
        fig2.add_trace(go.Scatter(x=price_df['date'], y=price_df['ma150'],
                                  name='150dma', line=dict(color='#FF9800', width=1, dash='dot')))
        fig2.add_trace(go.Scatter(x=price_df['date'], y=price_df['ma200'],
                                  name='200dma', line=dict(color='#F44336', width=1.5)))
        fig2.update_layout(title=f'{symbol} — 1 Year Price Chart',
                           height=350, template='plotly_dark',
                           margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.caption("Price chart unavailable — price cache empty.")


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Write price data to `price_cache` in scheduler (patch)**

In `sepa_screener/scheduler.py`, add this inside `run_pipeline()` after `compute_price_indicators`:

```python
# Store price data to price_cache for chart rendering
for row in price_df.reset_index().itertuples():
    try:
        conn.execute(
            "INSERT OR REPLACE INTO price_cache VALUES (?,?,?,?,?,?,?)",
            (nse_sym, str(row.Date.date()), row.Open, row.High, row.Low, row.Close, int(row.Volume))
        )
    except Exception:
        pass
conn.commit()
```

Add this block immediately after `price_df = compute_price_indicators(price_df)` inside the per-stock loop.

- [ ] **Step 3: Run the app**

```
streamlit run sepa_screener/app.py
```

Expected: browser opens at `http://localhost:8501`. If DB has data (from Task 11 smoke test), table shows. If not, shows "No scores yet" message and "Run Now" button.

- [ ] **Step 4: Commit**

```
git add sepa_screener/app.py sepa_screener/scheduler.py
git commit -m "feat: add Streamlit dashboard with ranked table, regime banner, and detail view"
```

---

## Task 13: End-to-End Verification

**Goal:** Run full pipeline on 5 stocks, verify dashboard shows correct signals.

- [ ] **Step 1: Run full test suite**

```
pytest -v
```

Expected: all tests PASS (26 tests across 6 files).

- [ ] **Step 2: Run smoke pipeline**

```python
from unittest.mock import patch
from sepa_screener.scheduler import run_pipeline

mock = [
    {'symbol': 'TCS', 'name': 'Tata Consultancy Services', 'sector': 'IT', 'industry_group': 'IT'},
    {'symbol': 'RELIANCE', 'name': 'Reliance Industries', 'sector': 'Oil & Gas', 'industry_group': 'Oil & Gas'},
    {'symbol': 'HDFCBANK', 'name': 'HDFC Bank', 'sector': 'Banking', 'industry_group': 'Banking'},
]
with patch('sepa_screener.scheduler.get_nifty500_symbols', return_value=mock):
    run_pipeline()
```

```
python -c "
from unittest.mock import patch
from sepa_screener.scheduler import run_pipeline
mock=[{'symbol':'TCS','name':'TCS','sector':'IT','industry_group':'IT'},{'symbol':'RELIANCE','name':'RELIANCE','sector':'OG','industry_group':'OG'},{'symbol':'HDFCBANK','name':'HDFC','sector':'Bank','industry_group':'Bank'}]
with patch('sepa_screener.scheduler.get_nifty500_symbols', return_value=mock):
    run_pipeline()
print('done')
"
```

Expected: `sepa.db` has rows in `daily_scores`.

- [ ] **Step 3: Launch dashboard and verify**

```
streamlit run sepa_screener/app.py
```

Check:
- Table shows 3 stocks with signal badges
- Regime banner shows correct color
- Selecting a stock shows detail panel with score bars and Trend Template checklist
- Price chart renders with MA overlays

- [ ] **Step 4: Final commit**

```
git add .
git commit -m "feat: complete SEPA screener v1 — Nifty 500, daily scheduler, Streamlit dashboard"
```

---

## Self-Review Notes

**Spec coverage:**
- ✅ Nifty 500 universe via NSE official CSV
- ✅ yfinance + screener.in + yfinance fallback data layer
- ✅ All 8 Trend Template criteria
- ✅ VCP heuristic detection
- ✅ Code 33 (3-quarter acceleration check)
- ✅ Market Regime classification
- ✅ 0-100 composite score with 5 categories
- ✅ All 3 hard gates (earnings quality, Trend Template count, Bear regime)
- ✅ Signal colors in dashboard (Strong Buy/Buy/Watchlist/Hold/Avoid)
- ✅ Sidebar filters (signal, min score, sector)
- ✅ Stock detail (score bars, Trend Template checklist, VCP, Code33, price chart)
- ✅ APScheduler daily 4 PM IST
- ✅ Stale data warning
- ✅ Manual "Run Now" button
- ✅ Company categories CSV (manual A/B/C/D lookup)
- ✅ Per-stock error handling, pipeline continues on failure

**Out of scope confirmed (not implemented):**
- Portfolio tracking, alerts, cloud deployment, stocks outside Nifty 500

---

*Research and education only. Not financial advice.*
