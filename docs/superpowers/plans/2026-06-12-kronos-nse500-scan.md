# Kronos NSE 500 Scan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "Kronos Scan" tab to the Streamlit dashboard that scans all NSE 500 stocks with 20-day and 60-day Kronos-mini forecasts and ranks the top 10 by projected short-term (20d) upside.

**Architecture:** New `sepa_screener/engine/kronos_scan.py` owns all scan logic as a progress-yielding generator. `sepa_screener/data/db.py` gets a PK migration (widen to include `pred_len`) plus two new helpers: `get_kronos_forecast_by_len` and `get_scan_results`. `app.py` wraps existing content in `st.tabs()` and adds a Kronos Scan tab with a live progress bar.

**Tech Stack:** Python 3.11, SQLite (via `db.py`), Streamlit, pandas, `kronos_forecast.forecast`, `nse.get_nifty500_symbols`

---

### Task 1: Widen DB schema + add helpers (TDD)

**Files:**
- Modify: `tests/test_kronos_db.py`
- Modify: `sepa_screener/data/db.py`

- [ ] **Step 1: Add failing tests to `tests/test_kronos_db.py`**

Add the following to the end of `tests/test_kronos_db.py`. Also update the existing `_make_result()` function — change `pred_len: 5` to `pred_len: 20` and update the two assertions that check `pred_len == 5` and `len(forecast_df) == 5`:

```python
# ── updated _make_result (change pred_len default 5→20 and df periods 5→20) ──
def _make_result(pred_len: int = 20, direction: str = 'UP', ret: float = 2.5) -> dict:
    forecast_df = pd.DataFrame(
        {
            'open': [101.0] * pred_len,
            'high': [103.0] * pred_len,
            'low': [99.0] * pred_len,
            'close': [102.0] * pred_len,
            'volume': [100_000] * pred_len,
            'amount': [0.0] * pred_len,
        },
        index=pd.bdate_range('2025-06-10', periods=pred_len),
    )
    return {
        'forecast_df': forecast_df,
        'expected_return_pct': ret,
        'direction': direction,
        'pred_len': pred_len,
        'last_close': 99.5,
    }
```

Update `test_upsert_and_get_roundtrip` assertions:
```python
    assert retrieved['pred_len'] == 20          # was 5
    assert len(retrieved['forecast_df']) == 20   # was 5
```

Add these new tests at the bottom of the file:

```python
# ── new tests ────────────────────────────────────────────────────────────────
import sqlite3 as _sqlite3
from sepa_screener.data.db import get_kronos_forecast_by_len, get_scan_results, _maybe_migrate_kronos_pk


def test_two_pred_lens_coexist_same_symbol_date():
    conn = init_db(':memory:')
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=20, ret=5.0))
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=60, ret=8.0))
    r20 = get_kronos_forecast_by_len(conn, 'TCS', 20)
    r60 = get_kronos_forecast_by_len(conn, 'TCS', 60)
    assert r20 is not None
    assert r60 is not None
    assert r20['expected_return_pct'] == 5.0
    assert r60['expected_return_pct'] == 8.0


def test_get_kronos_forecast_defaults_to_pred_len_20():
    conn = init_db(':memory:')
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=20, ret=5.0))
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=60, ret=8.0))
    result = get_kronos_forecast(conn, 'TCS')
    assert result is not None
    assert result['pred_len'] == 20
    assert result['expected_return_pct'] == 5.0


def test_get_kronos_forecast_by_len_returns_none_when_missing():
    conn = init_db(':memory:')
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is None
    assert get_kronos_forecast_by_len(conn, 'TCS', 60) is None


def test_get_scan_results_sorted_by_ret_20d():
    conn = init_db(':memory:')
    conn.execute("INSERT OR IGNORE INTO stocks VALUES (?,?,?,?,?)",
                 ('TCS', 'Tata Consultancy', 'IT', 'IT', 'B'))
    conn.execute("INSERT OR IGNORE INTO stocks VALUES (?,?,?,?,?)",
                 ('INFY', 'Infosys', 'IT', 'IT', 'B'))
    conn.commit()
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=20, ret=3.0))
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=60, ret=7.0))
    upsert_kronos_forecast(conn, 'INFY', _make_result(pred_len=20, ret=8.0))
    upsert_kronos_forecast(conn, 'INFY', _make_result(pred_len=60, ret=12.0))
    results = get_scan_results(conn, top_n=10)
    assert len(results) == 2
    assert results[0]['symbol'] == 'INFY'
    assert results[1]['symbol'] == 'TCS'
    assert results[0]['ret_20d'] == 8.0
    assert results[0]['ret_60d'] == 12.0
    assert results[1]['ret_20d'] == 3.0


def test_get_scan_results_respects_top_n():
    conn = init_db(':memory:')
    for i, sym in enumerate(['A', 'B', 'C', 'D', 'E']):
        conn.execute("INSERT OR IGNORE INTO stocks VALUES (?,?,?,?,?)",
                     (sym, sym, 'X', 'X', 'B'))
        conn.commit()
        upsert_kronos_forecast(conn, sym, _make_result(pred_len=20, ret=float(i)))
        upsert_kronos_forecast(conn, sym, _make_result(pred_len=60, ret=float(i)))
    results = get_scan_results(conn, top_n=3)
    assert len(results) == 3


def test_migration_preserves_existing_rows():
    conn = _sqlite3.connect(':memory:')
    conn.row_factory = _sqlite3.Row
    conn.execute("""
        CREATE TABLE kronos_forecasts (
            symbol TEXT, forecast_date TEXT, pred_len INTEGER,
            expected_return_pct REAL, direction TEXT, forecast_json TEXT,
            PRIMARY KEY (symbol, forecast_date)
        )
    """)
    conn.execute(
        "INSERT INTO kronos_forecasts VALUES (?, ?, ?, ?, ?, ?)",
        ('TCS', '2026-01-01', 20, 5.0, 'UP', '{}'),
    )
    conn.commit()
    _maybe_migrate_kronos_pk(conn)
    row = conn.execute(
        "SELECT * FROM kronos_forecasts WHERE symbol='TCS'"
    ).fetchone()
    assert row is not None
    assert row['expected_return_pct'] == 5.0
    conn.execute(
        "INSERT INTO kronos_forecasts VALUES (?, ?, ?, ?, ?, ?)",
        ('TCS', '2026-01-01', 60, 8.0, 'UP', '{}'),
    )
    conn.commit()
    count = conn.execute(
        "SELECT COUNT(*) FROM kronos_forecasts WHERE symbol='TCS'"
    ).fetchone()[0]
    assert count == 2


def test_migration_is_idempotent():
    conn = init_db(':memory:')
    _maybe_migrate_kronos_pk(conn)
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=20))
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=60))
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is not None
    assert get_kronos_forecast_by_len(conn, 'TCS', 60) is not None
```

- [ ] **Step 2: Run tests — verify they fail**

```
pytest tests/test_kronos_db.py -v
```

Expected: failures on all new tests — `ImportError: cannot import name 'get_kronos_forecast_by_len'` and existing tests fail due to `pred_len==5` assertion change.

- [ ] **Step 3: Update `kronos_forecasts` DDL in `sepa_screener/data/db.py`**

In the `DDL` string (around line 66), replace:
```python
CREATE TABLE IF NOT EXISTS kronos_forecasts (
    symbol TEXT,
    forecast_date TEXT,
    pred_len INTEGER,
    expected_return_pct REAL,
    direction TEXT,
    forecast_json TEXT,
    PRIMARY KEY (symbol, forecast_date)
);
```
with:
```python
CREATE TABLE IF NOT EXISTS kronos_forecasts (
    symbol TEXT,
    forecast_date TEXT,
    pred_len INTEGER,
    expected_return_pct REAL,
    direction TEXT,
    forecast_json TEXT,
    PRIMARY KEY (symbol, forecast_date, pred_len)
);
```

- [ ] **Step 4: Add `_maybe_migrate_kronos_pk` to `sepa_screener/data/db.py`**

Add this function after the `DDL` constant and before `init_db`:

```python
import re as _re


def _maybe_migrate_kronos_pk(conn: sqlite3.Connection) -> None:
    """Widen kronos_forecasts PK from (symbol, forecast_date) to include pred_len."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='kronos_forecasts'"
    ).fetchone()
    if row is None:
        return  # Table doesn't exist yet; DDL will create with correct schema
    sql = row['sql'] if hasattr(row, 'keys') else row[0]
    pk_match = _re.search(r'primary\s+key\s*\(([^)]+)\)', sql.lower())
    if pk_match:
        pk_cols = [c.strip().strip('"\'') for c in pk_match.group(1).split(',')]
        if 'pred_len' in pk_cols:
            return  # Already migrated
    conn.executescript("""
        CREATE TABLE kronos_forecasts_new (
            symbol TEXT,
            forecast_date TEXT,
            pred_len INTEGER,
            expected_return_pct REAL,
            direction TEXT,
            forecast_json TEXT,
            PRIMARY KEY (symbol, forecast_date, pred_len)
        );
        INSERT OR IGNORE INTO kronos_forecasts_new
            SELECT symbol, forecast_date, pred_len,
                   expected_return_pct, direction, forecast_json
            FROM kronos_forecasts;
        DROP TABLE kronos_forecasts;
        ALTER TABLE kronos_forecasts_new RENAME TO kronos_forecasts;
    """)
    conn.commit()
```

- [ ] **Step 5: Update `init_db` to call migration before DDL**

Replace the existing `init_db` function:

```python
def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _maybe_migrate_kronos_pk(conn)
    conn.executescript(DDL)
    conn.commit()
    return conn
```

- [ ] **Step 6: Update `get_kronos_forecast` to filter by `pred_len`**

Replace the existing `get_kronos_forecast` function:

```python
def get_kronos_forecast(conn: sqlite3.Connection, symbol: str, pred_len: int = 20) -> Optional[dict]:
    return get_kronos_forecast_by_len(conn, symbol, pred_len)
```

- [ ] **Step 7: Add `get_kronos_forecast_by_len` after `get_kronos_forecast`**

```python
def get_kronos_forecast_by_len(conn: sqlite3.Connection, symbol: str, pred_len: int) -> Optional[dict]:
    today = datetime.now().strftime('%Y-%m-%d')
    row = conn.execute(
        "SELECT * FROM kronos_forecasts WHERE symbol=? AND forecast_date=? AND pred_len=?",
        (symbol, today, pred_len),
    ).fetchone()
    if row is None:
        return None
    forecast_df = pd.read_json(StringIO(row['forecast_json']), orient='split')
    return {
        'forecast_df': forecast_df,
        'expected_return_pct': row['expected_return_pct'],
        'direction': row['direction'],
        'pred_len': row['pred_len'],
    }
```

- [ ] **Step 8: Add `get_scan_results` after `get_kronos_forecast_by_len`**

```python
def get_scan_results(conn: sqlite3.Connection, top_n: int = 10) -> list[dict]:
    today = datetime.now().strftime('%Y-%m-%d')
    rows = conn.execute("""
        SELECT
            kf20.symbol,
            COALESCE(s.name, kf20.symbol) AS name,
            COALESCE(s.sector, 'Unknown') AS sector,
            pc.last_close,
            kf20.expected_return_pct AS ret_20d,
            kf20.direction AS dir_20d,
            kf60.expected_return_pct AS ret_60d,
            kf60.direction AS dir_60d
        FROM kronos_forecasts kf20
        LEFT JOIN kronos_forecasts kf60
            ON kf20.symbol = kf60.symbol
            AND kf60.forecast_date = kf20.forecast_date
            AND kf60.pred_len = 60
        LEFT JOIN stocks s ON kf20.symbol = s.symbol
        LEFT JOIN (
            SELECT symbol, close AS last_close
            FROM price_cache p1
            WHERE date = (
                SELECT MAX(date) FROM price_cache p2 WHERE p2.symbol = p1.symbol
            )
        ) pc ON kf20.symbol = pc.symbol
        WHERE kf20.forecast_date = ? AND kf20.pred_len = 20
        ORDER BY kf20.expected_return_pct DESC
        LIMIT ?
    """, (today, top_n)).fetchall()
    return [dict(r) for r in rows]
```

- [ ] **Step 9: Run tests — verify they pass**

```
pytest tests/test_kronos_db.py -v
```

Expected: all tests pass including new ones.

- [ ] **Step 10: Commit**

```bash
git add sepa_screener/data/db.py tests/test_kronos_db.py
git commit -m "feat: widen kronos_forecasts PK to include pred_len, add scan helpers"
```

---

### Task 2: Implement `kronos_scan.py` (TDD)

**Files:**
- Create: `tests/test_kronos_scan.py`
- Create: `sepa_screener/engine/kronos_scan.py`

- [ ] **Step 1: Create `tests/test_kronos_scan.py` with failing tests**

```python
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from sepa_screener.data.db import init_db, get_kronos_forecast_by_len
from sepa_screener.engine.kronos_scan import scan_nse500


def _make_price_rows(n: int = 100) -> list[dict]:
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    rng = np.random.default_rng(0)
    prices = 100.0 * (1 + (rng.standard_normal(n) * 0.01).cumsum())
    return [
        {
            'date': d.strftime('%Y-%m-%d'),
            'open': float(p * 0.99), 'high': float(p * 1.01),
            'low': float(p * 0.98), 'close': float(p),
            'volume': 100_000,
        }
        for d, p in zip(dates, prices)
    ]


def _make_forecast_result(pred_len: int = 20, ret: float = 5.0) -> dict:
    df = pd.DataFrame(
        {
            'open': [101.0] * pred_len, 'high': [103.0] * pred_len,
            'low': [99.0] * pred_len, 'close': [102.0] * pred_len,
            'volume': [100_000] * pred_len, 'amount': [0.0] * pred_len,
        },
        index=pd.bdate_range('2025-06-10', periods=pred_len),
    )
    return {
        'forecast_df': df, 'expected_return_pct': ret,
        'direction': 'UP', 'pred_len': pred_len, 'last_close': 99.5,
    }


NSE_SYMBOLS = [
    {'symbol': 'TCS', 'name': 'Tata Consultancy', 'sector': 'IT', 'industry_group': 'IT'},
    {'symbol': 'INFY', 'name': 'Infosys', 'sector': 'IT', 'industry_group': 'IT'},
]


def test_scan_yields_progress_tuples():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(100)
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast',
               return_value=_make_forecast_result(pred_len=20)):
        tuples = list(scan_nse500(conn, pred_lens=[20]))
    assert tuples[0] == (1, 2, 'TCS')
    assert tuples[1] == (2, 2, 'INFY')


def test_scan_caches_both_pred_lens():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(100)
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast',
               side_effect=lambda rows, pred_len: _make_forecast_result(pred_len=pred_len)):
        list(scan_nse500(conn, pred_lens=[20, 60]))
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is not None
    assert get_kronos_forecast_by_len(conn, 'TCS', 60) is not None
    assert get_kronos_forecast_by_len(conn, 'INFY', 20) is not None
    assert get_kronos_forecast_by_len(conn, 'INFY', 60) is not None


def test_scan_skips_symbol_with_insufficient_price_data():
    conn = init_db(':memory:')
    short_rows = _make_price_rows(30)
    mock_forecast = MagicMock()
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=short_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', mock_forecast):
        list(scan_nse500(conn, pred_lens=[20]))
    mock_forecast.assert_not_called()
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is None


def test_scan_resumes_skipping_cached():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(100)
    call_count = {'n': 0}

    def counting(rows, pred_len):
        call_count['n'] += 1
        return _make_forecast_result(pred_len=pred_len)

    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 2

    call_count['n'] = 0
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 0  # all cached


def test_scan_force_reruns_cached():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(100)
    call_count = {'n': 0}

    def counting(rows, pred_len):
        call_count['n'] += 1
        return _make_forecast_result(pred_len=pred_len)

    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 2

    call_count['n'] = 0
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20], force=True))
    assert call_count['n'] == 2  # force ignores cache


def test_scan_raises_when_nse_fetch_fails():
    conn = init_db(':memory:')
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=[]):
        with pytest.raises(RuntimeError, match='Failed to fetch NSE 500 symbol list'):
            list(scan_nse500(conn))
```

- [ ] **Step 2: Run tests — verify they fail**

```
pytest tests/test_kronos_scan.py -v
```

Expected: `ModuleNotFoundError: No module named 'sepa_screener.engine.kronos_scan'`

- [ ] **Step 3: Create `sepa_screener/engine/kronos_scan.py`**

```python
import logging
import sqlite3
from typing import Generator, Optional

from sepa_screener.data.nse import get_nifty500_symbols
from sepa_screener.data.db import (
    get_price_history, upsert_kronos_forecast, get_kronos_forecast_by_len,
)
from sepa_screener.engine.kronos_forecast import forecast

logger = logging.getLogger(__name__)

_MIN_PRICE_ROWS = 60


def scan_nse500(
    conn: sqlite3.Connection,
    pred_lens: Optional[list] = None,
    force: bool = False,
) -> Generator[tuple[int, int, str], None, None]:
    """
    Generator that scans NSE 500 stocks with Kronos forecasts.
    Yields (done, total, symbol) progress tuples.
    Skips symbols with fewer than 60 price rows in DB.
    Caches results; reruns only uncached pred_lens unless force=True.
    """
    if pred_lens is None:
        pred_lens = [20, 60]

    symbols_data = get_nifty500_symbols()
    if not symbols_data:
        raise RuntimeError('Failed to fetch NSE 500 symbol list')

    symbols = [s['symbol'] for s in symbols_data]
    total = len(symbols)

    for done, symbol in enumerate(symbols, 1):
        for pred_len in pred_lens:
            if not force and get_kronos_forecast_by_len(conn, symbol, pred_len) is not None:
                continue
            rows = get_price_history(conn, symbol)
            if len(rows) < _MIN_PRICE_ROWS:
                logger.warning(
                    'Skipping %s pred_len=%d: %d rows (need %d)',
                    symbol, pred_len, len(rows), _MIN_PRICE_ROWS,
                )
                continue
            result = forecast(rows, pred_len=pred_len)
            if result is None:
                logger.warning('Kronos returned None for %s pred_len=%d', symbol, pred_len)
                continue
            upsert_kronos_forecast(conn, symbol, result)
        yield (done, total, symbol)
```

- [ ] **Step 4: Run tests — verify they pass**

```
pytest tests/test_kronos_scan.py tests/test_kronos_db.py -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add sepa_screener/engine/kronos_scan.py tests/test_kronos_scan.py
git commit -m "feat: add kronos_scan.py for NSE 500 bulk scan with cache+resume"
```

---

### Task 3: Add Kronos Scan tab to Streamlit app

**Files:**
- Modify: `sepa_screener/app.py`

- [ ] **Step 1: Update imports at top of `sepa_screener/app.py`**

Replace the existing `from sepa_screener.data.db import (...)` block:

```python
from sepa_screener.data.db import (
    init_db, get_latest_scores, get_last_run_info, get_price_history,
    upsert_kronos_forecast, get_kronos_forecast, get_scan_results,
)
```

- [ ] **Step 2: Add `_render_scan_table` helper before `_render_kronos_forecast` in `sepa_screener/app.py`**

Insert this function before `_render_kronos_forecast`:

```python
def _render_scan_table(results: list[dict]) -> None:
    df = pd.DataFrame(results)
    rename_map = {
        'symbol': 'Symbol', 'name': 'Name', 'sector': 'Sector',
        'last_close': 'Last Close', 'ret_20d': '20d Return %',
        'dir_20d': '20d Dir', 'ret_60d': '60d Return %', 'dir_60d': '60d Dir',
    }
    available = [c for c in rename_map if c in df.columns]
    df_display = df[available].rename(columns=rename_map)

    def _color_dir(val):
        if val == 'UP':
            return 'background-color: #00C853; color: black; font-weight: bold'
        if val == 'DOWN':
            return 'background-color: #D50000; color: white; font-weight: bold'
        return ''

    style_cols = [c for c in ('20d Dir', '60d Dir') if c in df_display.columns]
    styled = df_display.style
    for col in style_cols:
        styled = styled.map(_color_dir, subset=[col])
    st.dataframe(styled, use_container_width=True)
```

- [ ] **Step 3: Add `_render_kronos_scan_tab` helper before `main` in `sepa_screener/app.py`**

Insert this function before `def main()`:

```python
def _render_kronos_scan_tab(conn) -> None:
    from sepa_screener.engine.kronos_scan import scan_nse500  # noqa: PLC0415

    st.subheader('\U0001f916 Kronos NSE 500 Scan')
    st.caption(
        'Scans all NSE 500 stocks with 20-day and 60-day Kronos-mini forecasts. '
        'First run ~80 min; same-day revisits are instant (cached).'
    )

    force = st.checkbox("Force refresh today's cache", value=False, key='kronos_scan_force')
    cached_results = get_scan_results(conn, top_n=10)

    if st.button('\U0001f680 Run Scan (NSE 500)', type='primary', key='kronos_scan_btn'):
        progress_bar = st.progress(0.0)
        status = st.empty()
        try:
            for done, total, sym in scan_nse500(conn, force=force):
                progress_bar.progress(done / total)
                status.text(f'Scanning: {sym} ({done}/{total})')
        except RuntimeError as exc:
            st.error(f'Scan failed: {exc}')
            return
        progress_bar.empty()
        status.empty()
        st.success('Scan complete!')
        cached_results = get_scan_results(conn, top_n=10)
        st.rerun()

    if cached_results:
        st.subheader(f'Top {len(cached_results)} — Ranked by 20-Day Projected Return')
        _render_scan_table(cached_results)
    else:
        st.info('No scan results yet for today. Click "Run Scan" to begin.')
```

- [ ] **Step 4: Restructure `main()` to use `st.tabs()`**

Replace the body of `main()` from `st.title(...)` through to the end, wrapping the existing SEPA Screener content in `tab1` and calling `_render_kronos_scan_tab` in `tab2`. The full updated `main()`:

```python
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

    tab1, tab2 = st.tabs(['📊 SEPA Screener', '🤖 Kronos Scan'])

    with tab1:
        # ── Ad-hoc stock analysis ────────────────────────────────────────────
        st.divider()
        st.subheader('\U0001f50d Analyze Any NSE Stock')
        st.caption('Enter any NSE symbol to run a full SEPA analysis on demand.')

        adhoc_col1, adhoc_col2 = st.columns([3, 1])
        with adhoc_col1:
            adhoc_input = st.text_input(
                'NSE Symbol',
                placeholder='e.g. TCS, RELIANCE, HDFCBANK',
                key='adhoc_input',
                label_visibility='collapsed',
            ).strip().upper()
        with adhoc_col2:
            adhoc_clicked = st.button('Analyze', type='primary', key='adhoc_btn')

        if adhoc_clicked:
            if not adhoc_input:
                st.warning('Enter an NSE symbol first.')
            else:
                with st.spinner(f'Fetching and scoring {adhoc_input}… (~30s if fundamentals uncached)'):
                    adhoc_result = analyze_stock(adhoc_input, conn)
                if adhoc_result:
                    st.session_state['_adhoc_result'] = adhoc_result
                    st.session_state['_adhoc_symbol'] = adhoc_input
                    st.rerun()
                else:
                    st.session_state.pop('_adhoc_result', None)
                    st.session_state.pop('_adhoc_symbol', None)
                    st.error(
                        f'Could not analyze **{adhoc_input}**. '
                        'Check the symbol is a valid NSE ticker (e.g. TCS, not TCS.NS).'
                    )

        if '_adhoc_result' in st.session_state:
            adhoc_res = st.session_state['_adhoc_result']
            adhoc_sym = st.session_state['_adhoc_symbol']
            adhoc_df = pd.DataFrame([adhoc_res])
            score_color = (
                '#00C853' if adhoc_res['total_score'] >= 70
                else '#FFD600' if adhoc_res['total_score'] >= 55
                else '#FF6D00' if adhoc_res['total_score'] >= 40
                else '#D50000'
            )
            st.markdown(
                f'**{adhoc_sym}** — Score: '
                f'<span style="background:{score_color};padding:2px 8px;border-radius:4px;'
                f'color:black;font-weight:bold">{adhoc_res["total_score"]}/100</span> &nbsp; '
                f'Signal: <span style="font-weight:bold">{adhoc_res["signal"]}</span>',
                unsafe_allow_html=True,
            )
            _render_detail(conn, adhoc_df, adhoc_sym, key_prefix='adhoc_')
            if st.button('Clear result', key='adhoc_clear'):
                del st.session_state['_adhoc_result']
                del st.session_state['_adhoc_symbol']
                st.rerun()

        # ── Load and filter data ─────────────────────────────────────────────
        rows = get_latest_scores(conn)
        if not rows:
            st.info("No scores yet. Click 'Run Now' in the sidebar to fetch data.")
        else:
            df = pd.DataFrame(rows)

            if selected_signals:
                df = df[df['signal'].isin(selected_signals)]

            df = df[df['total_score'] >= min_score]

            if selected_sector != 'All':
                df = df[df['sector'] == selected_sector]

            df = df.sort_values('total_score', ascending=False).reset_index(drop=True)

            # ── Regime banner ────────────────────────────────────────────────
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

            # ── Stock detail selector ────────────────────────────────────────
            st.divider()
            st.subheader('Stock Detail')
            if not df.empty:
                selected_symbol = st.selectbox(
                    'Select stock',
                    options=df['symbol'].tolist(),
                    format_func=lambda s: f"{s} — {df.loc[df['symbol']==s,'name'].iloc[0] if 'name' in df.columns and not df.loc[df['symbol']==s,'name'].empty else s}",
                )
                _render_detail(conn, df, selected_symbol)

    with tab2:
        _render_kronos_scan_tab(conn)
```

- [ ] **Step 5: Launch app and verify**

```
streamlit run sepa_screener/app.py
```

Check:
1. "📊 SEPA Screener" tab shows existing screener content unchanged
2. "🤖 Kronos Scan" tab visible and loads
3. "Run Scan" button visible, "Force refresh" checkbox present
4. "No scan results yet" message shown (no data yet)
5. No import errors in terminal

- [ ] **Step 6: Commit**

```bash
git add sepa_screener/app.py
git commit -m "feat: add Kronos Scan tab with NSE 500 bulk scan and live progress"
```
