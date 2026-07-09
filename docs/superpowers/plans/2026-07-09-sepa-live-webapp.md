# SEPA Live Webapp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix screener accuracy bugs, then deploy as an always-live webapp: GitHub Actions runs the SEPA pipeline + Kronos NSE-500 scan nightly and uploads `sepa.db` to a Hugging Face Dataset; a Hugging Face Space (Streamlit) serves two tabs (SEPA Momentum, Kronos Scan) plus on-demand single-stock analysis.

**Architecture:** Existing package `sepa_screener/` (data / engine / app layers, SQLite). Phase 0 = accuracy fixes in engine + data layers. Phase 1 = app rework (no in-process scheduler, HF Dataset sync). Phase 2 = GitHub public repo, Actions workflows, HF Dataset + Space.

**Tech Stack:** Python 3.11+, Streamlit, SQLite, pandas/numpy/scipy, yfinance, BeautifulSoup, PyTorch (Kronos-mini via `third_party/kronos`), huggingface_hub, GitHub Actions, pytest.

**Spec:** `docs/superpowers/specs/2026-07-09-sepa-live-webapp-design.md`

## Global Constraints

- Dev machine is Windows; CI/Space are Linux. No OS-specific paths in code — use `pathlib`.
- All tests green before every commit: `python -m pytest tests -q`.
- SQLite schema changes must be additive migrations in `sepa_screener/data/db.py` (existing DBs must keep working).
- `sepa_screener/sepa.db` must never be committed after Task 1.
- Repo will become public — no tokens, emails, or credentials in code or history.
- Env vars used by new code: `HF_TOKEN` (write token), `SEPA_DATASET_REPO` (e.g. `<hf-user>/sepa-screener-data`).
- Signal thresholds unchanged: STRONG BUY ≥85, BUY ≥70, WATCHLIST ≥55, HOLD ≥40, else AVOID.

---

### Task 1: Green baseline — fix failing tests, commit pending diffs, untrack DB

**Files:**
- Modify: `tests/test_kronos_scan.py` (fixture row counts)
- Modify: `.gitignore`
- Commit (already modified in working tree): `sepa_screener/data/fetcher.py`, `sepa_screener/engine/kronos_forecast.py`, `sepa_screener/engine/kronos_scan.py`

**Interfaces:**
- Produces: green test suite (74 tests); `sepa.db` untracked.

Context: working tree has uncommitted fixes (`fetch_prices` period `1y`→`2y`, Kronos `max_context` 2048→512, `_MIN_PRICE_ROWS` 60→400). Three tests fail because their fixtures build only 100 price rows while the scan now requires 400.

- [ ] **Step 1: Update test fixture default and call sites**

In `tests/test_kronos_scan.py`, change the fixture default:

```python
def _make_price_rows(n: int = 450) -> list[dict]:
```

Then replace every `_make_price_rows(100)` with `_make_price_rows(450)` (occurs in `test_scan_yields_progress_tuples`, `test_scan_caches_both_pred_lens`, `test_scan_resumes_skipping_cached`, `test_scan_force_reruns_cached`, `test_scan_handles_none_forecast`). Leave `test_scan_skips_symbol_with_insufficient_price_data` at `_make_price_rows(30)` — 30 < 400 still exercises the skip path.

- [ ] **Step 2: Run full suite, verify all pass**

Run: `python -m pytest tests -q`
Expected: `74 passed`

- [ ] **Step 3: Untrack the DB and ignore junk**

Append to `.gitignore`:

```
sepa_screener/sepa.db
pipeline_2y.log
*.log
```

Run:

```bash
git rm --cached sepa_screener/sepa.db
```

- [ ] **Step 4: Commit**

```bash
git add .gitignore tests/test_kronos_scan.py sepa_screener/data/fetcher.py sepa_screener/engine/kronos_forecast.py sepa_screener/engine/kronos_scan.py
git commit -m "fix: adopt 2y/512/400 config, update scan tests, untrack sepa.db

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: Fundamentals scraper — read NEWEST quarters, not oldest

**Files:**
- Modify: `sepa_screener/data/fetcher.py:127-214` (`_parse_screener_html`, `_compute_quality_flags`)
- Test: `tests/test_fetcher_parse.py` (create)

**Interfaces:**
- Consumes: nothing new.
- Produces: `_parse_screener_html(html) -> Optional[dict]` unchanged signature, but `eps[0]`/`revenue[0]`/`margin[0]` are now the MOST RECENT quarter (this is what `engine/fundamentals.py` already assumes).

Context/bug: screener.in's quarterly table lists quarters oldest→newest left-to-right (~12 columns). Current code takes `cells[1:7]` = oldest 6. Everything downstream (Code 33, EPS YoY, margins, OPM flag) therefore uses ~3-year-old data.

- [ ] **Step 1: Write failing test with representative HTML fixture**

Create `tests/test_fetcher_parse.py`:

```python
from sepa_screener.data.fetcher import _parse_screener_html


def _make_html(eps_cells: list[str], sales_cells: list[str],
               profit_cells: list[str], opm_cells: list[str]) -> str:
    def row(label, cells):
        tds = ''.join(f'<td>{c}</td>' for c in cells)
        return f'<tr><td>{label}</td>{tds}</tr>'
    return f"""
    <html><body>
    <section id="quarters"><table>
      <tr><th>Header</th>{''.join(f'<th>Q{i}</th>' for i in range(len(eps_cells)))}</tr>
      {row('Sales', sales_cells)}
      {row('OPM %', opm_cells)}
      {row('Net Profit', profit_cells)}
      {row('EPS in Rs', eps_cells)}
    </table></section>
    </body></html>
    """


def test_parse_takes_newest_six_quarters_most_recent_first():
    # 8 quarters, oldest -> newest left to right (like screener.in)
    eps = ['1', '2', '3', '4', '5', '6', '7', '8']          # newest = 8
    sales = ['100', '110', '120', '130', '140', '150', '160', '170']
    profit = ['10', '11', '12', '13', '14', '15', '16', '17']
    opm = ['20%'] * 8
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result is not None
    assert result['eps'] == [8.0, 7.0, 6.0, 5.0, 4.0, 3.0]      # newest first
    assert result['revenue'] == [170.0, 160.0, 150.0, 140.0, 130.0, 120.0]


def test_parse_short_table_pads_with_none():
    # Only 3 quarters listed (recent IPO)
    eps = ['1', '2', '3']
    sales = ['100', '110', '120']
    profit = ['10', '11', '12']
    opm = ['20%'] * 3
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['eps'] == [3.0, 2.0, 1.0, None, None, None]


def test_opm_declining_flag_uses_newest_quarters():
    # OPM improving in old quarters, declining in the newest 3 -> flag = 1
    eps = ['1'] * 8
    sales = ['100'] * 8
    profit = ['10'] * 8
    opm = ['10%', '11%', '12%', '13%', '25%', '24%', '23%', '22%']
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['quality_flags'] >= 1


def test_opm_healthy_no_flag():
    eps = ['1'] * 8
    sales = ['100'] * 8
    profit = ['10'] * 8
    opm = ['20%', '20%', '21%', '21%', '22%', '22%', '23%', '23%']
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['quality_flags'] == 0
```

- [ ] **Step 2: Run tests, verify failure**

Run: `python -m pytest tests/test_fetcher_parse.py -v`
Expected: FAIL — `result['eps']` equals `[1.0, 2.0, ...]` (oldest first) under current code.

- [ ] **Step 3: Fix `_parse_row` to take newest 6, reversed**

In `_parse_screener_html`, replace the value-extraction block inside `_parse_row`:

```python
    def _parse_row(row_label: str) -> list[Optional[float]]:
        for row in rows:
            cells = row.find_all('td')
            if not cells:
                continue
            label = cells[0].get_text(strip=True).replace('+', '').strip()
            if label.lower() == row_label.lower():
                values = []
                # screener.in lists quarters oldest -> newest; take the
                # newest 6 and reverse so index 0 = most recent quarter
                for cell in cells[1:][-6:]:
                    text = cell.get_text(strip=True).replace(',', '').replace('%', '')
                    try:
                        values.append(float(text))
                    except ValueError:
                        values.append(None)
                values.reverse()
                while len(values) < 6:
                    values.append(None)
                return values[:6]
        return [None] * 6
```

- [ ] **Step 4: Fix OPM flag to read newest quarters**

In `_compute_quality_flags`, replace the OPM block:

```python
    # Flag: OPM declining across the 3 most recent quarters
    opm_section = soup.find('section', {'id': 'quarters'})
    if opm_section:
        rows = opm_section.find_all('tr')
        for row in rows:
            cells = row.find_all('td')
            if cells and 'OPM' in cells[0].get_text():
                opms = []
                for cell in cells[1:][-4:]:   # newest 4, chronological
                    try:
                        opms.append(float(cell.get_text(strip=True).replace('%', '')))
                    except ValueError:
                        pass
                opms.reverse()               # index 0 = most recent
                if len(opms) >= 3 and opms[0] < opms[1] < opms[2]:
                    flags += 1
                break
```

Note: `sales`/`net_profit` passed into `_compute_quality_flags` are already newest-first after Step 3, and its second flag block already assumes newest-first (`sales[0] > sales[2]` = revenue growing) — that block is now CORRECT and needs no change.

- [ ] **Step 5: Run tests**

Run: `python -m pytest tests/test_fetcher_parse.py tests/test_fundamentals.py -v`
Expected: all PASS

- [ ] **Step 6: Full suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/fetcher.py tests/test_fetcher_parse.py
git commit -m "fix: parse newest screener.in quarters (was reading oldest 6)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Fundamentals cache staleness (7-day refetch)

**Files:**
- Modify: `sepa_screener/data/db.py:171-183` (`get_fundamentals`)
- Test: `tests/test_db.py` (append)

**Interfaces:**
- Produces: `get_fundamentals(conn, symbol, max_age_days: int = 7) -> Optional[dict]` — returns None when cached row's `fetched_date` is older than `max_age_days`, so callers (`scheduler.py`, `engine/adhoc.py` — no changes needed there) refetch automatically.

- [ ] **Step 1: Write failing test**

Append to `tests/test_db.py`:

```python
def test_get_fundamentals_stale_returns_none():
    from datetime import datetime, timedelta
    from sepa_screener.data.db import init_db, upsert_fundamentals, get_fundamentals

    conn = init_db(':memory:')
    upsert_fundamentals(conn, 'TCS', {'eps': [1] * 6, 'revenue': [2] * 6,
                                      'margin': [3] * 6})
    # Fresh -> returned
    assert get_fundamentals(conn, 'TCS') is not None
    # Backdate fetched_date by 8 days -> stale
    old = (datetime.now() - timedelta(days=8)).strftime('%Y-%m-%d')
    conn.execute("UPDATE fundamentals_cache SET fetched_date=? WHERE symbol='TCS'", (old,))
    conn.commit()
    assert get_fundamentals(conn, 'TCS') is None
    # But still returned when caller allows old data
    assert get_fundamentals(conn, 'TCS', max_age_days=30) is not None
```

- [ ] **Step 2: Run, verify fails**

Run: `python -m pytest tests/test_db.py::test_get_fundamentals_stale_returns_none -v`
Expected: FAIL (stale row still returned)

- [ ] **Step 3: Implement**

Replace `get_fundamentals` in `sepa_screener/data/db.py`:

```python
def get_fundamentals(conn: sqlite3.Connection, symbol: str,
                     max_age_days: int = 7) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM fundamentals_cache WHERE symbol=?", (symbol,)
    ).fetchone()
    if row is None:
        return None
    fetched = row['fetched_date']
    if fetched:
        try:
            age = (datetime.now() - datetime.strptime(fetched, '%Y-%m-%d')).days
            if age > max_age_days:
                return None
        except ValueError:
            return None
    return {
        'eps': [row[f'eps_q{i}'] for i in range(1, 7)],
        'revenue': [row[f'rev_q{i}'] for i in range(1, 7)],
        'margin': [row[f'margin_q{i}'] for i in range(1, 7)],
        'roe': row['roe'],
        'debt_equity': row['debt_equity'],
    }
```

- [ ] **Step 4: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/db.py tests/test_db.py
git commit -m "feat: expire fundamentals cache after 7 days

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Score rescale to true /100 + Code 33 threshold fix

**Files:**
- Modify: `sepa_screener/engine/scoring.py`
- Test: `tests/test_scoring.py` (update expected values + new max-score test)

**Interfaces:**
- Produces: `score_stock(...)` same signature/return keys. New point scale:
  - Technical (0-25): TT 8/8 → 15 pts, 7/8 → 9, else 0. VCP: ≥3 contractions → 10, 2 → 6, else 2; VCP zeroed when TT < 8.
  - Fundamental (0-25): code33_quarters 3 → 15, 2 → 10, 1 → 5, 0 → 0 (NOTE: current code checks `>= 4`, unreachable — `code33_quarters` maxes at 3). Surprise ≥10 → +5, ≥5 → +3. quality_flags 0 → +2, ≥3 → −10. Bonus +3 when code33_quarters == 3 AND surprise ≥ 25.
  - Momentum 0-20, Company 0-15, Regime 0-15 unchanged. Max total = exactly 100.

- [ ] **Step 1: Write/adjust tests**

Append to `tests/test_scoring.py`:

```python
def test_perfect_stock_scores_exactly_100():
    from sepa_screener.engine.scoring import score_stock
    result = score_stock(
        symbol='X',
        trend_result={'criteria_met': 8},
        vcp_result={'contraction_count': 3},
        fund_result={'code33_quarters': 3, 'eps_surprise_pct': 30.0,
                     'quality_flags': 0},
        company_category='A',
        industry_group_rank=None,
        regime_result={'regime': 'Bull', 'points': 15},
        rs_rank=97.0,
    )
    assert result['total_score'] == 100
    assert result['signal'] == 'STRONG BUY'
    assert result['score_technical'] == 25
    assert result['score_fundamental'] == 25


def test_code33_three_quarters_earns_full_base():
    from sepa_screener.engine.scoring import score_stock
    result = score_stock(
        symbol='X',
        trend_result={'criteria_met': 8},
        vcp_result={'contraction_count': 0},
        fund_result={'code33_quarters': 3, 'eps_surprise_pct': 0.0,
                     'quality_flags': 1},
        company_category='B',
        industry_group_rank=None,
        regime_result={'regime': 'Bull', 'points': 15},
        rs_rank=50.0,
    )
    assert result['score_fundamental'] == 15  # 15 base, no surprise, no clean bonus
```

Then run the existing scoring tests and update any exact-value assertions to the new table above (TT full pass contributes 15 not 10; TT 7/8 contributes 9 not 6; code33 `3` now earns 15). Behavioral assertions (gates, signal ordering) stay unchanged.

- [ ] **Step 2: Run, verify new tests fail**

Run: `python -m pytest tests/test_scoring.py -v`
Expected: new tests FAIL (current max is 87)

- [ ] **Step 3: Implement rescale**

In `sepa_screener/engine/scoring.py`, replace Category 2 and Category 3 blocks:

```python
    # Category 2: Technical — 0-25 pts (TT 0-15 + VCP 0-10)
    criteria_met = trend_result.get('criteria_met', 0)
    if criteria_met == 8:
        tt_pts = 15
    elif criteria_met == 7:
        tt_pts = 9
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

    technical_pts = tt_pts + vcp_pts

    # Category 3: Fundamental — 0-25 pts
    code33_q = fund_result.get('code33_quarters', 0)
    if code33_q >= 3:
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

    if code33_q == 3 and surprise >= 25:
        fund_pts += 3  # sustained triple-acceleration bonus

    fund_pts = max(0, min(25, fund_pts))
```

Everything else (momentum, company, regime, gates, totals) unchanged.

- [ ] **Step 4: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/engine/scoring.py tests/test_scoring.py
git commit -m "fix: rescale composite score to true /100, fix unreachable Code33 tier

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: Weighted RS rank (IBD-style 3/6/9/12-month)

**Files:**
- Modify: `sepa_screener/data/fetcher.py:83-99` (`compute_rs_ranks`, add `weighted_rs_return`)
- Modify: `sepa_screener/engine/adhoc.py:34-75` (`_compute_rs_rank`)
- Test: `tests/test_rs_rank.py` (create)

**Interfaces:**
- Produces: `weighted_rs_return(close: pd.Series) -> Optional[float]` in `sepa_screener/data/fetcher.py` — weighted % return `0.4·r63 + 0.2·r126 + 0.2·r189 + 0.2·r252`, weights renormalized over available windows, None if < 127 rows. `compute_rs_ranks` and adhoc `_compute_rs_rank` both use it.

- [ ] **Step 1: Write failing tests**

Create `tests/test_rs_rank.py`:

```python
import numpy as np
import pandas as pd

from sepa_screener.data.fetcher import weighted_rs_return, compute_rs_ranks


def _series(daily_pct: float, n: int = 300) -> pd.Series:
    return pd.Series(100.0 * (1 + daily_pct) ** np.arange(n))


def test_weighted_return_favors_recent_strength():
    # Stock A: flat for 300 days then nothing special
    flat = pd.Series([100.0] * 300)
    # Stock B: flat then +50% in last 63 days
    vals = [100.0] * 237 + list(np.linspace(100, 150, 63))
    recent = pd.Series(vals)
    assert weighted_rs_return(recent) > weighted_rs_return(flat)


def test_weighted_return_none_when_too_short():
    assert weighted_rs_return(pd.Series([100.0] * 100)) is None


def test_weighted_return_renormalizes_missing_windows():
    # 150 rows: only 63d and 126d windows available; result finite
    s = _series(0.001, n=150)
    r = weighted_rs_return(s)
    assert r is not None and r > 0


def test_compute_rs_ranks_orders_universe():
    strong = pd.DataFrame({'Close': _series(0.002).values})
    weak = pd.DataFrame({'Close': _series(-0.001).values})
    ranks = compute_rs_ranks({'A.NS': strong, 'B.NS': weak})
    assert ranks['A.NS'] > ranks['B.NS']
```

- [ ] **Step 2: Run, verify import failure**

Run: `python -m pytest tests/test_rs_rank.py -v`
Expected: FAIL — `ImportError: cannot import name 'weighted_rs_return'`

- [ ] **Step 3: Implement in fetcher**

In `sepa_screener/data/fetcher.py`, add above `compute_rs_ranks` and rewrite it:

```python
RS_WINDOWS = [(63, 0.4), (126, 0.2), (189, 0.2), (252, 0.2)]


def weighted_rs_return(close: pd.Series) -> Optional[float]:
    """
    IBD-style weighted relative-strength return (%):
    0.4·3m + 0.2·6m + 0.2·9m + 0.2·12m, weights renormalized over the
    windows the series actually covers. None if fewer than 127 rows.
    """
    if len(close) < 127:
        return None
    score, total_w = 0.0, 0.0
    for window, weight in RS_WINDOWS:
        if len(close) > window:
            ret = (close.iloc[-1] / close.iloc[-window - 1] - 1) * 100
            score += weight * ret
            total_w += weight
    return score / total_w if total_w else None


def compute_rs_ranks(price_dict: dict[str, pd.DataFrame]) -> dict[str, float]:
    """
    Weighted-return percentile rank for each symbol across the universe.
    Returns dict of yf_symbol -> percentile rank (0-100).
    """
    returns = {}
    for sym, df in price_dict.items():
        ret = weighted_rs_return(df['Close'])
        if ret is not None:
            returns[sym] = ret

    if not returns:
        return {}

    series = pd.Series(returns)
    ranks = series.rank(pct=True) * 100
    return ranks.to_dict()
```

- [ ] **Step 4: Use the same helper in adhoc**

In `sepa_screener/engine/adhoc.py`, import and rewrite `_compute_rs_rank` internals:

```python
from sepa_screener.data.fetcher import (
    fetch_prices, compute_price_indicators, fetch_fundamentals,
    weighted_rs_return,
)
```

```python
def _compute_rs_rank(
    nse_symbol: str,
    price_df: pd.DataFrame,
    conn: sqlite3.Connection,
) -> float:
    """
    Rank nse_symbol's weighted RS return as a percentile (0-100) against
    all symbols currently stored in price_cache. Returns 50.0 if the
    universe is too small or the stock lacks 127 rows of history.
    """
    new_return = weighted_rs_return(price_df['Close'])
    if new_return is None:
        return 50.0

    cache_df = pd.read_sql(
        "SELECT symbol, date, close FROM price_cache ORDER BY symbol, date",
        conn,
    )
    if cache_df.empty:
        return 50.0

    universe = {}
    for sym, grp in cache_df[cache_df['symbol'] != nse_symbol].groupby('symbol'):
        ret = weighted_rs_return(grp.sort_values('date')['close'])
        if ret is not None:
            universe[sym] = ret
    if not universe:
        return 50.0

    combined = pd.concat([pd.Series(universe), pd.Series({nse_symbol: new_return})])
    pct_rank = float(combined.rank(pct=True)[nse_symbol] * 100)
    return round(pct_rank, 1)
```

- [ ] **Step 5: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/fetcher.py sepa_screener/engine/adhoc.py tests/test_rs_rank.py
git commit -m "feat: IBD-style weighted 3/6/9/12m RS rank replaces 6m-only

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: VCP recency — grade the most recent swings

**Files:**
- Modify: `sepa_screener/engine/vcp.py:58-62`
- Test: `tests/test_vcp.py` (append)

**Interfaces:**
- Produces: `detect_vcp(df)` unchanged signature; when >4 swings, evaluates the LAST 4 chronologically.

- [ ] **Step 1: Write failing test**

Append to `tests/test_vcp.py`:

```python
def test_vcp_uses_most_recent_swings():
    """Old wide noise followed by recent clean contractions must be detected.

    Build 126 days: first ~60 days erratic large swings, last ~66 days three
    successively tighter pullbacks with shrinking volume.
    """
    import numpy as np
    import pandas as pd
    from sepa_screener.engine.vcp import detect_vcp

    rng = np.random.default_rng(42)
    # Erratic early phase: big alternating 15-20% swings
    early = []
    price = 100.0
    for i in range(60):
        price *= 1.18 if i % 8 < 4 else 0.85
        early.append(price)
    # Recent phase: contractions of ~12%, ~7%, ~3% around rising base
    recent = []
    base = early[-1]
    for amp, seg in [(0.12, 22), (0.07, 22), (0.03, 22)]:
        for i in range(seg):
            recent.append(base * (1 + amp * np.sin(np.pi * i / (seg - 1))))
        base = recent[-1]
    closes = np.array(early + recent)
    n = len(closes)
    vols = np.linspace(2_000_000, 500_000, n)  # contracting volume
    df = pd.DataFrame({
        'High': closes * 1.01,
        'Low': closes * 0.99,
        'Close': closes,
        'Volume': vols,
    }, index=pd.bdate_range('2025-01-01', periods=n))

    result = detect_vcp(df)
    assert result['contraction_count'] >= 2, (
        'recent tightening must register even after early noise'
    )
```

- [ ] **Step 2: Run, verify fails**

Run: `python -m pytest tests/test_vcp.py::test_vcp_uses_most_recent_swings -v`
Expected: FAIL under `swings[:4]` (grades the erratic early swings). If it passes by luck, tighten the early-phase noise amplitude until it fails, then proceed — the assertion must demonstrate the recency bug.

- [ ] **Step 3: Fix slice**

In `sepa_screener/engine/vcp.py` replace:

```python
    # If we have too many swings, keep only those with consistent alternation
    # Filter to only consider significant swings
    if len(swings) > 4:
        # Keep first 4 swings
        swings = swings[:4]
```

with:

```python
    # VCP contractions form into the pivot — grade the most recent swings
    if len(swings) > 4:
        swings = swings[-4:]
```

- [ ] **Step 4: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/engine/vcp.py tests/test_vcp.py
git commit -m "fix: VCP grades most recent 4 swings instead of oldest

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: Per-criterion Trend Template storage + honest UI checklist

**Files:**
- Modify: `sepa_screener/data/db.py` (DDL, migration, `upsert_score`)
- Modify: `sepa_screener/scheduler.py:180-192` (record dict)
- Modify: `sepa_screener/engine/adhoc.py:164-182` (record dict)
- Modify: `sepa_screener/app.py:357-372` (checklist render)
- Test: `tests/test_db.py` (append)

**Interfaces:**
- Produces: `daily_scores.criteria_json` TEXT column (nullable). `upsert_score` accepts optional `criteria_json` key (JSON dict of the 8 booleans from `check_trend_template`'s `criteria`). UI renders real pass/fail; falls back to count-based display for old rows.

- [ ] **Step 1: Write failing test**

Append to `tests/test_db.py`:

```python
def test_daily_scores_criteria_json_roundtrip():
    import json
    from sepa_screener.data.db import init_db, upsert_score, get_latest_scores

    conn = init_db(':memory:')
    criteria = {f'c{i}_x': (i % 2 == 0) for i in range(1, 9)}
    record = {
        'symbol': 'TCS', 'date': '2026-07-09',
        'score_momentum': 10, 'score_technical': 15, 'score_fundamental': 10,
        'score_company': 10, 'score_regime': 10, 'total_score': 55,
        'signal': 'WATCHLIST', 'trend_template_count': 4,
        'vcp_contractions': 1, 'vcp_confidence': 'LOW',
        'code33_quarters': 0, 'eps_surprise_pct': None, 'quality_flags': 0,
        'data_missing': 0, 'criteria_json': json.dumps(criteria),
    }
    upsert_score(conn, record)
    row = get_latest_scores(conn)[0]
    assert json.loads(row['criteria_json']) == criteria


def test_upsert_score_without_criteria_json_still_works():
    from sepa_screener.data.db import init_db, upsert_score, get_latest_scores

    conn = init_db(':memory:')
    record = {
        'symbol': 'INFY', 'date': '2026-07-09',
        'score_momentum': 0, 'score_technical': 0, 'score_fundamental': 0,
        'score_company': 10, 'score_regime': 5, 'total_score': 15,
        'signal': 'AVOID', 'trend_template_count': 2,
        'vcp_contractions': 0, 'vcp_confidence': 'LOW',
        'code33_quarters': 0, 'eps_surprise_pct': None, 'quality_flags': 0,
        'data_missing': 0,
    }
    upsert_score(conn, record)  # must not raise
    assert get_latest_scores(conn)[0]['criteria_json'] is None
```

- [ ] **Step 2: Run, verify fails**

Run: `python -m pytest tests/test_db.py -k criteria -v`
Expected: FAIL (no such column / KeyError)

- [ ] **Step 3: Implement DB side**

In `sepa_screener/data/db.py`:

(a) Add to `daily_scores` DDL after `data_missing INTEGER DEFAULT 0,`... i.e. new column line `criteria_json TEXT,` just before `UNIQUE(symbol, date)`.

(b) Add migration helper and call it inside `init_db` after `_maybe_migrate_kronos_pk(conn)`:

```python
def _maybe_add_criteria_json(conn: sqlite3.Connection) -> None:
    """Additive migration: criteria_json column on daily_scores."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='daily_scores'"
    ).fetchone()
    if row is None:
        return  # DDL will create with the column
    cols = [r[1] for r in conn.execute("PRAGMA table_info(daily_scores)").fetchall()]
    if 'criteria_json' not in cols:
        conn.execute("ALTER TABLE daily_scores ADD COLUMN criteria_json TEXT")
        conn.commit()
```

(c) In `upsert_score`, make the key optional and persist it:

```python
def upsert_score(conn: sqlite3.Connection, record: dict) -> None:
    record = {**record}
    record.setdefault('criteria_json', None)
    conn.execute("""
        INSERT OR REPLACE INTO daily_scores
        (symbol, date, score_momentum, score_technical, score_fundamental,
         score_company, score_regime, total_score, signal, trend_template_count,
         vcp_contractions, vcp_confidence, code33_quarters, eps_surprise_pct,
         quality_flags, data_missing, criteria_json)
        VALUES (:symbol,:date,:score_momentum,:score_technical,:score_fundamental,
                :score_company,:score_regime,:total_score,:signal,:trend_template_count,
                :vcp_contractions,:vcp_confidence,:code33_quarters,:eps_surprise_pct,
                :quality_flags,:data_missing,:criteria_json)
    """, record)
    conn.commit()
```

- [ ] **Step 4: Producers write it**

In `sepa_screener/scheduler.py`, in the `record = {...}` dict inside `run_pipeline`, add:

```python
                'criteria_json': json.dumps(trend_result['criteria']),
```

and add `import json` at the top of the file.

In `sepa_screener/engine/adhoc.py`, in the `record = {...}` dict inside `analyze_stock`, add the same line and `import json` at the top.

- [ ] **Step 5: UI renders real booleans**

In `sepa_screener/app.py`, replace the checklist block in `_render_detail` (currently `tt_count = row.get(...)` through the `for i, label ...` loop):

```python
        st.markdown('**Trend Template (8 Criteria)**')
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
        criteria_raw = row.get('criteria_json')
        if criteria_raw:
            passed = list(json.loads(criteria_raw).values())
            for label, ok in zip(criteria_labels, passed):
                st.markdown(f"{'✅' if ok else '❌'} {label}")
        else:
            tt_count = row.get('trend_template_count', 0)
            st.markdown(f"{tt_count}/8 criteria met "
                        "(per-criterion detail available after next data refresh)")
```

Add `import json` to `app.py` imports. Note: `check_trend_template` builds `criteria` as an insertion-ordered dict c1→c8, so `zip(labels, values)` aligns.

- [ ] **Step 6: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/db.py sepa_screener/scheduler.py sepa_screener/engine/adhoc.py sepa_screener/app.py tests/test_db.py
git commit -m "feat: persist per-criterion trend template booleans, honest UI checklist

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: run_log honesty

**Files:**
- Modify: `sepa_screener/data/db.py:215-221` (`log_run_complete`)
- Test: `tests/test_db.py` (append)

**Interfaces:**
- Produces: `log_run_complete(conn, run_id, stocks_processed, errors)` — status becomes `'completed_with_errors'` when `errors` nonempty, `'success'` otherwise.

- [ ] **Step 1: Write failing test**

```python
def test_log_run_complete_status_reflects_errors():
    from sepa_screener.data.db import init_db, log_run_start, log_run_complete, get_last_run_info

    conn = init_db(':memory:')
    rid = log_run_start(conn)
    log_run_complete(conn, rid, 490, ['TCS', 'INFY'])
    assert get_last_run_info(conn)['status'] == 'completed_with_errors'

    rid2 = log_run_start(conn)
    log_run_complete(conn, rid2, 500, [])
    assert get_last_run_info(conn)['status'] == 'success'
```

- [ ] **Step 2: Run, verify fails; implement**

Run: `python -m pytest tests/test_db.py::test_log_run_complete_status_reflects_errors -v` → FAIL.

Replace status literal in `log_run_complete`:

```python
def log_run_complete(conn: sqlite3.Connection, run_id: int,
                     stocks_processed: int, errors: list) -> None:
    status = 'completed_with_errors' if errors else 'success'
    conn.execute(
        "UPDATE run_log SET completed_at=?, status=?, stocks_processed=?, errors=? WHERE id=?",
        (datetime.now().isoformat(), status, stocks_processed, json.dumps(errors), run_id)
    )
    conn.commit()
```

- [ ] **Step 3: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/db.py tests/test_db.py
git commit -m "fix: run_log status reports completed_with_errors

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: HF Dataset sync module

**Files:**
- Create: `sepa_screener/data/sync.py`
- Test: `tests/test_sync.py` (create)
- Modify: none

**Interfaces:**
- Produces:
  - `download_latest_db(dest_path: str) -> bool` — pulls newest `sepa.db` from HF Dataset `$SEPA_DATASET_REPO` into `dest_path`; returns False (no exception) when env unset, network down, or copy fails (e.g. Windows file lock).
  - `upload_db(src_path: str) -> None` — uploads to the same Dataset; raises on failure (nightly job must fail loudly).
- Consumes: env `HF_TOKEN`, `SEPA_DATASET_REPO`.

- [ ] **Step 1: Add dependency**

Run: `pip install huggingface_hub`
(Will be pinned in `requirements.txt` in Task 12.)

- [ ] **Step 2: Write failing tests (mock huggingface_hub)**

Create `tests/test_sync.py`:

```python
from unittest.mock import patch, MagicMock


def test_download_returns_false_without_repo_env(monkeypatch, tmp_path):
    monkeypatch.delenv('SEPA_DATASET_REPO', raising=False)
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)
    assert sync.download_latest_db(str(tmp_path / 'sepa.db')) is False


def test_download_copies_cached_file(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)

    src = tmp_path / 'cached.db'
    src.write_bytes(b'dbdata')
    dest = tmp_path / 'sepa.db'
    with patch.object(sync, 'hf_hub_download', return_value=str(src)) as dl:
        assert sync.download_latest_db(str(dest)) is True
    assert dest.read_bytes() == b'dbdata'
    dl.assert_called_once()


def test_download_swallows_network_errors(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)
    with patch.object(sync, 'hf_hub_download', side_effect=OSError('offline')):
        assert sync.download_latest_db(str(tmp_path / 'sepa.db')) is False


def test_upload_calls_hf_api(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    monkeypatch.setenv('HF_TOKEN', 'hf_dummy')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)

    src = tmp_path / 'sepa.db'
    src.write_bytes(b'x')
    api = MagicMock()
    with patch.object(sync, 'HfApi', return_value=api):
        sync.upload_db(str(src))
    api.upload_file.assert_called_once_with(
        path_or_fileobj=str(src),
        path_in_repo='sepa.db',
        repo_id='user/sepa-data',
        repo_type='dataset',
    )
```

- [ ] **Step 3: Run, verify fails**

Run: `python -m pytest tests/test_sync.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 4: Implement**

Create `sepa_screener/data/sync.py`:

```python
"""Sync sepa.db with a Hugging Face Dataset repo.

Nightly GitHub Actions job calls upload_db(); the Streamlit Space calls
download_latest_db() on startup / refresh. Both are no-ops-with-log when
SEPA_DATASET_REPO is unset so local development keeps working offline.
"""
import os
import shutil
import logging

from huggingface_hub import hf_hub_download, HfApi

logger = logging.getLogger(__name__)

DB_FILENAME = 'sepa.db'


def _repo_id() -> str:
    return os.environ.get('SEPA_DATASET_REPO', '')


def download_latest_db(dest_path: str) -> bool:
    """Download newest sepa.db from the HF Dataset into dest_path.

    Returns True when dest_path now holds the latest version, False on any
    failure (unset env, network error, file lock). Never raises.
    """
    repo_id = _repo_id()
    if not repo_id:
        logger.info('SEPA_DATASET_REPO unset — skipping DB download')
        return False
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=DB_FILENAME,
            repo_type='dataset',
            token=os.environ.get('HF_TOKEN') or None,
        )
        shutil.copyfile(cached, dest_path)
        logger.info('Downloaded latest %s from %s', DB_FILENAME, repo_id)
        return True
    except Exception as exc:
        logger.warning('DB download failed: %s', exc)
        return False


def upload_db(src_path: str) -> None:
    """Upload sepa.db to the HF Dataset. Raises on failure — the nightly
    job must fail loudly rather than silently serve stale data."""
    repo_id = _repo_id()
    if not repo_id:
        raise RuntimeError('SEPA_DATASET_REPO env var is required for upload')
    api = HfApi(token=os.environ.get('HF_TOKEN') or None)
    api.upload_file(
        path_or_fileobj=src_path,
        path_in_repo=DB_FILENAME,
        repo_id=repo_id,
        repo_type='dataset',
    )
```

Note for implementer: tests reload the module, so read env at call time via `_repo_id()`, not at import time (as written above).

- [ ] **Step 5: Run suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/sync.py tests/test_sync.py
git commit -m "feat: HF Dataset sync module for sepa.db transport

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 10: App rework — drop in-process scheduler, add data sync UI

**Files:**
- Modify: `sepa_screener/app.py`
- Test: manual smoke run (Streamlit UI; no unit tests for layout)

**Interfaces:**
- Consumes: `download_latest_db` from Task 9.
- Produces: app that never starts APScheduler; data arrives via HF Dataset pull.

- [ ] **Step 1: Remove scheduler wiring**

In `sepa_screener/app.py`:

(a) Delete the import line `from sepa_screener.scheduler import start_scheduler, run_pipeline` and the whole `get_scheduler` cached function.

(b) Add import: `from sepa_screener.data.sync import download_latest_db`.

(c) Replace `get_db` so the freshest DB is pulled once per cache window:

```python
@st.cache_resource(ttl=3600)
def get_db():
    download_latest_db(str(DB_PATH))  # no-op locally without env vars
    return init_db(str(DB_PATH))
```

(d) In `main()`, delete `scheduler = get_scheduler()` and the whole sidebar “Pipeline” block (`st.subheader('Pipeline')` through the `Run Now` button + rerun). Replace with:

```python
        st.divider()
        st.subheader('Data')
        if run_info and run_info.get('run_date'):
            st.caption(f"Data as of: {run_info['run_date']}")
        if st.button('⟳ Check for newer data'):
            get_db.clear()
            st.rerun()
```

Note: `run_info` is computed before the sidebar today (`run_info = get_last_run_info(conn)` at top of `main`) — keep that ordering, or move the sidebar block after it.

(e) Two label fixes while in this file:
- Stale-data warning: change `timedelta(hours=24)` to `timedelta(hours=96)` so weekends don't trigger it (nightly job runs Mon–Fri only).
- In `_render_detail`, change the line `st.markdown(f"**EPS Surprise (YoY):** {surprise:+.1f}%")` to `st.markdown(f"**EPS YoY growth:** {surprise:+.1f}%")` — the metric is YoY growth, not surprise vs estimates.

- [ ] **Step 2: Smoke test locally**

Run (PowerShell):

```powershell
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
streamlit run sepa_screener/app.py --server.headless true --server.port 8511
```

Verify: app boots, both tabs render, sidebar shows “Data as of”, no APScheduler thread in logs, “Check for newer data” button reruns without error (logs `SEPA_DATASET_REPO unset — skipping DB download`). Stop the server.

- [ ] **Step 3: Full suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/app.py
git commit -m "feat: app pulls data from HF Dataset, drops in-process scheduler

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 11: Kronos tab — latest scan date, full table, filters

**Files:**
- Modify: `sepa_screener/data/db.py` (add `get_latest_scan_results`)
- Modify: `sepa_screener/app.py` (`_render_kronos_scan_tab`)
- Test: `tests/test_kronos_db.py` (append)

**Interfaces:**
- Produces: `get_latest_scan_results(conn) -> tuple[list[dict], Optional[str]]` — all rows for the most recent `forecast_date` having `pred_len=20` (joined with 60d, names, last close; same row shape as existing `get_scan_results`), plus that date. Existing `get_scan_results` stays (still used by manual fallback path if referenced elsewhere).

- [ ] **Step 1: Write failing test**

Append to `tests/test_kronos_db.py`:

```python
def test_get_latest_scan_results_uses_most_recent_date():
    import pandas as pd
    from sepa_screener.data.db import init_db, get_latest_scan_results

    conn = init_db(':memory:')
    fdf = pd.DataFrame({'close': [100.0]}, index=pd.bdate_range('2026-07-10', periods=1))
    fjson = fdf.to_json(orient='split', date_format='iso')
    rows = [
        ('OLD', '2026-07-01', 20, 9.0, 'UP', fjson),
        ('NEW1', '2026-07-08', 20, 5.0, 'UP', fjson),
        ('NEW2', '2026-07-08', 20, -2.0, 'DOWN', fjson),
        ('NEW1', '2026-07-08', 60, 11.0, 'UP', fjson),
    ]
    conn.executemany(
        "INSERT INTO kronos_forecasts VALUES (?,?,?,?,?,?)", rows)
    conn.commit()

    results, scan_date = get_latest_scan_results(conn)
    assert scan_date == '2026-07-08'
    assert [r['symbol'] for r in results] == ['NEW1', 'NEW2']  # ranked by 20d return
    assert results[0]['ret_60d'] == 11.0


def test_get_latest_scan_results_empty_db():
    from sepa_screener.data.db import init_db, get_latest_scan_results
    conn = init_db(':memory:')
    results, scan_date = get_latest_scan_results(conn)
    assert results == [] and scan_date is None
```

- [ ] **Step 2: Run, verify fails; implement**

Run: `python -m pytest tests/test_kronos_db.py -k latest_scan -v` → FAIL (ImportError).

Add to `sepa_screener/data/db.py` (below `get_scan_results`):

```python
def get_latest_scan_results(conn: sqlite3.Connection) -> tuple[list[dict], Optional[str]]:
    """All scan rows for the most recent forecast_date (pred_len=20),
    ranked by 20-day projected return. Returns ([], None) when no scans."""
    row = conn.execute(
        "SELECT MAX(forecast_date) FROM kronos_forecasts WHERE pred_len=20"
    ).fetchone()
    scan_date = row[0] if row else None
    if scan_date is None:
        return [], None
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
    """, (scan_date,)).fetchall()
    return [dict(r) for r in rows], scan_date
```

- [ ] **Step 3: Rework the tab UI**

In `sepa_screener/app.py`, update imports (`get_latest_scan_results` instead of `get_scan_results`) and replace `_render_kronos_scan_tab` body after the `force` checkbox:

```python
    results, scan_date = get_latest_scan_results(conn)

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
        st.rerun()

    if not results:
        st.info('No scan results yet. The nightly job populates this tab automatically.')
        return

    st.caption(f'Scan date: {scan_date} · {len(results)} stocks')

    fcol1, fcol2 = st.columns(2)
    with fcol1:
        dir_filter = st.selectbox('Direction (20d)', ['All', 'UP', 'DOWN'],
                                  key='kronos_dir_filter')
    with fcol2:
        min_ret = st.number_input('Min 20d return %', value=-100.0, step=1.0,
                                  key='kronos_min_ret')

    filtered = [
        r for r in results
        if (dir_filter == 'All' or r['dir_20d'] == dir_filter)
        and (r['ret_20d'] is not None and r['ret_20d'] >= min_ret)
    ]

    st.subheader(f'Top 10 — Ranked by 20-Day Projected Return')
    _render_scan_table(filtered[:_SCAN_TOP_N])

    with st.expander(f'Full results ({len(filtered)} stocks)'):
        _render_scan_table(filtered)
```

Remove the now-dead `cached_results = get_scan_results(...)` line and the old bottom `if cached_results:` block. If `get_scan_results` has no remaining callers after this, delete it from `db.py` and drop its import.

- [ ] **Step 4: Smoke test**

Same Streamlit launch as Task 10 Step 2. Kronos tab shows latest scan (local DB has 2026-06 scan data) with filters working — confirms date no longer today-keyed.

- [ ] **Step 5: Full suite + commit**

```bash
python -m pytest tests -q
git add sepa_screener/data/db.py sepa_screener/app.py tests/test_kronos_db.py
git commit -m "feat: Kronos tab shows latest scan with filters and full table

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 12: Nightly entry script + requirements.txt

**Files:**
- Create: `scripts/run_nightly.py`
- Create: `requirements.txt`
- Test: `tests/test_run_nightly.py` (create)

**Interfaces:**
- Consumes: `run_pipeline` (`sepa_screener/scheduler.py`), `scan_nse500`, `init_db`, `upload_db`.
- Produces: `python scripts/run_nightly.py` — full nightly run; exits nonzero on fatal error. `--skip-kronos` flag for a fast pipeline-only run.

- [ ] **Step 1: Write failing test**

Create `tests/test_run_nightly.py`:

```python
from unittest.mock import patch, MagicMock


def test_nightly_runs_pipeline_scan_upload(tmp_path):
    from scripts.run_nightly import main

    conn = MagicMock()
    with patch('scripts.run_nightly.run_pipeline') as pipeline, \
         patch('scripts.run_nightly.init_db', return_value=conn) as initdb, \
         patch('scripts.run_nightly.scan_nse500',
               return_value=iter([(1, 2, 'TCS'), (2, 2, 'INFY')])) as scan, \
         patch('scripts.run_nightly.upload_db') as upload:
        main([])
    pipeline.assert_called_once()
    scan.assert_called_once()
    assert scan.call_args.kwargs.get('force') is True
    upload.assert_called_once()


def test_nightly_skip_kronos_flag():
    conn = MagicMock()
    from scripts.run_nightly import main
    with patch('scripts.run_nightly.run_pipeline'), \
         patch('scripts.run_nightly.init_db', return_value=conn), \
         patch('scripts.run_nightly.scan_nse500') as scan, \
         patch('scripts.run_nightly.upload_db'):
        main(['--skip-kronos'])
    scan.assert_not_called()
```

- [ ] **Step 2: Run, verify fails; implement**

Run: `python -m pytest tests/test_run_nightly.py -v` → FAIL (no module).

Create `scripts/__init__.py` (empty) and `scripts/run_nightly.py`:

```python
"""Nightly job: SEPA pipeline -> Kronos NSE500 scan -> upload DB to HF Dataset.

Run by GitHub Actions (see .github/workflows/nightly.yml). Exits nonzero on
fatal errors so the workflow run shows red.
"""
import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sepa_screener.scheduler import run_pipeline, DB_PATH
from sepa_screener.data.db import init_db
from sepa_screener.engine.kronos_scan import scan_nse500
from sepa_screener.data.sync import upload_db

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('nightly')


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-kronos', action='store_true',
                        help='run SEPA pipeline + upload only')
    args = parser.parse_args(argv)

    logger.info('=== SEPA pipeline ===')
    run_pipeline()

    if not args.skip_kronos:
        logger.info('=== Kronos NSE500 scan ===')
        conn = init_db(str(DB_PATH))
        for done, total, sym in scan_nse500(conn, force=True):
            if done % 25 == 0 or done == total:
                logger.info('Kronos scan progress: %d/%d (%s)', done, total, sym)

    logger.info('=== Upload DB ===')
    upload_db(str(DB_PATH))
    logger.info('Nightly run complete')


if __name__ == '__main__':
    main(sys.argv[1:])
```

- [ ] **Step 3: Create requirements.txt**

```
streamlit>=1.35
plotly>=5.20
pandas>=2.0
numpy>=1.26
scipy>=1.11
yfinance>=0.2.40
requests>=2.31
beautifulsoup4>=4.12
apscheduler>=3.10
pytz
huggingface_hub>=0.23
torch>=2.2
einops
safetensors
matplotlib
tqdm
pytest>=8.0
```

(torch/einops/safetensors/matplotlib/tqdm cover `third_party/kronos/model` imports; verify against `third_party/kronos/requirements.txt` and add anything missing that `model/` actually imports — check with `grep -h "^import\|^from" third_party/kronos/model/*.py`.)

- [ ] **Step 4: Run suite + commit**

```bash
python -m pytest tests -q
git add scripts/ requirements.txt
git commit -m "feat: nightly entry script and pinned requirements

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 13: GitHub Actions workflows + vendor Kronos model code

**Files:**
- Create: `.github/workflows/nightly.yml`
- Create: `.github/workflows/ci.yml`
- Modify: `.gitignore` (un-ignore `third_party/kronos/model`)
- Create: `README.md` (repo README with HF Space front matter — the Space is a mirror of this repo)

**Interfaces:**
- Consumes: `scripts/run_nightly.py`, repo secrets `HF_TOKEN`, repo variables `SEPA_DATASET_REPO`, `HF_SPACE_REPO` (set in Task 14).
- Produces: nightly cron 12:00 UTC Mon–Fri (17:30 IST); CI on push runs pytest and mirrors `main` to the HF Space.

- [ ] **Step 1: Track Kronos model code**

`third_party/` is fully gitignored. Replace the `third_party/` line in `.gitignore` with:

```
third_party/*
!third_party/kronos
third_party/kronos/*
!third_party/kronos/model/
!third_party/kronos/LICENSE
!third_party/kronos/requirements.txt
```

Run:

```bash
git add third_party/kronos/model third_party/kronos/LICENSE third_party/kronos/requirements.txt .gitignore
git status --short   # confirm only model/ code (~a few 100 KB), no weights/figures
```

If `git status` shows anything larger than ~1 MB from `third_party/`, stop and tighten the ignore patterns instead of committing.

- [ ] **Step 2: Create `.github/workflows/ci.yml`**

```yaml
name: CI
on:
  push:
    branches: [main, master]
  workflow_dispatch:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: pip
      - run: pip install -r requirements.txt
      - run: python -m pytest tests -q

  sync-space:
    needs: test
    if: github.ref == 'refs/heads/main' || github.ref == 'refs/heads/master'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - name: Push to HF Space
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          HF_SPACE_REPO: ${{ vars.HF_SPACE_REPO }}
        run: |
          git push --force \
            "https://oauth2:${HF_TOKEN}@huggingface.co/spaces/${HF_SPACE_REPO}" \
            HEAD:main
```

- [ ] **Step 3: Create `.github/workflows/nightly.yml`**

```yaml
name: Nightly SEPA + Kronos run
on:
  schedule:
    - cron: '0 12 * * 1-5'   # 17:30 IST, Mon-Fri (after NSE close)
  workflow_dispatch:
    inputs:
      skip_kronos:
        description: 'Skip Kronos scan (pipeline only)'
        type: boolean
        default: false

jobs:
  nightly:
    runs-on: ubuntu-latest
    timeout-minutes: 300
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: pip
      - run: pip install -r requirements.txt
      - run: python -m pytest tests -q
      - name: Run nightly pipeline + scan + upload
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
          SEPA_DATASET_REPO: ${{ vars.SEPA_DATASET_REPO }}
        run: |
          FLAGS=""
          if [ "${{ inputs.skip_kronos }}" = "true" ]; then FLAGS="--skip-kronos"; fi
          python scripts/run_nightly.py $FLAGS
```

- [ ] **Step 4: Create `README.md`**

```markdown
---
title: SEPA Screener
emoji: 📈
colorFrom: green
colorTo: gray
sdk: streamlit
app_file: sepa_screener/app.py
pinned: false
---

# SEPA Screener — NSE India

Minervini SEPA momentum screener + Kronos-mini AI price forecasts for NSE 500.

- **Tab 1 — SEPA Momentum:** composite 0-100 score (trend template, VCP,
  Code 33 fundamentals, market regime), refreshed nightly.
- **Tab 2 — Kronos Scan:** 20-day and 60-day Kronos-mini forecasts, all
  NSE 500 stocks, ranked by projected return.
- **Ad-hoc:** analyze any NSE symbol on demand.

Data pipeline runs nightly at 17:30 IST via GitHub Actions and publishes
`sepa.db` to a Hugging Face Dataset; this Space pulls the latest DB.

Set Space variables: `SEPA_DATASET_REPO` (and secret `HF_TOKEN` if the
dataset is private).

**Not financial advice.** Forecasts are probabilistic model output.
```

- [ ] **Step 5: Commit**

```bash
python -m pytest tests -q
git add .github .gitignore README.md third_party/kronos/model third_party/kronos/LICENSE third_party/kronos/requirements.txt
git commit -m "feat: CI + nightly workflows, vendor kronos model code, Space README

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 14: Publish — scrub history, GitHub repo, HF Dataset + Space  ⚠️ CHECKPOINT

**Files:** none (operations task)

**Interfaces:**
- Consumes: everything prior; user-provided HF write token.
- Produces: public GitHub repo with clean history; HF Dataset repo; HF Space building; secrets/variables wired.

> **STOP — user input required before this task:** Hugging Face write token
> (create at https://huggingface.co/settings/tokens, type "Write") and HF
> username. Also confirm repo name (default `sepa-screener`). Do not paste
> the token into any file; set it only via `gh secret set` and HF Space
> secrets. This task rewrites git history (destructive) — confirm with user
> immediately before Step 2.

- [ ] **Step 1: Preflight**

```bash
python -m pytest tests -q          # green
git status --short                  # clean tree (stash/commit strays)
git count-objects -vH               # note size before scrub
```

- [ ] **Step 2: Scrub large/private blobs from history (destructive — confirm first)**

```bash
pip install git-filter-repo
git filter-repo --force --invert-paths \
  --path sepa_screener/sepa.db \
  --path-glob '*.png' \
  --path-glob '*.xlsx'
git count-objects -vH               # confirm shrink (was ~68MB+ of DB blobs)
```

Note: `git filter-repo` removes remotes (none configured) and rewrites all commit hashes. Untracked working-tree files (xlsx/png analysis leftovers) are unaffected and stay local — they're ignored/untracked so they won't be pushed.

- [ ] **Step 3: Create public GitHub repo and push**

```bash
gh repo create sepa-screener --public --source=. --remote=origin --push
gh repo view --web=false
```

Default branch = current branch (`master`). Confirm CI workflow triggers and `test` job passes: `gh run watch`.

- [ ] **Step 4: Create HF Dataset + Space (python, HF_TOKEN in env only)**

```python
# run as: python scripts/setup_hf.py  (create this throwaway or run inline)
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ['HF_TOKEN'])
user = api.whoami()['name']
api.create_repo(f'{user}/sepa-screener-data', repo_type='dataset', private=True)
api.create_repo(f'{user}/sepa-screener', repo_type='space',
                space_sdk='streamlit', private=False)
api.add_space_secret(f'{user}/sepa-screener', 'HF_TOKEN', os.environ['HF_TOKEN'])
api.add_space_variable(f'{user}/sepa-screener', 'SEPA_DATASET_REPO',
                       f'{user}/sepa-screener-data')
print('dataset:', f'{user}/sepa-screener-data')
print('space:  ', f'{user}/sepa-screener')
```

- [ ] **Step 5: Wire GitHub secrets/variables**

```bash
gh secret set HF_TOKEN            # paste token at prompt
gh variable set SEPA_DATASET_REPO --body "<user>/sepa-screener-data"
gh variable set HF_SPACE_REPO --body "<user>/sepa-screener"
```

- [ ] **Step 6: Seed the Dataset with current local DB + trigger Space sync**

```powershell
$env:SEPA_DATASET_REPO = '<user>/sepa-screener-data'
$env:HF_TOKEN = '<token>'    # session only, never committed
python -c "from sepa_screener.data.sync import upload_db; upload_db('sepa_screener/sepa.db')"
```

Then re-run CI to mirror code to the Space: `gh workflow run ci.yml && gh run watch`.

- [ ] **Step 7: Verify Space builds and serves**

Open `https://huggingface.co/spaces/<user>/sepa-screener` — build logs clean, app loads, both tabs render with seeded data, sidebar shows “Data as of”.

---

### Task 15: End-to-end verification

**Files:** none

- [ ] **Step 1: Trigger nightly manually (pipeline-only first, fast)**

```bash
gh workflow run nightly.yml -f skip_kronos=true
gh run watch
```

Expected: green; Dataset gets a fresh `sepa.db` commit (check dataset repo page's commit history).

- [ ] **Step 2: Full nightly (Kronos included)**

```bash
gh workflow run nightly.yml
gh run watch
```

Expected: green within ~2.5h; run log shows Kronos progress lines up to 500/500.

- [ ] **Step 3: Verify Space picks up fresh data**

In the Space UI: click “⟳ Check for newer data” → “Data as of” shows today; Kronos tab scan date shows today; ad-hoc analysis of e.g. `TCS` returns score + criteria checklist with real booleans; ad-hoc Kronos forecast button produces a chart (proves torch works in the Space).

- [ ] **Step 4: Confirm cron is armed**

`gh api repos/{owner}/sepa-screener/actions/workflows` — nightly workflow `state: active`. Done: report Space URL + dataset repo + nightly schedule to user.
