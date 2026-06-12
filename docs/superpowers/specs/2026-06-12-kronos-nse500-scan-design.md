# Kronos NSE 500 Bulk Scan — Design Spec

**Date:** 2026-06-12  
**Status:** Approved

## Overview

New "Kronos Scan" tab in the Streamlit dashboard that scans all NSE 500 stocks using Kronos-mini, forecasts 20-day and 60-day price trajectories, and surfaces the top 10 stocks with highest projected short-term (20d) upside.

---

## Architecture

### New file: `sepa_screener/engine/kronos_scan.py`

Owns all scan logic. No UI code.

**Public API:**

```python
def scan_nse500(
    conn: sqlite3.Connection,
    pred_lens: list[int] = [20, 60],
    force: bool = False,
    top_n: int = 10,
) -> Generator[tuple[int, int, str], None, list[dict]]:
    """
    Generator. Yields (done, total, current_symbol) progress tuples.
    After exhaustion, return value (via StopIteration.value) is the
    top_n ranked results list.
    """
```

**Scan logic per symbol:**
1. For each `pred_len` in `pred_lens`:
   - If `force=False`: check `kronos_forecasts` table for today's row with this `pred_len` → skip if found
   - Else: call `get_price_history(conn, symbol)`
   - If `len(rows) < 60`: skip (insufficient history), log warning
   - Call `forecast(rows, pred_len)` → if result not None, call `upsert_kronos_forecast(conn, symbol, result)`
2. Yield `(done_count, total, symbol)` after each symbol completes

**Result assembly:**
- Query `kronos_forecasts` for today, both pred_lens, JOIN to `stocks` for sector
- Pivot to one row per symbol: `{symbol, name, sector, last_close, ret_20d, dir_20d, ret_60d, dir_60d}`
- Sort by `ret_20d` descending
- Return top N rows

### Modified file: `sepa_screener/app.py`

Add "Kronos Scan" tab alongside existing tabs.

**Tab UI elements:**
- "Run Scan (NSE 500)" button
- "Force refresh today's cache" checkbox (passes `force=True`)
- Live progress: `st.progress(done/total)` + `st.empty()` showing `"Scanning: {symbol} ({done}/{total})"`
- On completion: `st.dataframe` with rich columns (see below)
- If cached results exist for today (both pred_lens present): show table immediately without scanning

---

## Data Model

**Schema migration required.** Current `kronos_forecasts` PK is `(symbol, forecast_date)` — does not include `pred_len`. Inserting both 20d and 60d rows for the same symbol on the same day would conflict. The PK must be widened.

Migration in `db.py` DDL (and applied at init time via `init_db`):

```sql
-- Drop and recreate with wider PK (SQLite cannot ALTER PRIMARY KEY)
-- Existing single-pred_len rows are preserved via INSERT OR IGNORE into new table
CREATE TABLE IF NOT EXISTS kronos_forecasts_v2 (
    symbol        TEXT,
    forecast_date TEXT,
    pred_len      INTEGER,
    expected_return_pct REAL,
    direction     TEXT,
    forecast_json TEXT,
    PRIMARY KEY (symbol, forecast_date, pred_len)
);
```

Migration script runs once: copies existing rows from `kronos_forecasts` → `kronos_forecasts_v2`, drops old table, renames new table. Applied in `init_db()` so it runs automatically on next app start.

`get_kronos_forecast(conn, symbol)` in `db.py` updated to accept optional `pred_len` arg (default 20 for backward compat). New helper `get_kronos_forecast_by_len(conn, symbol, pred_len)` added for explicit lookup.

---

## Results Table Columns

| Column | Source |
|---|---|
| Symbol | `kronos_forecasts.symbol` |
| Name | `stocks.name` |
| Sector | `stocks.sector` |
| Last Close | `forecast_json` last historical close |
| 20d Return % | `expected_return_pct` where `pred_len=20` |
| 20d Direction | `direction` where `pred_len=20` |
| 60d Return % | `expected_return_pct` where `pred_len=60` |
| 60d Direction | `direction` where `pred_len=60` |

Sorted by **20d Return %** descending. Top 10 shown.

---

## Edge Cases

| Scenario | Handling |
|---|---|
| Symbol in NSE 500, no price data in DB | Skip silently, log warning |
| `len(price_rows) < 60` | Skip, log warning |
| `forecast()` returns None | Skip, no cache entry written; retried on next scan |
| `get_nifty500_symbols()` fails | Show error in tab, abort scan |
| Scan interrupted mid-run | Resume picks up from uncached symbols (cache+resume) |
| Both pred_lens not yet cached | Show partial table if 20d cached but not 60d (60d column blank) |

---

## Performance

- ~500 stocks × 2 pred_lens × ~5s inference = ~80 min cold scan
- Same-day re-visits: instant (all cached)
- Cache+resume: interrupted scan restarts from where it left off
- Streamlit UI remains responsive via generator drain loop (yields control per symbol)

---

## Files Changed

| File | Change |
|---|---|
| `sepa_screener/engine/kronos_scan.py` | **New** — scan logic, result assembly |
| `sepa_screener/data/db.py` | **Modify** — schema migration (widen PK), update `get_kronos_forecast`, add `get_kronos_forecast_by_len` |
| `sepa_screener/app.py` | **Modify** — add "Kronos Scan" tab |

Schema migration runs automatically via `init_db()` on next app start.
