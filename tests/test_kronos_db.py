import pandas as pd
import pytest
from sepa_screener.data.db import init_db, upsert_kronos_forecast, get_kronos_forecast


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


def test_get_kronos_forecast_returns_none_when_no_data():
    conn = init_db(":memory:")
    assert get_kronos_forecast(conn, 'MISSING') is None


def test_upsert_and_get_roundtrip():
    conn = init_db(":memory:")
    result = _make_result()
    upsert_kronos_forecast(conn, 'TCS', result)
    retrieved = get_kronos_forecast(conn, 'TCS')
    assert retrieved is not None
    assert retrieved['direction'] == 'UP'
    assert retrieved['expected_return_pct'] == 2.5
    assert retrieved['pred_len'] == 20          # was 5
    assert len(retrieved['forecast_df']) == 20   # was 5


def test_upsert_overwrites_existing():
    conn = init_db(":memory:")
    result1 = _make_result()
    upsert_kronos_forecast(conn, 'TCS', result1)

    result2 = _make_result(direction='DOWN', ret=-1.2)
    upsert_kronos_forecast(conn, 'TCS', result2)

    retrieved = get_kronos_forecast(conn, 'TCS')
    assert retrieved['direction'] == 'DOWN'
    assert retrieved['expected_return_pct'] == -1.2


def test_get_different_symbols_independent():
    conn = init_db(":memory:")
    r1 = _make_result()
    r2 = _make_result()
    r2['direction'] = 'DOWN'
    r2['expected_return_pct'] = -3.0
    upsert_kronos_forecast(conn, 'TCS', r1)
    upsert_kronos_forecast(conn, 'INFY', r2)

    assert get_kronos_forecast(conn, 'TCS')['direction'] == 'UP'
    assert get_kronos_forecast(conn, 'INFY')['direction'] == 'DOWN'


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


def test_get_scan_results_handles_missing_60d():
    conn = init_db(':memory:')
    conn.execute("INSERT OR IGNORE INTO stocks VALUES (?,?,?,?,?)",
                 ('TCS', 'Tata Consultancy', 'IT', 'IT', 'B'))
    conn.commit()
    upsert_kronos_forecast(conn, 'TCS', _make_result(pred_len=20, ret=5.0))
    # No 60d forecast inserted
    results = get_scan_results(conn, top_n=10)
    assert len(results) == 1
    assert results[0]['symbol'] == 'TCS'
    assert results[0]['ret_20d'] == 5.0
    assert results[0]['ret_60d'] is None  # LEFT JOIN returns None
    assert results[0]['dir_60d'] is None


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
