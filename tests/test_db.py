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
    assert info['status'] == 'completed_with_errors'

def test_log_run_complete_status_reflects_errors():
    from sepa_screener.data.db import init_db, log_run_start, log_run_complete, get_last_run_info

    conn = init_db(':memory:')
    rid = log_run_start(conn)
    log_run_complete(conn, rid, 490, ['TCS', 'INFY'])
    assert get_last_run_info(conn)['status'] == 'completed_with_errors'

    rid2 = log_run_start(conn)
    log_run_complete(conn, rid2, 500, [])
    assert get_last_run_info(conn)['status'] == 'success'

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


def test_criteria_json_empty_dict_roundtrips_as_empty_string():
    import json
    from sepa_screener.data.db import init_db, upsert_score, get_latest_scores

    conn = init_db(':memory:')
    record = {
        'symbol': 'NEWCO', 'date': '2026-07-09',
        'score_momentum': 0, 'score_technical': 0, 'score_fundamental': 0,
        'score_company': 10, 'score_regime': 5, 'total_score': 15,
        'signal': 'AVOID', 'trend_template_count': 0,
        'vcp_contractions': 0, 'vcp_confidence': 'LOW',
        'code33_quarters': 0, 'eps_surprise_pct': None, 'quality_flags': 0,
        'data_missing': 0, 'criteria_json': json.dumps({}),
    }
    upsert_score(conn, record)
    row = get_latest_scores(conn)[0]
    assert row['criteria_json'] == '{}'
    assert json.loads(row['criteria_json']) == {}
