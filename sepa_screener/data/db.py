import sqlite3
import json
import pandas as pd
from io import StringIO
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

CREATE TABLE IF NOT EXISTS kronos_forecasts (
    symbol TEXT,
    forecast_date TEXT,
    pred_len INTEGER,
    expected_return_pct REAL,
    direction TEXT,
    forecast_json TEXT,
    PRIMARY KEY (symbol, forecast_date)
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

def upsert_kronos_forecast(conn: sqlite3.Connection, symbol: str, result: dict) -> None:
    today = datetime.now().strftime('%Y-%m-%d')
    forecast_json = result['forecast_df'].to_json(orient='split', date_format='iso')
    conn.execute(
        """
        INSERT OR REPLACE INTO kronos_forecasts
            (symbol, forecast_date, pred_len, expected_return_pct, direction, forecast_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (symbol, today, result['pred_len'], result['expected_return_pct'],
         result['direction'], forecast_json),
    )
    conn.commit()


def get_kronos_forecast(conn: sqlite3.Connection, symbol: str) -> Optional[dict]:
    today = datetime.now().strftime('%Y-%m-%d')
    row = conn.execute(
        "SELECT * FROM kronos_forecasts WHERE symbol=? AND forecast_date=?",
        (symbol, today),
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
