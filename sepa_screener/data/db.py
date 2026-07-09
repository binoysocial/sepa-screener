import sqlite3
import json
import re as _re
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
    criteria_json TEXT,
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
    PRIMARY KEY (symbol, forecast_date, pred_len)
);
"""


def _maybe_migrate_kronos_pk(conn: sqlite3.Connection) -> None:
    """Widen kronos_forecasts PK from (symbol, forecast_date) to include pred_len."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='kronos_forecasts'"
    ).fetchone()
    if row is None:
        return  # Table doesn't exist yet; DDL will create with correct schema
    sql = row['sql'] if hasattr(row, 'keys') else row[0]

    # Check if pred_len column exists
    col_names = [r[1] for r in conn.execute("PRAGMA table_info(kronos_forecasts)").fetchall()]
    has_pred_len_col = 'pred_len' in col_names

    if has_pred_len_col:
        pk_match = _re.search(r'primary\s+key\s*\(([^)]+)\)', sql.lower())
        if pk_match:
            pk_cols = [c.strip().strip('"\'') for c in pk_match.group(1).split(',')]
            if 'pred_len' in pk_cols:
                return  # Already migrated

    # Migrate: create new table with wider PK, copy data, swap
    pred_len_col = 'pred_len' if has_pred_len_col else '20'
    conn.executescript(f"""
        DROP TABLE IF EXISTS kronos_forecasts_new;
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
            SELECT symbol, forecast_date, {pred_len_col},
                   expected_return_pct, direction, forecast_json
            FROM kronos_forecasts;
        DROP TABLE kronos_forecasts;
        ALTER TABLE kronos_forecasts_new RENAME TO kronos_forecasts;
    """)
    conn.commit()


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


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _maybe_migrate_kronos_pk(conn)
    _maybe_add_criteria_json(conn)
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
    status = 'completed_with_errors' if errors else 'success'
    conn.execute(
        "UPDATE run_log SET completed_at=?, status=?, stocks_processed=?, errors=? WHERE id=?",
        (datetime.now().isoformat(), status, stocks_processed, json.dumps(errors), run_id)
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


def get_kronos_forecast(conn: sqlite3.Connection, symbol: str, pred_len: int = 20) -> Optional[dict]:
    return get_kronos_forecast_by_len(conn, symbol, pred_len)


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
