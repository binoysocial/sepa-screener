import os
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

from sepa_screener.data.db import (
    init_db, get_latest_scores, get_last_run_info, get_price_history,
    upsert_kronos_forecast, get_kronos_forecast, get_latest_scan_results,
)
from sepa_screener.data.sync import download_latest_db
from sepa_screener.engine.adhoc import analyze_stock

DB_PATH = Path(__file__).parent / 'sepa.db'

SIGNAL_COLORS = {
    'STRONG BUY': '#00C853',
    'BUY': '#69F0AE',
    'WATCHLIST': '#FFD600',
    'HOLD': '#FF6D00',
    'AVOID': '#D50000',
}

SIGNAL_ORDER = ['STRONG BUY', 'BUY', 'WATCHLIST', 'HOLD', 'AVOID']

_SCAN_TOP_N = 10


@st.cache_resource(ttl=3600)
def get_db():
    download_latest_db(str(DB_PATH))  # no-op locally without env vars
    return init_db(str(DB_PATH))


def color_signal(val):
    color = SIGNAL_COLORS.get(val, '#888888')
    return f'background-color: {color}; color: black; font-weight: bold; border-radius: 4px;'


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


def _render_kronos_scan_tab(conn) -> None:
    from sepa_screener.engine.kronos_scan import scan_nse500  # noqa: PLC0415

    st.subheader('\U0001f916 Kronos NSE 500 Scan')
    st.caption(
        'Scans all NSE 500 stocks with 20-day and 60-day Kronos-mini forecasts. '
        'First run ~80 min; same-day revisits are instant (cached).'
    )

    results, scan_date = get_latest_scan_results(conn)

    if os.environ.get('ENABLE_KRONOS_LIVE'):
        force = st.checkbox("Force refresh today's cache", value=False, key='kronos_scan_force')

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
    else:
        st.caption(
            'Live NSE 500 scanning is unavailable in this deployment '
            '(runs on a low-memory host). Results below come from the '
            'nightly batch job instead.'
        )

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


def main():
    st.set_page_config(page_title='SEPA Screener', layout='wide', page_icon='📈')
    conn = get_db()

    # ── Stale data warning ──────────────────────────────────────────────────
    run_info = get_last_run_info(conn)
    if run_info:
        last_run = datetime.fromisoformat(run_info['completed_at']) if run_info.get('completed_at') else None
        if last_run and datetime.now() - last_run > timedelta(hours=96):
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
        st.subheader('Data')
        if run_info and run_info.get('run_date'):
            st.caption(f"Data as of: {run_info['run_date']}")
        if st.button('⟳ Check for newer data'):
            get_db.clear()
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


def _render_kronos_forecast(result: dict, price_df) -> None:
    direction = result['direction']
    ret = result['expected_return_pct']
    pred_len = result['pred_len']
    color = '#00C853' if direction == 'UP' else '#D50000'
    arrow = '▲' if direction == 'UP' else '▼'

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            f'<span style="background:{color};padding:6px 14px;border-radius:6px;'
            f'color:black;font-weight:bold;font-size:18px">'
            f'{arrow} {direction} &nbsp; {ret:+.1f}%</span>',
            unsafe_allow_html=True,
        )
    with col2:
        st.caption(f'Kronos-mini · {pred_len}-day forward forecast')

    forecast_df = result['forecast_df']
    forecast_df.index = pd.to_datetime(forecast_df.index)

    fig = go.Figure()
    if price_df is not None and not price_df.empty:
        last_30 = price_df.tail(30)
        fig.add_trace(go.Scatter(
            x=last_30['date'], y=last_30['close'],
            name='Historical', line=dict(color='white', width=1.5),
        ))
    fig.add_trace(go.Scatter(
        x=forecast_df.index, y=forecast_df['close'],
        name='Forecast', line=dict(color=color, width=2, dash='dash'),
    ))
    if len(forecast_df) > 0:
        fig.add_vrect(
            x0=forecast_df.index[0], x1=forecast_df.index[-1],
            fillcolor=color, opacity=0.05, line_width=0,
        )
    fig.update_layout(
        title=f'Kronos {pred_len}-Day Close Price Forecast',
        height=300, template='plotly_dark',
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption('⚠️ Kronos forecasts are probabilistic. Not financial advice.')


def _render_detail(conn, df: pd.DataFrame, symbol: str, key_prefix: str = ''):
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
        parsed_criteria = json.loads(criteria_raw) if criteria_raw else {}
        if parsed_criteria:
            passed = list(parsed_criteria.values())
            for label, ok in zip(criteria_labels, passed):
                st.markdown(f"{'✅' if ok else '❌'} {label}")
        else:
            tt_count = row.get('trend_template_count', 0)
            st.markdown(f"{tt_count}/8 criteria met "
                        "(per-criterion detail available after next data refresh)")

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
            st.markdown(f"**EPS YoY growth:** {surprise:+.1f}%")
        if flags > 0:
            st.warning(f"⚠️ Earnings quality flags: {flags} detected")
        else:
            st.success("✅ Earnings quality: clean")

    # Price chart
    st.divider()
    price_rows = get_price_history(conn, symbol)
    price_df = None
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

    # Kronos AI forecast section
    st.divider()
    st.subheader('\U0001f916 Kronos AI Forecast')

    cached = get_kronos_forecast(conn, symbol)
    if cached:
        _render_kronos_forecast(cached, price_df)
    elif os.environ.get('ENABLE_KRONOS_LIVE'):
        if st.button('\U0001f916 Run Kronos Forecast (20-day)', key=f'{key_prefix}kronos_{symbol}'):
            with st.spinner('Running Kronos AI forecast... (first run: ~60s model download)'):
                from sepa_screener.engine.kronos_forecast import forecast as _kronos_forecast  # noqa: PLC0415
                result = _kronos_forecast(price_rows)
            if result:
                upsert_kronos_forecast(conn, symbol, result)
                st.rerun()
            else:
                st.error('Kronos forecast failed — check terminal logs.')
    else:
        st.caption(
            'Live on-demand forecast is unavailable in this deployment '
            '(runs on a low-memory host). Check the **Kronos Scan** tab — '
            'nightly batch forecasts cover all NSE 500 stocks.'
        )


if __name__ == '__main__':
    main()
