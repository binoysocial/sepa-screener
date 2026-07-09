# SEPA Live Webapp — Design Spec

**Date:** 2026-07-09
**Status:** Approved (hosting, data store, repo visibility, fix scope confirmed by user)

## Amendment (2026-07-09, during Task 14 execution): hosting pivot HF Spaces → Render

During deployment it was discovered that Hugging Face's free tier no longer
supports what this design assumed: `space_sdk='streamlit'` is rejected by
the creation API outright, and free `cpu-basic` hardware for any
interactive SDK (Gradio/Docker/Streamlit) now requires a paid PRO
subscription (confirmed live against the account: `isPro: false`,
`canPay: false` → `402 Payment Required`). Only fully static Spaces are
free, which cannot run this Python/Streamlit app.

**Decision (user):** switch app hosting to **Render.com** free web service
(512 MB RAM / 0.1 CPU, 750 free hours/month, sleeps after 15 min idle).
The HF Dataset repo (`binoysocial/sepa-screener-data`) is unaffected and
stays as the data-transport layer — it was already created successfully
before the Space step failed.

**Consequence:** 512 MB is too little to load `torch` + Kronos-mini for
live on-demand forecasting in the deployed app. **Decision (user):** drop
live ad-hoc Kronos forecasting from the deployed app. Ad-hoc analysis stays
SEPA-only (instant, no torch needed). Kronos forecasts for any of the
NSE 500 stocks remain available via Tab 2, sourced from the nightly
GitHub Actions batch scan (which has full RAM and already covers the
Kronos surface the design promised). `torch`/`einops`/`safetensors` and
the on-demand Kronos button are gated behind an `ENABLE_KRONOS_LIVE`
env var (default unset/false) so the Render deployment never imports
`torch` — running locally with the full `requirements.txt` and the env
var set still exposes the live button unchanged, for the user's own
machine.

Updated architecture:

```
GitHub Actions (unchanged): nightly pipeline + Kronos scan + upload to HF Dataset
HF Dataset repo (unchanged): sepa.db transport
Render free web service (replaces HF Space):
  - requirements-web.txt (slim: no torch/einops/safetensors/matplotlib/tqdm)
  - render.yaml blueprint, auto-deploy on push to main via Render's GitHub integration
  - Same app.py, same two tabs; ad-hoc Kronos button hidden by default
```

## Goal

Turn the local SEPA + Kronos screener into an always-reachable webapp on free
infrastructure. Daily screened results appear automatically in two tabs
(SEPA Momentum engine, Kronos forecast engine); any NSE symbol can be scanned
on demand. No PC required after setup.

## Decisions (locked)

| Decision | Choice |
|---|---|
| App hosting | Hugging Face Spaces (Streamlit, free tier: 2 vCPU / 16 GB RAM) |
| Data transport | HF Dataset repo — nightly job uploads `sepa.db`, Space downloads latest |
| Compute for daily runs | GitHub Actions cron on a **public** repo (unlimited free minutes) |
| Fix scope before ship | Critical bugs + quality fixes (list below), not full nit list |

## Architecture

```
GitHub public repo (code + workflows)
  └─ Actions nightly job — cron 0 12 * * 1-5 UTC (17:30 IST, Mon–Fri)
       1. pytest (abort on red)
       2. SEPA pipeline: NSE 500 prices (2y) → trend template + VCP +
          fundamentals → composite scores → sepa.db
       3. Kronos scan: 20d + 60d forecasts, all NSE 500, force=True
       4. Upload sepa.db to HF Dataset repo (secret: HF_TOKEN)
     Actions on-push job — pytest + sync app code to HF Space

HF Dataset repo (private ok)
  └─ sepa.db, replaced nightly (single file, latest-only; HF versions it)

HF Space (Streamlit)
  ├─ On startup + hourly + manual button: download newest sepa.db from Dataset
  ├─ Tab 1 "SEPA Momentum": ranked score table, signal/score/sector filters,
  │    regime banner, stock detail (real per-criterion checklist, VCP,
  │    fundamentals, price chart, cached Kronos forecast)
  ├─ Tab 2 "Kronos Scan": full ranked forecast table for latest scan date,
  │    direction + min-return filters, top-10 highlight,
  │    manual "Run Scan" kept as fallback
  └─ Ad-hoc section: any NSE symbol → SEPA score + on-demand Kronos forecast
       (Kronos-mini loads lazily in Space RAM; fits in 16 GB)
```

## Phase 0 — Accuracy fixes (before deployment)

1. **Fundamentals scraper quarter order** (`data/fetcher.py`): screener.in
   quarterly table runs oldest→newest left-to-right; current code takes
   `cells[1:7]` (oldest 6). Fix: take last 6 cells, reverse, so index 0 =
   most recent quarter. Applies to Sales / Net Profit / EPS rows and the OPM
   quality-flag check (which must also read the newest cells and compare in
   correct chronological direction).
2. **Per-criterion Trend Template storage**: add `criteria_json` TEXT column
   to `daily_scores` (nullable; old rows fall back to count-based display).
   Pipeline and ad-hoc store the c1–c8 boolean dict. UI checklist renders the
   real booleans instead of "first N pass".
3. **VCP recency** (`engine/vcp.py`): when more than 4 swings detected, keep
   the most recent 4 (`swings[-4:]`), not the first 4. Contractions must be
   evaluated in chronological order into the pivot.
4. **Test suite green**: update 3 failing kronos_scan tests for
   `_MIN_PRICE_ROWS = 400` (fixtures get ≥400 rows or patch the constant);
   commit the pending working-tree diffs (period=2y, max_context=512,
   min_rows=400).
5. **Fundamentals cache staleness**: `get_fundamentals` currently returns
   cached row forever. Add check on `fetched_date`; refetch when older than
   7 days.
6. **Score rescale to true /100**: technical category = TT 15 pts
   (8 criteria = 15, 7 = 9, else 0) + VCP 10 pts (≥3 contractions = 10,
   2 = 6, else 2; still zeroed when TT < 8) → max 25. Fundamental category:
   Code33 15 + surprise 5 + quality 2, cap raised so 25 is reachable via
   Code33 15 + surprise 5 + clean 2 + 3 bonus when code33_quarters == 3 and
   surprise ≥ 25. Signal thresholds unchanged. UI bar-chart maxes match.
7. **Weighted RS rank**: replace 6-month-only return with IBD-style weighted
   score = 0.4·r(63d) + 0.2·r(126d) + 0.2·r(189d) + 0.2·r(252d), then
   percentile-rank across universe. Symbols lacking 252 rows use available
   windows with weights renormalized (min 126 rows required).
8. **run_log honesty**: status `'completed_with_errors'` when errors list
   nonempty; ad-hoc regime fallback and pipeline regime fallback log clearly.

Renames (labels only, no schema change): UI shows "EPS YoY growth %" instead
of "EPS Surprise".

## Phase 1 — App rework

- Remove APScheduler from the Streamlit process (`get_scheduler`,
  `start_scheduler` usage in `app.py`); `scheduler.py` keeps `run_pipeline`
  as the entry point for the Actions job (rename module or keep; no
  in-process cron).
- New `data/sync.py`: `download_latest_db()` / `upload_db()` using
  `huggingface_hub` (`hf_hub_download` with `force_download` on newer commit,
  `HfApi.upload_file`). Space calls download on startup and via sidebar
  "Check for newer data" button + hourly TTL cache; Actions job calls upload.
- Kronos tab reads latest `forecast_date` present in `kronos_forecasts`
  (not today's date) — `get_scan_results` gains
  `SELECT MAX(forecast_date)` resolution and the tab shows that date.
  Full table (not top-10 only) with direction filter and min-return slider;
  top 10 visually highlighted.
- Sidebar: data-as-of date from `run_log`, stale warning if > 3 trading days.
- Ad-hoc flow unchanged; Kronos forecast button works in Space.
- `direction = 'UP' if ret > 0 else 'DOWN'` stays (0 → DOWN acceptable).

## Phase 2 — Ops / deployment

- `.gitignore`: `sepa_screener/sepa.db`, logs, `*.png` debug shots, xlsx
  scratch files. Rewrite git history to drop the 68 MB DB blob before the
  repo goes public (fresh orphan branch or `git filter-repo`; repo is
  local-only so history rewrite is safe).
- Create public GitHub repo, push. Secrets: `HF_TOKEN` (write).
- Create HF Dataset repo + HF Space (Streamlit SDK). Space gets
  `requirements.txt` (streamlit, plotly, pandas, yfinance, bs4, torch CPU,
  huggingface_hub, kronos deps) and clones `third_party/kronos` at build via
  `packages.txt`/setup script or vendored copy.
- Workflows:
  - `nightly.yml`: cron 12:00 UTC Mon–Fri; pytest → pipeline → kronos scan
    → upload DB. Fails loudly; failure visible on repo badge.
  - `ci.yml`: pytest on every push; on main success, push app code to Space
    git remote (HF_TOKEN).
- Risk: screener.in may block GitHub runner IPs → existing yfinance fallback
  + 7-day fundamentals cache degrade gracefully; log counts of
  fallback-sourced symbols in run_log errors.
- Runtime budget: Kronos scan ~80–120 min on 2-vCPU runner; job timeout set
  to 300 min; public repo = free.

## Testing

- Existing 74 tests stay green; new tests per Phase 0 fix (quarter-order
  parse against saved screener.in HTML fixture, criteria_json round-trip,
  VCP recency on synthetic swings, weighted RS, cache staleness, score
  bounds = exactly 100 max).
- CI runs pytest on push and before nightly pipeline.

## Out of scope (explicit)

Auth, alerts/Telegram, backtesting, intraday data, Supabase, VCP prominence
retuning, intraday 52-week high/low, ad-hoc RS performance rewrite.

## Prerequisites (user, one-time)

- Hugging Face account + write token → GitHub repo secret `HF_TOKEN`.
- Approve GitHub repo creation (public, name suggestion: `sepa-screener`).

## Execution model

Subagent-driven: writing-plans skill produces task-level plan; implementation
by subagents under supervision; code review before merge; local merges (no
PRs) per user preference.
