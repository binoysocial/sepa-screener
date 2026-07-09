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
