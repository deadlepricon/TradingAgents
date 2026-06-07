# Walk-Forward Backtesting

Run the TradingAgents pipeline on historical dates, score whether each prediction was right, and simulate a leveraged long/short paper portfolio.

Each day the agents produce a **Buy / Overweight / Hold / Underweight / Sell** rating. The backtest:

1. Runs agents with a pinned `trade_date` (no sentiment analyst — point-in-time fidelity)
2. Enters a simulated long or short at that day's close (5× leverage by default)
3. Scores accuracy over a **5-trading-day** window
4. Writes per-day logs and a summary report

## Prerequisites

From the project root, with the virtualenv active:

```bash
source .venv/bin/activate   # if not already active
```

Required in `.env`:

| Variable | Purpose |
|----------|---------|
| `DEEPSEEK_API_KEY` | Agent runs (default model: `deepseek-v4-flash`) |

Optional but recommended for historical news:

| Variable | Purpose |
|----------|---------|
| `ALPHA_VANTAGE_API_KEY` | Switches news to Alpha Vantage with true date ranges |

## Quick start

**Full 50-day backtest** (recommended with `--resume` so crashes don't restart from scratch):

```bash
.venv/bin/python -m backtest.main --ticker BTC-USD --days 50 --leverage 5 --resume
```

**Small smoke test** (5 days):

```bash
.venv/bin/python -m backtest.main --ticker BTC-USD --days 5 --leverage 5 --resume
```

**Rebuild report from cache** (no LLM calls):

```bash
.venv/bin/python -m backtest.main --ticker BTC-USD --days 50 --report-only
```

**Dry run** (price/scoring plumbing only, no agents):

```bash
.venv/bin/python -m backtest.main --dry-run --days 5
```

**Unbiased batch sample** — 10 tickers × 5 random days each (reproducible with `--seed`):

```bash
.venv/bin/python -m backtest.main --batch --sample 5 --seed 42 --resume
```

Default tickers: BTC-USD, ETH-USD, NVDA, AAPL, MSFT, TSLA, GOOGL, AMZN, META, SPY.

Custom universe:

```bash
.venv/bin/python -m backtest.main --batch --tickers NVDA,AAPL,MSFT --sample 5 --seed 42 --resume
```

Single ticker with random days (not batch):

```bash
.venv/bin/python -m backtest.main --ticker NVDA --sample 5 --seed 42 --resume
```

Batch outputs live under `backtest/results/batch/latest/batch_report.md`. The sampled days are saved in `backtest/results/batch/manifest.json` so `--resume` reuses the same dates.

By default backtests use **concise agent output** (2 paragraphs max per agent, plus one summary table for analysts). This cuts token cost roughly in half without changing the rating/stop-loss pipeline. Use `--no-concise` if you want full reports for a final validation run.

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--ticker` | `BTC-USD` | Yahoo Finance symbol |
| `--days` | `50` | Number of trading days to backtest |
| `--holding-days` | `5` | Hold / scoring window in trading days |
| `--leverage` | `5.0` | Notional leverage on each trade |
| `--position-pct` | `0.10` | Margin fraction of equity per trade |
| `--model` | `deepseek-v4-flash` | DeepSeek model for all agents |
| `--resume` | off | Skip days that already have cached JSON |
| `--report-only` | off | Rebuild reports from cache only |
| `--dry-run` | off | Skip LLM calls |
| `--verbose` | off | Debug logging |
| `--batch` | off | Run default 10-ticker universe with random day sampling |
| `--tickers` | (batch default) | Comma-separated tickers for `--batch` |
| `--sample` | `5` with `--batch` | Random trading days per ticker |
| `--pool-days` | `120` | Historical pool size for random sampling |
| `--seed` | `42` | Random seed (same seed → same sampled days) |
| `--no-concise` | off | Full-length agent reports (default caps at 2 paragraphs) |

## Output locations

All results live under `backtest/results/` (gitignored):

```
backtest/results/BTC-USD/
├── latest/
│   ├── backtest_report.md    ← always read this summary
│   ├── backtest_report.json
│   └── backtest_days.csv
├── day_logs/
│   └── 2026-05-29.md         ← one readable log per signal day
├── days/
│   └── 2026-05-29.json       ← cached day result (--resume uses these)
└── agent_logs/               ← full agent state per LLM run
```

Clear all results:

```bash
rm -rf backtest/results/*
```

## How accuracy is scored

For **Buy / Overweight / Sell / Underweight** signals only. **Hold** is logged but not scored.

1. **Take profit / stop loss** — scan daily high/low for each day after entry:
   - Long: TP if `high >= target`, SL if `low <= stop`
   - Short: TP if `low <= target`, SL if `high >= stop`
   - TP/SL must be on the correct side of entry (invalid agent levels are ignored)
2. **If neither hits by day 5** — fall back to direction: did the day-5 close move the right way?
3. **If no valid TP/SL** — direction-only

TP comes from the Portfolio Manager `price_target`. Stop loss comes from the Trader proposal.

## Supported tickers

Any symbol [Yahoo Finance](https://finance.yahoo.com/) supports via `yfinance`. Use the same format as the main TradingAgents CLI.

### Crypto (24/7, `-USD` suffix → crypto pipeline)

| Ticker | Notes |
|--------|-------|
| `BTC-USD` | Default; good liquidity |
| `ETH-USD` | Also used as crypto benchmark |
| `SOL-USD` | |
| `DOGE-USD` | |

### US stocks (Mon–Fri sessions)

| Ticker | Notes |
|--------|-------|
| `AAPL` | |
| `NVDA` | |
| `MSFT` | |
| `TSLA` | |
| `SPY` | Index ETF |
| `QQQ` | Tech ETF |

### International (exchange suffix)

| Market | Example |
|--------|---------|
| Hong Kong | `0700.HK` |
| Tokyo | `7203.T` |
| London | `AZN.L` |
| India NSE | `RELIANCE.NS` |
| Canada | `SHOP.TO` |
| Australia | `BHP.AX` |

Examples:

```bash
.venv/bin/python -m backtest.main --ticker ETH-USD --days 30 --resume
.venv/bin/python -m backtest.main --ticker NVDA --days 30 --resume
.venv/bin/python -m backtest.main --ticker SPY --days 30 --resume
```

### Ticker tips

- **Crypto** tickers must end in `-USD` (e.g. `BTC-USD`, not `BTC`).
- **Stocks** use the Yahoo symbol including suffix (e.g. `7203.T`, not `TM`).
- Pick symbols with enough history for your `--days` plus `--holding-days` plus the 7-day end buffer.
- Crypto runs 7 days a week; stocks only score on market days.

## What the backtest does *not* do

- **Sentiment analyst is disabled** — StockTwits/Reddit are live-only and would leak future data.
- **Portfolio P&L** exits at day-5 close — accuracy may use TP/SL hits earlier, but simulated trades still close on the fixed schedule unless extended later.
- **One position at a time** per ticker — overlapping signals while a trade is open are logged but skipped for entry.

## Runtime and cost

- ~2–5 minutes per day (full agent graph × DeepSeek)
- 50 days ≈ 2–4 hours and ~750–1,250 LLM calls
- Use `--resume` and run overnight or in batches (`--days 10` first)

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Run interrupted | `--resume` continues from cached days |
| Want updated report only | `--report-only` |
| Empty / stale report | Check `backtest/results/<TICKER>/latest/backtest_report.md` |
| No news on old dates | Set `ALPHA_VANTAGE_API_KEY` in `.env` |
| `DEEPSEEK_API_KEY` errors | Add key to `.env` in project root |
