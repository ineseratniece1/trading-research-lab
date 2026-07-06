# Trading Lab — Day Trading Strategy Research

**Disclaimer:** This project is for **educational and research purposes only**. Nothing in this repository constitutes financial advice, a recommendation to trade, or an invitation to invest. No strategy tested here has been validated for live trading. **Do not use this code with real money or connect it to a live broker.**

---

## Overview

A systematic day trading research framework that tests multiple intraday strategies using walk-forward validation on free yfinance 5-minute data. The goal is to determine whether any simple, parameterized day trading strategy can demonstrate a statistically reliable edge on liquid US equities and ETFs.

All strategies are evaluated under realistic assumptions: 0.1% commission, 0.05% slippage, 1% account risk per trade, no overnight holds, and a maximum of one trade per ticker per day.

## Tools Used

- **Python 3** — core language
- **yfinance** — free Yahoo Finance historical data
- **pandas / numpy** — data processing and analysis
- **matplotlib** — result visualization
- **Walk-Forward Validation** — 70% train / 30% test split by trading day to prevent look-ahead bias

## Strategies Tested

| Strategy | Direction | Description |
|----------|-----------|-------------|
| Opening Range Breakout (ORB) | Long / Short | Breakout from first N-minute range with fixed R-multiple targets |
| Opening Range Reversal | Long / Short | Fade the opening range breakout back inside the range |
| VWAP Pullback | Long | Buy when price touches VWAP with a bounce, target fixed R-multiple |
| RSI Mean Reversion | Long / Short | Enter when RSI crosses oversold/overbought threshold, target fixed R |
| Gap Fade | Short | Fade overnight gaps, expecting mean reversion |
| PDH / PDL Breakout | Long / Short | Breakout from previous day's high or low |

Each strategy has 2–3 tunable parameters tested across a discrete grid.

## Validation Method

1. **Data source:** yfinance 5-minute candles for AAPL, MSFT, NVDA, TSLA, SPY, QQQ
2. **Data range:** Last ~40 trading days (free tier limitation)
3. **Market hours:** 09:30 – 16:00 New York time only
4. **Walk-forward split:** 70% of trading days for training, 30% for testing
5. **Parameter selection:** Best configuration chosen on training data only
6. **Acceptance criteria (strict):**
   - Minimum 20 trades in the test set
   - No single trade contributes >50% of total P&L
7. **Costs included:** 0.1% commission + 0.05% slippage on entry and exit

## Key Result

**309 combinations tested — 0 accepted.**

No strategy/ticker/parameter combination passed the acceptance criteria. The most common failures were:

- **Too few trades** — most test windows produced fewer than 10 trades, making results statistically meaningless.
- **Single-trade dominance** — a single winning or losing trade often accounted for the majority of total P&L.
- **Training set losses** — many strategies lost money even on the training data, indicating no exploitable signal.

The primary limitation is the **small dataset**. yfinance 5-minute data is free but limited to roughly the last 60 days, yielding only ~26 usable trading days. This is insufficient for reliable walk-forward validation or drawing conclusions about strategy performance.

**Bottom line: With this free dataset, no reliable intraday edge was found.**

---

## Installation

```bash
git clone <repo-url>
cd trading-lab
python -m venv .venv
source .venv/bin/activate
pip install yfinance pandas numpy matplotlib
```

## Usage

```bash
# Full research framework (6 strategies, 6 tickers)
python daytrade_research_framework.py

# Standalone ORB strategy
python daytrade_opening_range_breakout.py

# Standalone VWAP pullback strategy
python daytrade_vwap_pullback.py

# Daily SMA comparison (legacy)
python compare_strategies.py
```

All scripts will download data automatically via yfinance and output results to the console. Visualizations and trade CSVs are saved to the working directory.

## Limitations

- **Short data history** — yfinance 5-minute data covers only ~40 days, making it impossible to test across different market regimes.
- **Low trade count** — intraday strategies with tight filters produce few signals; 8 test days is rarely enough for 20+ trades.
- **Free data quality** — yfinance data may contain gaps, adjusted prices unsuitable for intraday work, and no Level 2 information.
- **Simple parameter grids** — only 2–3 parameters per strategy were tested; more complex strategies were not explored.
- **No transaction cost model** — slippage is a flat 0.05% rather than a market-impact model; real slippage may be worse.
- **No survivorship bias adjustment** — but this is mitigated since tested tickers are still actively traded.

## Next Steps

1. **Improve data quality and history** — source higher-quality intraday data with longer history (e.g., Polygon, IQFeed, or broker-provided APIs).
2. **Keep using walk-forward validation** — this is the correct methodology to avoid overfitting and must be retained.
3. **Require at least 30–50 test trades** before trusting any result — the current 20-trade minimum is the absolute floor, not a sufficient target.
4. **Continue with paper trading only** — no strategy has demonstrated a reliable edge, so no real capital should be at risk.
5. **Do not connect to a real broker yet** — until a strategy passes rigorous walk-forward validation with adequate sample size, live trading is premature.
