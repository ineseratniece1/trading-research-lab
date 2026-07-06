# Trading Lab Research Summary

## Files Tested

| File | Description |
|------|-------------|
| `backtest_moving_average.py` | 50/200 SMA crossover on daily AAPL data |
| `daytrade_opening_range_breakout.py` | ORB strategy on 5-min data with parameter sweep and walk-forward |
| `daytrade_vwap_pullback.py` | VWAP pullback long strategy with walk-forward |
| `daytrade_research_framework.py` | Comprehensive framework testing 6 strategies across 6 tickers with walk-forward and rejection criteria |

## Results

### Daily 50/200 SMA Crossover
Underperformed buy and hold on daily AAPL data. Simple moving average crossovers do not provide a reliable edge on this timeframe.

### Opening Range Breakout (ORB)
Showed promising returns during the in-sample parameter search, but failed consistently on unseen test data in walk-forward validation. The strategy was selecting parameters that fit noise rather than a genuine edge.

### VWAP Pullback
Lost money on both training and test sets across all tickers. No parameter combination produced positive returns on unseen data.

### Research Framework (6 Strategies × 6 Tickers)
- **309 combinations tested** across ORB, OR Reversal, VWAP Pullback, RSI Mean Reversion, Gap Fade, and PDH/PDL Breakout.
- **0 accepted** — every combination failed either the minimum 20-trade threshold or the single-trade dominance rule (>50% of total P&L from one trade).
- Most strategies triggered fewer than 10 trades in the 8-day test window, making it impossible to draw statistically meaningful conclusions.
- The honest conclusion: **no valid edge found with this free dataset.**

## Key Limitation

The primary constraint is the use of free yfinance 5-minute data, which provides only the last ~40 trading days (~26 trading days after filtering for market hours). This is insufficient for:

- Generating enough trades to reach statistical significance.
- Testing across different market regimes (bull, bear, volatile, calm).
- Reliable walk-forward validation where the test set has meaningful sample size.

## Next Steps

1. **Improve data quality and history** — source higher-quality intraday data with longer history (e.g., Polygon, IQFeed, or broker-provided APIs).
2. **Keep using walk-forward validation** — this is the correct methodology to avoid overfitting and must be retained.
3. **Require at least 30–50 test trades** before trusting any result — the current 20-trade minimum is the absolute floor, not a sufficient target.
4. **Continue with paper trading only** — no strategy has demonstrated a reliable edge, so no real capital should be at risk.
5. **Do not connect to a real broker yet** — until a strategy passes rigorous walk-forward validation with adequate sample size, live trading is premature.
