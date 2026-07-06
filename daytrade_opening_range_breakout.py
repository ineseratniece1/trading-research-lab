import yfinance as yf
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

START_CASH = 10000.0
RISK_PCT = 0.01
COMMISSION = 0.001
SLIPPAGE = 0.0005

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "SPY", "QQQ"]
OPENING_RANGES = [15, 30, 45]
TAKE_PROFITS = [1.0, 1.5, 2.0, 3.0]
STOP_BUFFERS = [0.0, 0.0005, 0.001]
DIRECTIONS = ["long", "short"]

MARKET_CLOSE = pd.Timestamp("16:00").time()


def backtest_orb(df, opening_range_min, tp_r, stop_buffer, direction):
    account_value = START_CASH
    trades = []
    daily_values = []
    or_cutoff = (
        pd.Timestamp("09:30") + pd.Timedelta(minutes=opening_range_min)
    ).time()

    for day, day_df in df.groupby("date"):
        day_df = day_df.sort_index()
        daily_values.append(account_value)

        or_bars = day_df[day_df.index.time <= or_cutoff]
        if len(or_bars) < 2:
            continue

        or_high = or_bars["high"].max()
        or_low = or_bars["low"].min()

        trading_bars = day_df[
            (day_df.index.time > or_cutoff) & (day_df.index.time <= MARKET_CLOSE)
        ]
        if len(trading_bars) == 0:
            continue

        entry_bar = None
        if direction == "long":
            for idx, bar in trading_bars.iterrows():
                if bar["close"] > or_high:
                    entry_bar = bar
                    break
        else:
            for idx, bar in trading_bars.iterrows():
                if bar["close"] < or_low:
                    entry_bar = bar
                    break

        if entry_bar is None:
            continue

        slip = 1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE
        entry_price = entry_bar["close"] * slip

        if direction == "long":
            stop_loss = or_low * (1 - stop_buffer)
            risk_per_share = entry_price - stop_loss
            take_profit = entry_price + tp_r * risk_per_share
        else:
            stop_loss = or_high * (1 + stop_buffer)
            risk_per_share = stop_loss - entry_price
            take_profit = entry_price - tp_r * risk_per_share

        if risk_per_share <= 0:
            continue

        position_size = int((account_value * RISK_PCT) / risk_per_share)
        if position_size < 1:
            continue

        entry_cost = position_size * entry_price
        entry_commission = entry_cost * COMMISSION

        exit_price = None
        exit_reason = None
        for idx, bar in trading_bars.iterrows():
            if bar.name <= entry_bar.name:
                continue
            if direction == "long":
                if bar["low"] <= stop_loss:
                    exit_price = stop_loss * (1 - SLIPPAGE)
                    exit_reason = "stop_loss"
                    break
                if bar["high"] >= take_profit:
                    exit_price = take_profit * (1 - SLIPPAGE)
                    exit_reason = "take_profit"
                    break
            else:
                if bar["high"] >= stop_loss:
                    exit_price = stop_loss * (1 + SLIPPAGE)
                    exit_reason = "stop_loss"
                    break
                if bar["low"] <= take_profit:
                    exit_price = take_profit * (1 + SLIPPAGE)
                    exit_reason = "take_profit"
                    break

        if exit_price is None:
            exit_bar = day_df.iloc[-1]
            slip_exit = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            exit_price = exit_bar["close"] * slip_exit
            exit_reason = "market_close"

        exit_proceeds = position_size * exit_price
        exit_commission = exit_proceeds * COMMISSION
        pnl = exit_proceeds - exit_commission - (entry_cost + entry_commission)
        account_value += pnl

        trades.append({
            "date": day,
            "entry_price": round(entry_price, 2),
            "exit_price": round(exit_price, 2),
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "position_size": position_size,
            "pnl": round(pnl, 2),
            "exit_reason": exit_reason,
        })

    if not trades:
        return None

    pnl_series = [t["pnl"] for t in trades]
    wins = [p for p in pnl_series if p > 0]
    losses = [p for p in pnl_series if p <= 0]
    num_trades = len(trades)
    win_rate = len(wins) / num_trades * 100
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    total_return = (account_value - START_CASH) / START_CASH * 100
    profit_factor = (
        sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
    )

    daily_values.append(account_value)
    equity = pd.Series(daily_values)
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = drawdown.min() * 100

    return {
        "final_value": account_value,
        "total_return": total_return,
        "trades": num_trades,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "max_dd": max_dd,
        "_trade_list": trades,
        "_equity": equity,
    }


def build_result_row(ticker, or_min, tp, sb, direction, result, period_label):
    return {
        "ticker": ticker,
        "period": period_label,
        "opening_range": or_min,
        "take_profit": tp,
        "stop_buffer": sb,
        "direction": direction,
        "trades": result["trades"],
        "win_rate": round(result["win_rate"], 1),
        "avg_win": round(result["avg_win"], 2),
        "avg_loss": round(result["avg_loss"], 2),
        "profit_factor": round(result["profit_factor"], 2),
        "final_value": round(result["final_value"], 2),
        "total_return": round(result["total_return"], 2),
        "max_dd": round(result["max_dd"], 2),
    }


today = datetime.date.today()
start_date = today - datetime.timedelta(days=40)

all_rows = []
test_trades_best = None
test_equity_best = None
best_test_label = ""

for ticker in TICKERS:
    print(f"\nProcessing {ticker}...")
    try:
        df = yf.download(ticker, interval="5m", start=start_date, end=today, progress=False)
    except Exception:
        print(f"  Skipping (download failed)")
        continue

    if df.empty or isinstance(df.index, pd.DatetimeIndex) is False:
        print(f"  Skipping (no data)")
        continue

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df.between_time("09:30", "16:00")
    df["date"] = df.index.date

    unique_dates = sorted(df["date"].unique())
    if len(unique_dates) < 10:
        print(f"  Skipping (only {len(unique_dates)} trading days)")
        continue

    split_idx = max(1, int(len(unique_dates) * 0.7))
    train_dates = set(unique_dates[:split_idx])
    test_dates = set(unique_dates[split_idx:])

    train_df = df[df["date"].isin(train_dates)]
    test_df = df[df["date"].isin(test_dates)]

    print(f"  Train: {len(train_dates)} days  |  Test: {len(test_dates)} days")

    best_train_config = None
    best_train_result = None

    for or_min in OPENING_RANGES:
        for tp in TAKE_PROFITS:
            for sb in STOP_BUFFERS:
                for direction in DIRECTIONS:
                    result = backtest_orb(train_df, or_min, tp, sb, direction)
                    if result is None:
                        continue
                    all_rows.append(
                        build_result_row(ticker, or_min, tp, sb, direction, result, "train")
                    )
                    if (
                        best_train_result is None
                        or result["final_value"] > best_train_result["final_value"]
                    ):
                        best_train_result = result
                        best_train_config = (or_min, tp, sb, direction)

    if best_train_config is None:
        print(f"  No training trades for {ticker}")
        continue

    or_min, tp, sb, direction = best_train_config
    print(
        f"  Best train: OR={or_min}min TP={tp}R Buffer={sb} {direction} "
        f"-> ${best_train_result['final_value']:,.2f} ({best_train_result['total_return']:+.2f}%)"
    )

    test_result = backtest_orb(test_df, or_min, tp, sb, direction)
    if test_result is None:
        print(f"  No test trades for best config")
        test_row = {
            "ticker": ticker,
            "period": "test",
            "opening_range": or_min,
            "take_profit": tp,
            "stop_buffer": sb,
            "direction": direction,
            "trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "final_value": START_CASH,
            "total_return": 0.0,
            "max_dd": 0.0,
        }
        all_rows.append(test_row)
        print(f"  Test: no trades")
        continue

    all_rows.append(
        build_result_row(ticker, or_min, tp, sb, direction, test_result, "test")
    )
    print(
        f"  Test:           {test_result['trades']} trades, "
        f"win {test_result['win_rate']:.1f}%, "
        f"${test_result['final_value']:,.2f} ({test_result['total_return']:+.2f}%)"
    )

    label = f"{ticker} OR={or_min} TP={tp} Buffer={sb} {direction}"
    if (
        test_trades_best is None
        or test_result["final_value"] > test_trades_best["final_value"]
    ):
        test_trades_best = test_result
        test_equity_best = test_result["_equity"]
        best_test_label = label

results_df = pd.DataFrame(all_rows)
results_df.to_csv("walk_forward_results.csv", index=False)

print()
print("=" * 148)
print(f"  {'WALK-FORWARD VALIDATION RESULTS':^146}")
print("=" * 148)
header = (
    f"  {'Ticker':<6} {'Period':>6} {'Range':>5} {'TP':>4} {'Buffer':>7}"
    f" {'Dir':>6} {'Trades':>7} {'Win%':>6} {'AvgWin':>9} {'AvgLoss':>9}"
    f" {'PF':>6} {'Final':>10} {'Return':>7} {'MaxDD':>7}"
)
print(header)
print("  " + "-" * 104)

for _, row in results_df.iterrows():
    print(
        f"  {row['ticker']:<6} {row['period']:>6} {row['opening_range']:>5}"
        f" {row['take_profit']:>4.1f} {row['stop_buffer']:>7.4f} {row['direction']:>6}"
        f" {row['trades']:>7} {row['win_rate']:>5.1f}%"
        f" ${row['avg_win']:>7,.2f} ${row['avg_loss']:>7,.2f}"
        f" {row['profit_factor']:>6.2f} ${row['final_value']:>7,.2f}"
        f" {row['total_return']:>6.2f}% {row['max_dd']:>6.2f}%"
    )

print("=" * 148)

if test_trades_best is not None:
    print(f"\n  Best test result: {best_test_label}")
    print(f"  Final: ${test_trades_best['final_value']:,.2f}")
    print()

    trade_list = test_trades_best.get("_trade_list", [])
    if trade_list:
        pd.DataFrame(trade_list).to_csv("best_test_trades.csv", index=False)
        print(f"  Trades saved: best_test_trades.csv")

    if test_equity_best is not None:
        equity = test_equity_best
        trades = trade_list
        trade_pnl = [t["pnl"] for t in trades]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]}
        )
        ax1.plot(range(len(equity)), equity.values, linewidth=1.2, color="#1f77b4")
        ax1.fill_between(
            range(len(equity)), START_CASH, equity.values, alpha=0.15, color="#1f77b4"
        )
        ax1.axhline(y=START_CASH, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
        ax1.set_title(
            f"Best OOS Test: {best_test_label}", fontsize=13
        )
        ax1.set_ylabel("Portfolio Value ($)")
        ax1.grid(alpha=0.3)

        colors = ["#2ca02c" if p > 0 else "#d62728" for p in trade_pnl]
        ax2.bar(
            range(len(trade_pnl)), trade_pnl, color=colors, linewidth=0.6, edgecolor="black"
        )
        ax2.axhline(y=0, color="gray", linewidth=0.5)
        ax2.set_ylabel("Trade P&L ($)")
        ax2.set_xlabel("Trade #")
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("best_test_chart.png", dpi=150, bbox_inches="tight")
        print(f"  Chart saved:     best_test_chart.png")

    print("=" * 148)
