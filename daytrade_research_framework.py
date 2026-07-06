import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

START_CASH = 10000.0
RISK_PCT = 0.01
COMMISSION = 0.001
SLIPPAGE = 0.0005
MIN_TEST_TRADES = 20
MAX_SINGLE_TRADE_CONTRIB = 0.50

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "SPY", "QQQ"]
MARKET_OPEN = pd.Timestamp("09:30").time()
MARKET_CLOSE = pd.Timestamp("16:00").time()

today = datetime.date.today()
start_date = today - datetime.timedelta(days=40)


def build_result(trades, account_value):
    if not trades:
        return None
    pnl = [t["pnl"] for t in trades]
    wins = [p for p in pnl if p > 0]
    losses = [p for p in pnl if p <= 0]
    num = len(trades)
    wr = len(wins) / num * 100
    aw = sum(wins) / len(wins) if wins else 0.0
    al = sum(losses) / len(losses) if losses else 0.0
    ret = (account_value - START_CASH) / START_CASH * 100
    pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
    abs_pnl = [abs(p) for p in pnl]
    largest_contrib = max(abs_pnl) / sum(abs_pnl) if sum(abs_pnl) > 0 else 0
    return {
        "trades": num, "win_rate": wr, "avg_win": aw, "avg_loss": al,
        "profit_factor": pf, "final_value": account_value,
        "total_return": ret, "largest_contrib": largest_contrib,
        "_pnl": pnl, "_trade_list": trades,
    }


def download(ticker):
    df = yf.download(ticker, interval="5m", start=start_date, end=today, progress=False)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df.between_time("09:30", "16:00")
    df["date"] = df.index.date
    return df


# ── Strategy 1: Opening Range Breakout ──────────────────────────────────

def orb_backtest(df, or_min, tp_r, direction):
    acct = START_CASH
    trades = []
    cutoff = (pd.Timestamp("09:30") + pd.Timedelta(minutes=or_min)).time()
    for day, dd in df.groupby("date"):
        dd = dd.sort_index()
        or_bars = dd[dd.index.time <= cutoff]
        if len(or_bars) < 2:
            continue
        or_high, or_low = or_bars["high"].max(), or_bars["low"].min()
        tb = dd[(dd.index.time > cutoff) & (dd.index.time <= MARKET_CLOSE)]
        if len(tb) == 0:
            continue
        entry = None
        for _, b in tb.iterrows():
            if direction == "long" and b["close"] > or_high:
                entry = b; break
            if direction == "short" and b["close"] < or_low:
                entry = b; break
        if entry is None:
            continue
        slip = 1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE
        ep = entry["close"] * slip
        if direction == "long":
            sl, r = or_low, ep - or_low
            tp = ep + tp_r * r
        else:
            sl, r = or_high, or_high - ep
            tp = ep - tp_r * r
        if r <= 0:
            continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1:
            continue
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if b.name <= entry.name: continue
            if direction == "long":
                if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
                if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
            else:
                if b["high"] >= sl: xp = sl * (1 + SLIPPAGE); xr = "stop"; break
                if b["low"] <= tp: xp = tp * (1 + SLIPPAGE); xr = "tp"; break
        if xp is None:
            se = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            xp = dd.iloc[-1]["close"] * se; xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl, "entry_price": ep, "exit_price": xp, "exit_reason": xr})
    return build_result(trades, acct)


# ── Strategy 2: Opening Range Reversal (Fakeout) ────────────────────────

def reversal_backtest(df, or_min, tp_r):
    acct = START_CASH
    trades = []
    cutoff = (pd.Timestamp("09:30") + pd.Timedelta(minutes=or_min)).time()
    for day, dd in df.groupby("date"):
        dd = dd.sort_index()
        or_bars = dd[dd.index.time <= cutoff]
        if len(or_bars) < 2:
            continue
        or_high, or_low = or_bars["high"].max(), or_bars["low"].min()
        tb = dd[(dd.index.time > cutoff) & (dd.index.time <= MARKET_CLOSE)]
        if len(tb) == 0:
            continue
        faked_low = False; faked_high = False
        entry = None; direction = None
        for _, b in tb.iterrows():
            if not faked_low and b["low"] < or_low:
                faked_low = True
            if not faked_high and b["high"] > or_high:
                faked_high = True
            if faked_low and b["close"] > or_low and direction is None:
                entry = b; direction = "long"; break
            if faked_high and b["close"] < or_high and direction is None:
                entry = b; direction = "short"; break
        if entry is None:
            continue
        ep = entry["close"] * (1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE)
        if direction == "long":
            sl, r = or_low * 0.9995, ep - or_low * 0.9995
            tp = ep + tp_r * r
        else:
            sl, r = or_high * 1.0005, or_high * 1.0005 - ep
            tp = ep - tp_r * r
        if r <= 0: continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1: continue
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if b.name <= entry.name: continue
            if direction == "long":
                if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
                if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
            else:
                if b["high"] >= sl: xp = sl * (1 + SLIPPAGE); xr = "stop"; break
                if b["low"] <= tp: xp = tp * (1 + SLIPPAGE); xr = "tp"; break
        if xp is None:
            se = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            xp = dd.iloc[-1]["close"] * se; xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl})
    return build_result(trades, acct)


# ── Strategy 3: VWAP Pullback ──────────────────────────────────────────

TRADE_START = pd.Timestamp("10:00").time()
TRADE_END = pd.Timestamp("15:30").time()

def vwap_backtest(df, touch_buffer, tp_r):
    acct = START_CASH
    trades = []
    for day, dd in df.groupby("date"):
        dd = dd.sort_index()
        dd["vwap"] = (dd["close"] * dd["volume"]).cumsum() / dd["volume"].cumsum()
        tb = dd[(dd.index.time >= TRADE_START) & (dd.index.time <= TRADE_END)]
        if len(tb) < 3: continue
        above = False; touched = False; plow = None; entry = None
        for _, b in tb.iterrows():
            if b["close"] > b["vwap"]: above = True
            if above and not touched and b["low"] <= b["vwap"] * (1 + touch_buffer):
                touched = True; plow = b["low"]
            if touched and entry is None and b["close"] > b["vwap"]:
                entry = b; break
        if entry is None or plow is None: continue
        ep = entry["close"] * (1 + SLIPPAGE)
        sl = plow * 0.9995; r = ep - sl
        if r <= 0: continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1: continue
        tp = ep + tp_r * r
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if b.name <= entry.name: continue
            if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
            if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
        if xp is None:
            xp = dd.iloc[-1]["close"] * (1 - SLIPPAGE); xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl})
    return build_result(trades, acct)


# ── Strategy 4: RSI Mean Reversion ──────────────────────────────────────

def rsi_backtest(df, period, oversold, overbought, tp_r):
    acct = START_CASH
    trades = []
    for day, dd in df.groupby("date"):
        dd = dd.sort_index()
        delta = dd["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        dd["rsi"] = 100 - (100 / (1 + rs))
        tb = dd[(dd.index.time >= TRADE_START) & (dd.index.time <= TRADE_END)].copy()
        if len(tb) < period + 2: continue
        direction = None; entry = None; plow = None; phigh = None
        for _, b in tb.iterrows():
            if pd.isna(b["rsi"]): continue
            if direction is None and b["rsi"] < oversold:
                direction = "long"; plow = b["low"]
            if direction is None and b["rsi"] > overbought:
                direction = "short"; phigh = b["high"]
            if direction == "long" and b["close"] > b["close"] and b["rsi"] >= oversold:
                pass
            if direction == "long" and entry is None and b["rsi"] > oversold:
                entry = b; break
            if direction == "short" and entry is None and b["rsi"] < overbought:
                entry = b; break
        if entry is None: continue
        ep = entry["close"] * (1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE)
        if direction == "long":
            sl = plow * 0.9995; r = ep - sl; tp = ep + tp_r * r
        else:
            sl = phigh * 1.0005; r = sl - ep; tp = ep - tp_r * r
        if r <= 0: continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1: continue
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if b.name <= entry.name: continue
            if direction == "long":
                if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
                if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
            else:
                if b["high"] >= sl: xp = sl * (1 + SLIPPAGE); xr = "stop"; break
                if b["low"] <= tp: xp = tp * (1 + SLIPPAGE); xr = "tp"; break
        if xp is None:
            se = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            xp = dd.iloc[-1]["close"] * se; xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl})
    return build_result(trades, acct)


# ── Strategy 5: Gap Fade ───────────────────────────────────────────────

def gap_fade_backtest(df, gap_threshold, tp_r):
    acct = START_CASH
    trades = []
    dates = sorted(df["date"].unique())
    prev_close = {}
    for i, d in enumerate(dates):
        dd = df[df["date"] == d].sort_index()
        if i == 0:
            prev_close[d] = dd.iloc[-1]["close"]
            continue
        prev_d = dates[i - 1]
        pc = prev_close[prev_d]
        first = dd.iloc[0]
        gap_pct = (first["open"] - pc) / pc
        direction = None
        if gap_pct > gap_threshold:
            direction = "short"
        elif gap_pct < -gap_threshold:
            direction = "long"
        if direction is None:
            prev_close[d] = dd.iloc[-1]["close"]
            continue
        tb = dd[(dd.index.time >= TRADE_START) & (dd.index.time <= MARKET_CLOSE)]
        if len(tb) < 2:
            prev_close[d] = dd.iloc[-1]["close"]
            continue
        ep = first["open"] * (1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE)
        if direction == "long":
            sl = ep * 0.995; r = ep - sl; tp = ep + tp_r * r
        else:
            sl = ep * 1.005; r = sl - ep; tp = ep - tp_r * r
        if r <= 0:
            prev_close[d] = dd.iloc[-1]["close"]
            continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1:
            prev_close[d] = dd.iloc[-1]["close"]
            continue
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if direction == "long":
                if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
                if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
            else:
                if b["high"] >= sl: xp = sl * (1 + SLIPPAGE); xr = "stop"; break
                if b["low"] <= tp: xp = tp * (1 + SLIPPAGE); xr = "tp"; break
        if xp is None:
            se = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            xp = dd.iloc[-1]["close"] * se; xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl})
        prev_close[d] = dd.iloc[-1]["close"]
    return build_result(trades, acct)


# ── Strategy 6: Prev Day High/Low Breakout ──────────────────────────────

def pdh_pdl_backtest(df, tp_r, direction):
    acct = START_CASH
    trades = []
    dates = sorted(df["date"].unique())
    prev_high = {}; prev_low = {}
    for i, d in enumerate(dates):
        dd = df[df["date"] == d].sort_index()
        if i == 0:
            prev_high[d] = dd["high"].max()
            prev_low[d] = dd["low"].min()
            continue
        prev_d = dates[i - 1]
        ph = prev_high[prev_d]
        pl = prev_low[prev_d]
        tb = dd[(dd.index.time >= TRADE_START) & (dd.index.time <= MARKET_CLOSE)]
        if len(tb) < 2:
            prev_high[d] = dd["high"].max()
            prev_low[d] = dd["low"].min()
            continue
        entry = None
        for _, b in tb.iterrows():
            if direction == "long" and b["close"] > ph:
                entry = b; break
            if direction == "short" and b["close"] < pl:
                entry = b; break
        if entry is None:
            prev_high[d] = dd["high"].max()
            prev_low[d] = dd["low"].min()
            continue
        ep = entry["close"] * (1 + SLIPPAGE if direction == "long" else 1 - SLIPPAGE)
        if direction == "long":
            sl = ph * 0.995; r = ep - sl; tp = ep + tp_r * r
        else:
            sl = pl * 1.005; r = sl - ep; tp = ep - tp_r * r
        if r <= 0:
            prev_high[d] = dd["high"].max()
            prev_low[d] = dd["low"].min()
            continue
        sz = int((acct * RISK_PCT) / r)
        if sz < 1:
            prev_high[d] = dd["high"].max()
            prev_low[d] = dd["low"].min()
            continue
        ec = sz * ep; ecom = ec * COMMISSION
        xp, xr = None, None
        for _, b in tb.iterrows():
            if b.name <= entry.name: continue
            if direction == "long":
                if b["low"] <= sl: xp = sl * (1 - SLIPPAGE); xr = "stop"; break
                if b["high"] >= tp: xp = tp * (1 - SLIPPAGE); xr = "tp"; break
            else:
                if b["high"] >= sl: xp = sl * (1 + SLIPPAGE); xr = "stop"; break
                if b["low"] <= tp: xp = tp * (1 + SLIPPAGE); xr = "tp"; break
        if xp is None:
            se = 1 - SLIPPAGE if direction == "long" else 1 + SLIPPAGE
            xp = dd.iloc[-1]["close"] * se; xr = "close"
        xpr = sz * xp; xcom = xpr * COMMISSION
        pnl = xpr - xcom - (ec + ecom)
        acct += pnl
        trades.append({"pnl": pnl})
        prev_high[d] = dd["high"].max()
        prev_low[d] = dd["low"].min()
    return build_result(trades, acct)


# ── Strategy definitions ────────────────────────────────────────────────

STRATEGIES = []

# 1. ORB
for d in ["long", "short"]:
    for o in [15, 30, 45]:
        for t in [1.0, 1.5, 2.0]:
            STRATEGIES.append(("ORB", {"direction": d, "or_min": o, "tp_r": t},
                               lambda df, o=o, t=t, d=d: orb_backtest(df, o, t, d)))

# 2. Reversal
for t in [1.0, 1.5, 2.0]:
    STRATEGIES.append(("OR_Reversal", {"or_min": 30, "tp_r": t},
                       lambda df, t=t: reversal_backtest(df, 30, t)))

# 3. VWAP
for tb in [0.0, 0.001]:
    for t in [1.0, 1.5, 2.0]:
        STRATEGIES.append(("VWAP_Pullback", {"touch": tb, "tp_r": t},
                           lambda df, tb=tb, t=t: vwap_backtest(df, tb, t)))

# 4. RSI
for d in ["long", "short"]:
    for thr, lbl in [(30, "30"), (35, "35")]:
        for t in [1.0, 1.5, 2.0]:
            ob = 70 if lbl == "30" else 65
            STRATEGIES.append(("RSI_Reversion", {"direction": d, "threshold": lbl, "tp_r": t},
                               lambda df, d=d, thr=thr, ob=ob, t=t: rsi_backtest(df, 14, thr, ob, t)))

# 5. Gap Fade
for g in [0.003, 0.005, 0.01]:
    for t in [1.0, 1.5, 2.0]:
        STRATEGIES.append(("Gap_Fade", {"gap": g, "tp_r": t},
                           lambda df, g=g, t=t: gap_fade_backtest(df, g, t)))

# 6. PDH/PDL Breakout
for d in ["long", "short"]:
    for t in [1.0, 1.5, 2.0]:
        STRATEGIES.append(("PDH_PDL_Breakout", {"direction": d, "tp_r": t},
                           lambda df, d=d, t=t: pdh_pdl_backtest(df, t, d)))

# ── Walk-forward runner ────────────────────────────────────────────────

all_results = []
rejected = []
best_valid = None
best_label = ""

for ticker in TICKERS:
    print(f"\n--- {ticker} ---")
    df = download(ticker)
    if df is None:
        print("  No data, skipping")
        continue
    dates = sorted(df["date"].unique())
    if len(dates) < 10:
        print(f"  Only {len(dates)} days, skipping")
        continue
    split = max(1, int(len(dates) * 0.7))
    train_dates = set(dates[:split])
    test_dates = set(dates[split:])
    train_df = df[df["date"].isin(train_dates)]
    test_df = df[df["date"].isin(test_dates)]
    print(f"  Train: {len(train_dates)}d  Test: {len(test_dates)}d")

    seen_configs = set()
    for sname, sparams, sfunc in STRATEGIES:
        cfg_key = f"{sname}_{sparams}"
        if cfg_key in seen_configs:
            continue
        seen_configs.add(cfg_key)

        train_r = sfunc(train_df.copy())
        if train_r is None or train_r["trades"] < 5:
            continue
        test_r = sfunc(test_df.copy())
        if test_r is None:
            continue

        row = {
            "strategy": sname, "ticker": ticker, **sparams,
            "train_return": round(train_r["total_return"], 2),
            "test_return": round(test_r["total_return"], 2),
            "test_trades": test_r["trades"],
            "test_win_rate": round(test_r["win_rate"], 1),
            "test_avg_win": round(test_r["avg_win"], 2),
            "test_avg_loss": round(test_r["avg_loss"], 2),
            "test_profit_factor": round(test_r["profit_factor"], 2),
            "test_max_dd": 0,
            "test_largest_contrib": round(test_r["largest_contrib"], 4),
            "test_final": round(test_r["final_value"], 2),
            "accepted": "",
        }

        reason = []
        if test_r["trades"] < MIN_TEST_TRADES:
            reason.append(f"trades={test_r['trades']}<{MIN_TEST_TRADES}")
        if test_r["largest_contrib"] > MAX_SINGLE_TRADE_CONTRIB:
            reason.append(f"1trade={test_r['largest_contrib']:.1%}>{MAX_SINGLE_TRADE_CONTRIB:.0%}")

        if reason:
            row["accepted"] = "REJECTED: " + "; ".join(reason)
            rejected.append(row)
        else:
            row["accepted"] = "ACCEPTED"
            all_results.append(row)
            lbl = f"{sname} {ticker} {sparams}"
            if best_valid is None or test_r["final_value"] > best_valid["__final"]:
                best_valid = {"result": test_r, "label": lbl, "__final": test_r["final_value"]}

print("\n" + "=" * 140)
print("  DAY TRADING RESEARCH FRAMEWORK — WALK-FORWARD RESULTS")
print("=" * 140)
h = (f"  {'Strategy':<18} {'Ticker':<6} {'Params':<22} {'TrnRet':>7} {'TstRet':>7}"
     f" {'Trds':>5} {'Win%':>6} {'AvgWin':>8} {'AvgLoss':>8} {'PF':>6}"
     f" {'1Trade':>7} {'Status'}")
print(h)
print("  " + "-" * 112)

for r in all_results:
    p = {k: v for k, v in r.items() if k not in [
        "strategy", "ticker", "train_return", "test_return", "test_trades",
        "test_win_rate", "test_avg_win", "test_avg_loss", "test_profit_factor",
        "test_max_dd", "test_largest_contrib", "test_final", "accepted"]}
    ps = " ".join(f"{k}={v}" for k, v in p.items())
    print(f"  {r['strategy']:<18} {r['ticker']:<6} {ps:<22}"
          f" {r['train_return']:>6.2f}% {r['test_return']:>6.2f}%"
          f" {r['test_trades']:>5} {r['test_win_rate']:>5.1f}%"
          f" ${r['test_avg_win']:>6,.2f} ${r['test_avg_loss']:>6,.2f}"
          f" {r['test_profit_factor']:>5.2f} {r['test_largest_contrib']:>6.1%}"
          f" {'✅' if 'ACCEPTED' in str(r['accepted']) else '❌'}")

for r in rejected:
    p = {k: v for k, v in r.items() if k not in [
        "strategy", "ticker", "train_return", "test_return", "test_trades",
        "test_win_rate", "test_avg_win", "test_avg_loss", "test_profit_factor",
        "test_max_dd", "test_largest_contrib", "test_final", "accepted"]}
    ps = " ".join(f"{k}={v}" for k, v in p.items())
    print(f"  {r['strategy']:<18} {r['ticker']:<6} {ps:<22}"
          f" {r['train_return']:>6.2f}% {r['test_return']:>6.2f}%"
          f" {r['test_trades']:>5} {r['test_win_rate']:>5.1f}%"
          f" ${r['test_avg_win']:>6,.2f} ${r['test_avg_loss']:>6,.2f}"
          f" {r['test_profit_factor']:>5.2f} {r['test_largest_contrib']:>6.1%}"
          f" {'✅' if 'ACCEPTED' in str(r['accepted']) else '❌'}")

print("=" * 140)

accepted_count = len(all_results)
print(f"\n  Accepted: {accepted_count}  |  Rejected: {len(rejected)}")

if accepted_count > 0:
    all_df = pd.DataFrame(all_results)
    all_df.to_csv("daytrade_research_results.csv", index=False)
    print(f"  Saved: daytrade_research_results.csv")

    rej_df = pd.DataFrame(rejected)
    rej_df.to_csv("rejected_results.csv", index=False)
    print(f"  Saved: rejected_results.csv")

    if best_valid:
        print(f"\n  Best valid: {best_valid['label']}")
        print(f"  Final: ${best_valid['__final']:,.2f}")
        tl = best_valid["result"].get("_trade_list", [])
        if tl:
            pd.DataFrame(tl).to_csv("best_valid_trades.csv", index=False)
            print(f"  Saved: best_valid_trades.csv")
        equity = pd.Series([START_CASH] + [START_CASH] + [START_CASH])
        try:
            pnl = best_valid["result"].get("_pnl", [])
            if pnl:
                eq = [START_CASH]
                for p in pnl:
                    eq.append(eq[-1] + p)
                equity = pd.Series(eq)
            fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
            a1.plot(range(len(equity)), equity.values, linewidth=1.2, color="#1f77b4")
            a1.fill_between(range(len(equity)), START_CASH, equity.values, alpha=0.15, color="#1f77b4")
            a1.axhline(y=START_CASH, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
            a1.set_title(f"Best Valid: {best_valid['label']}", fontsize=13)
            a1.set_ylabel("Portfolio Value ($)"); a1.grid(alpha=0.3)
            colors = ["#2ca02c" if p > 0 else "#d62728" for p in pnl]
            a2.bar(range(len(pnl)), pnl, color=colors, linewidth=0.6, edgecolor="black")
            a2.axhline(y=0, color="gray", linewidth=0.5)
            a2.set_ylabel("Trade P&L ($)"); a2.set_xlabel("Trade #"); a2.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig("best_valid_chart.png", dpi=150, bbox_inches="tight")
            print(f"  Saved: best_valid_chart.png")
        except Exception:
            pass
else:
    print("\n  No valid edge found with this free dataset.")
    print("  All strategy/ticker combinations failed acceptance criteria.")
    print("  (Rejected: insufficient trades or single-trade dominance)")

print("=" * 140)
