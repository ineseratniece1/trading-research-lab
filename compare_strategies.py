import yfinance as yf
import backtrader as bt
import datetime
import pandas as pd
import matplotlib.pyplot as plt


class SmaCross50_200(bt.Strategy):
    params = (("pfast", 50), ("pslow", 200))

    def __init__(self):
        self.fast_ma = bt.ind.SMA(self.data.close, period=self.p.pfast)
        self.slow_ma = bt.ind.SMA(self.data.close, period=self.p.pslow)
        self.crossover = bt.ind.CrossOver(self.fast_ma, self.slow_ma)

    def next(self):
        if not self.position:
            if self.crossover > 0:
                self.buy()
        elif self.crossover < 0:
            self.close()


class SmaCross20_100(bt.Strategy):
    params = (("pfast", 20), ("pslow", 100))

    def __init__(self):
        self.fast_ma = bt.ind.SMA(self.data.close, period=self.p.pfast)
        self.slow_ma = bt.ind.SMA(self.data.close, period=self.p.pslow)
        self.crossover = bt.ind.CrossOver(self.fast_ma, self.slow_ma)

    def next(self):
        if not self.position:
            if self.crossover > 0:
                self.buy()
        elif self.crossover < 0:
            self.close()


class RsiStrategy(bt.Strategy):
    params = (("rsi_period", 14), ("rsi_low", 30), ("rsi_high", 70))

    def __init__(self):
        self.rsi = bt.ind.RSI(self.data.close, period=self.p.rsi_period)

    def next(self):
        if not self.position:
            if self.rsi < self.p.rsi_low:
                self.buy()
        elif self.rsi > self.p.rsi_high:
            self.close()


def run_strategy(strategy_class, df, strategy_name):
    cerebro = bt.Cerebro()
    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)
    cerebro.addstrategy(strategy_class)
    cerebro.broker.setcash(10000.0)
    cerebro.broker.setcommission(commission=0.001)

    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="returns")

    start_cash = cerebro.broker.getvalue()
    results = cerebro.run()
    end_cash = cerebro.broker.getvalue()
    total_return = (end_cash - start_cash) / start_cash * 100

    strat = results[0]
    dd = strat.analyzers.drawdown.get_analysis()
    ta = strat.analyzers.trades.get_analysis()
    ret_series = strat.analyzers.returns.get_analysis()

    ret_index = sorted(ret_series.keys())
    cum_returns = pd.Series(
        [1 + ret_series[d] for d in ret_index],
        index=ret_index,
        name=strategy_name,
    ).cumprod()

    num_trades = ta.get("total", {}).get("closed", 0)
    won = ta.get("won", {})
    lost = ta.get("lost", {})
    win_count = won.get("total", 0)
    win_rate = (win_count / num_trades * 100) if num_trades > 0 else None

    return {
        "name": strategy_name,
        "final_value": end_cash,
        "total_return": total_return,
        "max_drawdown": dd["max"]["drawdown"],
        "trades": num_trades,
        "win_rate": win_rate,
        "equity_curve": cum_returns,
    }


if __name__ == "__main__":
    df = yf.download("AAPL", start="2018-01-01", end=datetime.date.today())
    df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]

    first_close = df["close"].iloc[0]
    last_close = df["close"].iloc[-1]
    bh_return = (last_close - first_close) / first_close * 100

    strategies = [
        (SmaCross50_200, "50/200 SMA"),
        (SmaCross20_100, "20/100 SMA"),
        (RsiStrategy, "RSI"),
    ]

    results = []
    for strategy_class, name in strategies:
        result = run_strategy(strategy_class, df, name)
        results.append(result)

    print("=" * 72)
    print(f"  {'STRATEGY COMPARISON — AAPL (2018-01-01 to ' + str(datetime.date.today()) + ')':^70}")
    print("=" * 72)
    print(f"  {'Strategy':<20} {'Final':>10} {'Return':>8} {'Drawdown':>10} {'Trades':>7} {'Win Rate':>9}")
    print("  " + "-" * 66)
    print(f"  {'Buy & Hold':<20} ${last_close * 10000 / first_close:>7,.2f} {bh_return:>7.2f}% {'N/A':>10} {'N/A':>7} {'N/A':>9}")
    for r in results:
        wr = f"{r['win_rate']:.1f}%" if r['win_rate'] is not None else "N/A"
        print(f"  {r['name']:<20} ${r['final_value']:>7,.2f} {r['total_return']:>7.2f}% {r['max_drawdown']:>9.2f}% {r['trades']:>7} {wr:>9}")
    print("=" * 72)

    plt.figure(figsize=(12, 6))
    bh_equity = df["close"] / first_close * 10000
    bh_equity.plot(label="Buy & Hold", linewidth=0.8, alpha=0.7)
    for r in results:
        r["equity_curve"].plot(label=r["name"], linewidth=1)

    plt.title("AAPL — Strategy Comparison (Equity Curves)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("strategy_comparison.png", dpi=150, bbox_inches="tight")
    print("  Chart saved as:  strategy_comparison.png")
    print("=" * 72)
