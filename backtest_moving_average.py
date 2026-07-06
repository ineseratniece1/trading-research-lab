import yfinance as yf
import backtrader as bt
import datetime


class MovingAverageCross(bt.Strategy):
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


if __name__ == "__main__":
    cerebro = bt.Cerebro()

    df = yf.download("AAPL", start="2018-01-01", end=datetime.date.today())
    df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    data = bt.feeds.PandasData(dataname=df)

    cerebro.adddata(data)
    cerebro.addstrategy(MovingAverageCross)
    cerebro.broker.setcash(10000.0)
    cerebro.broker.setcommission(commission=0.001)

    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio, _name="sharpe",
        timeframe=bt.TimeFrame.Days, annualize=True,
    )

    start_cash = cerebro.broker.getvalue()
    results = cerebro.run()
    end_cash = cerebro.broker.getvalue()
    total_return = (end_cash - start_cash) / start_cash * 100

    strat = results[0]

    dd = strat.analyzers.drawdown.get_analysis()
    ta = strat.analyzers.trades.get_analysis()
    sr = strat.analyzers.sharpe.get_analysis()

    num_trades = ta.get("total", {}).get("closed", 0)
    won = ta.get("won", {})
    lost = ta.get("lost", {})
    win_count = won.get("total", 0)
    loss_count = lost.get("total", 0)
    win_rate = (win_count / num_trades * 100) if num_trades > 0 else 0.0
    best_trade = won.get("pnl", {}).get("max", 0.0) or 0.0
    worst_trade = lost.get("pnl", {}).get("max", 0.0) or 0.0
    sharpe = sr.get("sharperatio", None)

    first_close = df["close"].iloc[0]
    last_close = df["close"].iloc[-1]
    bh_return = (last_close - first_close) / first_close * 100

    print("=" * 54)
    print(f"  {'BACKTEST RESULTS — AAPL (50/200 SMA CROSS)':^50}")
    print("=" * 54)
    print(f"  Period:         2018-01-01 to {datetime.date.today()}")
    print(f"  Starting Cash:  ${start_cash:>8,.2f}")
    print(f"  Final Value:    ${end_cash:>8,.2f}")
    print(f"  Strategy Return: {total_return:>7.2f}%")
    print(f"  Buy & Hold:      {bh_return:>7.2f}%")
    print(f"  Max Drawdown:    {dd['max']['drawdown']:.2f}%")
    if sharpe is not None:
        print(f"  Sharpe Ratio:    {sharpe:.2f}")
    else:
        print("  Sharpe Ratio:    N/A")
    print(f"  Trades:         {num_trades}")
    print(f"  Win Rate:       {win_rate:.1f}%")
    print(f"  Best Trade:     ${best_trade:>8,.2f}")
    print(f"  Worst Trade:    ${worst_trade:>8,.2f}")
    print("=" * 54)

    import matplotlib.pyplot as plt
    df["close"].plot(label="AAPL Close", linewidth=0.8)
    df["sma50"] = df["close"].rolling(50).mean()
    df["sma200"] = df["close"].rolling(200).mean()
    df["sma50"].plot(label="50-day SMA", linewidth=1)
    df["sma200"].plot(label="200-day SMA", linewidth=1)
    plt.title("AAPL — 50/200 SMA Crossover Strategy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("backtest_chart.png", dpi=150, bbox_inches="tight")
    print(f"  Chart saved as:  backtest_chart.png")
    print("=" * 54)
