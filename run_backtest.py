"""
MyEdgeCraft Walk-Forward Historical Backtester CLI.
Evaluates the Quant Floor-First strategy across 1,000 live Binance candles per coin
and reports Win Rate, Profit Factor, Expectancy (R), Sharpe Ratio, and Kelly %.
"""

import argparse
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
from myedgecraft.backtester import run_walk_forward_backtest

console = Console()


def load_watchlist() -> list:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
            return cfg.get("watchlist", ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SUIUSDT", "SOLUSDT"])
    return ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SUIUSDT", "SOLUSDT"]


def main():
    parser = argparse.ArgumentParser(description="MyEdgeCraft Historical Backtester")
    parser.add_argument("--coins", nargs="+", default=load_watchlist(), help="Coins to backtest")
    parser.add_argument("--interval", type=str, default="15m", help="Candle interval (15m, 1h)")
    parser.add_argument("--candles", type=int, default=1000, help="Number of historical candles (up to 1000)")
    parser.add_argument("--risk-pct", type=float, default=2.0, help="Risk per trade (%)")
    args = parser.parse_args()

    console.print(
        Panel(
            f"[bold cyan]MyEdgeCraft Quant Walk-Forward Backtester[/bold cyan]\n"
            f"Interval: [yellow]{args.interval}[/yellow] | Candles: [white]{args.candles}[/white] | "
            f"Risk/Trade: [white]{args.risk_pct}%[/white] | Fee: 0.10% round-trip",
            border_style="cyan",
        )
    )

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Coin", style="bold white", no_wrap=True)
    table.add_column("Src", no_wrap=True)
    table.add_column("Tr", justify="right", no_wrap=True)
    table.add_column("Win%", justify="right", no_wrap=True)
    table.add_column("PF", justify="right", no_wrap=True)
    table.add_column("Exp", justify="right", no_wrap=True)
    table.add_column("Ret%", justify="right", no_wrap=True)
    table.add_column("DD%", justify="right", no_wrap=True)
    table.add_column("Shrp", justify="right", no_wrap=True)
    table.add_column("Kly%", justify="right", no_wrap=True)

    for sym in args.coins:
        res = run_walk_forward_backtest(
            symbol=sym,
            interval=args.interval,
            limit=args.candles,
            risk_per_trade_pct=args.risk_pct,
        )
        ret_col = "green" if res["net_return_pct"] > 0 else "red"
        exp_col = "green" if res["expectancy_r"] > 0 else "red"
        src_short = "Binance" if "Binance" in res["source"] else ("Yahoo" if "Yahoo" in res["source"] else "Sim")
        table.add_row(
            res["symbol"].replace("USDT", ""),
            src_short,
            str(res["total_trades"]),
            f"{res['win_rate_pct']:.1f}%",
            f"{res['profit_factor']:.2f}",
            f"[{exp_col}]{res['expectancy_r']:+.2f}R[/{exp_col}]",
            f"[{ret_col}]{res['net_return_pct']:+.1f}%[/{ret_col}]",
            f"-{res['max_drawdown_pct']:.1f}%",
            f"{res['sharpe']:.2f}",
            f"{res['empirical_kelly_pct']:.1f}%",
        )

    console.print(table)


if __name__ == "__main__":
    main()
