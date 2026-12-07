"""
MyEdgeCraft CLI Multi-Coin Scanner.
Scans Binance watchlist concurrently for Floor setups, computes INR sizing,
renders annotated EdgeCraft charts, and optionally watches in a live loop.
"""

import argparse
import os
import sys
import time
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
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplcache"))

from myedgecraft.scanner import scan_watchlist
from myedgecraft.vision_engine import render_annotated_chart

console = Console()


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def render_terminal_report(scan_data: dict, save_charts: bool = True) -> None:
    btc = scan_data["btc_benchmark"]
    results = scan_data["results"]

    btc_color = "green" if "Bullish" in btc["trend"] else "red"
    header = (
        f"[bold cyan]MyEdgeCraft Live Scanner[/bold cyan]  |  "
        f"Time: [white]{scan_data['timestamp']}[/white]  |  "
        f"TF: [yellow]{scan_data['primary_interval']}[/yellow] / {scan_data['macro_interval']}\n"
        f"BTC Leader: [bold]{btc['price_fmt']}[/bold]  "
        f"([{btc_color}]{btc['trend']}[/{btc_color}], RSI {btc['rsi']:.1f}, "
        f"MACD {'Bullish' if btc['macd_bullish'] else 'Bearish'})"
    )
    console.print(Panel(header, border_style="cyan"))

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta", expand=False)
    table.add_column("#", justify="center", no_wrap=True)
    table.add_column("Coin", style="bold white", no_wrap=True)
    table.add_column("Price", justify="right", no_wrap=True)
    table.add_column("Trend", no_wrap=True)
    table.add_column("RSI", justify="right", no_wrap=True)
    table.add_column("Floor", justify="right", no_wrap=True)
    table.add_column("Ceiling", justify="right", no_wrap=True)
    table.add_column("R:R", justify="center", no_wrap=True)
    table.add_column("Score", justify="center", no_wrap=True)
    table.add_column("Verdict", no_wrap=False)

    for idx, item in enumerate(results, start=1):
        s = item["setup"]
        plan = s["trade_plan"]

        grade_color = (
            "bold green"
            if s["grade"] in ("A+", "A")
            else ("yellow" if s["grade"] == "B" else "red")
        )
        trend_color = "green" if "Bullish" in s["trend"] else "red"
        verdict_color = (
            "bold green"
            if s["action"] in ("BUY_FLOOR", "BUY_SETUP")
            else ("yellow" if "WATCH" in s["action"] or "WAIT" in s["action"] else "red")
        )

        table.add_row(
            f"#{idx}",
            f"{s['symbol']}\n[dim]{item['source'][:12]}[/dim]",
            s["price_fmt"],
            f"[{trend_color}]{s['trend']}[/{trend_color}]",
            f"{s['rsi']:.1f}",
            f"{s['nearest_floor_fmt']} [dim](-{s['dist_to_floor_pct']:.1f}%)[/dim]",
            f"{s['nearest_ceiling_fmt']} [dim](+{s['dist_to_ceiling_pct']:.1f}%)[/dim]",
            f"1:{plan['rr_tp1']:.2f}",
            f"[{grade_color}]{s['grade']} ({s['score']}%)[/{grade_color}]",
            f"[{verdict_color}]{s['verdict']}[/{verdict_color}]",
        )

    console.print(table)

    # Print detailed plan for top setup & any actionable signals
    top = results[0]["setup"]
    plan = top["trade_plan"]
    sz = top["sizing"]
    q = top.get("quant", {})
    beta_str = f" | BTC Beta {q['btc_beta']}" if q.get("btc_beta") is not None else ""
    detail_msg = (
        f"[bold]Top Ranked Asset: {top['symbol']}[/bold] — {top['verdict']}\n"
        f"• Reason: {top['reason']}\n"
        f"• Quant Math: Z-Score [cyan]{q.get('z_score', 0):+.2f}[/cyan] | "
        f"VWAP {q.get('vwap_fmt', '--')} ({q.get('dist_vwap_pct', 0):+.2f}%) | "
        f"Hurst [magenta]{q.get('hurst', 0.5):.2f}[/magenta] ({q.get('regime', '--')}) | "
        f"R² {q.get('reg_r2', 0):.2f} | Book Imb {q.get('ob_imbalance', 0):+.2f}{beta_str}\n"
        f"• Plan: Entry [cyan]{plan['entry_fmt']}[/cyan]  |  "
        f"Hard SL [red]{plan['sl_fmt']}[/red] (-{plan['risk_pct']}%)  |  "
        f"TP1 [green]{plan['tp1_fmt']}[/green] (1:{plan['rr_tp1']})  |  "
        f"TP2 [green]{plan['tp2_fmt']}[/green] (1:{plan['rr_tp2']})\n"
        f"• Kelly Sizing (₹{sz['capital_inr']:,.0f} @ {sz['leverage']}x, p={sz.get('win_prob_est', 0.5):.0%}, Kelly={sz.get('kelly_risk_pct', 0):.2f}%): "
        f"Margin ₹{sz['margin_inr']:,.0f} (${sz['margin_usdt']:.2f})  |  "
        f"Max Risk [red]-₹{sz['est_loss_inr']:.0f}[/red]  |  "
        f"Est Profit TP1 [green]+₹{sz['est_profit_tp1_inr']:.0f}[/green] / TP2 [green]+₹{sz['est_profit_tp2_inr']:.0f}[/green]"
    )
    console.print(Panel(detail_msg, title="Top Trade Plan & Risk Sizing", border_style="green" if top["grade"] in ("A+", "A") else "yellow"))

    # Alert sound if any coin has Grade A+ or A
    actionable = [r for r in results if r["setup"]["action"] in ("BUY_FLOOR", "BUY_SETUP")]
    if actionable:
        console.print(f"[bold green]ALERT: {len(actionable)} actionable floor setup(s) found![/bold green]")
        print("\a", end="", flush=True)

    if save_charts:
        out_dir = PROJECT_ROOT / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in results:
            sym = item["symbol"]
            out_path = out_dir / f"{sym.lower()}_{scan_data['primary_interval']}.png"
            render_annotated_chart(
                df=item["df_15m"],
                setup=item["setup"],
                levels=item["levels_15m"],
                patterns=item["patterns_15m"],
                formations=item["formations_15m"],
                output_path=str(out_path),
                interval=scan_data["primary_interval"],
                source_label=item["source"],
            )
        console.print(f"[dim]Annotated EdgeCraft charts saved to: {out_dir}[/dim]\n")


def main():
    cfg = load_config()
    acc = cfg.get("account", {})
    default_coins = cfg.get("watchlist", ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SUIUSDT", "SOLUSDT"])

    parser = argparse.ArgumentParser(description="MyEdgeCraft Multi-Coin Binance Floor Scanner")
    parser.add_argument("--coins", nargs="+", default=default_coins, help="List of coins (e.g. BTCUSDT ETHUSDT SUIUSDT)")
    parser.add_argument("--interval", type=str, default=cfg.get("primary_interval", "15m"), help="Primary interval (5m, 15m, 1h)")
    parser.add_argument("--macro", type=str, default=cfg.get("macro_interval", "1h"), help="Macro trend interval (1h, 4h)")
    parser.add_argument("--capital", type=float, default=acc.get("capital_inr", 3000.0), help="Account capital in INR")
    parser.add_argument("--leverage", type=int, default=acc.get("max_leverage", 3), help="Max leverage (1-3)")
    parser.add_argument("--watch", type=int, default=0, help="Auto-refresh interval in seconds (e.g. 60). 0 = run once")
    parser.add_argument("--no-charts", action="store_true", help="Skip saving PNG charts")
    args = parser.parse_args()

    while True:
        scan_data = scan_watchlist(
            symbols=args.coins,
            primary_interval=args.interval,
            macro_interval=args.macro,
            limit=cfg.get("candles_limit", 120),
            capital_inr=args.capital,
            usdt_inr_rate=acc.get("usdt_inr_rate", 85.0),
            max_risk_pct=acc.get("max_risk_pct", 2.0),
            max_leverage=args.leverage,
            min_rr_ratio=acc.get("min_rr_ratio", 1.5),
        )
        render_terminal_report(scan_data, save_charts=not args.no_charts)

        if args.watch <= 0:
            break
        console.print(f"[dim]Next scan in {args.watch}s... (Press Ctrl+C to stop)[/dim]")
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            console.print("\n[yellow]Scanner stopped by user.[/yellow]")
            break


if __name__ == "__main__":
    main()
