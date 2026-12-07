"""
Walk-Forward Historical Backtester for MyEdgeCraft.
Simulates floor-first setups over historical candles with zero look-ahead bias
and computes Win Rate, Profit Factor, Expectancy (R), Sharpe Ratio, Max Drawdown,
and empirical Quarter-Kelly sizing.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from .market_data import fetch_market_data, normalize_binance_symbol
from .indicators import compute_indicators, compute_quant_regime
from .levels_patterns import (
    detect_support_resistance,
    detect_candlestick_patterns,
)
from .risk_engine import evaluate_trade_setup, compute_fractional_kelly


def run_walk_forward_backtest(
    symbol: str,
    df_raw: Optional[pd.DataFrame] = None,
    interval: str = "15m",
    limit: int = 1000,
    lookback_bars: int = 90,
    max_hold_bars: int = 24,
    risk_per_trade_pct: float = 2.0,
    fee_roundtrip_pct: float = 0.10,
    min_score: int = 62,
) -> Dict[str, Any]:
    """
    Runs a causal walk-forward simulation over historical candles.
    At bar t, only candles [t - lookback_bars : t + 1] are visible.
    """
    clean_sym = normalize_binance_symbol(symbol)
    source = "Provided DataFrame"
    if df_raw is None:
        res = fetch_market_data(clean_sym, interval=interval, limit=limit)
        df_raw = res["df"]
        source = res["source"]

    df = compute_indicators(df_raw).reset_index(drop=True)
    n = len(df)
    if n < lookback_bars + 15:
        raise ValueError(f"Insufficient candles ({n}) for backtest lookback ({lookback_bars}).")

    # Precompute causal candlestick patterns on full series (each bar only uses bar t and t-1)
    all_patterns = detect_candlestick_patterns(df)
    patterns_by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for p in all_patterns:
        patterns_by_idx.setdefault(p["index"], []).append(p)

    trades: List[Dict[str, Any]] = []
    equity_curve = [100.0]
    t = lookback_bars

    while t < n - 3:
        row = df.iloc[t]
        rsi_val = float(row["RSI"]) if pd.notna(row["RSI"]) else 50.0
        z_val = float(row["Z_Score"]) if pd.notna(row["Z_Score"]) else 0.0

        # Fast pre-filter: require green bounce candle and avoid overbought bars
        if float(row["Close"]) <= float(row["Open"]) or rsi_val >= 69.0 or z_val >= 1.9:
            t += 1
            continue

        window_df = df.iloc[t - lookback_bars : t + 1]
        levels = detect_support_resistance(window_df, num_levels=5)

        # Slice patterns strictly <= t, shifted relative to window_df
        win_start = t - lookback_bars
        win_patterns = []
        for idx in range(max(1, t - 6), t + 1):
            for pat in patterns_by_idx.get(idx, []):
                p_copy = dict(pat)
                p_copy["index"] = idx - win_start
                win_patterns.append(p_copy)

        regime = compute_quant_regime(window_df, window=30)
        setup = evaluate_trade_setup(
            symbol=clean_sym,
            df=window_df,
            levels=levels,
            patterns=win_patterns,
            formations=[],
            quant_regime=regime,
            max_risk_pct=risk_per_trade_pct,
        )

        # Enter on BUY_FLOOR, BUY_SETUP, or high-conviction WATCH with valid R:R
        if setup["action"] in ("BUY_FLOOR", "BUY_SETUP") or (
            setup["score"] >= min_score and setup["trade_plan"]["rr_pass"] and setup["near_floor"]
        ):
            plan = setup["trade_plan"]
            entry = plan["entry"]
            sl = plan["sl"]
            tp1 = plan["tp1"]
            risk_abs = max(entry - sl, entry * 0.001)

            outcome_r = None
            exit_bar = min(n - 1, t + max_hold_bars)
            exit_reason = "TIMEOUT"

            for f_idx in range(t + 1, min(n, t + max_hold_bars + 1)):
                f_row = df.iloc[f_idx]
                f_low = float(f_row["Low"])
                f_high = float(f_row["High"])

                # Conservative rule: if both SL and TP1 are touched in same bar, SL hits first
                if f_low <= sl:
                    outcome_r = -1.0
                    exit_bar = f_idx
                    exit_reason = "SL"
                    break
                if f_high >= tp1:
                    outcome_r = (tp1 - entry) / risk_abs
                    exit_bar = f_idx
                    exit_reason = "TP1"
                    break

            if outcome_r is None:
                exit_close = float(df.iloc[exit_bar]["Close"])
                outcome_r = (exit_close - entry) / risk_abs

            # Subtract trading fee impact in R units
            fee_r = (fee_roundtrip_pct / max(plan["risk_pct"], 0.1))
            net_r = outcome_r - fee_r

            trade_ret_pct = net_r * risk_per_trade_pct
            new_eq = equity_curve[-1] * (1.0 + trade_ret_pct / 100.0)
            equity_curve.append(new_eq)

            trades.append(
                {
                    "entry_bar": t,
                    "exit_bar": exit_bar,
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "reason": exit_reason,
                    "net_r": round(net_r, 3),
                    "ret_pct": round(trade_ret_pct, 2),
                    "score": setup["score"],
                }
            )
            # Advance past trade exit so we don't overlap positions
            t = exit_bar + 1
        else:
            t += 1

    # Compute Quantitative Performance Metrics
    total = len(trades)
    if total == 0:
        return {
            "symbol": clean_sym,
            "interval": interval,
            "source": source,
            "candles": n,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "net_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "empirical_kelly_pct": 0.0,
            "trades": [],
        }

    r_vals = np.array([tr["net_r"] for tr in trades], dtype=float)
    wins = r_vals[r_vals > 0]
    losses = r_vals[r_vals <= 0]

    win_rate = float(len(wins) / total)
    avg_win_r = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss_r = float(abs(np.mean(losses))) if len(losses) > 0 else 1.0
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    expectancy_r = float(np.mean(r_vals))

    # Max Drawdown on equity curve
    eq_arr = np.array(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(eq_arr)
    drawdowns = (peaks - eq_arr) / peaks * 100.0
    max_dd = float(np.max(drawdowns))
    net_ret = float((eq_arr[-1] / eq_arr[0] - 1.0) * 100.0)

    # Trade Sharpe approximation
    std_r = float(np.std(r_vals))
    sharpe = float((expectancy_r / std_r) * np.sqrt(total)) if std_r > 1e-9 else 0.0

    # Empirical Quarter-Kelly based on actual backtest win rate & payoff ratio
    payoff_b = (avg_win_r / avg_loss_r) if avg_loss_r > 1e-9 else 1.0
    emp_kelly = compute_fractional_kelly(win_rate, payoff_b, max_risk_pct=risk_per_trade_pct)

    return {
        "symbol": clean_sym,
        "interval": interval,
        "source": source,
        "candles": n,
        "total_trades": total,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate_pct": round(win_rate * 100.0, 1),
        "profit_factor": round(profit_factor, 2),
        "expectancy_r": round(expectancy_r, 3),
        "net_return_pct": round(net_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "empirical_kelly_pct": emp_kelly,
        "trades": trades[-10:],
    }
