"""
Multi-Coin Concurrent Floor Scanner for MyEdgeCraft.
Scans BTC first as the market benchmark, then evaluates all watchlist coins
on both 15m (execution) and 1h (macro trend) timeframes concurrently.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np

from .market_data import fetch_market_data, fetch_binance_orderbook, normalize_binance_symbol
from .indicators import compute_indicators, compute_quant_regime
from .levels_patterns import (
    detect_support_resistance,
    detect_candlestick_patterns,
    detect_chart_formations,
)
from .risk_engine import evaluate_trade_setup


def _compute_btc_beta(df_coin, df_btc) -> Optional[float]:
    """Computes rolling return Beta relative to BTCUSDT."""
    if df_btc is None or len(df_coin) < 30 or len(df_btc) < 30:
        return None
    r_coin = df_coin["Close"].pct_change().dropna().iloc[-60:].values
    r_btc = df_btc["Close"].pct_change().dropna().iloc[-60:].values
    m = min(len(r_coin), len(r_btc))
    if m < 20:
        return None
    var_btc = float(np.var(r_btc[-m:]))
    if var_btc <= 1e-12:
        return None
    cov = float(np.cov(r_coin[-m:], r_btc[-m:])[0, 1])
    return round(cov / var_btc, 2)


def analyze_single_coin(
    symbol: str,
    primary_interval: str = "15m",
    macro_interval: str = "1h",
    limit: int = 120,
    btc_context: Optional[Dict[str, Any]] = None,
    btc_df=None,
    capital_inr: float = 3000.0,
    usdt_inr_rate: float = 85.0,
    max_risk_pct: float = 2.0,
    max_leverage: int = 3,
    min_rr_ratio: float = 1.5,
) -> Dict[str, Any]:
    """Fetches and analyzes both 15m and 1h charts for a single coin with quant metrics."""
    clean_sym = normalize_binance_symbol(symbol)

    # Fetch 15m, 1h, and live Order Book depth
    primary_res = fetch_market_data(clean_sym, interval=primary_interval, limit=limit)
    macro_res = fetch_market_data(clean_sym, interval=macro_interval, limit=limit)
    orderbook = fetch_binance_orderbook(clean_sym) if primary_res["is_live"] else None

    df_15m = compute_indicators(primary_res["df"])
    df_1h = compute_indicators(macro_res["df"])

    levels_15m = detect_support_resistance(df_15m)
    patterns_15m = detect_candlestick_patterns(df_15m)
    formations_15m = detect_chart_formations(df_15m)
    regime_15m = compute_quant_regime(df_15m)

    levels_1h = detect_support_resistance(df_1h)
    patterns_1h = detect_candlestick_patterns(df_1h)
    formations_1h = detect_chart_formations(df_1h)
    regime_1h = compute_quant_regime(df_1h)

    btc_beta = None if clean_sym == "BTCUSDT" else _compute_btc_beta(df_15m, btc_df)

    macro_setup = evaluate_trade_setup(
        symbol=clean_sym,
        df=df_1h,
        levels=levels_1h,
        patterns=patterns_1h,
        formations=formations_1h,
        quant_regime=regime_1h,
        capital_inr=capital_inr,
        usdt_inr_rate=usdt_inr_rate,
        max_risk_pct=max_risk_pct,
        max_leverage=max_leverage,
        min_rr_ratio=min_rr_ratio,
    )

    primary_setup = evaluate_trade_setup(
        symbol=clean_sym,
        df=df_15m,
        levels=levels_15m,
        patterns=patterns_15m,
        formations=formations_15m,
        macro_summary=macro_setup,
        btc_context=btc_context,
        orderbook=orderbook,
        quant_regime=regime_15m,
        btc_beta=btc_beta,
        capital_inr=capital_inr,
        usdt_inr_rate=usdt_inr_rate,
        max_risk_pct=max_risk_pct,
        max_leverage=max_leverage,
        min_rr_ratio=min_rr_ratio,
    )

    return {
        "symbol": clean_sym,
        "source": primary_res["source"],
        "is_live": primary_res["is_live"],
        "orderbook": orderbook,
        "setup": primary_setup,
        "macro": macro_setup,
        "df_15m": df_15m,
        "df_1h": df_1h,
        "levels_15m": levels_15m,
        "patterns_15m": patterns_15m,
        "formations_15m": formations_15m,
    }


def scan_watchlist(
    symbols: List[str],
    primary_interval: str = "15m",
    macro_interval: str = "1h",
    limit: int = 120,
    capital_inr: float = 3000.0,
    usdt_inr_rate: float = 85.0,
    max_risk_pct: float = 2.0,
    max_leverage: int = 3,
    min_rr_ratio: float = 1.5,
) -> Dict[str, Any]:
    """
    Scans BTC first for market-leader context, then concurrently scans all
    remaining symbols and returns ranked results.
    """
    normalized = []
    for s in symbols:
        ns = normalize_binance_symbol(s)
        if ns not in normalized:
            normalized.append(ns)

    if "BTCUSDT" not in normalized:
        normalized.insert(0, "BTCUSDT")

    # Step 1: Analyze BTCUSDT first as benchmark
    btc_result = analyze_single_coin(
        "BTCUSDT",
        primary_interval=primary_interval,
        macro_interval=macro_interval,
        limit=limit,
        btc_context=None,
        capital_inr=capital_inr,
        usdt_inr_rate=usdt_inr_rate,
        max_risk_pct=max_risk_pct,
        max_leverage=max_leverage,
        min_rr_ratio=min_rr_ratio,
    )
    btc_ctx = btc_result["setup"]

    # Step 2: Analyze all other coins concurrently
    others = [s for s in normalized if s != "BTCUSDT"]
    results = [btc_result]

    if others:
        with ThreadPoolExecutor(max_workers=min(6, len(others))) as pool:
            futures = [
                pool.submit(
                    analyze_single_coin,
                    sym,
                    primary_interval=primary_interval,
                    macro_interval=macro_interval,
                    limit=limit,
                    btc_context=btc_ctx,
                    btc_df=btc_result["df_15m"],
                    capital_inr=capital_inr,
                    usdt_inr_rate=usdt_inr_rate,
                    max_risk_pct=max_risk_pct,
                    max_leverage=max_leverage,
                    min_rr_ratio=min_rr_ratio,
                )
                for sym in others
            ]
            for fut in futures:
                results.append(fut.result())

    # Sort by score descending, with actionable floor buys on top
    priority_map = {
        "BUY_FLOOR": 5,
        "BUY_SETUP": 4,
        "WATCH": 3,
        "WAIT_CEILING": 2,
        "WAIT_POOR_RR": 2,
        "WAIT_OVERBOUGHT": 1,
        "AVOID_BTC_DRAG": 0,
        "NO_TRADE": 0,
    }
    results.sort(
        key=lambda r: (priority_map.get(r["setup"]["action"], 0), r["setup"]["score"]),
        reverse=True,
    )

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "primary_interval": primary_interval,
        "macro_interval": macro_interval,
        "btc_benchmark": btc_ctx,
        "results": results,
    }
