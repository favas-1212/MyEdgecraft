"""
Floor/Ceiling & Candlestick Pattern Detector for MyEdgeCraft.
Guarantees floors below and ceilings above current price, and identifies
high-probability candlestick reversals and classical chart formations.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy import signal, stats


def find_swing_points(df: pd.DataFrame, window: int = 4) -> Tuple[List[int], List[int]]:
    """Identifies local swing highs and swing lows."""
    highs, lows = [], []
    p_high = df["High"].values
    p_low = df["Low"].values
    n = len(df)

    for i in range(window, n - window):
        if all(p_high[i] >= p_high[i - j] for j in range(1, window + 1)) and all(
            p_high[i] >= p_high[i + j] for j in range(1, window + 1)
        ):
            highs.append(i)
        if all(p_low[i] <= p_low[i - j] for j in range(1, window + 1)) and all(
            p_low[i] <= p_low[i + j] for j in range(1, window + 1)
        ):
            lows.append(i)

    return highs, lows


def _compute_kde_hvn_levels(df: pd.DataFrame) -> List[float]:
    """
    Computes Volume-Weighted Kernel Density Estimation (KDE) over price action
    and extracts High-Volume Nodes (local maxima) as institutional Floors/Ceilings.
    """
    p_min = float(df["Low"].min())
    p_max = float(df["High"].max())
    if p_max - p_min <= 1e-10 or len(df) < 15:
        return []

    vols = df["Volume"].values.astype(float)
    vols = np.where(vols > 0, vols, 1.0)
    prices = np.concatenate([df["Low"].values, df["High"].values, df["Close"].values]).astype(float)
    weights = np.concatenate([vols, vols, vols * 1.5])
    weights = weights / np.sum(weights)

    try:
        kde = stats.gaussian_kde(prices, bw_method=0.16, weights=weights)
        grid = np.linspace(p_min, p_max, 200)
        density = kde(grid)
        peaks, _ = signal.find_peaks(density, distance=10, prominence=float(np.max(density)) * 0.08)
        return [float(grid[idx]) for idx in peaks]
    except Exception:
        return []


def detect_support_resistance(df: pd.DataFrame, num_levels: int = 6) -> Dict[str, List[float]]:
    """
    Identifies horizontal Support (Floors) and Resistance (Ceilings) using
    Volume-Weighted KDE High-Volume Nodes + multi-window swing extremes.
    Guarantees both floors below current price and ceilings above current price.
    """
    close_price = float(df["Close"].iloc[-1])
    period_min = float(df["Low"].min())
    period_max = float(df["High"].max())

    # 1. Volume-Weighted KDE High-Volume Nodes
    kde_peaks = _compute_kde_hvn_levels(df)

    # 2. Structural Swing Highs/Lows + Recent 25-bar Extremes
    swing_prices: List[float] = list(kde_peaks)
    for w in (3, 4, 5):
        highs, lows = find_swing_points(df, window=w)
        swing_prices.extend(float(df["High"].iloc[i]) for i in highs)
        swing_prices.extend(float(df["Low"].iloc[i]) for i in lows)

    swing_prices.extend([period_min, period_max])
    recent = df.iloc[-25:]
    swing_prices.extend([float(recent["Low"].min()), float(recent["High"].max())])
    swing_prices = sorted(set(swing_prices))

    sups = sorted(p for p in swing_prices if p < close_price * 0.9995)
    ress = sorted(p for p in swing_prices if p > close_price * 1.0005)

    selected: List[float] = []

    # Prioritize nearest KDE HVN / swing floor below price + period floor
    if sups:
        kde_sups = [p for p in kde_peaks if p < close_price * 0.999]
        nearest_floor = max(kde_sups) if kde_sups else sups[-1]
        # Ensure we don't miss a closer swing low
        if sups[-1] > nearest_floor and (close_price - sups[-1]) / close_price < 0.015:
            nearest_floor = sups[-1]
        lowest_floor = sups[0]
        selected.append(lowest_floor)
        if abs(nearest_floor - lowest_floor) / close_price > 0.004:
            selected.append(nearest_floor)
    else:
        selected.append(period_min * 0.99)

    if ress:
        kde_ress = [p for p in kde_peaks if p > close_price * 1.001]
        nearest_ceiling = min(kde_ress) if kde_ress else ress[0]
        if ress[0] < nearest_ceiling and (ress[0] - close_price) / close_price < 0.015:
            nearest_ceiling = ress[0]
        highest_ceiling = ress[-1]
        selected.append(nearest_ceiling)
        if abs(highest_ceiling - nearest_ceiling) / close_price > 0.004:
            selected.append(highest_ceiling)
    else:
        selected.append(period_max * 1.01)

    # Fill intermediate levels prioritizing KDE peaks first
    for pk in kde_peaks:
        if len(selected) >= num_levels:
            break
        if not any(abs(pk - lvl) / close_price < 0.008 for lvl in selected):
            selected.append(pk)

    if len(selected) < num_levels and len(swing_prices) >= num_levels:
        clusters = np.array_split(swing_prices, num_levels)
        for cluster in clusters:
            if len(cluster) == 0:
                continue
            mean_val = float(np.mean(cluster))
            if not any(abs(mean_val - lvl) / close_price < 0.008 for lvl in selected):
                selected.append(mean_val)

    floors = sorted(p for p in selected if p < close_price)
    ceilings = sorted(p for p in selected if p >= close_price)
    return {
        "floors": floors,
        "ceilings": ceilings,
        "kde_peaks": sorted(kde_peaks),
        "all_levels": sorted(floors + ceilings),
    }


def detect_candlestick_patterns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Detects high-signal candlestick reversal patterns."""
    patterns: List[Dict[str, Any]] = []
    n = len(df)

    for i in range(1, n):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        body = abs(c - o)
        full_range = h - l
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        if full_range <= 1e-10:
            continue

        # 1. Doji variants
        if body <= 0.12 * full_range:
            name = "Doji"
            sentiment = "neutral"
            if lower_wick >= 2.0 * upper_wick:
                name = "Dragonfly Doji"
                sentiment = "bullish"
            elif upper_wick >= 2.0 * lower_wick:
                name = "Gravestone Doji"
                sentiment = "bearish"
            patterns.append(
                {
                    "index": i,
                    "name": name,
                    "price": c,
                    "sentiment": sentiment,
                    "confidence": 0.82,
                }
            )

        # 2. Hammer
        if body > 0 and lower_wick >= 2.0 * body and upper_wick <= 0.25 * body:
            patterns.append(
                {
                    "index": i,
                    "name": "Hammer",
                    "price": l,
                    "sentiment": "bullish",
                    "confidence": 0.88,
                }
            )

        # 3. Shooting Star / Inverted Hammer
        if body > 0 and upper_wick >= 2.0 * body and lower_wick <= 0.25 * body:
            name = "Inverted Hammer" if c > o else "Shooting Star"
            sentiment = "bullish" if name == "Inverted Hammer" else "bearish"
            patterns.append(
                {
                    "index": i,
                    "name": name,
                    "price": h,
                    "sentiment": sentiment,
                    "confidence": 0.85,
                }
            )

        # 4. Bullish / Bearish Engulfing
        prev_o, prev_c = float(prev["Open"]), float(prev["Close"])
        if prev_c < prev_o and c > o and o <= prev_c and c >= prev_o:
            patterns.append(
                {
                    "index": i,
                    "name": "Bullish Engulfing",
                    "price": c,
                    "sentiment": "bullish",
                    "confidence": 0.91,
                }
            )
        elif prev_c > prev_o and c < o and o >= prev_c and c <= prev_o:
            patterns.append(
                {
                    "index": i,
                    "name": "Bearish Engulfing",
                    "price": c,
                    "sentiment": "bearish",
                    "confidence": 0.91,
                }
            )

    return patterns


def detect_chart_formations(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Detects Double Bottom (W) and Double Top (M) formations."""
    formations: List[Dict[str, Any]] = []
    highs, lows = find_swing_points(df, window=5)

    for i in range(len(lows) - 1):
        idx1, idx2 = lows[i], lows[i + 1]
        p1, p2 = float(df["Low"].iloc[idx1]), float(df["Low"].iloc[idx2])
        if abs(p1 - p2) / min(p1, p2) < 0.02 and (idx2 - idx1) >= 6:
            mid_high = float(df["High"].iloc[idx1:idx2].max())
            if mid_high > max(p1, p2) * 1.015:
                formations.append(
                    {
                        "name": "Double Bottom",
                        "start_idx": idx1,
                        "end_idx": idx2,
                        "neckline": mid_high,
                        "sentiment": "bullish",
                    }
                )

    for i in range(len(highs) - 1):
        idx1, idx2 = highs[i], highs[i + 1]
        p1, p2 = float(df["High"].iloc[idx1]), float(df["High"].iloc[idx2])
        if abs(p1 - p2) / min(p1, p2) < 0.02 and (idx2 - idx1) >= 6:
            mid_low = float(df["Low"].iloc[idx1:idx2].min())
            if mid_low < min(p1, p2) * 0.985:
                formations.append(
                    {
                        "name": "Double Top",
                        "start_idx": idx1,
                        "end_idx": idx2,
                        "neckline": mid_low,
                        "sentiment": "bearish",
                    }
                )

    return formations
