"""
Quantitative Technical Indicators & Statistical Regime Engine for MyEdgeCraft.
Computes EMA 20/50, Bollinger Bands, RSI 14, MACD, ATR 14, Volume Ratio,
rolling VWAP & bands, Price Z-Score, Linear Regression R^2, and Hurst Exponent.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly causal technical and statistical indicators on OHLCV data."""
    out = df.copy()

    # Exponential & Simple Moving Averages
    out["EMA_20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["SMA_20"] = out["Close"].rolling(window=20).mean()
    std_20 = out["Close"].rolling(window=20).std()

    # Bollinger Bands (20, 2)
    out["BB_Middle"] = out["SMA_20"]
    out["BB_Upper"] = out["SMA_20"] + (std_20 * 2.0)
    out["BB_Lower"] = out["SMA_20"] - (std_20 * 2.0)

    # Price Z-Score: how many standard deviations price is stretched from 20-bar mean
    out["Z_Score"] = (out["Close"] - out["SMA_20"]) / (std_20 + 1e-10)

    # Rolling Session VWAP (48-bar rolling institutional fair value) & 2-sigma Bands
    typical_price = (out["High"] + out["Low"] + out["Close"]) / 3.0
    tp_vol = typical_price * out["Volume"]
    vol_sum = out["Volume"].rolling(window=48, min_periods=1).sum()
    out["VWAP"] = tp_vol.rolling(window=48, min_periods=1).sum() / (vol_sum + 1e-10)
    vwap_dev = (typical_price - out["VWAP"]).rolling(window=48, min_periods=5).std().fillna(0.0)
    out["VWAP_Upper"] = out["VWAP"] + 2.0 * vwap_dev
    out["VWAP_Lower"] = out["VWAP"] - 2.0 * vwap_dev

    # RSI (14) using Wilder smoothing
    delta = out["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    out["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    # MACD (12, 26, 9)
    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Average True Range (ATR 14)
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR"] = tr.rolling(window=14).mean()

    # Volume Spike Ratio
    out["Vol_SMA_20"] = out["Volume"].rolling(window=20).mean()
    out["Vol_Ratio"] = out["Volume"] / (out["Vol_SMA_20"] + 1e-9)

    return out


def compute_hurst_exponent(series: np.ndarray, max_lag: int = 16) -> float:
    """
    Estimates the Hurst exponent H via multi-lag log-price variance scaling.
    H < 0.45: Mean-Reverting (Floor bounces favored)
    H ~ 0.50: Random Walk / Chop
    H > 0.55: Trending (Breakouts favored)
    """
    if len(series) < 40:
        return 0.5

    log_p = np.log(np.maximum(series, 1e-9))
    lags = np.arange(2, min(max_lag, len(series) // 3))
    if len(lags) < 4:
        return 0.5

    tau = []
    for lag in lags:
        diffs = log_p[lag:] - log_p[:-lag]
        std_val = np.std(diffs)
        tau.append(max(std_val, 1e-10))

    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    hurst = float(np.clip(poly[0], 0.05, 0.95))
    return round(hurst, 3)


def compute_quant_regime(df: pd.DataFrame, window: int = 30) -> Dict[str, Any]:
    """
    Computes market regime statistics over the trailing window:
    - Hurst Exponent (Mean-reverting vs Trending)
    - Linear Regression slope (% per bar) and R^2 trend cleanliness
    """
    sub = df.iloc[-window:] if len(df) >= window else df
    closes = sub["Close"].values.astype(float)
    x = np.arange(len(closes), dtype=float)

    if len(closes) >= 5 and np.std(closes) > 1e-12:
        res = stats.linregress(x, closes)
        slope_pct = (res.slope / max(closes[0], 1e-9)) * 100.0
        r2 = float(res.rvalue ** 2)
    else:
        slope_pct = 0.0
        r2 = 0.0

    hurst = compute_hurst_exponent(df["Close"].iloc[-80:].values.astype(float))

    if hurst < 0.45:
        regime = "Mean-Reverting (Floor Bounce Favored)"
    elif hurst > 0.55:
        regime = "Trending (Breakout Favored)"
    else:
        regime = "Random Walk / Balanced"

    return {
        "hurst": hurst,
        "regime": regime,
        "reg_slope_pct": round(float(slope_pct), 4),
        "reg_r2": round(float(r2), 3),
    }
