"""
Technical Indicators Engine for MyEdgeCraft.
Computes EMA 20/50, Bollinger Bands, RSI 14, MACD, ATR 14, and Volume Spike ratios.
"""

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes full suite of intraday technical indicators on OHLCV data."""
    out = df.copy()

    # Exponential & Simple Moving Averages
    out["EMA_20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["SMA_20"] = out["Close"].rolling(window=20).mean()

    # Bollinger Bands (20, 2)
    bb_std = out["Close"].rolling(window=20).std()
    out["BB_Middle"] = out["SMA_20"]
    out["BB_Upper"] = out["SMA_20"] + (bb_std * 2.0)
    out["BB_Lower"] = out["SMA_20"] - (bb_std * 2.0)

    # RSI (14) using Wilder-style exponential smoothing for accuracy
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

    # Average True Range (ATR 14) for dynamic stop-loss volatility awareness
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

    # Volume Spike Ratio (Current volume vs 20-candle average)
    out["Vol_SMA_20"] = out["Volume"].rolling(window=20).mean()
    out["Vol_Ratio"] = out["Volume"] / (out["Vol_SMA_20"] + 1e-9)

    return out
