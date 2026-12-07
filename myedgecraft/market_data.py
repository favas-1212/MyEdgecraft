"""
Live Market Data Fetcher for MyEdgeCraft.
Connects to Binance multi-endpoint API for OHLCV klines and 24h stats,
with Yahoo Finance and synthetic market simulation fallbacks.
"""

import json
import random
import urllib.request
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

BINANCE_ENDPOINTS = [
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api2.binance.com",
    "https://api3.binance.com",
    "https://data-api.binance.vision",
]

SIMULATED_BASE_PRICES = {
    "BTCUSDT": 75000.0,
    "ETHUSDT": 1825.0,
    "BNBUSDT": 565.0,
    "SUIUSDT": 0.85,
    "SOLUSDT": 90.0,
    "XRPUSDT": 0.58,
    "DOGEUSDT": 0.14,
}


def normalize_binance_symbol(symbol: str) -> str:
    """Normalizes user input (e.g. 'eth', 'ETH-USD', 'ethusdt') to Binance pair."""
    clean = symbol.strip().upper().replace("-", "").replace("/", "")
    if clean.endswith("USD") and not clean.endswith("USDT"):
        clean = clean[:-3] + "USDT"
    if not clean.endswith("USDT") and not clean.endswith("BUSD"):
        clean += "USDT"
    return clean


def generate_synthetic_ohlcv(
    symbol: str, num_candles: int = 100, interval: str = "15m"
) -> pd.DataFrame:
    """Generates realistic synthetic OHLCV data tailored to the symbol's price scale."""
    seed = sum(ord(ch) for ch in symbol) + (15 if interval == "15m" else 60)
    rng = np.random.default_rng(seed)

    base_price = SIMULATED_BASE_PRICES.get(symbol, 100.0)
    returns = rng.normal(0.0002, 0.008, num_candles)
    prices = base_price * np.exp(np.cumsum(returns))

    opens, highs, lows, closes, volumes = [], [], [], [], []
    for p in prices:
        intra_vol = rng.uniform(0.002, 0.012)
        o = float(p * (1 + rng.normal(0, 0.002)))
        c = float(p * (1 + rng.normal(0, 0.004)))
        h = float(max(o, c) * (1 + abs(rng.normal(0, intra_vol * 0.7))))
        l = float(min(o, c) * (1 - abs(rng.normal(0, intra_vol * 0.7))))
        v = float(rng.uniform(5000, 120000))
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
        volumes.append(v)

    freq = "15min" if interval == "15m" else ("1h" if interval == "1h" else "1D")
    dates = pd.date_range(end=pd.Timestamp.now(), periods=num_candles, freq=freq)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
        }
    )


def fetch_binance_klines(
    symbol: str, interval: str = "15m", limit: int = 120, timeout: int = 8
) -> Tuple[pd.DataFrame, str]:
    """Fetches real-time OHLCV klines from Binance public API across backup mirrors."""
    clean_sym = normalize_binance_symbol(symbol)
    valid_intervals = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "1d"}
    b_interval = interval.lower() if interval.lower() in valid_intervals else "15m"

    last_err: Optional[Exception] = None
    for base in BINANCE_ENDPOINTS:
        url = f"{base}/api/v3/klines?symbol={clean_sym}&interval={b_interval}&limit={limit}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode())
                if raw and len(raw) >= 20:
                    df = pd.DataFrame(
                        raw,
                        columns=[
                            "Open_time",
                            "Open",
                            "High",
                            "Low",
                            "Close",
                            "Volume",
                            "Close_time",
                            "Quote_asset_volume",
                            "Number_of_trades",
                            "Taker_buy_base_asset_volume",
                            "Taker_buy_quote_asset_volume",
                            "Ignore",
                        ],
                    )
                    df["Date"] = pd.to_datetime(df["Open_time"], unit="ms")
                    for col in ["Open", "High", "Low", "Close", "Volume"]:
                        df[col] = df[col].astype(float)
                    return df[["Date", "Open", "High", "Low", "Close", "Volume"]], clean_sym
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"All Binance endpoints failed for {clean_sym}: {last_err}")


def fetch_binance_orderbook(
    symbol: str, limit: int = 50, timeout: int = 5
) -> Dict[str, Any]:
    """
    Fetches live Level-2 order book depth from Binance and computes
    Bid-Ask Imbalance and nearest major Bid/Ask liquidity walls.
    """
    clean_sym = normalize_binance_symbol(symbol)
    for base in BINANCE_ENDPOINTS:
        url = f"{base}/api/v3/depth?symbol={clean_sym}&limit={limit}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode())
                bids = [(float(p), float(q)) for p, q in raw.get("bids", [])]
                asks = [(float(p), float(q)) for p, q in raw.get("asks", [])]
                if not bids or not asks:
                    continue

                bid_vol = sum(p * q for p, q in bids)
                ask_vol = sum(p * q for p, q in asks)
                total = bid_vol + ask_vol
                imbalance = (bid_vol - ask_vol) / total if total > 0 else 0.0

                best_bid = bids[0][0]
                best_ask = asks[0][0]
                spread_pct = ((best_ask - best_bid) / max(best_bid, 1e-9)) * 100.0

                bid_wall = max(bids, key=lambda x: x[0] * x[1])[0]
                ask_wall = max(asks, key=lambda x: x[0] * x[1])[0]

                return {
                    "symbol": clean_sym,
                    "is_live": True,
                    "imbalance": round(imbalance, 3),
                    "bid_notional": round(bid_vol, 2),
                    "ask_notional": round(ask_vol, 2),
                    "bid_wall": bid_wall,
                    "ask_wall": ask_wall,
                    "spread_pct": round(spread_pct, 4),
                }
        except Exception:
            continue

    return {
        "symbol": clean_sym,
        "is_live": False,
        "imbalance": 0.0,
        "bid_notional": 0.0,
        "ask_notional": 0.0,
        "bid_wall": None,
        "ask_wall": None,
        "spread_pct": 0.0,
    }


def fetch_market_data(
    symbol: str, interval: str = "15m", limit: int = 120
) -> Dict[str, Any]:
    """
    Fetches live market OHLCV data with multi-source resilience.
    Returns dict with dataframe, clean_symbol, source, and is_live flag.
    """
    clean_sym = normalize_binance_symbol(symbol)

    # 1. Primary: Binance Live Direct API
    try:
        df, sym = fetch_binance_klines(clean_sym, interval=interval, limit=limit)
        return {
            "df": df,
            "symbol": sym,
            "source": "Binance Live",
            "is_live": True,
            "error": None,
        }
    except Exception as binance_err:
        # 2. Secondary: Yahoo Finance (skip if DNS itself is completely offline)
        if "getaddrinfo failed" not in str(binance_err):
            try:
                import yfinance as yf

                yf_sym = clean_sym[:-4] + "-USD" if clean_sym.endswith("USDT") else clean_sym
                yf_period = "5d" if interval in {"1m", "5m", "15m", "30m", "1h"} else "3mo"
                df = yf.Ticker(yf_sym).history(period=yf_period, interval=interval, timeout=4)
                if df is not None and not df.empty and len(df) >= 20:
                    df = df.reset_index()
                    date_col = "Datetime" if "Datetime" in df.columns else "Date"
                    if date_col != "Date":
                        df = df.rename(columns={date_col: "Date"})
                    return {
                        "df": df[["Date", "Open", "High", "Low", "Close", "Volume"]],
                        "symbol": clean_sym,
                        "source": "Yahoo Finance",
                        "is_live": True,
                        "error": None,
                    }
            except Exception:
                pass

        # 3. Fallback: Synthetic offline action
        df = generate_synthetic_ohlcv(clean_sym, num_candles=limit, interval=interval)
        return {
            "df": df,
            "symbol": clean_sym,
            "source": "SIMULATED / OFFLINE",
            "is_live": False,
            "error": str(binance_err),
        }
