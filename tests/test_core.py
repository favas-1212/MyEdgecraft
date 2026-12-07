"""
Automated unit tests for MyEdgeCraft core engine.
Run with: python -m unittest discover -s tests -v
"""

import os
import tempfile
import unittest

import pandas as pd

from myedgecraft.market_data import normalize_binance_symbol, generate_synthetic_ohlcv
from myedgecraft.indicators import compute_indicators
from myedgecraft.levels_patterns import (
    detect_support_resistance,
    detect_candlestick_patterns,
    detect_chart_formations,
)
from myedgecraft.risk_engine import evaluate_trade_setup
from myedgecraft.vision_engine import render_annotated_chart


class TestMyEdgeCraftCore(unittest.TestCase):
    def test_symbol_normalization(self):
        self.assertEqual(normalize_binance_symbol("eth"), "ETHUSDT")
        self.assertEqual(normalize_binance_symbol("BTC-USD"), "BTCUSDT")
        self.assertEqual(normalize_binance_symbol("suiusdt"), "SUIUSDT")

    def test_indicators_and_levels(self):
        df = generate_synthetic_ohlcv("ETHUSDT", num_candles=100, interval="15m")
        df = compute_indicators(df)

        for col in ["EMA_20", "EMA_50", "BB_Upper", "BB_Lower", "RSI", "MACD", "ATR", "Vol_Ratio"]:
            self.assertIn(col, df.columns)

        rsi_last = float(df["RSI"].iloc[-1])
        self.assertGreaterEqual(rsi_last, 0.0)
        self.assertLessEqual(rsi_last, 100.0)

        levels = detect_support_resistance(df)
        close_price = float(df["Close"].iloc[-1])
        self.assertTrue(len(levels["floors"]) >= 1)
        self.assertTrue(len(levels["ceilings"]) >= 1)
        self.assertTrue(all(f < close_price for f in levels["floors"]))
        self.assertTrue(all(c >= close_price for c in levels["ceilings"]))

    def test_candlestick_hammer_detection(self):
        # Construct synthetic candles ending in a clear Hammer
        rows = []
        for i in range(10):
            rows.append({"Open": 100.0, "High": 102.0, "Low": 98.0, "Close": 101.0, "Volume": 1000.0})
        # Hammer: small body near top (100 -> 100.5), long lower wick down to 95.0
        rows.append({"Open": 100.0, "High": 100.6, "Low": 95.0, "Close": 100.5, "Volume": 2000.0})
        df = pd.DataFrame(rows)
        patterns = detect_candlestick_patterns(df)
        names = [p["name"] for p in patterns]
        self.assertIn("Hammer", names)

    def test_ceiling_guard_blocks_buy(self):
        df = generate_synthetic_ohlcv("ETHUSDT", num_candles=100, interval="15m")
        df = compute_indicators(df)
        close_price = float(df["Close"].iloc[-1])

        # Force a ceiling just 0.1% above current close
        levels = {
            "floors": [close_price * 0.97],
            "ceilings": [close_price * 1.001, close_price * 1.03],
            "all_levels": [close_price * 0.97, close_price * 1.001, close_price * 1.03],
        }
        setup = evaluate_trade_setup(
            symbol="ETHUSDT",
            df=df,
            levels=levels,
            patterns=[],
            formations=[],
            capital_inr=3000.0,
            max_leverage=3,
        )
        self.assertEqual(setup["action"], "WAIT_CEILING")
        self.assertLessEqual(setup["score"], 45)

    def test_vision_chart_render(self):
        df = generate_synthetic_ohlcv("BTCUSDT", num_candles=80, interval="15m")
        df = compute_indicators(df)
        levels = detect_support_resistance(df)
        patterns = detect_candlestick_patterns(df)
        formations = detect_chart_formations(df)
        setup = evaluate_trade_setup("BTCUSDT", df, levels, patterns, formations)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_img = os.path.join(tmpdir, "test_chart.png")
            res = render_annotated_chart(
                df=df,
                setup=setup,
                levels=levels,
                patterns=patterns,
                formations=formations,
                output_path=out_img,
            )
            self.assertTrue(os.path.exists(out_img))
            self.assertGreater(os.path.getsize(out_img), 10000)
            self.assertEqual(res["vision"]["status"], "EdgeCraft ViT Vision Verified")
            self.assertEqual(res["vision"]["patch_tokens"], 576)


if __name__ == "__main__":
    unittest.main()
