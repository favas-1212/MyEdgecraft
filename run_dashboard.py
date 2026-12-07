"""
MyEdgeCraft Local Web Dashboard Server.
Serves the interactive Trading Terminal UI and JSON REST endpoints for live
multi-coin scanning, candlestick chart inspection, and EdgeCraft ViT renders.
"""

import argparse
import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import yaml

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "myedgecraft" / "web"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplcache"))

from myedgecraft.scanner import scan_watchlist, analyze_single_coin
from myedgecraft.vision_engine import render_annotated_chart


def load_config() -> dict:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def serialize_candles(df) -> list:
    candles = []
    for i in range(len(df)):
        row = df.iloc[i]
        candles.append(
            {
                "t": str(row["Date"])[5:16],
                "o": float(row["Open"]),
                "h": float(row["High"]),
                "l": float(row["Low"]),
                "c": float(row["Close"]),
                "v": float(row["Volume"]),
                "ema20": float(row["EMA_20"]) if row["EMA_20"] == row["EMA_20"] else None,
                "ema50": float(row["EMA_50"]) if row["EMA_50"] == row["EMA_50"] else None,
                "rsi": round(float(row["RSI"]), 2) if row["RSI"] == row["RSI"] else None,
            }
        )
    return candles


class EdgeCraftHandler(BaseHTTPRequestHandler):
    cfg = load_config()

    def log_message(self, format, *args):
        # Quiet clean request logging
        return

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path):
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        acc = self.cfg.get("account", {})
        capital = float(qs.get("capital", [acc.get("capital_inr", 3000.0)])[0])
        leverage = int(qs.get("leverage", [acc.get("max_leverage", 3)])[0])
        interval = qs.get("interval", [self.cfg.get("primary_interval", "15m")])[0]
        macro = qs.get("macro", [self.cfg.get("macro_interval", "1h")])[0]

        if path == "/api/health":
            self._send_json({"status": "ok", "app": "MyEdgeCraft AI"})
            return

        if path == "/api/scan":
            default_list = self.cfg.get("watchlist", ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SUIUSDT", "SOLUSDT"])
            raw_syms = qs.get("symbols", [",".join(default_list)])[0]
            symbols = [s.strip() for s in raw_syms.split(",") if s.strip()]

            scan_data = scan_watchlist(
                symbols=symbols,
                primary_interval=interval,
                macro_interval=macro,
                limit=self.cfg.get("candles_limit", 120),
                capital_inr=capital,
                usdt_inr_rate=acc.get("usdt_inr_rate", 85.0),
                max_risk_pct=acc.get("max_risk_pct", 2.0),
                max_leverage=leverage,
                min_rr_ratio=acc.get("min_rr_ratio", 1.5),
            )

            items = []
            for r in scan_data["results"]:
                items.append(
                    {
                        "symbol": r["symbol"],
                        "source": r["source"],
                        "is_live": r["is_live"],
                        "setup": r["setup"],
                        "macro": {
                            "trend": r["macro"]["trend"],
                            "rsi": r["macro"]["rsi"],
                            "verdict": r["macro"]["verdict"],
                        },
                    }
                )

            self._send_json(
                {
                    "timestamp": scan_data["timestamp"],
                    "interval": interval,
                    "macro_interval": macro,
                    "btc_benchmark": scan_data["btc_benchmark"],
                    "items": items,
                }
            )
            return

        if path == "/api/coin":
            symbol = qs.get("symbol", ["ETHUSDT"])[0]
            btc_res = analyze_single_coin(
                "BTCUSDT",
                primary_interval=interval,
                macro_interval=macro,
                capital_inr=capital,
                max_leverage=leverage,
            )
            btc_ctx = None if symbol.upper().startswith("BTC") else btc_res["setup"]

            coin_res = (
                btc_res
                if symbol.upper().startswith("BTC")
                else analyze_single_coin(
                    symbol,
                    primary_interval=interval,
                    macro_interval=macro,
                    btc_context=btc_ctx,
                    capital_inr=capital,
                    usdt_inr_rate=acc.get("usdt_inr_rate", 85.0),
                    max_risk_pct=acc.get("max_risk_pct", 2.0),
                    max_leverage=leverage,
                    min_rr_ratio=acc.get("min_rr_ratio", 1.5),
                )
            )

            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            img_name = f"{coin_res['symbol'].lower()}_{interval}_web.png"
            img_path = OUTPUTS_DIR / img_name
            render_res = render_annotated_chart(
                df=coin_res["df_15m"],
                setup=coin_res["setup"],
                levels=coin_res["levels_15m"],
                patterns=coin_res["patterns_15m"],
                formations=coin_res["formations_15m"],
                output_path=str(img_path),
                interval=interval,
                source_label=coin_res["source"],
            )

            self._send_json(
                {
                    "symbol": coin_res["symbol"],
                    "source": coin_res["source"],
                    "is_live": coin_res["is_live"],
                    "interval": interval,
                    "setup": coin_res["setup"],
                    "macro": coin_res["macro"],
                    "levels": coin_res["levels_15m"],
                    "patterns": coin_res["patterns_15m"][-12:],
                    "candles": serialize_candles(coin_res["df_15m"].iloc[-80:]),
                    "chart_image_url": f"/outputs/{img_name}",
                    "vision": render_res["vision"],
                }
            )
            return

        if path.startswith("/outputs/"):
            rel_name = Path(path).name
            self._send_file(OUTPUTS_DIR / rel_name)
            return

        if path == "/" or path == "/index.html":
            self._send_file(WEB_DIR / "index.html")
            return

        clean_rel = path.lstrip("/")
        target = (WEB_DIR / clean_rel).resolve()
        if str(target).startswith(str(WEB_DIR.resolve())):
            self._send_file(target)
        else:
            self.send_error(403, "Forbidden")


def main():
    cfg = load_config()
    srv_cfg = cfg.get("server", {})
    parser = argparse.ArgumentParser(description="MyEdgeCraft Web Dashboard Server")
    parser.add_argument("--host", default=srv_cfg.get("host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=srv_cfg.get("port", 8765))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), EdgeCraftHandler)
    print(f"MyEdgeCraft Dashboard running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MyEdgeCraft Dashboard...")
        server.server_close()


if __name__ == "__main__":
    main()
