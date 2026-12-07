# MyEdgeCraft AI

An intraday crypto **Floor-First Scanner, Risk/Reward Planner, and Vision Transformer (ViT) Chart Analyzer** built for live Binance markets.

---

## Key Features

- **Live Multi-Endpoint Binance Feed**: Connects directly to Binance public market APIs (`api.binance.com`, `api1`–`api3`, `data-api.binance.vision`) with automatic Yahoo Finance and offline simulation fallbacks.
- **BTC Market-Leader Filter**: Evaluates `BTCUSDT` first on `15m` and `1h` timeframes and warns against altcoin long setups during strong BTC sell-offs.
- **Guaranteed Floor & Ceiling Detection**: Identifies horizontal support floors below current price and resistance ceilings above price, even during sharp market drops or rallies.
- **Strict Risk & Guardrail Engine**:
  - **Ceiling Guard**: Blocks buys within `0.40%` under resistance (`WAIT_CEILING`).
  - **Overbought Guard**: Flags stretched momentum when `RSI >= 70`.
  - **Minimum R:R Gate**: Enforces at least `1:1.5` Risk/Reward to TP1, with a Scale-Out TP1 (65% exit) + TP2 runner plan.
  - **INR / USDT Position Sizing**: Calculates exact order margin and max risk from your capital (e.g. ₹3,000), risk percentage (2%), and leverage (1x–3x).
- **Standalone EdgeCraft ViT Vision Engine**: Renders dark-theme annotated candlestick charts (with EMA 20/50, Bollinger Bands, Volume, RSI, Floor/Ceiling lines, and Risk/Reward boxes) and extracts patch embeddings using a lightweight PyTorch ConvPyramid + Transformer encoder.
- **Interactive Web Dashboard & Rich CLI Scanner**: Choose between a live browser terminal (`http://127.0.0.1:8765`) or a fast colorized PowerShell/CLI scanner with auto-watch alerts.

---

## Architecture

```text
MyEdgeCraft/
├── config.yaml                  # Watchlist, risk rules, INR capital & server port
├── pyproject.toml               # Python project metadata & dependencies
├── requirements.txt             # Pip dependencies
├── run_dashboard.py             # Local web dashboard server (http://127.0.0.1:8765)
├── run_scanner.py               # Rich CLI multi-coin scanner & --watch loop
├── start_dashboard.bat          # Windows one-click web dashboard launcher
├── start_scanner.bat            # Windows one-click 60s auto-watch launcher
├── myedgecraft/
│   ├── market_data.py           # Multi-mirror Binance klines + fallbacks
│   ├── indicators.py            # EMA 20/50, BB, RSI 14, MACD, ATR 14, Vol Ratio
│   ├── levels_patterns.py       # Floor/Ceiling clustering, candlesticks, Double Top/Bottom
│   ├── risk_engine.py           # Scoring, guardrails, scale-out plan & INR sizing
│   ├── vision_engine.py         # PyTorch ViT encoder & TradingView-style PNG renderer
│   ├── scanner.py               # Concurrent multi-coin scanner
│   └── web/                     # HTML5 Canvas chart + watchlist frontend
└── tests/
    └── test_core.py             # Unit tests for core engines
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/MyEdgeCraft.git
cd MyEdgeCraft

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Launch Interactive Web Dashboard
```powershell
python run_dashboard.py
```
Open **http://127.0.0.1:8765** in your browser (or double-click `start_dashboard.bat` on Windows).

### 2. Run the CLI Multi-Coin Scanner
```powershell
# Scan default watchlist once (BTCUSDT, ETHUSDT, BNBUSDT, SUIUSDT, SOLUSDT)
python run_scanner.py

# Scan specific coins
python run_scanner.py --coins ETHUSDT SUIUSDT --interval 15m

# Auto-watch every 60 seconds with custom INR capital & leverage
python run_scanner.py --watch 60 --capital 3000 --leverage 3
```

### 3. Run the 1,000-Candle Historical Backtester
```powershell
python run_backtest.py --interval 15m --candles 1000
```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## Configuration

Customize your default watchlist, timeframes, INR capital, max risk percentage, and R:R threshold in [`config.yaml`](config.yaml).

---

## Disclaimer

This software is provided for educational, research, and technical-analysis assistance only. It is **not** financial advice. Cryptocurrency trading carries high risk; always verify levels independently and manage your own risk.

## License

Released under the [MIT License](LICENSE).
