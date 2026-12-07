"""
Risk & Trade Setup Engine for MyEdgeCraft.
Enforces Floor-First entry rules, Ceiling Guard, BTC Drag filter,
Risk/Reward gating (>= 1:1.5), and INR/USDT position sizing.
"""

from typing import Dict, Any, List, Optional
import pandas as pd


def format_price(val: float) -> str:
    """Formats price cleanly depending on asset scale (e.g. BTC vs SUI)."""
    if val >= 1000:
        return f"${val:,.2f}"
    if val >= 10:
        return f"${val:,.2f}"
    if val >= 1:
        return f"${val:,.3f}"
    return f"${val:,.4f}"


def evaluate_trade_setup(
    symbol: str,
    df: pd.DataFrame,
    levels: Dict[str, List[float]],
    patterns: List[Dict[str, Any]],
    formations: List[Dict[str, Any]],
    macro_summary: Optional[Dict[str, Any]] = None,
    btc_context: Optional[Dict[str, Any]] = None,
    capital_inr: float = 3000.0,
    usdt_inr_rate: float = 85.0,
    max_risk_pct: float = 2.0,
    max_leverage: int = 3,
    min_rr_ratio: float = 1.5,
) -> Dict[str, Any]:
    """
    Evaluates a coin's intraday setup and produces a structured Trade Plan & Scorecard.
    """
    last = df.iloc[-1]
    prev = df.iloc[-2]
    n = len(df)

    close_price = float(last["Close"])
    prev_close = float(prev["Close"])
    change_pct = ((close_price - prev_close) / max(prev_close, 1e-9)) * 100.0

    ema20 = float(last["EMA_20"])
    ema50 = float(last["EMA_50"])
    rsi = float(last["RSI"]) if pd.notna(last["RSI"]) else 50.0
    macd = float(last["MACD"])
    macd_sig = float(last["MACD_Signal"])
    atr = float(last["ATR"]) if pd.notna(last["ATR"]) else close_price * 0.005
    vol_ratio = float(last["Vol_Ratio"]) if pd.notna(last["Vol_Ratio"]) else 1.0

    # 1. Trend Assessment
    if ema20 > ema50 and close_price > ema20:
        trend = "Strong Bullish"
        trend_score = 22
    elif ema20 > ema50:
        trend = "Moderate Bullish"
        trend_score = 12
    elif ema20 < ema50 and close_price < ema20:
        trend = "Strong Bearish"
        trend_score = -22
    else:
        trend = "Moderate Bearish"
        trend_score = -12

    # 2. RSI Health
    if rsi >= 70:
        rsi_state = "Overbought (Danger)"
        rsi_score = -15
    elif rsi <= 30:
        rsi_state = "Oversold (Reversal Zone)"
        rsi_score = 22
    elif rsi > 50:
        rsi_state = "Bullish Momentum"
        rsi_score = 14
    else:
        rsi_state = "Bearish Momentum"
        rsi_score = -5

    # 3. MACD Momentum
    macd_bullish = macd > macd_sig
    macd_score = 16 if macd_bullish else -10

    # 4. Recent Candlestick Confirmation (last 6 candles)
    recent_patterns = [p for p in patterns if p["index"] >= n - 6]
    recent_bullish = [p for p in recent_patterns if p["sentiment"] == "bullish"]
    recent_bearish = [p for p in recent_patterns if p["sentiment"] == "bearish"]
    pattern_score = 15 if len(recent_bullish) > len(recent_bearish) else (-8 if len(recent_bearish) > len(recent_bullish) else 0)

    # 5. Floor & Ceiling Distances
    floors = levels.get("floors", [])
    ceilings = levels.get("ceilings", [])
    nearest_floor = floors[-1] if floors else close_price * 0.985
    nearest_ceiling = ceilings[0] if ceilings else close_price * 1.015
    next_ceiling = ceilings[1] if len(ceilings) > 1 else nearest_ceiling * 1.012

    dist_to_floor_pct = ((close_price - nearest_floor) / close_price) * 100.0
    dist_to_ceiling_pct = ((nearest_ceiling - close_price) / close_price) * 100.0

    # Floor-First Trade Plan Calculation
    at_ceiling = dist_to_ceiling_pct <= 0.40
    near_floor = dist_to_floor_pct <= 0.90

    if at_ceiling:
        # Suggest waiting for pullback to the floor
        plan_entry = nearest_floor * 1.002
        plan_sl = nearest_floor * 0.9965
        plan_tp1 = nearest_ceiling
    else:
        plan_entry = close_price
        # Tight structural stop just below the floor (0.35% below floor, max 0.5% ATR cushion)
        floor_stop = nearest_floor * 0.9965
        min_buffer_stop = close_price * 0.9975
        plan_sl = min(floor_stop, min_buffer_stop)
        plan_tp1 = nearest_ceiling

    risk = max(plan_entry - plan_sl, close_price * 0.001)
    reward_tp1 = max(plan_tp1 - plan_entry, 0.0)
    plan_tp2 = max(next_ceiling, plan_entry + risk * 2.5)
    reward_tp2 = max(plan_tp2 - plan_entry, 0.0)

    rr_tp1 = reward_tp1 / risk
    rr_tp2 = reward_tp2 / risk
    rr_pass = rr_tp1 >= min_rr_ratio

    # 6. Macro (1H) Alignment & BTC Drag Check
    macro_bullish = True
    macro_note = "N/A"
    if macro_summary:
        macro_bullish = "Bullish" in macro_summary.get("trend", "") or macro_summary.get("rsi", 50) <= 32
        macro_note = f"{macro_summary.get('trend', 'N/A')} (RSI {macro_summary.get('rsi', 50):.1f})"

    btc_drag_warning = False
    btc_note = "BTC Neutral/Supportive"
    if btc_context and symbol != "BTCUSDT":
        btc_trend = btc_context.get("trend", "")
        btc_macd_bull = btc_context.get("macd_bullish", True)
        if btc_trend == "Strong Bearish" and not btc_macd_bull:
            btc_drag_warning = True
            btc_note = f"BTC Drag Warning ({btc_trend}, RSI {btc_context.get('rsi', 50):.1f})"
        else:
            btc_note = f"BTC {btc_trend} (RSI {btc_context.get('rsi', 50):.1f})"

    # 7. Composite Score (0 - 100)
    score = 45 + trend_score + rsi_score + macd_score + pattern_score
    if near_floor:
        score += 12
    if rr_pass:
        score += 10
    if btc_drag_warning:
        score -= 20
    if vol_ratio >= 1.3:
        score += 5

    score = max(5, min(98, int(round(score))))

    # 8. Decision & Guardrails
    if at_ceiling:
        action = "WAIT_CEILING"
        verdict = "DO NOT BUY - AT CEILING"
        reason = f"Price is only {dist_to_ceiling_pct:.2f}% below ceiling ({format_price(nearest_ceiling)}). Wait for breakout above ceiling or dip to floor ({format_price(nearest_floor)})."
        score = min(score, 45)
        grade = "C"
    elif rsi >= 70:
        action = "WAIT_OVERBOUGHT"
        verdict = "OVERBOUGHT - WAIT FOR DIP"
        reason = f"RSI is {rsi:.1f} (>= 70). Market is overextended; wait for pullback to {format_price(nearest_floor)}."
        score = min(score, 48)
        grade = "C"
    elif btc_drag_warning:
        action = "AVOID_BTC_DRAG"
        verdict = "CAUTION - BTC DUMPING"
        reason = f"{btc_note}. Avoid altcoin longs until BTC stabilizes."
        score = min(score, 40)
        grade = "D"
    elif not rr_pass:
        action = "WAIT_POOR_RR"
        verdict = "WAIT - POOR R:R"
        reason = f"Current R:R is 1:{rr_tp1:.2f} (< 1:{min_rr_ratio:.1f}). Wait for a cleaner pullback near {format_price(nearest_floor)}."
        score = min(score, 52)
        grade = "C"
    elif score >= 75 and near_floor:
        action = "BUY_FLOOR"
        verdict = "STRONG FLOOR BUY"
        reason = f"Price is {dist_to_floor_pct:.2f}% near floor ({format_price(nearest_floor)}) with R:R 1:{rr_tp1:.2f} (TP2 1:{rr_tp2:.2f})."
        grade = "A+"
    elif score >= 65:
        action = "BUY_SETUP"
        verdict = "BULLISH SETUP READY"
        reason = f"Aligned momentum with R:R 1:{rr_tp1:.2f}. Enter near {format_price(plan_entry)} with hard SL {format_price(plan_sl)}."
        grade = "A"
    elif score >= 52:
        action = "WATCH"
        verdict = "WATCH FLOOR / CONFIRM"
        reason = f"Wait for green Hammer or Bullish Engulfing near {format_price(nearest_floor)}."
        grade = "B"
    else:
        action = "NO_TRADE"
        verdict = "BEARISH / STAY IN CASH"
        reason = "Trend and momentum are bearish. Protect USDT and wait."
        grade = "D"

    # 9. INR & USDT Position Sizing Calculator
    max_risk_inr = capital_inr * (max_risk_pct / 100.0)
    max_risk_usdt = max_risk_inr / usdt_inr_rate
    risk_pct_move = (risk / plan_entry) * 100.0
    # Position value that loses max_risk_usdt if SL hits
    ideal_position_usdt = max_risk_usdt / max(risk_pct_move / 100.0, 0.001)
    capital_usdt = capital_inr / usdt_inr_rate
    capped_position_usdt = min(ideal_position_usdt, capital_usdt * max_leverage)
    required_margin_usdt = capped_position_usdt / max_leverage
    required_margin_inr = required_margin_usdt * usdt_inr_rate
    est_loss_inr = capped_position_usdt * (risk_pct_move / 100.0) * usdt_inr_rate
    est_profit_tp1_inr = est_loss_inr * rr_tp1
    est_profit_tp2_inr = est_loss_inr * rr_tp2

    return {
        "symbol": symbol,
        "price": close_price,
        "price_fmt": format_price(close_price),
        "change_pct": round(change_pct, 2),
        "period_low": float(df["Low"].min()),
        "period_high": float(df["High"].max()),
        "trend": trend,
        "rsi": round(rsi, 2),
        "rsi_state": rsi_state,
        "macd": round(macd, 4),
        "macd_signal": round(macd_sig, 4),
        "macd_bullish": macd_bullish,
        "vol_ratio": round(vol_ratio, 2),
        "nearest_floor": round(nearest_floor, 6),
        "nearest_floor_fmt": format_price(nearest_floor),
        "nearest_ceiling": round(nearest_ceiling, 6),
        "nearest_ceiling_fmt": format_price(nearest_ceiling),
        "dist_to_floor_pct": round(dist_to_floor_pct, 2),
        "dist_to_ceiling_pct": round(dist_to_ceiling_pct, 2),
        "near_floor": near_floor,
        "at_ceiling": at_ceiling,
        "recent_patterns": recent_patterns[-4:],
        "formations": formations,
        "macro_note": macro_note,
        "macro_bullish": macro_bullish,
        "btc_note": btc_note,
        "btc_drag_warning": btc_drag_warning,
        "score": score,
        "grade": grade,
        "action": action,
        "verdict": verdict,
        "reason": reason,
        "trade_plan": {
            "entry": round(plan_entry, 6),
            "entry_fmt": format_price(plan_entry),
            "sl": round(plan_sl, 6),
            "sl_fmt": format_price(plan_sl),
            "tp1": round(plan_tp1, 6),
            "tp1_fmt": format_price(plan_tp1),
            "tp2": round(plan_tp2, 6),
            "tp2_fmt": format_price(plan_tp2),
            "rr_tp1": round(rr_tp1, 2),
            "rr_tp2": round(rr_tp2, 2),
            "risk_pct": round(risk_pct_move, 2),
            "rr_pass": rr_pass,
        },
        "sizing": {
            "capital_inr": round(capital_inr, 2),
            "leverage": max_leverage,
            "margin_inr": round(required_margin_inr, 2),
            "margin_usdt": round(required_margin_usdt, 2),
            "est_loss_inr": round(est_loss_inr, 2),
            "est_profit_tp1_inr": round(est_profit_tp1_inr, 2),
            "est_profit_tp2_inr": round(est_profit_tp2_inr, 2),
        },
    }
