const state = {
  watchlist: ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SUIUSDT", "SOLUSDT"],
  selectedSymbol: "ETHUSDT",
  interval: "15m",
  capital: 3000,
  leverage: 3,
  timer: null,
  currentCoinData: null,
};

function verdictClass(action) {
  if (action === "BUY_FLOOR" || action === "BUY_SETUP") return "v-buy";
  if (action === "AVOID_BTC_DRAG" || action === "NO_TRADE") return "v-avoid";
  return "v-wait";
}

function fmtPrice(v) {
  if (v >= 10) return `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (v >= 1) return `$${Number(v).toFixed(3)}`;
  return `$${Number(v).toFixed(4)}`;
}

async function runWatchlistScan() {
  const btn = document.getElementById("scanBtn");
  btn.textContent = "Scanning...";
  btn.disabled = true;

  try {
    const syms = state.watchlist.join(",");
    const url = `/api/scan?symbols=${encodeURIComponent(syms)}&interval=${state.interval}&capital=${state.capital}&leverage=${state.leverage}`;
    const res = await fetch(url);
    const data = await res.json();

    const btc = data.btc_benchmark;
    document.getElementById("btcPill").textContent =
      `BTC Leader: ${btc.price_fmt} | ${btc.trend} | RSI ${btc.rsi}`;
    document.getElementById("timePill").textContent = `Last Scan: ${data.timestamp}`;

    const container = document.getElementById("watchlistContainer");
    container.innerHTML = "";

    data.items.forEach((item) => {
      const s = item.setup;
      const card = document.createElement("div");
      card.className = `coin-card ${item.symbol === state.selectedSymbol ? "active" : ""}`;
      card.innerHTML = `
        <div class="coin-row-top">
          <span class="coin-sym">${item.symbol}</span>
          <span class="coin-price">${s.price_fmt}</span>
        </div>
        <div class="coin-row-mid">
          <span>Score: <strong>${s.grade} (${s.score}%)</strong></span>
          <span>R:R 1:${s.trade_plan.rr_tp1}</span>
        </div>
        <div class="coin-row-mid">
          <span>Flr -${s.dist_to_floor_pct}%</span>
          <span>Ceil +${s.dist_to_ceiling_pct}%</span>
        </div>
        <span class="coin-verdict ${verdictClass(s.action)}">${s.verdict}</span>
      `;
      card.onclick = () => {
        state.selectedSymbol = item.symbol;
        loadCoinDetail(item.symbol);
        document.querySelectorAll(".coin-card").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
      };
      container.appendChild(card);
    });
  } catch (err) {
    console.error("Scan error:", err);
  } finally {
    btn.textContent = "Scan Watchlist";
    btn.disabled = false;
  }
}

async function loadCoinDetail(symbol) {
  try {
    const url = `/api/coin?symbol=${encodeURIComponent(symbol)}&interval=${state.interval}&capital=${state.capital}&leverage=${state.leverage}`;
    const res = await fetch(url);
    const data = await res.json();
    state.currentCoinData = data;

    const s = data.setup;
    const plan = s.trade_plan;
    const sz = s.sizing;

    document.getElementById("sourcePill").textContent = `Feed: ${data.source}`;
    document.getElementById("chartTitle").textContent = `${data.symbol} (${data.interval})`;
    document.getElementById("chartSub").textContent = `${s.price_fmt} (${s.change_pct >= 0 ? "+" : ""}${s.change_pct}%) • ${s.btc_note}`;

    document.getElementById("gradeBadge").textContent = `Grade ${s.grade}`;
    document.getElementById("scoreText").textContent = `Confidence ${s.score}%`;
    document.getElementById("verdictText").textContent = s.verdict;
    document.getElementById("verdictReason").textContent = s.reason;

    document.getElementById("mEntry").textContent = plan.entry_fmt;
    document.getElementById("mSl").textContent = `${plan.sl_fmt} (-${plan.risk_pct}%)`;
    document.getElementById("mTp1").textContent = plan.tp1_fmt;
    document.getElementById("mTp2").textContent = plan.tp2_fmt;
    document.getElementById("mRR").textContent = `TP1 1:${plan.rr_tp1} | TP2 1:${plan.rr_tp2}`;

    document.getElementById("sMargin").textContent = `₹${sz.margin_inr.toLocaleString()} ($${sz.margin_usdt})`;
    document.getElementById("sLoss").textContent = `-₹${sz.est_loss_inr}`;
    document.getElementById("sProfit1").textContent = `+₹${sz.est_profit_tp1_inr}`;
    document.getElementById("sProfit2").textContent = `+₹${sz.est_profit_tp2_inr}`;

    document.getElementById("cTrend").textContent = s.trend;
    document.getElementById("cMacro").textContent = s.macro_note;
    document.getElementById("cRsi").textContent = `${s.rsi} (${s.rsi_state})`;
    document.getElementById("cMacd").textContent = s.macd_bullish ? "Bullish Cross" : "Bearish Cross";
    document.getElementById("cFloor").textContent = `${s.nearest_floor_fmt} (-${s.dist_to_floor_pct}%)`;
    document.getElementById("cCeiling").textContent = `${s.nearest_ceiling_fmt} (+${s.dist_to_ceiling_pct}%)`;
    if (s.quant) {
      document.getElementById("cQuant").textContent = `Z ${s.quant.z_score >= 0 ? "+" : ""}${s.quant.z_score} | ${s.quant.vwap_fmt}`;
      document.getElementById("cRegime").textContent = `H=${s.quant.hurst} | R²=${s.quant.reg_r2}`;
      document.getElementById("cBook").textContent = `${s.quant.ob_imbalance >= 0 ? "+" : ""}${s.quant.ob_imbalance}`;
    }

    const patList = document.getElementById("patternsList");
    patList.innerHTML = "";
    if (data.patterns.length === 0) {
      patList.innerHTML = `<div class="pat-item"><span>No recent isolated reversal candle</span></div>`;
    } else {
      data.patterns.slice(-5).reverse().forEach((p) => {
        const div = document.createElement("div");
        div.className = "pat-item";
        const cls = p.sentiment === "bullish" ? "green" : p.sentiment === "bearish" ? "red" : "amber";
        div.innerHTML = `<span class="${cls}">${p.name}</span><span>${fmtPrice(p.price)}</span>`;
        patList.appendChild(div);
      });
    }

    document.getElementById("visionChartImg").src = `${data.chart_image_url}?t=${Date.now()}`;
    document.getElementById("visionStats").textContent =
      `${data.vision.status} | Resolution: ${data.vision.resolution} | ViT Patch Tokens: ${data.vision.patch_tokens} | Feature Density: ${data.vision.visual_feature_density}`;

    drawCandles(data);
  } catch (err) {
    console.error("Coin detail error:", err);
  }
}

function drawCandles(data) {
  const canvas = document.getElementById("candleCanvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(600, rect.width * dpr);
  canvas.height = 480 * dpr;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const w = rect.width || 600;
  const h = 480;
  ctx.fillStyle = "#0e1117";
  ctx.fillRect(0, 0, w, h);

  const candles = data.candles || [];
  if (candles.length === 0) return;

  const padL = 14, padR = 72, padT = 20, padB = 28;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;

  let minP = Infinity, maxP = -Infinity;
  candles.forEach((c) => {
    minP = Math.min(minP, c.l);
    maxP = Math.max(maxP, c.h);
  });
  const plan = data.setup.trade_plan;
  minP = Math.min(minP, plan.sl);
  maxP = Math.max(maxP, plan.tp1);

  const range = Math.max(maxP - minP, minP * 0.005);
  minP -= range * 0.06;
  maxP += range * 0.06;

  const yOf = (p) => padT + ((maxP - p) / (maxP - minP)) * chartH;
  const stepX = chartW / candles.length;

  // Grid
  ctx.strokeStyle = "#1c212e";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (chartH / 4) * i;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();
    const gp = maxP - ((maxP - minP) / 4) * i;
    ctx.fillStyle = "#8b93a7";
    ctx.font = "11px Segoe UI";
    ctx.fillText(fmtPrice(gp), w - padR + 6, gy + 4);
  }

  // Risk / Reward shading on last 14 candles
  const rrStartX = padL + Math.max(0, candles.length - 14) * stepX;
  const rrW = padL + chartW - rrStartX;
  const yEntry = yOf(plan.entry);
  const yTp1 = yOf(plan.tp1);
  const ySl = yOf(plan.sl);

  ctx.fillStyle = "rgba(8, 153, 129, 0.14)";
  ctx.fillRect(rrStartX, Math.min(yEntry, yTp1), rrW, Math.abs(yTp1 - yEntry));
  ctx.fillStyle = "rgba(242, 54, 69, 0.14)";
  ctx.fillRect(rrStartX, Math.min(yEntry, ySl), rrW, Math.abs(ySl - yEntry));

  // Floors & Ceilings
  (data.levels.floors || []).forEach((flr) => {
    if (flr >= minP && flr <= maxP) {
      const y = yOf(flr);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#00e676";
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    }
  });
  (data.levels.ceilings || []).forEach((ceil) => {
    if (ceil >= minP && ceil <= maxP) {
      const y = yOf(ceil);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#ffab00";
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    }
  });
  ctx.setLineDash([]);

  // Candles
  const bodyW = Math.max(2, stepX * 0.62);
  candles.forEach((c, idx) => {
    const cx = padL + idx * stepX + stepX * 0.5;
    const isBull = c.c >= c.o;
    const col = isBull ? "#089981" : "#f23645";
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 1.2;

    ctx.beginPath();
    ctx.moveTo(cx, yOf(c.h));
    ctx.lineTo(cx, yOf(c.l));
    ctx.stroke();

    const topY = yOf(Math.max(c.o, c.c));
    const botY = yOf(Math.min(c.o, c.c));
    ctx.fillRect(cx - bodyW / 2, topY, bodyW, Math.max(1.5, botY - topY));
  });

  // EMA 20 & EMA 50
  const drawLine = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    candles.forEach((c, idx) => {
      if (c[key] == null) return;
      const cx = padL + idx * stepX + stepX * 0.5;
      const cy = yOf(c[key]);
      if (!started) { ctx.moveTo(cx, cy); started = true; } else { ctx.lineTo(cx, cy); }
    });
    ctx.stroke();
  };
  drawLine("ema20", "#2962ff");
  drawLine("ema50", "#ff9800");
}

function setupEvents() {
  document.getElementById("scanBtn").onclick = () => {
    runWatchlistScan();
    loadCoinDetail(state.selectedSymbol);
  };

  document.getElementById("addCoinBtn").onclick = () => {
    const raw = document.getElementById("customSymbol").value.trim().toUpperCase();
    if (!raw) return;
    const sym = raw.endsWith("USDT") ? raw : `${raw}USDT`;
    if (!state.watchlist.includes(sym)) state.watchlist.unshift(sym);
    state.selectedSymbol = sym;
    document.getElementById("customSymbol").value = "";
    runWatchlistScan();
    loadCoinDetail(sym);
  };

  document.getElementById("intervalSelect").onchange = (e) => {
    state.interval = e.target.value;
    runWatchlistScan();
    loadCoinDetail(state.selectedSymbol);
  };

  document.getElementById("capitalInput").onchange = (e) => {
    state.capital = Math.max(100, Number(e.target.value) || 3000);
    runWatchlistScan();
    loadCoinDetail(state.selectedSymbol);
  };

  document.getElementById("leverageSelect").onchange = (e) => {
    state.leverage = Number(e.target.value) || 3;
    runWatchlistScan();
    loadCoinDetail(state.selectedSymbol);
  };

  document.getElementById("autoRefreshChk").onchange = (e) => {
    if (state.timer) clearInterval(state.timer);
    if (e.target.checked) {
      state.timer = setInterval(() => {
        runWatchlistScan();
        loadCoinDetail(state.selectedSymbol);
      }, 30000);
    }
  };

  document.getElementById("tabInteractive").onclick = () => {
    document.getElementById("tabInteractive").classList.add("active");
    document.getElementById("tabEdgeCraft").classList.remove("active");
    document.getElementById("interactiveView").classList.remove("hidden");
    document.getElementById("visionView").classList.add("hidden");
  };

  document.getElementById("tabEdgeCraft").onclick = () => {
    document.getElementById("tabEdgeCraft").classList.add("active");
    document.getElementById("tabInteractive").classList.remove("active");
    document.getElementById("visionView").classList.remove("hidden");
    document.getElementById("interactiveView").classList.add("hidden");
  };

  window.addEventListener("resize", () => {
    if (state.currentCoinData) drawCandles(state.currentCoinData);
  });
}

setupEvents();
runWatchlistScan();
loadCoinDetail(state.selectedSymbol);
