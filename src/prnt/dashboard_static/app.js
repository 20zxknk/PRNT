(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";

  const state = {
    runs: [],
    selectedRun: "",
    compareRun: "",
    primaryData: null,
    compareData: null,
    refreshMs: 3000,
    emaAlpha: 0.35,
    xAxis: "step",
    winAutoZoom: true,
    hiddenSeries: new Set(),
    lastFetchAt: 0,
    pollTimer: null,
    inFlight: false,
    activeView: "metrics",
  };

  /* ---------- Formatting helpers ---------- */
  function fmtSteps(n) {
    if (n == null || !Number.isFinite(n)) return "–";
    const abs = Math.abs(n);
    if (abs >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (abs >= 1e4) return (n / 1e3).toFixed(1) + "k";
    if (abs >= 1e3) return (n / 1e3).toFixed(2) + "k";
    return String(Math.round(n));
  }

  function fmtDur(sec) {
    if (sec == null || !Number.isFinite(sec)) return "–";
    sec = Math.max(0, Math.round(sec));
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    const pad = (v) => String(v).padStart(2, "0");
    if (h > 0) return `${h}h ${pad(m)}m`;
    if (m > 0) return `${m}m ${pad(s)}s`;
    return `${s}s`;
  }

  function fmtAxis(v) {
    if (!Number.isFinite(v)) return "";
    const abs = Math.abs(v);
    if (abs === 0) return "0";
    if (abs >= 1000) return fmtSteps(v);
    if (abs >= 100) return String(Math.round(v));
    if (abs >= 10) return v.toFixed(1);
    if (abs >= 1) return v.toFixed(2).replace(/\.?0+$/, "");
    if (abs >= 0.01) return v.toFixed(3).replace(/\.?0+$/, "");
    return v.toExponential(1);
  }

  function fmtPct(v, digits = 1) {
    if (v == null || !Number.isFinite(v)) return "–";
    return (v * 100).toFixed(digits) + "%";
  }

  function fmtNum(v, digits = 2) {
    if (v == null || !Number.isFinite(v)) return "–";
    return v.toFixed(digits);
  }

  function fmtAgo(unixSec) {
    if (!unixSec) return "–";
    const delta = Math.max(0, Date.now() / 1000 - unixSec);
    if (delta < 60) return `${Math.round(delta)}s ago`;
    if (delta < 3600) return `${Math.round(delta / 60)}m ago`;
    if (delta < 86400) return `${(delta / 3600).toFixed(1)}h ago`;
    return `${Math.round(delta / 86400)}d ago`;
  }

  function shortenGpuName(name) {
    if (!name) return "GPU";
    return name
      .replace(/^NVIDIA\s+GeForce\s+/i, "")
      .replace(/^NVIDIA\s+/i, "")
      .replace(/\s+Laptop\s+GPU$/i, "")
      .trim();
  }

  function escHtml(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  /* ---------- Theme handling ---------- */
  const THEME_MODES = ["auto", "light", "dark"];
  function applyTheme(mode) {
    if (mode === "auto") {
      document.documentElement.removeAttribute("data-theme");
      $("themeBtn").textContent = "◐";
      $("themeBtn").title = "Theme: Auto (click for Light)";
    } else if (mode === "light") {
      document.documentElement.setAttribute("data-theme", "light");
      $("themeBtn").textContent = "☀";
      $("themeBtn").title = "Theme: Light (click for Dark)";
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
      $("themeBtn").textContent = "☾";
      $("themeBtn").title = "Theme: Dark (click for Auto)";
    }
    try {
      localStorage.setItem("balatro_dash_theme", mode);
    } catch {}
  }

  function initTheme() {
    let saved = "auto";
    try {
      const v = localStorage.getItem("balatro_dash_theme");
      if (THEME_MODES.includes(v)) saved = v;
    } catch {}
    applyTheme(saved);
    $("themeBtn").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "auto";
      const next = THEME_MODES[(THEME_MODES.indexOf(current) + 1) % THEME_MODES.length];
      applyTheme(next);
    });
  }

  /* ---------- EMA & Series extraction ---------- */
  function applyEma(points, alpha) {
    if (!points.length || alpha <= 0) return points;
    const out = new Array(points.length);
    let acc = points[0][1];
    out[0] = [points[0][0], acc];
    for (let i = 1; i < points.length; i++) {
      acc = alpha * acc + (1 - alpha) * points[i][1];
      out[i] = [points[i][0], acc];
    }
    return out;
  }

  function extractSeries(metrics, field, scale = 1) {
    const xKey = state.xAxis === "update" ? "update" : "step";
    const pts = [];
    for (const row of metrics || []) {
      const x = row[xKey];
      const y = row[field];
      if (typeof x === "number" && Number.isFinite(x) && typeof y === "number" && Number.isFinite(y)) {
        pts.push([x, y * scale]);
      }
    }
    return pts;
  }

  function extractEventXs(metrics, field) {
    const xKey = state.xAxis === "update" ? "update" : "step";
    const xs = [];
    for (const row of metrics || []) {
      const x = row[xKey];
      const y = row[field];
      if (typeof x === "number" && Number.isFinite(x) && typeof y === "number" && y > 0) {
        xs.push(x);
      }
    }
    return xs;
  }

  /* ---------- SVG Chart Engine ---------- */
  function svgEl(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, String(attrs[k]));
    if (parent) parent.appendChild(e);
    return e;
  }

  function renderLegend(container, seriesList) {
    container.innerHTML = "";
    for (const s of seriesList) {
      if (s.compare) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "leg-item" + (state.hiddenSeries.has(s.id) ? " off" : "");
      btn.innerHTML =
        `<span class="leg-swatch${s.markers ? " dot" : ""}" style="background:${s.color}"></span>` +
        `<span>${escHtml(s.label)}</span>`;
      btn.addEventListener("click", () => {
        if (state.hiddenSeries.has(s.id)) state.hiddenSeries.delete(s.id);
        else state.hiddenSeries.add(s.id);
        renderAllCharts();
      });
      container.appendChild(btn);
    }
  }

  function niceBounds(values, { yMin, yMax, padTop = 0.08, padBottom = 0.05 }) {
    if (!values.length) {
      const lo = yMin ?? 0;
      const hi = yMax ?? lo + 1;
      return [lo, hi > lo ? hi : lo + 1];
    }
    let minV = Math.min(...values);
    let maxV = Math.max(...values);
    if (minV === maxV) {
      const delta = Math.abs(minV) > 0 ? Math.abs(minV) * 0.2 : 1;
      minV -= delta;
      maxV += delta;
    } else {
      const span = maxV - minV;
      minV -= span * padBottom;
      maxV += span * padTop;
    }
    const lo = yMin != null ? yMin : minV;
    const hi = yMax != null ? yMax : maxV;
    return hi > lo ? [lo, hi] : [lo, lo + 1];
  }

  function renderChart(svgId, {
    series,
    refs = [],
    events = [],
    left = {},
    right = null,
    legendEl = null,
  }) {
    const svg = $(svgId);
    const wrap = svg.parentElement;
    const tip = wrap.querySelector(".tip");
    svg.innerHTML = "";

    if (legendEl) renderLegend(legendEl, series);

    const visible = series.filter((s) => !state.hiddenSeries.has(s.id) && s.points.length > 0);
    const W = Math.max(240, Math.round(svg.clientWidth || wrap.clientWidth || 400));
    const H = Math.max(90, Math.round(svg.clientHeight || 160));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const hasRight = Boolean(right && visible.some((s) => s.axis === "right"));
    const L = 44;
    const R = hasRight ? 44 : 12;
    const T = 10;
    const B = 22;

    if (!visible.length) {
      svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, svg).textContent = "no data yet";
      return;
    }

    const allX = [];
    for (const s of visible) {
      allX.push(s.points[0][0], s.points[s.points.length - 1][0]);
    }
    const xMin = Math.min(...allX);
    const xMax = Math.max(Math.max(...allX), xMin + 1);
    const xScale = (v) => L + ((v - xMin) / (xMax - xMin)) * (W - L - R);

    // Prepare smoothed points
    const prepared = visible.map((s) => {
      const smooth = s.smooth !== false && !s.markers && state.emaAlpha > 0;
      const smoothed = smooth ? applyEma(s.points, state.emaAlpha) : s.points;
      return { ...s, raw: s.points, smoothed, hasSmooth: smooth };
    });

    // Left axis bounds
    const leftVals = [];
    for (const s of prepared) {
      if ((s.axis || "left") === "left") {
        for (const p of s.raw) leftVals.push(p[1]);
      }
    }
    for (const r of refs) {
      if ((r.axis || "left") === "left" && r.includeInScale !== false) {
        leftVals.push(r.value);
      }
    }
    const [lLo, lHi] = niceBounds(leftVals, left);
    const yLeft = (v) => T + (1 - (v - lLo) / (lHi - lLo || 1)) * (H - T - B);

    // Right axis bounds (if present)
    let rLo = 0;
    let rHi = 1;
    let yRight = yLeft;
    if (hasRight) {
      const rightVals = [];
      for (const s of prepared) {
        if (s.axis === "right") {
          for (const p of s.raw) rightVals.push(p[1]);
        }
      }
      for (const r of refs) {
        if (r.axis === "right" && r.includeInScale !== false) {
          rightVals.push(r.value);
        }
      }
      [rLo, rHi] = niceBounds(rightVals, right);
      yRight = (v) => T + (1 - (v - rLo) / (rHi - rLo || 1)) * (H - T - B);
    }

    const yFor = (axis) => (axis === "right" ? yRight : yLeft);

    // Gridlines & Y ticks
    const tickCount = H > 180 ? 4 : 2;
    for (let i = 0; i <= tickCount; i++) {
      const frac = i / tickCount;
      const yPos = T + (1 - frac) * (H - T - B);
      svgEl("line", { x1: L, x2: W - R, y1: yPos, y2: yPos, stroke: "var(--grid)", "stroke-width": 1 }, svg);
      const lv = lLo + frac * (lHi - lLo);
      svgEl("text", { x: L - 6, y: yPos + 3, "text-anchor": "end" }, svg).textContent =
        (left.fmt || fmtAxis)(lv);
      if (hasRight) {
        const rv = rLo + frac * (rHi - rLo);
        const rt = svgEl("text", { x: W - R + 6, y: yPos + 3, "text-anchor": "start" }, svg);
        if (right.color) rt.style.fill = right.color;
        rt.textContent = (right.fmt || fmtAxis)(rv);
      }
    }

    // X ticks
    const xTicks = W > 440 ? 4 : 3;
    for (let i = 0; i <= xTicks; i++) {
      const xv = xMin + ((xMax - xMin) * i) / xTicks;
      const anchor = i === 0 ? "start" : i === xTicks ? "end" : "middle";
      const lbl = state.xAxis === "update" ? `#${Math.round(xv)}` : fmtSteps(Math.round(xv));
      svgEl("text", { x: xScale(xv), y: H - 5, "text-anchor": anchor }, svg).textContent = lbl;
    }

    // Clip path for plotted series
    const clipId = `clip-${svgId}`;
    const defs = svgEl("defs", {}, svg);
    const cp = svgEl("clipPath", { id: clipId }, defs);
    svgEl("rect", { x: L, y: T - 2, width: Math.max(1, W - L - R), height: Math.max(1, H - T - B + 4) }, cp);
    const plot = svgEl("g", { "clip-path": `url(#${clipId})` }, svg);

    // Reference lines
    for (const r of refs) {
      const yFn = yFor(r.axis || "left");
      const py = yFn(r.value);
      if (py < T - 2 || py > H - B + 2) continue;
      svgEl("line", {
        x1: L,
        x2: W - R,
        y1: py,
        y2: py,
        stroke: r.color || "var(--ref)",
        "stroke-width": 1,
        "stroke-dasharray": "3 3",
        opacity: r.opacity ?? 0.85,
      }, svg);
      if (r.label) {
        const ty = py < T + 12 ? py + 10 : py - 3;
        const txt = svgEl("text", {
          x: W - R - 2,
          y: ty,
          "text-anchor": "end",
          opacity: 0.9,
        }, svg);
        if (r.color) txt.style.fill = r.color;
        txt.textContent = r.label;
      }
    }

    // Event ticks (e.g., PPO early stop)
    for (const ex of events) {
      const px = xScale(ex);
      svgEl("line", {
        x1: px,
        x2: px,
        y1: H - B - 8,
        y2: H - B,
        stroke: "var(--bad)",
        "stroke-width": 2,
        opacity: 0.85,
      }, plot);
    }

    // Draw area fills first (e.g., ep_count)
    for (const s of prepared) {
      if (!s.area || s.compare) continue;
      const yFn = yFor(s.axis || "left");
      const pts = s.smoothed;
      if (pts.length < 2) continue;
      const poly =
        `${xScale(pts[0][0])},${H - B} ` +
        pts.map((p) => `${xScale(p[0])},${yFn(p[1])}`).join(" ") +
        ` ${xScale(pts[pts.length - 1][0])},${H - B}`;
      svgEl("polygon", { points: poly, fill: s.color, opacity: 0.1 }, plot);
    }

    // Draw series lines and markers
    for (const s of prepared) {
      const yFn = yFor(s.axis || "left");
      if (s.hasSmooth && !s.compare) {
        svgEl("polyline", {
          points: s.raw.map((p) => `${xScale(p[0])},${yFn(p[1])}`).join(" "),
          fill: "none",
          stroke: s.color,
          "stroke-width": 1.1,
          opacity: 0.24,
        }, plot);
      }

      if (s.smoothed.length > 1) {
        const lineAttrs = {
          points: s.smoothed.map((p) => `${xScale(p[0])},${yFn(p[1])}`).join(" "),
          fill: "none",
          stroke: s.color,
          "stroke-width": s.compare ? 1.5 : s.markers ? 1.6 : 1.9,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
          opacity: s.compare ? 0.72 : 1,
        };
        if (s.compare || s.dashed) lineAttrs["stroke-dasharray"] = "4 3";
        svgEl("polyline", lineAttrs, plot);
      }

      if (s.markers || s.smoothed.length === 1) {
        for (const p of s.smoothed) {
          svgEl("circle", {
            cx: xScale(p[0]),
            cy: yFn(p[1]),
            r: s.compare ? 2.8 : 3.5,
            fill: s.color,
            stroke: "var(--panel)",
            "stroke-width": 1.3,
          }, plot);
        }
      }
    }

    // Interactive hover crosshair
    const cross = svgEl("line", {
      y1: T,
      y2: H - B,
      stroke: "var(--ref)",
      "stroke-width": 1,
      "stroke-dasharray": "2 2",
      visibility: "hidden",
    }, svg);

    const hoverDots = prepared.map((s) =>
      svgEl("circle", {
        r: 3.8,
        fill: s.color,
        stroke: "var(--panel)",
        "stroke-width": 1.5,
        visibility: "hidden",
      }, svg),
    );

    const hit = svgEl("rect", {
      x: L,
      y: T,
      width: Math.max(1, W - L - R),
      height: Math.max(1, H - T - B),
      fill: "transparent",
    }, svg);

    function nearestPoint(pts, targetX) {
      let lo = 0;
      let hi = pts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (pts[mid][0] < targetX) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0 && Math.abs(pts[lo - 1][0] - targetX) <= Math.abs(pts[lo][0] - targetX)) {
        return pts[lo - 1];
      }
      return pts[lo];
    }

    hit.addEventListener("pointermove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const px = Math.min(W - R, Math.max(L, ev.clientX - rect.left));
      const targetX = xMin + ((px - L) / (W - L - R || 1)) * (xMax - xMin);

      // Anchor crosshair to the densest primary series
      const anchorSeries = prepared.find((s) => !s.compare && !s.markers) || prepared[0];
      const anchorPt = nearestPoint(anchorSeries.raw, targetX);
      const cx = xScale(anchorPt[0]);

      cross.setAttribute("x1", cx);
      cross.setAttribute("x2", cx);
      cross.setAttribute("visibility", "visible");

      const headerLabel =
        state.xAxis === "update"
          ? `Update #${Math.round(anchorPt[0])}`
          : `${Math.round(anchorPt[0]).toLocaleString()} steps`;
      let html = `<div class="tip-head">${headerLabel}</div>`;

      prepared.forEach((s, idx) => {
        const pt = nearestPoint(s.raw, anchorPt[0]);
        const sPt = nearestPoint(s.smoothed, anchorPt[0]);
        const yFn = yFor(s.axis || "left");
        const dot = hoverDots[idx];
        const maxGap = (xMax - xMin) * (s.markers ? 0.12 : 0.08);
        if (Math.abs(pt[0] - anchorPt[0]) <= Math.max(maxGap, 1)) {
          dot.setAttribute("cx", xScale(pt[0]));
          dot.setAttribute("cy", yFn(sPt[1]));
          dot.setAttribute("visibility", "visible");
          const valStr = (s.fmt || ((v) => v.toFixed(2)))(pt[1]);
          const suffix = s.hasSmooth ? ` <span style="opacity:.65">(ema ${(s.fmt || ((v) => v.toFixed(2)))(sPt[1])})</span>` : "";
          html += `<div class="tip-row"><span class="tip-lbl"><span class="tip-dot" style="background:${s.color}"></span>${escHtml(s.label)}</span><span>${valStr}${suffix}</span></div>`;
        } else {
          dot.setAttribute("visibility", "hidden");
        }
      });

      tip.innerHTML = html;
      tip.style.display = "block";
      const tipW = tip.offsetWidth || 160;
      const tipH = tip.offsetHeight || 60;
      const placeLeft = cx + tipW + 18 > W;
      const leftPx = placeLeft ? Math.max(4, cx - tipW - 12) : Math.min(W - tipW - 4, cx + 12);
      const topPx = Math.max(4, Math.min(H - tipH - 4, ev.clientY - rect.top - tipH / 2));
      tip.style.left = `${leftPx}px`;
      tip.style.top = `${topPx}px`;
    });

    hit.addEventListener("pointerleave", () => {
      cross.setAttribute("visibility", "hidden");
      hoverDots.forEach((d) => d.setAttribute("visibility", "hidden"));
      tip.style.display = "none";
    });
  }

  /* ---------- KPI & Header Rendering ---------- */
  function renderStatusBadge(status) {
    const badge = $("statusBadge");
    const text = $("statusText");
    const st = status || "idle";
    badge.className = `badge ${st}`;
    text.textContent = st.toUpperCase();
  }

  function renderKpis(detail, compareDetail) {
    const s = detail.summary || {};
    const metrics = detail.metrics || [];
    const last = metrics[metrics.length - 1] || {};
    const cfg = detail.config || {};
    const cs = compareDetail?.summary || null;

    renderStatusBadge(s.status);

    // 1. Steps & Progress
    const pct = s.progress_pct != null ? s.progress_pct : s.status === "done" ? 100 : null;
    $("kpiPct").textContent = pct != null ? `${pct.toFixed(1)}%` : "–";
    $("kpiSteps").textContent =
      s.latest_step != null
        ? s.total_steps != null
          ? `${fmtSteps(s.latest_step)} / ${fmtSteps(s.total_steps)}`
          : `${fmtSteps(s.latest_step)} steps`
        : "0 steps";
    $("kpiProgressFill").style.width = `${Math.min(100, Math.max(0, pct ?? 0))}%`;
    const stepParts = [];
    if (s.eta_seconds != null) stepParts.push(`ETA ${fmtDur(s.eta_seconds)}`);
    else if (s.status === "done") stepParts.push("completed");
    else if (s.updated_at) stepParts.push(`last ${fmtAgo(s.updated_at)}`);
    if (s.num_updates) stepParts.push(`${s.num_updates} upd`);
    $("kpiStepsSub").textContent = stepParts.join(" · ") || "waiting for updates…";

    // 2. Throughput
    $("kpiUpdate").textContent = s.latest_update != null ? `upd #${Math.round(s.latest_update)}` : "–";
    $("kpiSps").textContent =
      s.latest_sps != null ? `${Math.round(s.latest_sps).toLocaleString()} SPS` : "–";
    const tRoll = last.t_roll;
    const tUpd = last.t_upd;
    if (typeof tRoll === "number" && typeof tUpd === "number" && tRoll + tUpd > 0) {
      const rollPct = (100 * tRoll) / (tRoll + tUpd);
      const updPct = 100 - rollPct;
      $("kpiRollFill").style.width = `${rollPct.toFixed(1)}%`;
      $("kpiUpdFill").style.width = `${updPct.toFixed(1)}%`;
      $("kpiSpsSub").textContent =
        `roll ${tRoll.toFixed(2)}s (${Math.round(rollPct)}%) · upd ${tUpd.toFixed(2)}s (${Math.round(updPct)}%)`;
    } else {
      $("kpiRollFill").style.width = "0%";
      $("kpiUpdFill").style.width = "0%";
      $("kpiSpsSub").textContent = "roll – · upd –";
    }

    // 3. Win Rate (DEV-500)
    const evalSeeds = cfg.eval_seeds ? `n=${cfg.eval_seeds}` : "EMA";
    $("kpiEvalTag").textContent = evalSeeds;
    const bestEv = s.best_eval_win_rate;
    const lastEv = s.latest_eval_win_rate;
    const lastTr = s.latest_train_win_rate;
    $("kpiWinRate").textContent =
      bestEv != null ? `${fmtPct(bestEv, 1)} best` : lastTr != null ? `${fmtPct(lastTr, 1)} train` : "–";
    $("kpiWinSub").textContent = `eval ${fmtPct(lastEv, 1)} · train ${fmtPct(lastTr, 1)}`;
    if (cs) {
      $("kpiWinCompare").hidden = false;
      $("kpiWinCompare").textContent = `vs ${cs.name}: best ${fmtPct(cs.best_eval_win_rate, 1)} · train ${fmtPct(cs.latest_train_win_rate, 1)}`;
    } else {
      $("kpiWinCompare").hidden = true;
    }

    // 4. Mean Ante & Rounds
    $("kpiAnte").textContent =
      s.latest_train_mean_ante != null
        ? `Ante ${fmtNum(s.latest_train_mean_ante, 2)} · ${fmtNum(s.latest_train_mean_rounds, 2)} rnd`
        : "–";
    $("kpiAnteSub").textContent =
      s.latest_eval_mean_ante != null
        ? `eval Ante ${fmtNum(s.latest_eval_mean_ante, 2)} · ${fmtNum(s.latest_eval_mean_rounds, 2)} rnd`
        : "no eval checkpoint yet";
    if (cs) {
      $("kpiAnteCompare").hidden = false;
      $("kpiAnteCompare").textContent =
        `vs ${cs.name}: Ante ${fmtNum(cs.latest_train_mean_ante, 2)} · ${fmtNum(cs.latest_train_mean_rounds, 2)} rnd`;
    } else {
      $("kpiAnteCompare").hidden = true;
    }

    // 5. PPO Health
    const kl = last.approx_kl;
    const vf = last.v_loss;
    const entT = last.ent_tac;
    const entM = last.ent_mac;
    const eps = last.ep_count;
    const earlyStop = last.early_stop;
    const targetKl = typeof cfg.target_kl === "number" ? cfg.target_kl : 0.03;

    $("hKl").textContent = kl != null ? (kl < 0.001 ? kl.toExponential(1) : kl.toFixed(4)) : "–";
    $("hVf").textContent = vf != null ? vf.toFixed(3) : "–";
    $("hEnt").textContent = entT != null && entM != null ? `${entT.toFixed(2)} / ${entM.toFixed(2)}` : "–";
    $("hEps").textContent = eps != null ? String(Math.round(eps)) : "–";

    const pill = $("healthPill");
    if (!metrics.length) {
      pill.className = "health-pill neutral";
      pill.textContent = "–";
    } else if (earlyStop > 0 || (kl != null && kl > targetKl * 1.25)) {
      pill.className = "health-pill bad";
      pill.textContent = earlyStop > 0 ? "Early Stop" : "High KL";
    } else if (eps != null && eps < 20) {
      pill.className = "health-pill warn";
      pill.textContent = "Low Eps";
    } else if (entT != null && entT < 0.35) {
      pill.className = "health-pill warn";
      pill.textContent = "Low Ent";
    } else {
      pill.className = "health-pill good";
      pill.textContent = "Healthy";
    }
  }

  /* ---------- Charts Rendering ---------- */
  function renderAllCharts() {
    const detail = state.primaryData;
    if (!detail) return;
    const m = detail.metrics || [];
    const cm = state.compareData?.metrics || [];
    const cName = state.compareData?.name || "";
    const cfg = detail.config || {};
    const last = m[m.length - 1] || {};

    // Compare legend banner
    if (state.compareData) {
      $("compareLegend").hidden = false;
      $("primaryNameLbl").textContent = detail.name;
      $("compareNameLbl").textContent = cName;
    } else {
      $("compareLegend").hidden = true;
    }

    // 1. Progression: Mean Ante & Rounds
    $("valProgression").textContent =
      last.train_mean_ante != null
        ? `Ante ${last.train_mean_ante.toFixed(2)} · ${fmtNum(last.train_mean_rounds, 2)} rnd`
        : "–";
    const progSeries = [
      { id: "tr_ante", label: "Train Ante", color: "var(--series)", axis: "left", points: extractSeries(m, "train_mean_ante"), fmt: (v) => v.toFixed(2) },
      { id: "ev_ante", label: "Eval Ante", color: "var(--series-2)", axis: "left", markers: true, points: extractSeries(m, "eval_mean_ante"), fmt: (v) => v.toFixed(2) },
      { id: "tr_rnd", label: "Train Rounds", color: "var(--series-3)", axis: "right", points: extractSeries(m, "train_mean_rounds"), fmt: (v) => v.toFixed(2) },
      { id: "ev_rnd", label: "Eval Rounds", color: "var(--series-4)", axis: "right", markers: true, points: extractSeries(m, "eval_mean_rounds"), fmt: (v) => v.toFixed(2) },
    ];
    if (cm.length) {
      progSeries.push(
        { id: "cmp_tr_ante", label: `${cName} Ante`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "train_mean_ante"), fmt: (v) => v.toFixed(2) },
        { id: "cmp_ev_ante", label: `${cName} Eval Ante`, color: "var(--compare)", axis: "left", compare: true, markers: true, points: extractSeries(cm, "eval_mean_ante"), fmt: (v) => v.toFixed(2) },
      );
    }
    renderChart("svgProgression", {
      series: progSeries,
      refs: [{ value: 3.0, label: "Ante 3 plateau", axis: "left", color: "var(--ref)" }],
      left: { yMin: 0.8, padTop: 0.14 },
      right: { yMin: 0, padTop: 0.14, color: "var(--series-3)" },
      legendEl: $("legProgression"),
    });

    // 2. Win Rate (%)
    const latestEvalWr = detail.summary?.latest_eval_win_rate;
    $("valWinRate").textContent =
      latestEvalWr != null
        ? `Eval ${fmtPct(latestEvalWr, 1)}`
        : last.train_win_rate != null
          ? `Train ${fmtPct(last.train_win_rate, 1)}`
          : "–";
    const winSeries = [
      { id: "tr_win", label: "Train Win %", color: "var(--series)", axis: "left", points: extractSeries(m, "train_win_rate", 100), fmt: (v) => `${v.toFixed(1)}%` },
      { id: "ev_win", label: "EMA Eval Win %", color: "var(--good)", axis: "left", markers: true, points: extractSeries(m, "eval_win_rate", 100), fmt: (v) => `${v.toFixed(1)}%` },
    ];
    if (cm.length) {
      winSeries.push(
        { id: "cmp_tr_win", label: `${cName} Train %`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "train_win_rate", 100), fmt: (v) => `${v.toFixed(1)}%` },
        { id: "cmp_ev_win", label: `${cName} Eval %`, color: "var(--compare)", axis: "left", compare: true, markers: true, points: extractSeries(cm, "eval_win_rate", 100), fmt: (v) => `${v.toFixed(1)}%` },
      );
    }
    const winRefs = [
      { value: 48.5, label: "BalatroNET 48.5%", includeInScale: !state.winAutoZoom },
      { value: 72.5, label: "Balatro Lab 72.5%", includeInScale: !state.winAutoZoom },
      { value: 95.4, label: "SOTA 95.4%", includeInScale: !state.winAutoZoom },
    ];
    renderChart("svgWinRate", {
      series: winSeries,
      refs: winRefs,
      left: state.winAutoZoom
        ? { yMin: 0, padTop: 0.15, fmt: (v) => `${fmtAxis(v)}%` }
        : { yMin: 0, yMax: 100, fmt: (v) => `${Math.round(v)}%` },
      legendEl: $("legWinRate"),
    });

    // 3. PPO Losses & Stability
    $("valPpo").textContent =
      last.v_loss != null ? `VF ${last.v_loss.toFixed(2)} · KL ${last.approx_kl != null ? last.approx_kl.toFixed(4) : "–"}` : "–";
    const lossSeries = [
      { id: "v_loss", label: "v_loss", color: "var(--series)", axis: "left", points: extractSeries(m, "v_loss"), fmt: (v) => v.toFixed(3) },
      { id: "pg_loss", label: "pg_loss", color: "var(--series-2)", axis: "right", points: extractSeries(m, "pg_loss"), fmt: (v) => v.toFixed(4) },
    ];
    if (cm.length) {
      lossSeries.push({ id: "cmp_v_loss", label: `${cName} v_loss`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "v_loss"), fmt: (v) => v.toFixed(3) });
    }
    renderChart("svgPpoLoss", {
      series: lossSeries,
      left: { yMin: 0, padTop: 0.1 },
      right: { padTop: 0.15, padBottom: 0.15, color: "var(--series-2)" },
      legendEl: $("legPpoLoss"),
    });

    const targetKl = typeof cfg.target_kl === "number" && cfg.target_kl > 0 ? cfg.target_kl : null;
    const klSeries = [
      { id: "approx_kl", label: "approx_kl", color: "var(--series-3)", axis: "left", points: extractSeries(m, "approx_kl"), fmt: (v) => v.toFixed(5) },
      { id: "clip_frac", label: "clip_frac %", color: "var(--series-4)", axis: "right", points: extractSeries(m, "clip_frac", 100), fmt: (v) => `${v.toFixed(1)}%` },
    ];
    if (cm.length) {
      klSeries.push({ id: "cmp_kl", label: `${cName} kl`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "approx_kl"), fmt: (v) => v.toFixed(5) });
    }
    renderChart("svgPpoKl", {
      series: klSeries,
      refs: targetKl != null ? [{ value: targetKl, label: `target_kl ${targetKl}`, axis: "left", includeInScale: false }] : [],
      events: extractEventXs(m, "early_stop"),
      left: { yMin: 0, padTop: 0.15 },
      right: { yMin: 0, padTop: 0.15, color: "var(--series-4)", fmt: (v) => `${fmtAxis(v)}%` },
      legendEl: $("legPpoKl"),
    });

    // 4. Exploration & Throughput
    $("valExplore").textContent =
      last.ent_tac != null
        ? `Ent ${last.ent_tac.toFixed(2)}/${fmtNum(last.ent_mac, 2)} · ${Math.round(last.sps || 0).toLocaleString()} SPS`
        : "–";
    const expSeries = [
      { id: "ent_tac", label: "ent_tac", color: "var(--series)", axis: "left", points: extractSeries(m, "ent_tac"), fmt: (v) => v.toFixed(2) },
      { id: "ent_mac", label: "ent_mac", color: "var(--series-2)", axis: "left", points: extractSeries(m, "ent_mac"), fmt: (v) => v.toFixed(2) },
      { id: "ep_count", label: "ep_count", color: "var(--series-3)", axis: "right", area: true, points: extractSeries(m, "ep_count"), fmt: (v) => String(Math.round(v)) },
    ];
    if (cm.length) {
      expSeries.push({ id: "cmp_ent_tac", label: `${cName} ent_tac`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "ent_tac"), fmt: (v) => v.toFixed(2) });
    }
    renderChart("svgExplore", {
      series: expSeries,
      left: { yMin: 0, padTop: 0.1 },
      right: { yMin: 0, padTop: 0.12, color: "var(--series-3)" },
      legendEl: $("legExplore"),
    });

    const tpSeries = [
      { id: "sps", label: "SPS", color: "var(--series)", axis: "left", points: extractSeries(m, "sps"), fmt: (v) => `${Math.round(v).toLocaleString()}` },
      { id: "t_roll", label: "t_roll (s)", color: "var(--series-3)", axis: "right", points: extractSeries(m, "t_roll"), fmt: (v) => `${v.toFixed(2)}s` },
      { id: "t_upd", label: "t_upd (s)", color: "var(--series-4)", axis: "right", points: extractSeries(m, "t_upd"), fmt: (v) => `${v.toFixed(2)}s` },
    ];
    if (cm.length) {
      tpSeries.push({ id: "cmp_sps", label: `${cName} SPS`, color: "var(--compare)", axis: "left", compare: true, points: extractSeries(cm, "sps"), fmt: (v) => `${Math.round(v).toLocaleString()}` });
    }
    renderChart("svgThroughput", {
      series: tpSeries,
      left: { yMin: 0, padTop: 0.12 },
      right: { yMin: 0, padTop: 0.12, color: "var(--series-3)", fmt: (v) => `${fmtAxis(v)}s` },
      legendEl: $("legThroughput"),
    });
  }

  /* ---------- Details (Config + Recent Updates) ---------- */
  function renderDetails(detail, compareDetail) {
    const cfg = detail.config || {};
    const cCfg = compareDetail?.config || null;
    const metrics = detail.metrics || [];

    const hintParts = [];
    if (cfg.n_layers && cfg.d_model) hintParts.push(`${cfg.n_layers}L · d=${cfg.d_model}`);
    if (cfg.num_envs) hintParts.push(`${cfg.num_envs} envs`);
    if (cfg.reward_mode) hintParts.push(cfg.reward_mode);
    hintParts.push(`${metrics.length} updates`);
    $("detailsHint").textContent = hintParts.join(" · ");

    const grid = $("configGrid");
    grid.innerHTML = "";
    const keys = Object.keys(cfg).sort();
    let hasDiff = false;
    for (const k of keys) {
      const val = Array.isArray(cfg[k]) ? cfg[k].join(", ") : String(cfg[k] ?? "null");
      const cmpVal = cCfg ? (Array.isArray(cCfg[k]) ? cCfg[k].join(", ") : String(cCfg[k] ?? "null")) : null;
      const isDiff = cCfg != null && val !== cmpVal;
      if (isDiff) hasDiff = true;
      const row = document.createElement("div");
      if (isDiff) {
        row.className = "diff";
        row.title = `Compare (${compareDetail.name}): ${cmpVal}`;
      }
      row.innerHTML = `<dt>${escHtml(k)}</dt><dd>${escHtml(val)}</dd>`;
      grid.appendChild(row);
    }
    $("configDiffNote").hidden = !hasDiff;

    const tbody = $("metricsTbody");
    tbody.innerHTML = "";
    const recent = metrics.slice(-20).reverse();
    for (const r of recent) {
      const tr = document.createElement("tr");
      if (r.eval_win_rate != null) tr.className = "has-eval";
      tr.innerHTML =
        `<td>${r.update != null ? Math.round(r.update) : "–"}</td>` +
        `<td>${r.step != null ? Math.round(r.step).toLocaleString() : "–"}</td>` +
        `<td>${r.sps != null ? Math.round(r.sps).toLocaleString() : "–"}</td>` +
        `<td>${r.t_roll != null && r.t_upd != null ? `${r.t_roll.toFixed(2)}s / ${r.t_upd.toFixed(2)}s` : "–"}</td>` +
        `<td>${r.ep_count != null ? Math.round(r.ep_count) : "–"}</td>` +
        `<td>${fmtNum(r.train_mean_ante, 2)}</td>` +
        `<td>${fmtNum(r.train_mean_rounds, 2)}</td>` +
        `<td>${fmtPct(r.train_win_rate, 1)}</td>` +
        `<td>${r.eval_win_rate != null ? fmtPct(r.eval_win_rate, 1) : "–"}</td>` +
        `<td>${fmtNum(r.v_loss, 3)}</td>` +
        `<td>${r.pg_loss != null ? r.pg_loss.toFixed(4) : "–"}</td>` +
        `<td>${r.approx_kl != null ? r.approx_kl.toFixed(4) : "–"}</td>` +
        `<td>${r.clip_frac != null ? (r.clip_frac * 100).toFixed(1) + "%" : "–"}</td>` +
        `<td>${r.ent_tac != null ? `${r.ent_tac.toFixed(2)} / ${fmtNum(r.ent_mac, 2)}` : "–"}</td>`;
      tbody.appendChild(tr);
    }
  }

  /* ---------- Run Selectors & System Telemetry ---------- */
  function renderSelectors() {
    const runSel = $("runSelect");
    const cmpSel = $("compareSelect");

    const statusGlyph = { live: "●", idle: "◐", done: "○" };
    runSel.innerHTML = "";
    if (!state.runs.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No runs found";
      runSel.appendChild(opt);
    } else {
      for (const r of state.runs) {
        const opt = document.createElement("option");
        opt.value = r.name;
        const pctStr = r.progress_pct != null ? ` (${r.progress_pct.toFixed(0)}%)` : "";
        const stepStr = r.latest_step != null ? ` · ${fmtSteps(r.latest_step)}` : "";
        opt.textContent = `${statusGlyph[r.status] || "○"} ${r.name}${stepStr}${pctStr}`;
        runSel.appendChild(opt);
      }
      runSel.value = state.selectedRun;
    }

    cmpSel.innerHTML = '<option value="">None</option>';
    for (const r of state.runs) {
      if (r.name === state.selectedRun) continue;
      const opt = document.createElement("option");
      opt.value = r.name;
      opt.textContent = r.name;
      cmpSel.appendChild(opt);
    }
    if (state.compareRun === state.selectedRun) state.compareRun = "";
    cmpSel.value = state.compareRun;
  }

  function renderGpu(sys) {
    const pill = $("gpuPill");
    const gpu = sys?.gpu;
    if (!gpu) {
      pill.hidden = true;
      return;
    }
    const name = shortenGpuName(gpu.name);
    const util = gpu.utilization_pct != null ? `${Math.round(gpu.utilization_pct)}%` : "–";
    const mem =
      gpu.memory_used_mb != null && gpu.memory_total_mb != null
        ? `${(gpu.memory_used_mb / 1024).toFixed(1)}/${(gpu.memory_total_mb / 1024).toFixed(1)} GB`
        : "–";
    const temp = gpu.temperature_c != null ? `${Math.round(gpu.temperature_c)}°C` : "–";
    pill.textContent = `${name} · ${util} · ${mem} · ${temp}`;
    pill.className = "gpu-pill" + (gpu.temperature_c != null && gpu.temperature_c >= 82 ? " hot" : "");
    pill.hidden = false;
  }

  /* ---------- Data Fetching & Poll Loop ---------- */
  async function fetchJson(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function refreshAll() {
    if (state.inFlight) return;
    state.inFlight = true;
    try {
      const [runs, sys] = await Promise.all([
        fetchJson("/api/runs"),
        fetchJson("/api/system").catch(() => ({ gpu: null })),
      ]);

      state.runs = runs;
      renderGpu(sys);

      if (!runs.length) {
        state.selectedRun = "";
        state.primaryData = null;
        state.compareData = null;
        renderSelectors();
        $("emptyBanner").hidden = false;
        renderStatusBadge("idle");
        state.lastFetchAt = Date.now();
        return;
      }

      $("emptyBanner").hidden = true;
      if (!state.selectedRun || !runs.some((r) => r.name === state.selectedRun)) {
        const fromUrl = new URLSearchParams(location.search).get("run");
        if (fromUrl && runs.some((r) => r.name === fromUrl)) {
          state.selectedRun = fromUrl;
        } else {
          const liveRun = runs.find((r) => r.status === "live");
          state.selectedRun = (liveRun || runs[0]).name;
        }
      }
      if (state.compareRun && !runs.some((r) => r.name === state.compareRun)) {
        state.compareRun = "";
      }
      renderSelectors();

      const fetches = [fetchJson("/api/runs/" + encodeURIComponent(state.selectedRun))];
      if (state.compareRun) {
        fetches.push(fetchJson("/api/runs/" + encodeURIComponent(state.compareRun)).catch(() => null));
      }
      const [primary, compare] = await Promise.all(fetches);
      state.primaryData = primary;
      state.compareData = compare || null;
      state.lastFetchAt = Date.now();

      renderKpis(primary, state.compareData);
      renderAllCharts();
      renderDetails(primary, state.compareData);
    } catch {
      $("pollStatus").textContent = "disconnected — retrying…";
    } finally {
      state.inFlight = false;
    }
  }

  function schedulePoll() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.refreshMs > 0) {
      state.pollTimer = setInterval(refreshAll, state.refreshMs);
    }
  }

  function updatePollClock() {
    if (!state.lastFetchAt) return;
    const sec = Math.max(0, Math.round((Date.now() - state.lastFetchAt) / 1000));
    const suffix = state.refreshMs === 0 ? "paused" : `updated ${sec}s ago`;
    $("pollStatus").textContent = suffix;
  }

  /* ---------- Event Wiring ---------- */
  function wireControls() {
    $("runSelect").addEventListener("change", (e) => {
      state.selectedRun = e.target.value;
      const url = new URL(location.href);
      if (state.selectedRun) url.searchParams.set("run", state.selectedRun);
      else url.searchParams.delete("run");
      history.replaceState(null, "", url);
      refreshAll();
    });

    $("compareSelect").addEventListener("change", (e) => {
      state.compareRun = e.target.value;
      refreshAll();
    });

    $("refreshSelect").addEventListener("change", (e) => {
      state.refreshMs = Number(e.target.value);
      schedulePoll();
      updatePollClock();
    });

    $("refreshNowBtn").addEventListener("click", () => refreshAll());

    $("emaSlider").addEventListener("input", (e) => {
      state.emaAlpha = Number(e.target.value);
      $("emaValue").textContent = state.emaAlpha.toFixed(2);
      renderAllCharts();
    });

    document.querySelectorAll(".seg-btn[data-xaxis]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.xAxis = btn.dataset.xaxis;
        document.querySelectorAll(".seg-btn[data-xaxis]").forEach((b) =>
          b.classList.toggle("active", b === btn),
        );
        renderAllCharts();
      });
    });

    $("winZoomBtn").addEventListener("click", () => {
      state.winAutoZoom = !state.winAutoZoom;
      $("winZoomBtn").textContent = state.winAutoZoom ? "Auto" : "0–100%";
      $("winZoomBtn").classList.toggle("active", state.winAutoZoom);
      renderAllCharts();
    });

    let resizeRaf = 0;
    window.addEventListener("resize", () => {
      cancelAnimationFrame(resizeRaf);
      resizeRaf = requestAnimationFrame(() => {
        if (state.activeView === "metrics") renderAllCharts();
      });
    });

    document.querySelectorAll(".view-tab[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setActiveView(btn.dataset.view);
      });
    });
  }

  function setActiveView(view) {
    const next = view === "watch" ? "watch" : "metrics";
    state.activeView = next;
    document.querySelectorAll(".view-tab[data-view]").forEach((btn) => {
      const active = btn.dataset.view === next;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    const metricsView = $("metricsView");
    const watchView = $("watchView");
    const metricsControls = $("metricsControls");
    if (metricsView) metricsView.hidden = next !== "metrics";
    if (watchView) watchView.hidden = next !== "watch";
    if (metricsControls) metricsControls.hidden = next !== "metrics";

    const url = new URL(location.href);
    if (next === "watch") url.searchParams.set("tab", "watch");
    else url.searchParams.delete("tab");
    history.replaceState(null, "", url);

    if (next === "metrics") {
      requestAnimationFrame(renderAllCharts);
    }
    window.dispatchEvent(new CustomEvent("balatro:viewchange", { detail: { view: next } }));
  }

  /* ---------- Boot ---------- */
  initTheme();
  wireControls();
  const initialTab = new URLSearchParams(location.search).get("tab");
  if (initialTab === "watch") {
    setActiveView("watch");
  }
  refreshAll();
  schedulePoll();
  setInterval(updatePollClock, 1000);
})();
