(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const SPEED_PRESETS = {
    1: { intervalMs: 900, steps: 1 },
    3: { intervalMs: 320, steps: 1 },
    8: { intervalMs: 240, steps: 2 },
  };

  const PHASE_LABELS = {
    blind_select: "BLIND SELECT",
    selecting_hand: "PLAY HAND",
    target_select: "TARGET CARDS",
    round_eval: "CASH OUT",
    shop: "SHOP",
    pack_opening: "BOOSTER PACK",
    game_over: "GAME OVER",
  };

  const watch = {
    initialized: false,
    sessionId: null,
    checkpoint: "",
    greedy: true,
    speed: 1,
    playing: false,
    playTimer: null,
    busy: false,
    state: null,
    topActions: [],
    values: { v_tac: null, v_mac: null },
    lastAction: null,
    actionLog: [],
    hoverAction: null,
  };

  /* ---------- Helpers ---------- */
  function escHtml(s) {
    return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function fmtNum(n) {
    if (n == null || !Number.isFinite(Number(n))) return "0";
    const v = Number(n);
    if (Math.abs(v) >= 1e7) return v.toExponential(2);
    if (Math.abs(v - Math.round(v)) < 1e-6) return Math.round(v).toLocaleString();
    return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  }

  function fmtSteps(n) {
    if (n == null || !Number.isFinite(n)) return "";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
    return String(Math.round(n));
  }

  function fmtVal(v) {
    if (v == null || !Number.isFinite(v)) return "–";
    return v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3);
  }

  function suitClass(suit) {
    if (suit === "Hearts") return "suit-hearts";
    if (suit === "Diamonds") return "suit-diamonds";
    if (suit === "Clubs") return "suit-clubs";
    if (suit === "Spades") return "suit-spades";
    return "";
  }

  function rarityClass(rarity) {
    if (rarity === 1) return "rarity-common";
    if (rarity === 2) return "rarity-uncommon";
    if (rarity === 3) return "rarity-rare";
    if (rarity === 4) return "rarity-legendary";
    return "";
  }

  function setClass(cardSet) {
    const low = String(cardSet || "").toLowerCase();
    if (low === "tarot") return "set-tarot";
    if (low === "planet") return "set-planet";
    if (low === "spectral") return "set-spectral";
    if (low === "voucher") return "set-voucher";
    if (low === "booster") return "set-booster";
    if (low === "joker") return "set-joker";
    return "set-default";
  }

  function editionLabel(ed) {
    if (!ed) return "";
    const map = { foil: "FOIL", holo: "HOLO", polychrome: "POLY", negative: "NEG" };
    return map[ed] || ed.toUpperCase();
  }

  function showError(msg) {
    const el = $("watchErrorBanner");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.hidden = false;
      el.textContent = msg;
    }
  }

  function setStatus(text) {
    $("watchStatusText").textContent = text;
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  /* ---------- Card HTML Renderers ---------- */
  function renderPlayingCardHtml(card, { lifted = false, compact = false, showPrice = false } = {}) {
    const classes = ["pcard"];
    if (compact) classes.push("compact");
    if (lifted) classes.push("lifted");
    if (card.face_down) classes.push("face-down");
    if (card.debuff) classes.push("debuffed");
    if (card.forced) classes.push("forced");
    if (card.selected_target) classes.push("target-selected");
    if (card.is_stone) classes.push("enh-stone");
    else if (card.enhancement) classes.push(`enh-${card.enhancement.toLowerCase()}`);
    if (card.edition) classes.push(`ed-${card.edition}`);
    const sCls = suitClass(card.suit);
    if (sCls) classes.push(sCls);

    if (card.face_down) {
      return (
        `<div class="${classes.join(" ")}" data-card-idx="${card.index}" title="Face-down card">` +
        `<div class="pcard-back-pattern"></div>` +
        (card.forced ? `<span class="pcard-lock" title="Forced selection">★</span>` : "") +
        `</div>`
      );
    }

    const badges = [];
    if (card.edition) {
      badges.push(`<span class="cbadge ed-${escHtml(card.edition)}">${editionLabel(card.edition)}</span>`);
    }
    if (card.enhancement) {
      badges.push(`<span class="cbadge enh">${escHtml(card.enhancement)}</span>`);
    }
    const sealHtml = card.seal
      ? `<span class="seal-dot seal-${escHtml(card.seal.toLowerCase())}" title="${escHtml(card.seal)} Seal"></span>`
      : "";
    const priceHtml = showPrice && card.cost > 0 ? `<span class="price-tag mono">$${card.cost}</span>` : "";
    const debuffHtml = card.debuff ? `<span class="debuff-x" title="Debuffed">✕</span>` : "";
    const forcedHtml = card.forced ? `<span class="pcard-lock" title="Forced selection (Cerulean Bell)">★</span>` : "";

    const centerContent = card.is_stone
      ? `<div class="pcard-stone-glyph">◆</div><div class="pcard-stone-lbl">STONE</div>`
      : `<div class="pcard-corner top"><span class="pcard-rank">${escHtml(card.rank_short)}</span><span class="pcard-suit-sm">${escHtml(card.suit_symbol)}</span></div>` +
        `<div class="pcard-center-suit">${escHtml(card.suit_symbol)}</div>`;

    const titleParts = [card.is_stone ? "Stone Card" : `${card.rank || "?"} of ${card.suit || "?"}`];
    if (card.enhancement) titleParts.push(card.enhancement);
    if (card.edition) titleParts.push(editionLabel(card.edition));
    if (card.seal) titleParts.push(`${card.seal} Seal`);
    if (card.debuff) titleParts.push("Debuffed");

    return (
      `<div class="${classes.join(" ")}" data-card-idx="${card.index}" title="${escHtml(titleParts.join(" · "))}">` +
      priceHtml +
      sealHtml +
      forcedHtml +
      debuffHtml +
      centerContent +
      (badges.length ? `<div class="pcard-badges">${badges.join("")}</div>` : "") +
      `</div>`
    );
  }

  function renderEntityCardHtml(card, { mode = "joker", highlighted = false, showPrice = false } = {}) {
    if (card.playing) {
      return renderPlayingCardHtml(card.playing, { showPrice, compact: mode === "shop" });
    }
    const classes = ["ecard", `mode-${mode}`, setClass(card.set)];
    const rCls = rarityClass(card.rarity);
    if (rCls) classes.push(rCls);
    if (card.edition) classes.push(`ed-${card.edition}`);
    if (card.face_down) classes.push("face-down");
    if (card.debuff) classes.push("debuffed");
    if (highlighted) classes.push("lifted");

    const stickers = [];
    if (card.eternal) stickers.push(`<span class="sticker eternal" title="Eternal">∞</span>`);
    if (card.perishable) {
      const t = card.perish_tally != null ? card.perish_tally : "";
      stickers.push(`<span class="sticker perishable" title="Perishable (${t} rounds left)">⏳${escHtml(t)}</span>`);
    }
    if (card.rental) stickers.push(`<span class="sticker rental" title="Rental ($3/round)">$</span>`);
    if (card.pinned) stickers.push(`<span class="sticker pinned" title="Pinned">📌</span>`);

    const topMeta = [];
    if (card.edition) {
      topMeta.push(`<span class="cbadge ed-${escHtml(card.edition)}">${editionLabel(card.edition)}</span>`);
    }
    if (card.rarity_name && mode !== "consumable") {
      topMeta.push(`<span class="rarity-pill ${rCls}">${escHtml(card.rarity_name)}</span>`);
    } else if (card.set && card.set !== "Joker" && !card.face_down) {
      topMeta.push(`<span class="set-pill">${escHtml(card.set)}</span>`);
    }

    const priceHtml = showPrice
      ? `<span class="price-tag mono">$${card.cost}</span>`
      : mode === "joker" || mode === "consumable"
        ? `<span class="sell-tag mono" title="Sell value">$${card.sell_cost}</span>`
        : "";

    const summaryHtml = card.summary
      ? `<div class="ecard-summary mono">${escHtml(card.summary)}</div>`
      : "";

    const debuffHtml = card.debuff ? `<span class="debuff-x" title="Debuffed">✕</span>` : "";

    return (
      `<div class="${classes.join(" ")}" title="${escHtml(card.name)}${card.summary ? " · " + escHtml(card.summary) : ""}">` +
      priceHtml +
      debuffHtml +
      (stickers.length ? `<div class="sticker-row">${stickers.join("")}</div>` : "") +
      `<div class="ecard-name">${escHtml(card.name)}</div>` +
      summaryHtml +
      (topMeta.length ? `<div class="ecard-foot">${topMeta.join("")}</div>` : "") +
      `</div>`
    );
  }

  /* ---------- Main Renderers ---------- */
  function getHighlightedSets() {
    const refAction = watch.hoverAction || watch.topActions[0] || null;
    const handSet = new Set();
    const jokerSet = new Set();
    if (refAction) {
      for (const idx of refAction.hand_indices || []) handSet.add(idx);
      for (const idx of refAction.joker_indices || []) jokerSet.add(idx);
    }
    return { handSet, jokerSet, refAction };
  }

  function renderHud(st) {
    const blind = st.blind || {};
    const blindBox = $("hudBlindBox");
    blindBox.className = "hud-blind" + (blind.boss ? " boss" : blind.slot === "Big" ? " big" : " small");
    $("hudBlindSlot").textContent = `${String(blind.slot || "Small").toUpperCase()} BLIND`;
    $("hudBossTag").hidden = !blind.boss;
    $("hudBlindName").textContent = blind.name || "Small Blind";

    const debuffEl = $("hudBlindDebuff");
    if (blind.disabled) {
      debuffEl.hidden = false;
      debuffEl.textContent = "Boss ability disabled";
    } else if (blind.debuff_desc) {
      debuffEl.hidden = false;
      debuffEl.textContent = blind.debuff_desc;
    } else {
      debuffEl.hidden = true;
    }

    $("hudRunMeta").textContent = `${st.back_name} · ${st.stake_name} · ${st.seed}`;

    const target = Math.max(0, Number(st.target_chips || 0));
    const chips = Math.max(0, Number(st.chips || 0));
    const pct = target > 0 ? Math.min(100, (100 * chips) / target) : 0;
    $("hudTargetChips").textContent = fmtNum(target);
    $("hudCurrentChips").textContent = fmtNum(chips);
    $("hudScoreFill").style.width = `${pct.toFixed(1)}%`;
    $("hudScoreFill").classList.toggle("cleared", target > 0 && chips >= target);
    $("hudScorePct").textContent = `${pct.toFixed(0)}%`;

    const phasePill = $("hudPhaseBadge");
    phasePill.textContent = PHASE_LABELS[st.phase] || String(st.phase || "").toUpperCase();
    phasePill.className = `hud-phase-pill phase-${st.phase}`;

    const ls = st.last_score;
    if (ls) {
      $("hudLastHandType").textContent = ls.hand_type || "–";
      $("hudLastChips").textContent = fmtNum(ls.chips);
      $("hudLastMult").textContent = fmtNum(ls.mult);
      $("hudLastTotal").textContent = fmtNum(ls.total);
    } else {
      $("hudLastHandType").textContent = "–";
      $("hudLastChips").textContent = "0";
      $("hudLastMult").textContent = "0";
      $("hudLastTotal").textContent = "0";
    }

    $("hudHands").textContent = String(st.hands_left ?? 0);
    $("hudDiscards").textContent = String(st.discards_left ?? 0);
    $("hudDollars").textContent = `$${st.dollars ?? 0}`;
    $("hudAnte").textContent = `${st.ante ?? 1} / ${st.win_ante ?? 8}`;
    $("hudRound").textContent = String(st.round ?? 0);
    $("hudDeckCount").textContent = `${st.deck_remaining ?? 0} / ${st.deck_total ?? 52}`;
    $("hudStepCount").textContent = String(st.step_count ?? 0);

    const tagsWrap = $("hudTagsWrap");
    if (st.tags && st.tags.length) {
      tagsWrap.hidden = false;
      tagsWrap.innerHTML = st.tags.map((t) => `<span class="tag-chip">${escHtml(t)}</span>`).join("");
    } else {
      tagsWrap.hidden = true;
      tagsWrap.innerHTML = "";
    }
  }

  function renderTable(st) {
    const { handSet, jokerSet, refAction } = getHighlightedSets();

    // 1. Jokers
    const jokers = st.jokers || [];
    $("jokerCount").textContent = `${jokers.length} / ${st.joker_slots ?? 5}`;
    $("jokersTray").innerHTML = jokers.length
      ? jokers.map((j, i) => renderEntityCardHtml(j, { mode: "joker", highlighted: jokerSet.has(i) })).join("")
      : `<div class="tray-empty">No jokers yet</div>`;

    // 2. Consumables
    const cons = st.consumables || [];
    $("consCount").textContent = `${cons.length} / ${st.consumable_slots ?? 2}`;
    $("consTray").innerHTML = cons.length
      ? cons.map((c) => renderEntityCardHtml(c, { mode: "consumable" })).join("")
      : `<div class="tray-empty">Empty</div>`;

    // 3. Middle Phase-Adaptive Stage
    const stage = $("tableMiddleStage");
    if (st.done) {
      const wonCls = st.won ? "victory" : "defeat";
      const heading = st.won ? "VICTORY — ANTE 8 CLEARED!" : `RUN ENDED — ANTE ${st.ante}`;
      stage.innerHTML =
        `<div class="stage-banner ${wonCls}">` +
        `<div class="stage-banner-title">${escHtml(heading)}</div>` +
        `<div class="stage-banner-sub mono">Rounds cleared: ${st.round} · Final bankroll: $${st.dollars} · Steps: ${st.step_count} · Seed: ${escHtml(st.seed)}</div>` +
        `</div>`;
    } else if (st.phase === "blind_select") {
      const cards = (st.blind_select || []).map((b) => {
        const cls = ["blind-card", b.boss ? "boss" : b.slot.toLowerCase()];
        if (b.active) cls.push("active");
        if (b.state === "Defeated") cls.push("defeated");
        if (b.state === "Skipped") cls.push("skipped");
        const tagLine = b.tag_name
          ? `<div class="blind-tag-row">Skip Tag: <span class="tag-chip">${escHtml(b.tag_name)}</span></div>`
          : b.debuff_desc
            ? `<div class="blind-debuff-line">${escHtml(b.debuff_desc)}</div>`
            : `<div class="blind-debuff-line muted">Boss Blind</div>`;
        return (
          `<div class="${cls.join(" ")}">` +
          `<div class="blind-card-head"><span>${escHtml(b.slot)}</span><span class="blind-state">${escHtml(b.state)}</span></div>` +
          `<div class="blind-card-name">${escHtml(b.name)}</div>` +
          `<div class="blind-card-chips mono">${fmtNum(b.chips)} chips</div>` +
          `<div class="blind-card-reward mono">Reward: $${b.dollars}</div>` +
          tagLine +
          `</div>`
        );
      });
      stage.innerHTML =
        `<div class="stage-head"><span>Blind Select — Ante ${st.ante}</span><span class="mono">Choose or Skip</span></div>` +
        `<div class="blind-grid">${cards.join("")}</div>`;
    } else if (st.phase === "shop") {
      const shop = st.shop || { cards: [], vouchers: [], boosters: [] };
      const rerollLbl = st.free_rerolls > 0 ? `Reroll: FREE (${st.free_rerolls})` : `Reroll: $${st.reroll_cost}`;
      const cardsHtml = shop.cards.length
        ? shop.cards.map((c) => renderEntityCardHtml(c, { mode: "shop", showPrice: true })).join("")
        : `<div class="tray-empty">Sold out</div>`;
      const vouchHtml = shop.vouchers.length
        ? shop.vouchers.map((c) => renderEntityCardHtml(c, { mode: "shop", showPrice: true })).join("")
        : `<div class="tray-empty">None</div>`;
      const boostHtml = shop.boosters.length
        ? shop.boosters.map((c) => renderEntityCardHtml(c, { mode: "shop", showPrice: true })).join("")
        : `<div class="tray-empty">None</div>`;
      stage.innerHTML =
        `<div class="stage-head"><span>Shop</span><span class="shop-reroll-pill mono">${escHtml(rerollLbl)}</span></div>` +
        `<div class="shop-layout">` +
        `<div class="shop-group"><div class="shop-sub">Cards</div><div class="card-tray">${cardsHtml}</div></div>` +
        `<div class="shop-group"><div class="shop-sub">Voucher</div><div class="card-tray">${vouchHtml}</div></div>` +
        `<div class="shop-group"><div class="shop-sub">Booster Packs</div><div class="card-tray">${boostHtml}</div></div>` +
        `</div>`;
    } else if (st.phase === "pack_opening" && st.pack) {
      const packCards = st.pack.cards || [];
      const cardsHtml = packCards.length
        ? packCards.map((c) => renderEntityCardHtml(c, { mode: "pack" })).join("")
        : `<div class="tray-empty">Pack empty</div>`;
      stage.innerHTML =
        `<div class="stage-head"><span>${escHtml(st.pack.kind)} Pack</span><span class="shop-reroll-pill mono">Choose ${st.pack.choices_remaining}</span></div>` +
        `<div class="card-tray pack-tray">${cardsHtml}</div>`;
    } else if (st.phase === "target_select" && st.target_select) {
      const ts = st.target_select;
      const selCount = (ts.selected_indices || []).length;
      stage.innerHTML =
        `<div class="stage-banner target">` +
        `<div class="stage-banner-title">Target Card Selection</div>` +
        `<div class="stage-banner-sub mono">Select ${ts.min_cards}–${ts.max_cards} hand card(s) · Currently selected: ${selCount}</div>` +
        `</div>`;
    } else if (st.phase === "round_eval") {
      const played = st.last_played_cards || [];
      const playedHtml = played.length
        ? `<div class="played-cards-row">${played.map((c) => renderPlayingCardHtml(c, { compact: true })).join("")}</div>`
        : "";
      stage.innerHTML =
        `<div class="stage-banner cashout">` +
        `<div class="stage-banner-title">Blind Cleared! · Cash Out +$${st.pending_cashout}</div>` +
        (st.last_score
          ? `<div class="stage-banner-sub mono">Winning hand: ${escHtml(st.last_score.hand_type)} (${fmtNum(st.last_score.chips)} × ${fmtNum(st.last_score.mult)} = ${fmtNum(st.last_score.total)})</div>`
          : "") +
        playedHtml +
        `</div>`;
    } else {
      // selecting_hand
      const played = st.last_played_cards || [];
      if (played.length) {
        const ls = st.last_score;
        const scoreLine = ls
          ? `<span class="mono">${escHtml(ls.hand_type)}: ${fmtNum(ls.chips)} × ${fmtNum(ls.mult)} = <b>${fmtNum(ls.total)}</b></span>`
          : "";
        stage.innerHTML =
          `<div class="stage-head"><span>Last Played Hand</span>${scoreLine}</div>` +
          `<div class="played-cards-row">${played.map((c) => renderPlayingCardHtml(c, { compact: true })).join("")}</div>`;
      } else {
        stage.innerHTML =
          `<div class="stage-empty">Selecting hand vs <b>${escHtml(st.blind?.name || "Blind")}</b> · Target <b class="mono">${fmtNum(st.target_chips)}</b> chips</div>`;
      }
    }

    // 4. Hand of Playing Cards
    const hand = st.hand || [];
    $("handCount").textContent = `${hand.length} / ${st.hand_size ?? 8}`;
    const hintEl = $("handHint");
    if (refAction && (refAction.hand_indices || []).length) {
      hintEl.textContent = watch.hoverAction ? `Previewing: ${refAction.label}` : `AI top move lifted`;
    } else {
      hintEl.textContent = "";
    }
    $("handTray").innerHTML = hand.length
      ? hand
          .map((c, i) =>
            renderPlayingCardHtml(c, {
              lifted: handSet.has(i) || c.selected_target,
            }),
          )
          .join("")
      : `<div class="tray-empty">No cards in hand</div>`;
  }

  function renderBrain() {
    $("brainModelTag").textContent = watch.checkpoint || "random";
    $("brainVTac").textContent = fmtVal(watch.values?.v_tac);
    $("brainVMac").textContent = fmtVal(watch.values?.v_mac);

    const lastEl = $("brainLastAction");
    if (watch.lastAction) {
      const a = watch.lastAction;
      const extras = [];
      if (a.score_earned != null && a.score_earned > 0) extras.push(`+${fmtNum(a.score_earned)} chips`);
      if (a.prob != null) extras.push(`${(a.prob * 100).toFixed(1)}%`);
      lastEl.className = `last-action-pill kind-${escHtml(a.kind || "meta")}`;
      lastEl.innerHTML =
        `<div class="la-main">${escHtml(a.label)}</div>` +
        (extras.length ? `<div class="la-meta mono">Step #${a.step} · ${escHtml(extras.join(" · "))}</div>` : "");
    } else {
      lastEl.className = "last-action-pill empty";
      lastEl.textContent = watch.sessionId ? "Run started — awaiting first step" : "No move yet";
    }

    const topEl = $("brainTopActions");
    if (!watch.topActions.length) {
      topEl.innerHTML = `<div class="tray-empty dark-muted">${watch.state?.done ? "Episode complete" : "No legal actions"}</div>`;
    } else {
      topEl.innerHTML = watch.topActions
        .map((a, idx) => {
          const pct = Math.max(0, Math.min(100, (a.prob || 0) * 100));
          return (
            `<div class="top-action-row${idx === 0 ? " rank-1" : ""}" data-top-idx="${idx}">` +
            `<div class="ta-bar" style="width:${pct.toFixed(1)}%"></div>` +
            `<div class="ta-content">` +
            `<span class="ta-rank mono">#${idx + 1}</span>` +
            `<span class="ta-label">${escHtml(a.label)}</span>` +
            `<span class="ta-prob mono">${pct.toFixed(1)}%</span>` +
            `</div>` +
            `</div>`
          );
        })
        .join("");

      topEl.querySelectorAll(".top-action-row").forEach((row) => {
        row.addEventListener("mouseenter", () => {
          const idx = Number(row.dataset.topIdx);
          watch.hoverAction = watch.topActions[idx] || null;
          if (watch.state) renderTable(watch.state);
        });
        row.addEventListener("mouseleave", () => {
          if (watch.hoverAction) {
            watch.hoverAction = null;
            if (watch.state) renderTable(watch.state);
          }
        });
      });
    }

    $("brainLogCount").textContent = `${watch.actionLog.length} moves`;
    const logEl = $("brainActionLog");
    logEl.innerHTML = watch.actionLog
      .map((item) => {
        const sc = item.score_earned != null && item.score_earned > 0 ? ` <span class="log-score">+${fmtNum(item.score_earned)}</span>` : "";
        return (
          `<li class="log-row kind-${escHtml(item.kind || "meta")}">` +
          `<span class="log-step">#${item.step}</span>` +
          `<span class="log-text">${escHtml(item.label)}${sc}</span>` +
          `</li>`
        );
      })
      .join("");
  }

  function renderAll() {
    if (watch.state) {
      renderHud(watch.state);
      renderTable(watch.state);
    }
    renderBrain();
    updateButtons();
  }

  function updateButtons() {
    const hasSession = Boolean(watch.sessionId);
    const done = Boolean(watch.state?.done);
    $("watchStepBtn").disabled = !hasSession || done || watch.busy;
    $("watchPlayBtn").disabled = !hasSession || done;
    $("watchPlayBtn").textContent = watch.playing ? "⏸ Pause" : "▶ Play";
    $("watchPlayBtn").classList.toggle("playing", watch.playing);
  }

  /* ---------- Playback & API Lifecycle ---------- */
  function stopPlaying() {
    watch.playing = false;
    if (watch.playTimer) {
      clearTimeout(watch.playTimer);
      watch.playTimer = null;
    }
    updateButtons();
  }

  function scheduleNextTick() {
    if (!watch.playing) return;
    const preset = SPEED_PRESETS[watch.speed] || SPEED_PRESETS[1];
    watch.playTimer = setTimeout(async () => {
      if (!watch.playing) return;
      await stepSession(preset.steps);
      if (watch.playing && watch.state && !watch.state.done) {
        scheduleNextTick();
      } else {
        stopPlaying();
      }
    }, preset.intervalMs);
  }

  async function loadOptionsAndCheckpoints() {
    try {
      const [ckpts, opts] = await Promise.all([
        apiGet("/api/checkpoints"),
        apiGet("/api/watch/options"),
      ]);

      const ckptSel = $("watchCkptSelect");
      const prevCkpt = ckptSel.value;
      ckptSel.innerHTML = "";
      for (const c of ckpts) {
        const opt = document.createElement("option");
        opt.value = c.id;
        const stepPart = c.step != null ? ` · ${fmtSteps(c.step)}` : "";
        const wrPart = c.best_win_rate != null ? ` · ${(c.best_win_rate * 100).toFixed(0)}% win` : "";
        opt.textContent = `${c.id}${stepPart}${wrPart}`;
        ckptSel.appendChild(opt);
      }
      const randOpt = document.createElement("option");
      randOpt.value = "";
      randOpt.textContent = "Random baseline";
      ckptSel.appendChild(randOpt);

      if (prevCkpt && ckpts.some((c) => c.id === prevCkpt)) {
        ckptSel.value = prevCkpt;
      } else if (ckpts.length) {
        ckptSel.value = ckpts[0].id;
      } else {
        ckptSel.value = "";
      }

      const deckSel = $("watchDeckSelect");
      if (deckSel.options.length <= 1 && Array.isArray(opts.decks)) {
        deckSel.innerHTML = "";
        for (const d of opts.decks) {
          const opt = document.createElement("option");
          opt.value = d.key;
          opt.textContent = d.name;
          deckSel.appendChild(opt);
        }
      }

      const stakeSel = $("watchStakeSelect");
      if (stakeSel.options.length <= 1 && Array.isArray(opts.stakes)) {
        stakeSel.innerHTML = "";
        for (const s of opts.stakes) {
          const opt = document.createElement("option");
          opt.value = String(s.stake);
          opt.textContent = `${s.stake} · ${s.name.replace(/\s+Stake$/, "")}`;
          stakeSel.appendChild(opt);
        }
      }

      const devSel = $("watchDevSeedSelect");
      if (devSel.options.length <= 1 && Array.isArray(opts.dev_seeds)) {
        devSel.innerHTML = '<option value="">DEV-500…</option>';
        opts.dev_seeds.forEach((seed, idx) => {
          const opt = document.createElement("option");
          opt.value = seed;
          opt.textContent = `#${idx + 1} · ${seed}`;
          devSel.appendChild(opt);
        });
      }
    } catch (err) {
      showError(`Failed to load checkpoints: ${err.message}`);
    }
  }

  async function startNewRun() {
    stopPlaying();
    if (watch.busy) return;
    watch.busy = true;
    showError("");
    setStatus("starting…");
    updateButtons();

    const ckptVal = $("watchCkptSelect").value || null;
    const deckVal = $("watchDeckSelect").value || "b_red";
    const stakeVal = Number($("watchStakeSelect").value || 1);
    const seedVal = $("watchSeedInput").value.trim() || null;

    try {
      const data = await apiPost("/api/watch/start", {
        checkpoint: ckptVal,
        back: deckVal,
        stake: stakeVal,
        seed: seedVal,
        greedy: watch.greedy,
      });
      watch.sessionId = data.session_id;
      watch.checkpoint = data.checkpoint || "";
      watch.state = data.state;
      watch.topActions = data.top_actions || [];
      watch.values = data.values || { v_tac: null, v_mac: null };
      watch.lastAction = null;
      watch.actionLog = [];
      watch.hoverAction = null;
      setStatus(`seed ${data.state?.seed || ""}`);
      renderAll();
    } catch (err) {
      showError(`Could not start run: ${err.message}`);
      setStatus("error");
    } finally {
      watch.busy = false;
      updateButtons();
    }
  }

  async function stepSession(steps = 1) {
    if (!watch.sessionId || watch.busy || watch.state?.done) return;
    watch.busy = true;
    showError("");
    updateButtons();

    try {
      const data = await apiPost("/api/watch/step", {
        session_id: watch.sessionId,
        steps,
      });
      watch.state = data.state;
      watch.topActions = data.top_actions || [];
      watch.values = data.values || { v_tac: null, v_mac: null };
      watch.hoverAction = null;
      if (data.last_action) {
        watch.lastAction = data.last_action;
      }
      if (Array.isArray(data.history) && data.history.length) {
        for (const h of data.history) {
          watch.actionLog.unshift(h);
        }
        if (watch.actionLog.length > 60) {
          watch.actionLog.length = 60;
        }
      }
      setStatus(data.done ? (data.won ? "VICTORY!" : "game over") : `step ${data.state?.step_count ?? 0}`);
      renderAll();
    } catch (err) {
      stopPlaying();
      showError(`Step error: ${err.message}`);
      setStatus("error");
    } finally {
      watch.busy = false;
      updateButtons();
    }
  }

  async function activateWatchTab() {
    await loadOptionsAndCheckpoints();
    if (!watch.initialized) {
      watch.initialized = true;
      await startNewRun();
    }
  }

  /* ---------- Event Wiring ---------- */
  function wireWatchControls() {
    $("watchNewRunBtn").addEventListener("click", () => startNewRun());
    $("watchStepBtn").addEventListener("click", () => {
      stopPlaying();
      stepSession(1);
    });
    $("watchPlayBtn").addEventListener("click", () => {
      if (watch.playing) {
        stopPlaying();
      } else if (watch.sessionId && !watch.state?.done) {
        watch.playing = true;
        updateButtons();
        scheduleNextTick();
      }
    });

    $("watchDevSeedSelect").addEventListener("change", (e) => {
      if (e.target.value) {
        $("watchSeedInput").value = e.target.value;
      }
    });

    document.querySelectorAll(".seg-btn[data-watch-greedy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        watch.greedy = btn.dataset.watchGreedy === "1";
        document.querySelectorAll(".seg-btn[data-watch-greedy]").forEach((b) =>
          b.classList.toggle("active", b === btn),
        );
      });
    });

    document.querySelectorAll(".seg-btn[data-watch-speed]").forEach((btn) => {
      btn.addEventListener("click", () => {
        watch.speed = Number(btn.dataset.watchSpeed) || 1;
        document.querySelectorAll(".seg-btn[data-watch-speed]").forEach((b) =>
          b.classList.toggle("active", b === btn),
        );
      });
    });

    window.addEventListener("balatro:viewchange", (ev) => {
      if (ev.detail?.view === "watch") {
        activateWatchTab();
      } else {
        stopPlaying();
      }
    });

    window.addEventListener("keydown", (ev) => {
      const watchView = $("watchView");
      if (!watchView || watchView.hidden) return;
      const tag = ev.target?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.code === "Space") {
        ev.preventDefault();
        $("watchPlayBtn").click();
      } else if (ev.key === "s" || ev.key === "S" || ev.key === "ArrowRight") {
        ev.preventDefault();
        $("watchStepBtn").click();
      } else if (ev.key === "n" || ev.key === "N") {
        ev.preventDefault();
        $("watchNewRunBtn").click();
      }
    });
  }

  wireWatchControls();
  if ($("watchView") && !$("watchView").hidden) {
    activateWatchTab();
  }
})();
