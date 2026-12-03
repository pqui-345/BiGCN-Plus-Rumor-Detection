(function () {
  "use strict";

  const STATE = {
    meta: null,
    dataset: null,
    tid: null,
    topology: "deep_viral",
    eventData: null,
    earlyData: null,
    verifyData: null,
    playTimer: null,
  };

  const CLS_COLORS = ["#176b45", "#b8291e", "#1b4d89", "#a85d0a"];
  const CLS_NAMES = ["NR", "FR", "TR", "UR"];
  const CLS_FULL_VI = {
    NR: "NR · Tin thật",
    FR: "FR · Tin giả",
    TR: "TR · Đã xác thực",
    UR: "UR · Chưa kiểm chứng",
  };
  const DEADLINE_SHORT = ["0p", "10p", "30p", "1g", "2g", "4g", "12g", "Full"];

  const PRESETS = {
    rumor: {
      text: "cops bought burger king for dylann roof following his arrest URL URL",
      topology: "deep_viral",
    },
    news: {
      text: "NASA Curiosity rover sends back new panoramic photo of Mount Sharp on Mars URL",
      topology: "flat_star",
    },
    graph_flip_ur: {
      text: "Reports claim Russian President Vladimir Putin has been missing for ten days amid health rumors URL",
      topology: "slow_sparse",
    },
    topology_flip: {
      text: "icymi: somehow lebron came out in shorts that didn't match the rest of his team ... so he had to change mid-quarter. URL",
      topology: "flat_star",
    },
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  async function apiGet(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  // Interactive Tree Canvas Renderer (Blueprint Aesthetic, Pan + Zoom + Hover Tooltip)
  class TreeCanvas {
    constructor(canvasId, tooltipId) {
      this.canvas = document.getElementById(canvasId);
      this.tooltip = document.getElementById(tooltipId);
      this.ctx = this.canvas.getContext("2d");
      this.tree = null;
      this.layoutNodes = [];
      this.posMap = new Map();
      this.maxDepth = 0;
      this.scale = 1.0;
      this.tx = 0;
      this.ty = 0;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this._bindEvents();
    }

    _bindEvents() {
      this.canvas.addEventListener("mousedown", (e) => {
        this.dragging = true;
        this.lastX = e.offsetX;
        this.lastY = e.offsetY;
      });
      window.addEventListener("mouseup", () => {
        this.dragging = false;
      });
      this.canvas.addEventListener("mousemove", (e) => {
        if (this.dragging) {
          this.tx += e.offsetX - this.lastX;
          this.ty += e.offsetY - this.lastY;
          this.lastX = e.offsetX;
          this.lastY = e.offsetY;
          this.draw();
          return;
        }
        this._handleHover(e.offsetX, e.offsetY);
      });
      this.canvas.addEventListener("mouseleave", () => {
        this.tooltip.style.display = "none";
      });
      this.canvas.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.12 : 0.89;
          const newScale = Math.min(4.0, Math.max(0.45, this.scale * factor));
          const ratio = newScale / this.scale;
          this.tx = e.offsetX - (e.offsetX - this.tx) * ratio;
          this.ty = e.offsetY - (e.offsetY - this.ty) * ratio;
          this.scale = newScale;
          this.draw();
        },
        { passive: false }
      );
    }

    resetView() {
      this.scale = 1.0;
      this.tx = 0;
      this.ty = 0;
      this.draw();
    }

    setTree(treeViz) {
      this.tree = treeViz;
      this.scale = 1.0;
      this.tx = 0;
      this.ty = 0;
      this._computeLayout();
      this.draw();
    }

    _computeLayout() {
      if (!this.tree || !this.tree.nodes.length) {
        this.layoutNodes = [];
        this.posMap = new Map();
        this.maxDepth = 0;
        return;
      }
      const w = this.canvas.width;
      const h = this.canvas.height;
      const nodes = this.tree.nodes;
      const edges = this.tree.edges;

      let maxD = 0;
      nodes.forEach((nd) => {
        maxD = Math.max(maxD, nd.depth);
      });

      const cx = w / 2;
      const cy = h / 2;
      const maxR = Math.min(w, h) * 0.42;
      const posMap = new Map();

      if (maxD === 0) {
        posMap.set(0, { x: cx, y: cy, nd: nodes[0] });
      } else {
        const childMap = new Map();
        edges.forEach((e) => {
          if (!childMap.has(e.from)) childMap.set(e.from, []);
          childMap.get(e.from).push(e.to);
        });
        const nodeMap = new Map(nodes.map((n) => [n.id, n]));

        const placeSub = (uid, a0, a1) => {
          const nd = nodeMap.get(uid);
          if (!nd) return;
          const mid = (a0 + a1) / 2;
          const r = nd.depth === 0 ? 0 : (nd.depth / Math.max(maxD, 1)) * maxR;
          posMap.set(uid, {
            x: cx + r * Math.cos(mid),
            y: cy + r * Math.sin(mid),
            nd,
          });
          const ch = childMap.get(uid) || [];
          if (!ch.length) return;
          const span = (a1 - a0) / ch.length;
          ch.forEach((cid, i) => {
            placeSub(cid, a0 + i * span, a0 + (i + 1) * span);
          });
        };
        placeSub(0, 0, Math.PI * 2);

        nodes.forEach((nd, i) => {
          if (!posMap.has(nd.id)) {
            const ang = (i / nodes.length) * Math.PI * 2;
            const r = (nd.depth / Math.max(maxD, 1)) * maxR;
            posMap.set(nd.id, { x: cx + r * Math.cos(ang), y: cy + r * Math.sin(ang), nd });
          }
        });
      }

      this.layoutNodes = Array.from(posMap.values());
      this.posMap = posMap;
      this.maxDepth = maxD;
    }

    _nodeColor(nd) {
      if (nd.is_root) return "#d97706";
      if (nd.delay <= 15) return "#176b45";
      if (nd.delay <= 120) return "#1b4d89";
      return "#b8291e";
    }

    draw() {
      const ctx = this.ctx;
      const w = this.canvas.width;
      const h = this.canvas.height;
      ctx.clearRect(0, 0, w, h);

      if (!this.tree || !this.layoutNodes.length) return;

      ctx.save();
      ctx.translate(this.tx, this.ty);
      ctx.scale(this.scale, this.scale);

      if (this.maxDepth > 0) {
        const cx = w / 2;
        const cy = h / 2;
        const maxR = Math.min(w, h) * 0.42;
        ctx.strokeStyle = "rgba(23, 21, 18, 0.08)";
        ctx.lineWidth = 0.8 / this.scale;
        ctx.setLineDash([4, 4]);
        for (let d = 1; d <= Math.min(this.maxDepth, 5); d++) {
          ctx.beginPath();
          ctx.arc(cx, cy, (d / Math.max(this.maxDepth, 1)) * maxR, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }

      ctx.strokeStyle = "rgba(52, 48, 41, 0.34)";
      ctx.lineWidth = Math.max(0.75, 1.15 / this.scale);
      this.tree.edges.forEach((e) => {
        const p1 = this.posMap.get(e.from);
        const p2 = this.posMap.get(e.to);
        if (!p1 || !p2) return;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      });

      this.layoutNodes.forEach(({ x, y, nd }) => {
        const radius = nd.is_root ? 10.5 : 4.0 + nd.centrality * 4.8;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = this._nodeColor(nd);
        ctx.fill();
        ctx.lineWidth = nd.is_root ? 2.4 : 1.0;
        ctx.strokeStyle = nd.is_root ? "#171512" : "#fdfbf7";
        ctx.stroke();
      });
      ctx.restore();

      if (this.tree.truncated_for_viz) {
        ctx.fillStyle = "rgba(23, 21, 18, 0.78)";
        ctx.font = "11px JetBrains Mono, monospace";
        ctx.fillText(`Hiển thị ${this.tree.n_shown}/${this.tree.n_full} nút đầu theo BFS`, 10, h - 10);
      }
    }

    _handleHover(mx, my) {
      const worldX = (mx - this.tx) / this.scale;
      const worldY = (my - this.ty) / this.scale;
      let hit = null;
      let minDist = 14 / this.scale;
      for (const item of this.layoutNodes) {
        const dx = item.x - worldX;
        const dy = item.y - worldY;
        const dist = Math.hypot(dx, dy);
        if (dist < minDist) {
          minDist = dist;
          hit = item;
        }
      }
      if (!hit) {
        this.tooltip.style.display = "none";
        return;
      }
      const nd = hit.nd;
      this.tooltip.innerHTML = `
        <strong>${nd.is_root ? "Nút Gốc (Source)" : "Phản hồi #" + nd.id}</strong><br/>
        Tầng: ${nd.depth} &bull; Trễ: ${nd.delay} phút<br/>
        PageRank: ${nd.centrality} &bull; Nhánh con: ${nd.children_count}
      `;
      this.tooltip.style.left = `${Math.min(this.canvas.clientWidth - 190, mx + 12)}px`;
      this.tooltip.style.top = `${Math.max(8, my - 12)}px`;
      this.tooltip.style.display = "block";
    }
  }

  let canvasVerify, canvasCases;

  function setActiveTopology(mode) {
    STATE.topology = mode;
    document.querySelectorAll("[data-topology]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.topology === mode);
    });
  }

  function renderProbBar(probs) {
    const segs = probs
      .map(
        (p, idx) =>
          `<div class="seg-${idx}" style="width:${(p * 100).toFixed(1)}%" title="${CLS_NAMES[idx]}: ${(p * 100).toFixed(1)}%"></div>`
      )
      .join("");
    return `<div class="mini-probs"><div class="mini-bar">${segs}</div><span>${(Math.max(...probs) * 100).toFixed(1)}%</span></div>`;
  }

  function renderShowdownTable(tableId, modelsObj) {
    const tbody = document.querySelector(`#${tableId} tbody`);
    const order = ["BiGCN-Plus-Clean", "RAGCL", "BiGCN-Base", "MLP-BoW", "TF-IDF-Ridge"];
    tbody.innerHTML = order
      .filter((m) => modelsObj[m])
      .map((m) => {
        const r = modelsObj[m];
        const conf = Math.max(...r.probs) * 100;
        const isPlus = m === "BiGCN-Plus-Clean";
        return `
          <tr class="${isPlus ? "row-highlight" : ""}">
            <td><code>${escapeHtml(m)}</code></td>
            <td><span class="lbl-chip lbl-${r.label}">${r.label}</span></td>
            <td class="right mono-val">${conf.toFixed(1).replace(".", ",")}%</td>
            <td>${renderProbBar(r.probs)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderXaiCouncil(xai, stripId, barsId) {
    const fw = xai.fusion_weights;
    document.getElementById(stripId).innerHTML = [
      { title: "Nhánh 1 · BiGCN", w: fw[0] },
      { title: "Nhánh 2 · Dual-SAGE", w: fw[1] },
      { title: "Nhánh 3 · Auto-LOO", w: fw[2] },
    ]
      .map(
        (b) => `
        <div class="fusion-box">
          <div class="f-title">${b.title}</div>
          <div class="f-val">w = ${(b.w * 100).toFixed(1).replace(".", ",")}%</div>
        </div>`
      )
      .join("");

    const branches = [
      { name: "Nhánh 1 (BiGCN)", p: xai.branch1_probs },
      { name: "Nhánh 2 (Dual-SAGE)", p: xai.branch2_probs },
      { name: "Nhánh 3 (TF-IDF+Graph)", p: xai.branch3_probs },
    ];
    document.getElementById(barsId).innerHTML = branches
      .map((b) => {
        const bestIdx = b.p.indexOf(Math.max(...b.p));
        const pct = (b.p[bestIdx] * 100).toFixed(1);
        return `
          <div class="b-row">
            <span>${b.name}</span>
            <div class="b-track"><div class="b-fill" style="width:${pct}%;background:${CLS_COLORS[bestIdx]}"></div></div>
            <span class="lbl-chip lbl-${CLS_NAMES[bestIdx]}">${CLS_NAMES[bestIdx]} ${pct}%</span>
          </div>`;
      })
      .join("");
  }

  function renderHighlightedClaim(text, tokenHighlights, verdictCode) {
    const raw = String(text || "");
    if (!tokenHighlights || !tokenHighlights.length) {
      return escapeHtml(raw);
    }

    const sorted = [...tokenHighlights].sort((a, b) => {
      const lenDiff = b.token.length - a.token.length;
      return lenDiff !== 0 ? lenDiff : Math.abs(b.score) - Math.abs(a.score);
    });

    const ranges = [];
    const overlaps = (s, e) => ranges.some((r) => !(e <= r.start || s >= r.end));

    for (const item of sorted) {
      const tok = item.token.trim();
      if (!tok) continue;
      const pattern = tok.includes(" ")
        ? new RegExp(`(?<!\\w)${escapeRegex(tok).replace(/\\ /g, "\\s+")}(?!\\w)`, "gi")
        : new RegExp(`(?<!\\w)${escapeRegex(tok)}(?!\\w)`, "gi");
      let m;
      while ((m = pattern.exec(raw)) !== null) {
        const s = m.index;
        const e = s + m[0].length;
        if (!overlaps(s, e)) {
          ranges.push({ start: s, end: e, item });
        }
      }
    }

    if (!ranges.length) {
      return escapeHtml(raw);
    }

    ranges.sort((a, b) => a.start - b.start);
    let html = "";
    let cursor = 0;
    for (const r of ranges) {
      if (r.start > cursor) {
        html += escapeHtml(raw.slice(cursor, r.start));
      }
      const chunk = escapeHtml(raw.slice(r.start, r.end));
      const sign = r.item.score >= 0 ? "+" : "";
      const tip =
        r.item.polarity === "support"
          ? `Ủng hộ ${verdictCode}: ${sign}${r.item.score.toFixed(4)}`
          : `Phản bác ${verdictCode}: ${sign}${r.item.score.toFixed(4)}`;
      const cls = r.item.polarity === "support" ? `tok-support tok-support-${verdictCode}` : "tok-oppose";
      html += `<span class="${cls}" title="${escapeHtml(tip)}">${chunk}</span>`;
      cursor = r.end;
    }
    if (cursor < raw.length) {
      html += escapeHtml(raw.slice(cursor));
    }
    return html;
  }

  function renderVerifyDossier(res) {
    const proof = res.proof;
    const plus = res.models["BiGCN-Plus-Clean"];
    const vCode = proof.verdict_code;

    // 1. Verdict Stamp & Score
    const stampEl = document.getElementById("verdict-stamp");
    stampEl.className = `verdict-stamp stamp-${vCode}`;
    void stampEl.offsetWidth;
    stampEl.classList.add("stamp-animate");
    stampEl.textContent = proof.verdict_stamp;

    document.getElementById("verdict-title").textContent = proof.verdict_vi;
    document.getElementById("verdict-conf").textContent = `${(proof.confidence * 100).toFixed(1).replace(".", ",")}%`;

    // 2. 4-Class Spectrum Bar
    document.getElementById("verdict-spectrum").innerHTML = plus.probs
      .map((p, idx) => `<div class="seg-${idx}" style="width:${(p * 100).toFixed(1)}%"></div>`)
      .join("");
    document.getElementById("verdict-spectrum-legend").innerHTML = plus.probs
      .map(
        (p, idx) =>
          `<span class="spec-item"><i class="spec-swatch" style="background:${CLS_COLORS[idx]}"></i>${CLS_FULL_VI[CLS_NAMES[idx]]}: <strong>${(p * 100).toFixed(1).replace(".", ",")}%</strong></span>`
      )
      .join("");

    // 3. Highlighted Claim
    document.getElementById("highlighted-claim").innerHTML = renderHighlightedClaim(
      res.text,
      proof.token_highlights,
      vCode
    );

    // 4. Text-only vs Graph Delta Strip
    const textPct = (proof.text_only_conf * 100).toFixed(1).replace(".", ",");
    const graphPct = (proof.confidence * 100).toFixed(1).replace(".", ",");
    if (proof.text_only_label !== vCode) {
      document.getElementById("verdict-delta").innerHTML =
        `<strong>Tác động của Đồ thị:</strong> Nếu chỉ đọc chữ (<code>TF-IDF-Ridge</code>), mô hình đoán <span class="lbl-chip lbl-${proof.text_only_label}">${proof.text_only_label}</span> (${textPct}%) &rarr; thêm cấu trúc lan truyền đã <strong>đảo chiều</strong> sang <span class="lbl-chip lbl-${vCode}">${vCode}</span> (${graphPct}%).`;
    } else {
      document.getElementById("verdict-delta").innerHTML =
        `<strong>Tác động của Đồ thị:</strong> Chỉ đọc chữ đoán <span class="lbl-chip lbl-${proof.text_only_label}">${proof.text_only_label}</span> (${textPct}%) &rarr; cấu trúc lan truyền củng cố lên <span class="lbl-chip lbl-${vCode}">${vCode}</span> (${graphPct}%), đồng thuận <strong>${proof.consensus_count}/${proof.consensus_total}</strong> mô hình.`;
    }

    // 5. Propagation Graph Card + 3 Human-Readable KPIs
    canvasVerify.setTree(res.tree_viz);
    document.getElementById("kpi-replies").textContent = `${Math.max(0, res.tree_viz.n_full - 1)} lượt`;
    document.getElementById("kpi-depth").textContent = `${res.tree_viz.max_depth} tầng`;

    const stat60m = (res.xai.graph_stats || []).find((g) => g.key === "ratio_le_60m");
    const pct60m = stat60m ? `${(stat60m.value * 100).toFixed(0)}%` : "—";
    document.getElementById("kpi-60m").textContent = pct60m;

    const graphBullet = (proof.evidence_bullets || [])[1];
    document.getElementById("graph-proof-line").textContent = graphBullet ? graphBullet.detail : "";

    // 6. Collapsible Drawer Details
    renderXaiCouncil(res.xai, "verify-fusion-strip", "verify-branch-bars");
    renderShowdownTable("verify-model-table", res.models);

    const casesEl = document.getElementById("nearest-cases-list");
    if (proof.nearest_cases && proof.nearest_cases.length) {
      casesEl.innerHTML = proof.nearest_cases
        .map(
          (c) => `
          <button type="button" class="precedent-card" data-jump-tid="${escapeHtml(c.tid)}">
            <div class="precedent-head">
              <span class="lbl-chip lbl-${c.true_label}">${escapeHtml(c.true_label_vi)}</span>
              <span class="precedent-sim">Giống ${(c.similarity * 100).toFixed(1)}% &bull; ${c.n_nodes} nút</span>
            </div>
            <p class="precedent-snippet">${escapeHtml(c.snippet.slice(0, 115))}${c.snippet.length > 115 ? "..." : ""}</p>
          </button>`
        )
        .join("");

      casesEl.querySelectorAll("[data-jump-tid]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const targetTid = btn.dataset.jumpTid;
          document.getElementById("filter-select").value = "all";
          populateEventSelect(targetTid);
          switchTab("cases");
          await loadCurrentEvent();
        });
      });
    } else {
      casesEl.innerHTML = `<div class="meta-line">Không tìm thấy mẫu tương đồng vượt ngưỡng 5% trong kho ${escapeHtml(res.dataset)}.</div>`;
    }
  }

  async function runVerify() {
    const text = document.getElementById("verify-text").value;
    const btn = document.getElementById("btn-verify");
    btn.disabled = true;
    try {
      const res = await apiPost("/api/what_if", {
        dataset: STATE.dataset,
        text,
        template_mode: STATE.topology,
        base_tid: STATE.tid,
        keep_edge_ratio: 1.0,
        max_delay: -1,
      });
      STATE.verifyData = res;
      renderVerifyDossier(res);
    } finally {
      btn.disabled = false;
    }
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  function populateEventSelect(preferredTid = null) {
    const ds = STATE.dataset;
    const filter = document.getElementById("filter-select").value;
    const all = STATE.meta.events[ds] || [];
    let filtered = all;
    if (filter === "highlight") filtered = all.filter((e) => e.win_tag === "highlight");
    else if (filter === "sparse") filtered = all.filter((e) => e.n_nodes <= 180);
    if (!filtered.length) filtered = all;

    document.getElementById("event-count").textContent = filtered.length;
    const sel = document.getElementById("event-select");
    sel.innerHTML = filtered
      .map((e) => {
        const tag = e.win_tag === "highlight" ? "★ " : "";
        return `<option value="${escapeHtml(e.tid)}">${tag}[${e.true_label}] #${escapeHtml(e.tid)} (${e.n_nodes} nút) — ${escapeHtml(e.snippet.slice(0, 48))}...</option>`;
      })
      .join("");
    if (preferredTid && filtered.some((e) => e.tid === preferredTid)) {
      sel.value = preferredTid;
    }
    STATE.tid = sel.value;
  }

  async function loadCurrentEvent() {
    if (!STATE.dataset || !STATE.tid) return;
    const [ev, early] = await Promise.all([
      apiGet(`/api/event?dataset=${encodeURIComponent(STATE.dataset)}&tid=${encodeURIComponent(STATE.tid)}&max_delay=-1`),
      apiGet(`/api/early_trajectory?dataset=${encodeURIComponent(STATE.dataset)}&tid=${encodeURIComponent(STATE.tid)}`),
    ]);
    STATE.eventData = ev;
    STATE.earlyData = early;

    document.getElementById("ev-meta").textContent = `Dataset: ${ev.dataset} • Event ID: #${ev.tid}`;
    document.getElementById("ev-true-badge").textContent = `Nhãn thật: ${ev.true_label_vi}`;
    document.getElementById("ev-tweet-text").textContent = ev.text;

    renderEarlyTrajectoryChart(early);
    document.getElementById("early-slider").value = 7;
    await updateEarlyStep(7);
  }

  function renderEarlyTrajectoryChart(early) {
    const canvas = document.getElementById("early-chart-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    document.getElementById("early-true-note").textContent = `Nhãn thật sự kiện: ${early.true_label}`;
    const pad = { l: 46, r: 18, t: 28, b: 36 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.strokeStyle = "#d6cfc1";
    ctx.lineWidth = 1;
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillStyle = "#5c564d";
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (ph * g) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillText((1 - g * 0.25).toFixed(2).replace(".", ","), 6, y + 4);
    }

    const pts = early.points;
    const xPos = (i) => pad.l + (pw * i) / Math.max(pts.length - 1, 1);
    const yPos = (v) => pad.t + ph * (1 - v);

    for (let c = 0; c < 4; c++) {
      ctx.strokeStyle = CLS_COLORS[c];
      ctx.lineWidth = c === early.y_true ? 3.2 : 1.7;
      ctx.setLineDash([]);
      ctx.beginPath();
      pts.forEach((pt, i) => {
        const x = xPos(i);
        const y = yPos(pt.plus_probs[c]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      pts.forEach((pt, i) => {
        ctx.fillStyle = CLS_COLORS[c];
        ctx.beginPath();
        ctx.arc(xPos(i), yPos(pt.plus_probs[c]), c === early.y_true ? 4.2 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    ctx.strokeStyle = "#171512";
    ctx.lineWidth = 1.9;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    pts.forEach((pt, i) => {
      const x = xPos(i);
      const y = yPos(pt.base_probs[early.y_true]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    pts.forEach((pt, i) => {
      ctx.fillStyle = "#343029";
      ctx.fillText(DEADLINE_SHORT[i] || pt.minutes, xPos(i) - 10, h - 10);
    });

    const legItems = [
      ...CLS_NAMES.map((nm, idx) => ({ nm: `BiGCN+ (${nm})`, c: CLS_COLORS[idx] })),
      { nm: `BiGCN-Base (${early.true_label})`, c: "#171512" },
    ];
    let lx = pad.l;
    legItems.forEach((it) => {
      ctx.fillStyle = it.c;
      ctx.fillRect(lx, 8, 12, 4);
      ctx.fillStyle = "#171512";
      ctx.fillText(it.nm, lx + 16, 14);
      lx += 116;
    });
  }

  async function updateEarlyStep(stepIdx) {
    if (!STATE.earlyData) return;
    const pt = STATE.earlyData.points[stepIdx];
    if (!pt) return;
    document.getElementById("early-time-label").textContent = pt.label;
    document.getElementById("early-kpi").innerHTML = `
      <div class="kpi-chip">Số nút: <strong class="mono-val">${pt.n_nodes}</strong></div>
      <div class="kpi-chip">Độ sâu: <strong class="mono-val">${pt.max_depth}</strong></div>
      <div class="kpi-chip">BiGCN-Plus: <span class="lbl-chip lbl-${pt.plus_pred}">${pt.plus_pred}</span></div>
      <div class="kpi-chip">BiGCN-Base: <span class="lbl-chip lbl-${pt.base_pred}">${pt.base_pred}</span></div>
    `;

    const evStep = await apiGet(
      `/api/event?dataset=${encodeURIComponent(STATE.dataset)}&tid=${encodeURIComponent(STATE.tid)}&max_delay=${pt.minutes}`
    );
    document.getElementById("early-tree-meta").textContent =
      `${evStep.tree_viz.n_full} nút · ${evStep.tree_viz.e_full} cạnh · sâu ${evStep.tree_viz.max_depth}`;
    canvasCases.setTree(evStep.tree_viz);
  }

  function setupListeners() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("dataset-select").addEventListener("change", async (e) => {
      STATE.dataset = e.target.value;
      const bInfo = STATE.meta.bundles_info[STATE.dataset];
      document.getElementById("bundle-pill").textContent =
        `${STATE.dataset} · ${bInfo.n_test_events} mẫu Test`;
      populateEventSelect();
      await loadCurrentEvent();
      await runVerify();
    });

    document.querySelectorAll("[data-topology]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        setActiveTopology(btn.dataset.topology);
        await runVerify();
      });
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const preset = PRESETS[btn.dataset.preset];
        if (!preset) return;
        document.getElementById("verify-text").value = preset.text;
        setActiveTopology(preset.topology);
        await runVerify();
      });
    });

    document.getElementById("btn-verify").addEventListener("click", runVerify);
    document.getElementById("btn-reset-zoom-verify").addEventListener("click", () => canvasVerify.resetView());
    document.getElementById("btn-reset-zoom-cases").addEventListener("click", () => canvasCases.resetView());

    document.getElementById("filter-select").addEventListener("change", () => {
      populateEventSelect();
      loadCurrentEvent();
    });

    document.getElementById("event-select").addEventListener("change", (e) => {
      STATE.tid = e.target.value;
      loadCurrentEvent();
    });

    document.getElementById("btn-send-to-verify").addEventListener("click", async () => {
      if (!STATE.eventData) return;
      document.getElementById("verify-text").value = STATE.eventData.text;
      setActiveTopology("use_base");
      switchTab("verify");
      await runVerify();
    });

    document.getElementById("early-slider").addEventListener("input", (e) => {
      updateEarlyStep(Number(e.target.value));
    });

    document.getElementById("btn-play-early").addEventListener("click", () => {
      if (STATE.playTimer) {
        clearInterval(STATE.playTimer);
        STATE.playTimer = null;
        document.getElementById("btn-play-early").textContent = "▶ Phát";
        return;
      }
      const slider = document.getElementById("early-slider");
      let cur = 0;
      slider.value = 0;
      updateEarlyStep(0);
      document.getElementById("btn-play-early").textContent = "⏸ Tạm dừng";
      STATE.playTimer = setInterval(() => {
        cur += 1;
        if (cur > 7) {
          clearInterval(STATE.playTimer);
          STATE.playTimer = null;
          document.getElementById("btn-play-early").textContent = "▶ Phát";
          return;
        }
        slider.value = cur;
        updateEarlyStep(cur);
      }, 1100);
    });
  }

  async function init() {
    canvasVerify = new TreeCanvas("tree-canvas-verify", "tree-tooltip-verify");
    canvasCases = new TreeCanvas("tree-canvas-cases", "tree-tooltip-cases");
    setupListeners();

    const meta = await apiGet("/api/meta");
    STATE.meta = meta;

    const dsSel = document.getElementById("dataset-select");
    if (!meta.available_datasets.length) {
      document.getElementById("bundle-pill").textContent = "Chưa tìm thấy gói trọng số .pt";
      return;
    }

    dsSel.innerHTML = meta.available_datasets.map((d) => `<option value="${d}">${d}</option>`).join("");
    STATE.dataset = meta.available_datasets.includes("Twitter16") ? "Twitter16" : meta.available_datasets[0];
    dsSel.value = STATE.dataset;

    const bInfo = meta.bundles_info[STATE.dataset];
    document.getElementById("bundle-pill").textContent =
      `${STATE.dataset} · ${bInfo.n_test_events} mẫu Test`;

    populateEventSelect();
    await loadCurrentEvent();

    document.getElementById("verify-text").value = PRESETS.rumor.text;
    setActiveTopology(PRESETS.rumor.topology);
    await runVerify();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
