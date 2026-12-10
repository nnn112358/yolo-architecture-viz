/* ================= UI アクション・イベント登録・初期化 ================= */
function strip() {
  const i = sel.layer, el = $("calc-strip");
  if (sel.unit !== null) {
    const u = unitsOf(i)[sel.unit];
    if (u && u.onnxOp) {
      el.innerHTML = `L${i} · ${esc(u.onnxOp)} (${esc(u.onnxName)}) <span class="m">· ${esc(u.lhs)} = ${esc(u.rhs)} · ${shapeTxt(u.out)}</span>`;
    } else if (u) {
      el.innerHTML = `L${i} · ${esc(u.lhs)} = ${esc(u.rhs)} <span class="m">· ${u.ops.map(o => o.op).join(" → ")} · ${shapeTxt(u.out)}</span>`;
    }
    return;
  }
  if (i < 0) {
    el.innerHTML = `x · 入力 (1,${IN_CH},${IMGSZ},${IMGSZ}) <span class="m">· ${esc(D.source)} を letterbox</span>`;
    return;
  }
  const opSummary = gran === "onnx"
    ? `ONNX 演算 ${ONNX_OPS[i].units.length} 個`
    : `PyTorch の演算 ${OPS[i].units.reduce((a, u) => a + u.ops.length, 0)} 回`;
  el.innerHTML = `L${i} · ${vname(i)} = self.model[${i}](${inputsOf(i).map(vname).join(", ")}) <span class="m">· ${esc(spec(i))} · → ${tup(outShape(i))} · ${fmt(paramsOf(i))} params · ${opSummary}</span>`;
}

function renderAllPanes() { renderDiagram(); renderCode(); renderValues(); strip(); }

function select(layer, unit = null, scrollDiagram = false) {
  sel = { layer, unit };
  markDiagram(); renderCode(); renderValues(); strip();
  if (scrollDiagram) scrollToNode(layer, unit);
}

function toggle(i, open) {
  if (i < 0) return;
  const want = open ?? !expanded.has(i);
  if (want) expanded.add(i); else expanded.delete(i);
  sel = { layer: i, unit: null };
  renderAllPanes();
  scrollToNode(i, null);
}

function scrollToNode(i, u) {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo || !geo.box[i]) return;
  const b = geo.box[i];
  let x = b.x, y = b.y, w = b.w, h = b.h;
  if (u !== null && expanded.has(i)) { const p = subLayout(i).pos.u[u]; x += p.x; y += p.y; w = p.w; h = p.h; }
  x *= zoom; y *= zoom; w *= zoom; h *= zoom;
  const left = svg.offsetLeft + x, top = svg.offsetTop + y, opt = { behavior: "smooth" };
  if (left < el.scrollLeft || left + Math.min(w, el.clientWidth - 40) > el.scrollLeft + el.clientWidth) opt.left = Math.max(0, left - 30);
  if (top < el.scrollTop || top + Math.min(h, el.clientHeight - 80) > el.scrollTop + el.clientHeight) opt.top = Math.max(0, top - 50);
  if ("left" in opt || "top" in opt) el.scrollTo(opt);
}

function badge() {
  const cd = clsData();
  if (cd) {
    $("det-badge").textContent = TASK === "sem"
      ? `表示: ${cd.id}:${cd.name} (${cd.pct}%)`
      : TASK === "classify"
        ? `表示: #${cd.id} ${cd.name} (${(cd.maxscore * 100).toFixed(1)}%)`
        : `表示: ch${cd.id} ${cd.name}` + (cd.count ? ` ×${cd.count}` : ` (${fmtScore(cd.maxscore)})`);
    return;
  }
  if (TASK === "classify" && D.cls) {
    const t0 = D.cls.top[0];
    $("det-badge").textContent = `予測: ${t0.name} (${(t0.prob * 100).toFixed(1)}%)`;
    return;
  }
  if (TASK === "depth" && D.depth) {
    $("det-badge").textContent = `深度: ${D.depth.min}–${D.depth.max}m (平均 ${D.depth.mean}m)`;
    return;
  }
  if (TASK === "sem" && D.sem) {
    $("det-badge").textContent = "領域: " + D.sem.shares.slice(0, 3).map(s => `${s.name} ${Math.round(s.pct)}%`).join(" · ");
    return;
  }
  const c = {};
  for (const b of D.boxes) c[b.name] = (c[b.name] || 0) + 1;
  $("det-badge").textContent = "検出: " + (D.boxes.length ? Object.entries(c).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(" · ") : "なし");
}

function setClass(val) {
  const next = val === "" || val === null || val === undefined ? null : +val;
  if (next !== null && (!D.classes || !D.classes[String(next)])) {
    if (!D.sample && lastOnnx) D.classes[String(next)] = buildOnnxClass(lastOnnx, next, D.boxes);
    else return;
  }
  selCls = next;
  selInst = 0;
  clsPicker.syncControls(); badge();
  renderDiagram(); renderValues(); strip();
}

function applyData(nd) {
  D = nd;
  if (D.sample) lastOnnx = null;
  selCls = null;
  for (const k in svgThumb) delete svgThumb[k];
  $("sample").hidden = D.sample;
  clsPicker.populate(); badge();
  renderDiagram(); renderValues(); strip();
}

function setGran(next) {
  if (gran === next) return;
  const prevUnit = sel.unit, prevLayer = sel.layer;
  gran = next;
  $("gran-onnx").classList.toggle("active", gran === "onnx");
  $("gran-pt").classList.toggle("active", gran === "pytorch");
  if (prevUnit !== null && prevLayer >= 0) {
    if (gran === "pytorch") {
      const ou = ONNX_OPS[prevLayer] && ONNX_OPS[prevLayer].units[prevUnit];
      sel.unit = (ou && ou.ptUnit !== null && ou.ptUnit !== undefined && OPS[prevLayer].units[ou.ptUnit]) ? ou.ptUnit : null;
    } else {
      const idx = ONNX_OPS[prevLayer] ? ONNX_OPS[prevLayer].units.findIndex(u => u.ptUnit === prevUnit) : -1;
      sel.unit = idx >= 0 ? idx : null;
    }
  }
  renderAllPanes();
}

const clsPicker = createClassPicker({ getData: () => D, getSelected: () => selCls, getClassInfo: classInfoOf, onSelect: setClass });

function bindEvents() {
  $("canvas").addEventListener("click", e => {
    const ti = e.target.closest("[data-toggle-img]"); if (ti) { toggleLayerImg(+ti.dataset.toggleImg); return; }
    const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
    const n = e.target.closest(".node"); if (n) select(+n.dataset.l, n.dataset.u !== undefined ? +n.dataset.u : null);
  });
  $("canvas").addEventListener("dblclick", e => {
    if (e.target.closest("[data-exp], [data-toggle-img]") || e.target.closest(".node.unit, .node.io")) return;
    const n = e.target.closest(".node, .outer"); if (n) toggle(+n.dataset.l);
  });
  $("layer-vis-btn").onclick = () => toggleLayerDrawer();
  $("layer-drawer-close").onclick = () => toggleLayerDrawer(false);
  $("layer-drawer").addEventListener("click", e => {
    const pr = e.target.closest("[data-lpreset]"); if (pr) { applyLayerPreset(pr.dataset.lpreset); return; }
    const lv = e.target.closest("[data-lvis]"); if (lv) { toggleLayerImg(+lv.dataset.lvis); return; }
    const lg = e.target.closest("[data-lgrp]");
    if (lg) {
      const ids = LAYER_GROUPS[+lg.dataset.lgrp].ids, allOff = ids.every(i => hiddenImgs.has(i));
      for (const i of ids) { if (allOff) hiddenImgs.delete(i); else hiddenImgs.add(i); }
      renderLayerDrawer(); renderDiagram();
    }
  });
  $("code-pre").addEventListener("click", e => {
    const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
    const r = e.target.closest("div[data-l]"); if (r) select(+r.dataset.l, r.dataset.u !== undefined ? +r.dataset.u : null, true);
  });
  $("code-pre").addEventListener("dblclick", e => {
    const r = e.target.closest("div[data-l]");
    if (r && !r.classList.contains("sub") && +r.dataset.l >= 0) { getSelection()?.removeAllRanges(); toggle(+r.dataset.l); }
  });
  $("val-body").addEventListener("click", e => {
    const ex = e.target.closest("[data-exp]"); if (ex) { toggle(+ex.dataset.exp); return; }
    const up = e.target.closest("[data-up]"); if (up) { select(+up.dataset.up, null, true); return; }
    const h = e.target.closest("[data-heat]"); if (h) { showHeat = h.dataset.heat === "1"; renderValues(); return; }
    const op = e.target.closest("[data-open-picker]"); if (op) { clsPicker.toggle(true); return; }
    const sc = e.target.closest("[data-set-cls]"); if (sc) { setClass(sc.dataset.setCls); return; }
    const pk = e.target.closest("[data-pick-cls]"); if (pk) { const cid = +pk.dataset.pickCls; setClass(selCls === cid ? null : cid); return; }
    const ins = e.target.closest("[data-inst]"); if (ins) { selInst = +ins.dataset.inst; renderValues(); return; }
    const tp = e.target.closest("[data-toggle-protos]"); if (tp) { showAllProtos = !showAllProtos; renderValues(); return; }
    const c = e.target.closest(".card[data-l]"); if (c) { mode = "sel"; select(+c.dataset.l, null, true); }
  });
  $("mode-sel").onclick = () => { mode = "sel"; renderValues(); };
  $("mode-all").onclick = () => { mode = "all"; renderValues(); };
  $("gran-onnx").onclick = () => setGran("onnx");
  $("gran-pt").onclick = () => setGran("pytorch");
  $("expand-all").onclick = () => { for (let i = 0; i < N; i++) expanded.add(i); renderAllPanes(); };
  $("collapse-all").onclick = () => { expanded.clear(); sel.unit = null; renderAllPanes(); };
  $("thumb-size").addEventListener("input", e => { thumbSize = +e.target.value; $("thumb-val").textContent = thumbSize + "px"; renderDiagram(); });
  addEventListener("keydown", e => {
    if (e.target.closest?.("input,textarea,button,select")) return;
    const i = sel.layer;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const d = e.key === "ArrowDown" ? 1 : -1;
      if (i >= 0 && expanded.has(i)) {
        const n = unitsOf(i).length, u = sel.unit === null ? (d > 0 ? 0 : -1) : sel.unit + d;
        if (u >= 0 && u < n) { select(i, u, true); return; }
        if (sel.unit !== null && u < 0) { select(i, null, true); return; }
      }
      select(Math.max(-1, Math.min(N - 1, i + d)), null, true);
    }
    if (e.key === "Enter") toggle(i);
  });
}

function initPage() {
  bindDivider($("divider"), "pane-left", "pane-right");
  bindDivider($("h-divider"), "pane-code", "pane-values");
  $("title-pill").textContent = `${META.title} 計算モデル`;
  $("model-nav").innerHTML = MODEL_LINKS.map(m =>
    `<a href="${m.file}" class="${m.id === META.id ? "active" : ""}" title="${esc(m.title)} の可視化を開く">${esc(m.label)}</a>`
  ).join("");
  const topHp = HEAD_PAGES[META.id];
  if (topHp) {
    const hlEl = $("head-link");
    hlEl.href = topHp[0];
    hlEl.textContent = topHp[1];
    hlEl.title = `${META.title} の Head 各中間層・PyTorch 関数可視化を開く`;
    hlEl.hidden = false;
  }
  $("gran-onnx").textContent = `ONNX (${ONNX_TOTAL})`;
  $("gran-pt").textContent = `PyTorch (${PT_TOTAL})`;
  $("expand-all").title = `全 ${N} 層を現在の粒度で展開`;
  $("spec-pill").textContent = `${N} 層 (L0–L${HEAD}) · ONNX ${ONNX_TOTAL} ops · ${fmt(D.total_params)} params · ダブルクリックで展開`;
  if (TASK === "depth" || !D.classOrder || !D.classOrder.length) {
    $("cls-bar").hidden = true;
  } else {
    const clLbl = $("cls-bar").querySelector(".lbl"), cpBtn = $("cls-picker-btn");
    if (TASK === "classify" || TASK === "rtdetr" || NC > 100) { clLbl.textContent = `Top-${D.classOrder.length} クラス:`; cpBtn.textContent = "一覧"; }
    else if (TASK === "sem") { clLbl.textContent = `クラス (${NC}ch):`; cpBtn.textContent = `${NC}ch 一覧`; }
    clsPicker.populate();
  }
  bindEvents();
  badge();
  renderAllPanes();
}

initPage();
