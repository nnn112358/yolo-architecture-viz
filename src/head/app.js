/* ================= UI アクション・イベント登録・初期化 ================= */
function badge() {
  const cd = clsData();
  if (cd) {
    $("det-badge").textContent = IS_POSE
      ? `関節: ${cd.id}:${cd.name} (${cd.count}/${D.boxes.length}人 · 最大 ${fmtScore(cd.maxscore)})`
      : D.headType === "sem" && cd.pct !== undefined
        ? `表示: ${cd.id}:${cd.name} (${cd.pct.toFixed(1)}% · 最大 ${fmtScore(cd.maxscore)})`
        : `表示: ch${cd.id} ${cd.name}` + (cd.count ? ` ×${cd.count}` : ` (${fmtScore(cd.maxscore)})`);
    return;
  }
  if (D.headType === "classify" && D.cls) {
    const t = D.cls.top[0];
    $("det-badge").textContent = `Top-1: ${t.name} (${(t.prob * 100).toFixed(1)}%)`;
    return;
  }
  if (D.headType === "depth" && D.depth) {
    $("det-badge").textContent = `深度: ${D.depth.min}〜${D.depth.max}m (中央値 ${D.depth.median}m)`;
    return;
  }
  if (D.headType === "sem" && D.sem) {
    const t = D.sem.shares[0];
    $("det-badge").textContent = `セグメント: ${D.sem.nc}ch (最多 ${t.name} ${t.pct.toFixed(1)}%)`;
    return;
  }
  const c = {};
  for (const b of D.boxes) c[b.name] = (c[b.name] || 0) + 1;
  $("det-badge").textContent = D.boxes.length
    ? "検出: " + Object.entries(c).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(" · ")
    : "検出なし";
}

function strip() {
  const sc = curScale(), el = $("calc-strip");
  if (selFn !== null && gran === "onnx") {
    const u = onnxListOf(selScale, selStage)[selFn];
    if (u) {
      const ttl = selStage === "out" ? HEAD_NAME : `${sc.name} · ${sc.stages[selStage].title}`;
      el.innerHTML = `${esc(ttl)} → <b>${esc(u.onnxOp)}</b> (${esc(u.onnxName)}) <span class="m">· ${esc(u.lhs)} = ${esc(u.rhs)} · ${tup(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</span>`;
      return;
    }
  }
  if (selStage === "out") {
    const midTxt = IS_SPECIAL ? `${sc.role}` : `P3 (6400) + P4 (1600) + P5 (400) → ${IS_OBB ? "回転 NMS" : "NMS"}`;
    el.innerHTML = `${HEAD_NAME} 出力 · (${OUT_SHAPE.join(", ")}) <span class="m">· ${esc(midTxt)} · ONNX ${HEAD_ONNX.total} ops · 合計 ${fmt(D.detectParams)} params</span>`;
    return;
  }
  const st = sc.stages[selStage];
  if (selFn !== null) {
    const fd = fnResolved(selScale, selStage, selFn);
    if (fd) {
      el.innerHTML = `${sc.name} · ${esc(st.title)} → <b>${esc(fd.op)}</b> <span class="m">· ${esc(fd.code)} · ${tup(fd.inShape)} → ${tup(fd.outShape)}${fd.params ? ` · ${fmt(fd.params)} params` : ""}</span>`;
      return;
    }
  }
  el.innerHTML = `${sc.name} · ${esc(st.title)} <span class="m">· ${esc(st.path)} · ${esc(st.op)} · → (1,${st.C},${st.H},${st.W})${st.params ? ` · ${fmt(st.params)} params` : ""}</span>`;
}

function renderAll(scrollCode = true) { renderDiagram(); renderCode(scrollCode); renderValues(); strip(); }

function selectScale(nextScale) {
  selScale = nextScale;
  if (selFn !== null && selFn >= fnListOf(selScale, selStage).length) selFn = null;
  renderAll();
}

function toggleExpandStage(sid, want) {
  if (!fnListOf(selScale, sid).length) return;
  const open = want ?? !expandedStages.has(sid);
  if (open) expandedStages.add(sid);
  else { expandedStages.delete(sid); if (selStage === sid) selFn = null; }
  renderAll();
}

function setGran(next) {
  if (gran === next) return;
  const prevFn = selFn;
  gran = next;
  $("gran-onnx").classList.toggle("active", gran === "onnx");
  $("gran-pt").classList.toggle("active", gran === "pytorch");
  if (gran === "pytorch") expandedStages.delete("out");
  if (prevFn !== null) {
    if (gran === "pytorch") {
      const ou = onnxListOf(selScale, selStage)[prevFn];
      selFn = (selStage !== "out" && ou && ou.ptFn !== null && ou.ptFn !== undefined && ptFnListOf(selScale, selStage)[ou.ptFn]) ? ou.ptFn : null;
    } else {
      const idx = onnxListOf(selScale, selStage).findIndex(o => o.ptFn === prevFn);
      selFn = idx >= 0 ? idx : null;
    }
  }
  renderAll();
}

function setClass(val) {
  selCls = val === "" || val === null || val === undefined ? null : +val;
  selInst = 0;
  clsPicker.syncControls(); badge(); renderAll();
}

const clsPicker = createClassPicker(IS_POSE
  ? { getData: () => D, getSelected: () => selCls, getClassInfo: cid => D.classes[String(cid)], onSelect: setClass, itemLabel: "関節", unitSuffix: "点", idPrefix: "", allLabel: "全関節" }
  : { getData: () => D, getSelected: () => selCls, getClassInfo: cid => D.classes[String(cid)], onSelect: setClass });

function bindEvents() {
  $("canvas").addEventListener("click", e => {
    const ex = e.target.closest("[data-exp-st]"); if (ex) { toggleExpandStage(ex.dataset.expSt); return; }
    const fn = e.target.closest(".fn-node[data-st][data-fn]");
    if (fn) { selStage = fn.dataset.st; selFn = +fn.dataset.fn; mode = "sel"; renderAll(); return; }
    const n = e.target.closest("[data-st]");
    if (n) { selStage = n.dataset.st; selFn = null; mode = "sel"; renderAll(); }
  });
  $("canvas").addEventListener("dblclick", e => {
    if (e.target.closest("[data-exp-st], .fn-node")) return;
    const n = e.target.closest(".node[data-st], .fn-outer[data-st]");
    if (n) toggleExpandStage(n.dataset.st);
  });
  $("code-pre").addEventListener("click", e => {
    const ex = e.target.closest("[data-exp-st]");
    if (ex) { toggleExpandStage(ex.dataset.expSt); return; }
    const row = e.target.closest("div[data-st]");
    if (!row) return;
    selStage = row.dataset.st;
    selFn = row.dataset.fn !== undefined ? +row.dataset.fn : null;
    mode = "sel";
    renderAll(false);
  });
  $("code-pre").addEventListener("dblclick", e => {
    if (e.target.closest("[data-exp-st]")) return;
    const row = e.target.closest("div[data-st]");
    if (row && !row.classList.contains("sub")) toggleExpandStage(row.dataset.st);
  });
  $("gran-onnx").onclick = () => setGran("onnx");
  $("gran-pt").onclick = () => setGran("pytorch");
  $("expand-all-fn").onclick = () => {
    if (expandedStages.size) { expandedStages.clear(); selFn = null; }
    else { for (const sid of [...D.stageOrder, "out"]) if (fnListOf(selScale, sid).length) expandedStages.add(sid); }
    renderAll();
  };
  $("scale-seg").addEventListener("click", e => {
    const b = e.target.closest("button[data-scale]");
    if (b) selectScale(+b.dataset.scale);
  });
  $("thumb-size").addEventListener("input", e => {
    thumbSize = +e.target.value;
    $("thumb-val").textContent = thumbSize + "px";
    renderDiagram();
  });
  $("val-body").addEventListener("click", e => {
    const ex = e.target.closest("[data-exp-st]"); if (ex) { toggleExpandStage(ex.dataset.expSt); return; }
    const pf = e.target.closest("[data-pick-fn]"); if (pf) { selFn = +pf.dataset.pickFn; expandedStages.add(selStage); renderAll(); return; }
    const fb = e.target.closest("[data-fn-back]"); if (fb) { selFn = null; renderAll(); return; }
    const h = e.target.closest("[data-heat]"); if (h) { showHeat = h.dataset.heat === "1"; renderValues(); return; }
    const op = e.target.closest("[data-open-picker]"); if (op) { clsPicker.toggle(true); return; }
    const sc = e.target.closest("[data-set-cls]"); if (sc) { setClass(sc.dataset.setCls); return; }
    const pk = e.target.closest("[data-pick-cls]"); if (pk) { const cid = +pk.dataset.pickCls; setClass(selCls === cid ? null : cid); return; }
    const ins = e.target.closest("[data-inst]"); if (ins) { selInst = +ins.dataset.inst; renderValues(); return; }
    const tp = e.target.closest("[data-toggle-protos]"); if (tp) { showAllProtos = !showAllProtos; renderValues(); return; }
    const jp = e.target.closest("[data-jump]");
    if (jp) { const [s, sid] = jp.dataset.jump.split(","); selScale = +s; selStage = sid; selFn = null; mode = "sel"; renderAll(); }
  });
  $("mode-sel").onclick = () => { mode = "sel"; renderValues(); };
  $("mode-branch").onclick = () => { mode = "branch"; renderValues(); };
  $("mode-matrix").onclick = () => { mode = "matrix"; renderValues(); };
  addEventListener("keydown", e => {
    if (e.target.closest?.("input,textarea,button,select")) return;
    if (IS_MULTI_SCALE && (e.key === "1" || e.key === "2" || e.key === "3")) { selectScale(+e.key - 1); return; }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const d = e.key === "ArrowDown" ? 1 : -1;
      const fns = expandedStages.has(selStage) ? fnListOf(selScale, selStage) : [];
      if (fns.length) {
        const nextFn = selFn === null ? (d > 0 ? 0 : -1) : selFn + d;
        if (nextFn >= 0 && nextFn < fns.length) { selFn = nextFn; renderAll(); return; }
        if (selFn !== null && nextFn < 0) { selFn = null; renderAll(); return; }
      }
      const idx = NAV_ORDER.indexOf(selStage);
      selStage = NAV_ORDER[Math.max(0, Math.min(NAV_ORDER.length - 1, idx + d))];
      selFn = null;
      renderAll();
    }
    if (e.key === "Enter") toggleExpandStage(selStage);
  });
}

function initPage() {
  $("head-title").textContent = D.title || "YOLO11n Detect Head";
  $("parent-link").href = D.parentPage || "yolo11_viz.html";
  $("parent-link").textContent = D.parentLabel || "← YOLO11n 全体";
  $("gran-onnx").textContent = `ONNX (${HEAD_ONNX.total})`;
  $("gran-pt").textContent = `PyTorch (${PT_FN_TOTAL})`;
  $("head-nav").innerHTML = HEAD_NAV.map(h =>
    `<a href="${h.file}" class="${h.key === HEAD_KEY ? "active" : ""}" title="${esc(h.title)}">${esc(h.label)}</a>`
  ).join("");
  $("thumb-size").value = String(thumbSize);
  $("thumb-val").textContent = thumbSize + "px";
  if (!IS_MULTI_SCALE) {
    $("scale-seg").hidden = true;
    $("mode-matrix").hidden = true;
  }
  if (!D.classOrder || !D.classOrder.length) {
    const cb = document.querySelector(".cls-bar");
    if (cb) cb.hidden = true;
  }
  if (IS_POSE) {
    const bar = $("cls-drawer").querySelector(".cls-drawer-bar");
    bar.querySelector(".lbl").textContent = "関節（17点）を選択:";
    $("cls-search").placeholder = "関節名・番号で検索 (例: 鼻, 手首, 肩, 0)";
    $("cls-sort-id").textContent = "0–16 順";
    $("cls-drawer-all").textContent = "全関節";
  }
  bindDivider($("divider"), "pane-left", "pane-right", 120);
  bindDivider($("h-divider"), "pane-code", "pane-values", 80);
  bindEvents();
  clsPicker.populate();
  badge();
  renderAll();
}

initPage();
